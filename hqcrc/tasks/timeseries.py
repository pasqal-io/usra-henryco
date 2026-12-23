"""Fit and autoregressive-prediction loops for time-series tasks.

``fit_circuit_loop`` runs the circuit once per training step; ``fit_loop`` turns
the outcomes into measurement vectors, reservoir states and a ridge read-out;
``predict_loop`` forecasts autoregressively, running the circuit at every step.
The ``*_no_circ`` loops are the classical-only counterparts, with a synthesised
measurement matrix. All arrays are column-per-time-step: ``data`` is
``(n_dims, T)``.
"""

import logging
from datetime import datetime, timezone
from math import isclose

import numpy as np
from pasqal_cloud import SDK
from qutip import Qobj
from tqdm import tqdm

from hqcrc.circuit.composer import CircuitComposer
from hqcrc.config.hyperparams import Hyperparameters
from hqcrc.config.noise import Noise
from hqcrc.execution.backend import build_backend
from hqcrc.execution.cloud import (
    FAILED_JOB_STATUSES,
    MAX_JOBS_PER_BATCH,
    SDK_ERRORS,
    collapse_replicas,
    record_batch_jobs,
)
from hqcrc.flows.checkpoint import RunCheckpoint
from hqcrc.measurement.protocol import MeasurementProtocolCollection
from hqcrc.measurement.strategies import compute_measurement_vector, random_measurement_matrix
from hqcrc.reservoir.dynamics import (
    apply_feature_map,
    create_reservoir_states,
    create_reservoir_vector,
)
from hqcrc.reservoir.regression import ridge_regression
from hqcrc.reservoir.reservoir import ReservoirCollection
from hqcrc.utils.metrics import vpt as compute_vpt

log = logging.getLogger(__name__)


def _reattach_job(
    backend,
    checkpoint: RunCheckpoint,
    stage: str,
    t: int,
    batches: dict,
):
    """Return (batch, job_index) for the cloud job recorded for step `t`, or None.

    None means the step has no recorded job, the batch can no longer be
    fetched, or the job failed — in all cases the step must be resubmitted.
    `batches` caches re-attached batches by ID so each is fetched only once.
    """
    ref = checkpoint.load_job(stage, t)
    if ref is None:
        return None
    batch_id, index = ref
    try:
        if batch_id not in batches:
            batches[batch_id] = backend.get_batch(batch_id)
        batch = batches[batch_id]
        batch.refresh()
        status = batch.ordered_jobs[index].status
    except (Exception, *SDK_ERRORS):
        log.warning("Could not re-attach to job %d of batch %s; resubmitting.", index, batch_id)
        return None
    if status in FAILED_JOB_STATUSES:
        log.warning("Job %d of batch %s is %s; resubmitting.", index, batch_id, status)
        return None
    return batch, index


def _log_batch(
    hyperparameters: Hyperparameters,
    stage: str,
    run: str,
    batch_id: str,
    steps: list[int],
) -> None:
    """Record submitted jobs in the batch log (see record_batch_jobs).

    A write failure is logged, not raised: the jobs are already submitted and paid for,
    so the run carries on (the batch ID is also in the INFO log).
    """
    try:
        record_batch_jobs(hyperparameters.path, stage, run, batch_id, steps)
    except OSError:
        log.exception("Could not record batch %s in the batch log.", batch_id)


def _to_logical(outcome: dict | Qobj, hyperparameters: Hyperparameters) -> dict | Qobj:
    """Fold a physical replica-register count dict into logical ``n_qubits`` counts.

    A no-op for ``replicas == 1``. Callers store the raw physical outcome and apply
    this only for read-out, so per-replica behaviour stays inspectable on disk.
    """
    if hyperparameters.replicas == 1:
        return outcome
    return collapse_replicas(outcome, hyperparameters.n_qubits, hyperparameters.replicas)


def _restore_rng(steps: dict[int, dict]) -> None:
    """Restore the global NumPy RNG to its state after the last saved step.

    A resumed run then draws the same samples an uninterrupted run would have.
    """
    if steps and "rng_state" in steps[max(steps)]:
        np.random.set_state(steps[max(steps)]["rng_state"])


def fit_circuit_loop(
    data: np.ndarray,
    hyperparameters: Hyperparameters,
    circuit: CircuitComposer,
    noise: Noise | None = None,
    sdk: SDK | None = None,
    checkpoint: RunCheckpoint | None = None,
    stage: str = "fit",
) -> dict[str, dict | Qobj]:
    """Run the circuit once per training step and return ``{"fit_<t>": outcome}``.

    Step ``t`` encodes the input column ``data[:, t]``, for ``t`` in
    ``0 .. train_length-1``. Local backends (``"qutip"``, ``"sv"``) run the
    steps one by one. The cloud backend submits all steps up front, in batches
    of ``hyperparameters.batch_size`` jobs, logs each batch to the batch log in
    ``hyperparameters.path``, then collects the jobs in step order.

    Args:
        data: Input series, shape ``(n_dims, T)`` with ``T >= train_length``.
        hyperparameters: Run configuration.
        circuit: Circuit composer that builds the sequence and its memory map.
        noise: Optional noise model for the local backends.
        sdk: Authenticated Pasqal Cloud SDK; required for ``backend="cloud"``.
        checkpoint: When given, every step's outcome is persisted as soon as it
            is available, and steps already saved are loaded instead of re-run.
            On the cloud backend each job's (batch ID, index) is recorded at
            submission, so a resumed run collects still-valid jobs from their
            original batch rather than resubmitting them.
        stage: Checkpoint sub-directory for this loop's steps.

    Returns:
        The outcome of every training step, keyed ``"fit_0"``, ``"fit_1"``, ...
        in step order. An outcome is a bitstring-count dict when shots are
        taken, otherwise the final state (a ``qt.Qobj`` for QuTiP, a
        ``torch.Tensor`` for emu-sv). Replica registers are not folded here.

    Raises:
        ValueError: If ``backend`` is ``"cloud"`` and ``sdk`` is ``None``.
    """
    backend = build_backend(
        hyperparameters=hyperparameters,
        noise=noise,
        sdk=sdk,
    )
    n_steps = hyperparameters.train_length
    outcomes = {}
    if checkpoint is not None:
        saved = checkpoint.load_steps(stage)
        outcomes = {t: s["outcome"] for t, s in saved.items() if t < n_steps}
        if outcomes:
            log.info("Loaded %d/%d fit outcomes from %s", len(outcomes), n_steps, checkpoint.root)
        _restore_rng(saved)
    todo = [t for t in range(n_steps) if t not in outcomes]

    def _store(t: int, outcome) -> None:
        outcomes[t] = outcome
        if checkpoint is not None:
            checkpoint.save_step(
                stage,
                t,
                {"outcome": outcome, "rng_state": np.random.get_state()},
            )

    if hyperparameters.backend in ["qutip", "sv"]:
        for t in tqdm(todo, desc="Training", initial=n_steps - len(todo), total=n_steps):
            memory_map_assigned = circuit.create_memory_map(data=data[:, t : t + 1])
            sequence = circuit.sequence.build(**memory_map_assigned)
            sequence.measure(basis="ground-rydberg")
            _store(t, backend.run(sequence))

    if hyperparameters.backend == "cloud" and todo:
        run = datetime.now(timezone.utc).isoformat()
        pending = {}  # t -> (batch, job index)
        if checkpoint is not None:
            batches = {}
            for t in todo:
                ref = _reattach_job(backend, checkpoint, stage, t, batches)
                if ref is not None:
                    pending[t] = ref
        to_submit = [t for t in todo if t not in pending]
        # Submit consecutive chunks of at most batch_size jobs (validated to be
        # <= MAX_JOBS_PER_BATCH) as separate batches, all up front so they queue
        # together.
        batch_size = hyperparameters.batch_size
        for start in range(0, len(to_submit), batch_size):
            chunk = to_submit[start : start + batch_size]
            jobs = [
                {
                    "runs": hyperparameters.shots,
                    "variables": circuit.create_memory_map(data=data[:, t : t + 1]),
                }
                for t in chunk
            ]
            batch = backend.submit_batch(
                sequence=circuit.sequence,
                jobs=jobs,
            )
            log.info(
                "Submitted %s batch %s: %d jobs, steps %d-%d.",
                stage,
                batch.id,
                len(chunk),
                chunk[0],
                chunk[-1],
            )
            _log_batch(hyperparameters, stage, run, batch.id, chunk)
            for index, t in enumerate(chunk):
                pending[t] = (batch, index)
                if checkpoint is not None:
                    checkpoint.record_job(stage, t, batch.id, index)
        for t in tqdm(todo, desc="Training", initial=n_steps - len(todo), total=n_steps):
            batch, index = pending[t]
            _store(t, backend.collect_job(batch, job_index=index))

    return {f"fit_{t}": outcomes[t] for t in range(n_steps)}


def fit_loop(
    outcome_dict: dict[str, dict | Qobj],
    data: np.ndarray,
    hyperparameters: Hyperparameters,
    measurement_collection: MeasurementProtocolCollection,
    reservoirs: ReservoirCollection,
    target: np.ndarray | None = None,
    meas_key: str = "meas",
    reservoir_dim: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Train the ridge read-out on the circuit outcomes of the training steps.

    The outcomes are folded to logical qubits (for replica registers), turned
    into measurement vectors, and fed with the inputs through the leaky
    reservoir update, starting from a zero state. The read-out is fitted on
    the states after the first ``prune_length`` steps.

    Args:
        outcome_dict: Outcomes keyed ``"fit_<t>"``, as returned by
            ``fit_circuit_loop``; one per training step, in step order.
        data: Input series, shape ``(n_dims, T)``; its first ``train_length``
            columns are the training inputs.
        hyperparameters: Run configuration.
        measurement_collection: Measurement protocols that turn an outcome into
            a measurement vector.
        reservoirs: Reservoirs used in the update and the read-out.
        target: Regression target, shape ``(input_dim, train_length -
            prune_length)``. Defaults to the one-step-ahead inputs
            ``data[:, prune_length + 1 : train_length + 1]``.
        meas_key: Key of the reservoir in `reservoirs` used to project the raw
            measurement vector into the recurrent state. Defaults to "meas";
            pass "meas0", "meas1", etc. to select a per-group reservoir.
        reservoir_dim: Dimension of the shared recurrent state. Defaults to
            the number of rows of the measurement matrix (the measurement
            collection's own meas_size). Pass the total meas_size across all
            split groups when `measurement_collection` is a single group with
            a smaller meas_size than the shared recurrent state.

    Returns:
        A tuple ``(W_out, states, r, M_array)``: the read-out weights, shape
        ``(input_dim, dim_states)``; the read-out states, shape ``(dim_states,
        train_length)``; the reservoir states, shape ``(reservoir_dim,
        train_length)``; and the measurement matrix, one column per outcome.
    """
    if target is None:
        target = data[:, hyperparameters.prune_length + 1 : hyperparameters.train_length + 1]

    M_out = compute_measurement_vector(
        outcome_dict={k: _to_logical(v, hyperparameters) for k, v in outcome_dict.items()},
        measurement_collection=measurement_collection,
        hyperparameters=hyperparameters,
    )
    M_array = np.column_stack([v.ravel() for v in M_out.values()])
    if reservoir_dim is None:
        reservoir_dim = M_array.shape[0]
    r = create_reservoir_vector(
        r=np.zeros((reservoir_dim, 1)),
        data=data[:, : hyperparameters.train_length],
        M_arr=M_array,
        hyperparameters=hyperparameters,
        reservoirs=reservoirs,
        meas_key=meas_key,
    )
    states = create_reservoir_states(
        r=r,
        data=data[:, : hyperparameters.train_length],
        reservoirs=reservoirs,
    )
    W_out = ridge_regression(
        states=states[:, hyperparameters.prune_length :],
        target=target,
        regularization=hyperparameters.regularization,
    )

    return W_out, states, r, M_array


def create_predict_step(
    r: np.ndarray,
    x: np.ndarray,
    W_out: np.ndarray,
    reservoirs: ReservoirCollection,
) -> np.ndarray:
    """Return the one-step forecast ``W_out @ [1; r_out(r); x_out(x)]``.

    Args:
        r: Reservoir state; reshaped to a column ``(reservoir_dim, 1)``.
        x: Current input, shape ``(input_dim, 1)``.
        W_out: Read-out weights, shape ``(input_dim, dim_states)``.
        reservoirs: Reservoirs holding the ``r_out`` and ``x_out`` maps.

    Returns:
        The forecast of the next input, shape ``(input_dim, 1)``.
    """
    r = r.reshape(-1, 1)

    return W_out @ np.vstack(
        (
            1,
            apply_feature_map(
                x=r,
                R=reservoirs.r_out,
            ),
            apply_feature_map(
                x=x,
                R=reservoirs.x_out,
            ),
        ),
    )


def predict_loop(
    r: np.ndarray,
    data: np.ndarray,
    W_out: np.ndarray,
    measurement_collection: MeasurementProtocolCollection,
    hyperparameters: Hyperparameters,
    reservoirs: ReservoirCollection,
    circuit: CircuitComposer,
    noise: Noise | None = None,
    sdk: SDK | None = None,
    meas_key: str = "meas",
    checkpoint: RunCheckpoint | None = None,
    stage: str = "predict",
) -> tuple[
    np.ndarray,
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, dict | Qobj],
    int,
]:
    """Forecast autoregressively, running the quantum circuit at every step.

    The first input is ``data[:, train_length]``; each forecast becomes the next
    input. At each step the circuit is run on the input, its measurement vector
    updates the reservoir state, and ``create_predict_step`` gives the forecast.
    After ``test_length`` steps, while the forecast stays within the VPT
    threshold over the whole window (the VPT equals the window length), one
    more step is predicted, up to ``train_length`` steps or the end of
    ``data``. On the cloud the steps share one open batch, which is replaced
    by a new one after ``MAX_JOBS_PER_BATCH`` jobs and closed at the end.

    Args:
        r: Reservoir state at the end of training, shape ``(reservoir_dim, 1)``.
        data: Full series, shape ``(n_dims, T)``; ``data[:, train_length + 1:]``
            is the ground truth of the forecast.
        W_out: Read-out weights, shape ``(input_dim, dim_states)``.
        measurement_collection: Measurement protocols that turn an outcome into
            a measurement vector.
        hyperparameters: Run configuration.
        reservoirs: Reservoirs used in the update and the read-out.
        circuit: Circuit composer that builds the sequence and its memory map.
        noise: Optional noise model for the local backends.
        sdk: Authenticated Pasqal Cloud SDK; required for ``backend="cloud"``.
        meas_key: Key of the measurement reservoir, as in ``fit_loop``.
        checkpoint: When given, each step's outcome, measurement vector M, reservoir
            state r and prediction y are persisted as soon as the step finishes.
            Saved steps are replayed from disk and the loop continues from the
            first missing one. On the cloud backend each job's (batch ID, index)
            is recorded at submission, so a job still in flight when the run
            died is collected on resume instead of being resubmitted.
        stage: Checkpoint sub-directory for this loop's steps (one per split group).

    Returns:
        A tuple ``(predictions, r_dict, M_dict, outcome_dict, n_steps)``:
        the forecasts, shape ``(n_dims, n_steps)``; the reservoir state
        ``(reservoir_dim, 1)`` and the measurement vector ``(meas_size, 1)`` of
        each step, keyed ``"predict_<t>"``; the raw outcomes keyed the same way
        (on the local backends only the last step's, to save memory); and the
        number of predicted steps.

    Raises:
        ValueError: If ``backend`` is ``"cloud"`` and ``sdk`` is ``None``.
    """
    backend = build_backend(
        hyperparameters=hyperparameters,
        noise=noise,
        sdk=sdk,
    )
    local = hyperparameters.backend in ["qutip", "sv"]
    outcome_dict = {}
    r_dict = {}
    M_dict = {}
    pred_cols = []
    xt = data[:, hyperparameters.train_length : hyperparameters.train_length + 1]
    batch = None
    n_batch_jobs = 0
    run = datetime.now(timezone.utc).isoformat()

    def _record(
        t: int,
        outcome,
        M_array: np.ndarray,
        r_t: np.ndarray,
        y: np.ndarray,
    ) -> None:
        nonlocal outcome_dict
        key = f"predict_{t}"
        if local:
            # Local states are large: keep only the latest.
            outcome_dict = {key: outcome}  # noqa: SIM904
        else:
            outcome_dict[key] = outcome
        M_dict[key] = M_array
        r_dict[key] = r_t
        pred_cols.append(y)

    start = 0
    if checkpoint is not None:
        saved = checkpoint.load_steps(stage)
        while start in saved:
            s = saved[start]
            _record(start, s["outcome"], s["M"], s["r"], s["y"])
            r, xt = s["r"], s["y"]
            start += 1
        if start:
            log.info("Resuming %s at step %d from %s", stage, start, checkpoint.root)
            _restore_rng({t: saved[t] for t in range(start)})

    def _execute(t: int, xt: np.ndarray):
        nonlocal batch, n_batch_jobs
        memory_map_assigned = circuit.create_memory_map(data=xt)
        if local:
            sequence = circuit.sequence.build(**memory_map_assigned)
            sequence.measure(basis="ground-rydberg")
            return backend.run(sequence=sequence)
        if checkpoint is not None:
            ref = _reattach_job(backend, checkpoint, stage, t, {})
            if ref is not None:
                return backend.collect_job(ref[0], job_index=ref[1])
        job = {"runs": hyperparameters.shots, "variables": memory_map_assigned}
        if batch is not None and n_batch_jobs >= MAX_JOBS_PER_BATCH:
            # Full batch: every job in it has been collected, so close it and
            # continue in a fresh one.
            _close(batch)
            batch = None
        if batch is None:
            batch = backend.submit_batch(
                sequence=circuit.sequence,
                jobs=[job],
                open_batch=True,
            )
            n_batch_jobs = 0
            log.info("Opened %s batch %s at step %d.", stage, batch.id, t)
        else:
            backend.add_jobs(
                batch=batch,
                jobs=[job],
            )
        _log_batch(hyperparameters, stage, run, batch.id, [t])
        index = n_batch_jobs
        n_batch_jobs += 1
        if checkpoint is not None:
            checkpoint.record_job(stage, t, batch.id, index)
        return backend.collect_job(batch, job_index=index)

    def _close(b) -> None:
        try:
            backend.close_batch(b)
        except (Exception, *SDK_ERRORS):
            log.exception("Failed to close open batch %s", getattr(b, "id", "<unknown>"))

    def _step(t: int, r: np.ndarray, xt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        outcome = _execute(t, xt)
        # Only this step's outcome feeds the reservoir update; outcome_dict may
        # hold every previous step on the cloud path.
        M_out = compute_measurement_vector(
            outcome_dict={f"predict_{t}": _to_logical(outcome, hyperparameters)},
            measurement_collection=measurement_collection,
            hyperparameters=hyperparameters,
        )
        M_array = np.column_stack([v.ravel() for v in M_out.values()])
        assert M_array.shape[1] == 1, f"expected one measurement column, got {M_array.shape}"
        r = create_reservoir_vector(
            r=r,
            data=xt,
            M_arr=M_array,
            hyperparameters=hyperparameters,
            reservoirs=reservoirs,
            meas_key=meas_key,
        )
        y = create_predict_step(
            r=r,
            x=xt,
            W_out=W_out,
            reservoirs=reservoirs,
        )
        _record(t, outcome, M_array, r, y)
        if checkpoint is not None:
            checkpoint.save_step(
                stage,
                t,
                {
                    "outcome": outcome,
                    "M": M_array,
                    "r": r,
                    "y": y,
                    "rng_state": np.random.get_state(),
                },
            )
        return r, y

    def _predictions() -> np.ndarray:
        return np.hstack(pred_cols) if pred_cols else np.zeros((data.shape[0], 0))

    try:
        for t in tqdm(
            range(start, hyperparameters.test_length),
            desc="Prediction",
            initial=min(start, hyperparameters.test_length),
            total=hyperparameters.test_length,
        ):
            r, xt = _step(t, r, xt)

        # A resume may already be past test_length, inside the VPT extension.
        current_steps = max(start, hyperparameters.test_length)
        max_steps = hyperparameters.train_length
        predictions = _predictions()

        vpt_val = compute_vpt(
            data=data[
                :,
                hyperparameters.train_length
                + 1 : hyperparameters.train_length
                + 1
                + current_steps,
            ],
            pred=predictions,
            threshold=hyperparameters.vpt_threshold,
            dt=hyperparameters.dt,
        )

        while (
            isclose(vpt_val, current_steps * hyperparameters.dt)
            and current_steps < max_steps
            and hyperparameters.train_length + 1 + current_steps < data.shape[1]
        ):
            log.debug("VPT saturates window at %d steps; extending prediction.", current_steps)
            r, xt = _step(current_steps, r, xt)
            predictions = _predictions()
            current_steps += 1

            vpt_val = compute_vpt(
                data=data[
                    :,
                    hyperparameters.train_length
                    + 1 : hyperparameters.train_length
                    + 1
                    + current_steps,
                ],
                pred=predictions,
                threshold=hyperparameters.vpt_threshold,
                dt=hyperparameters.dt,
            )

    finally:
        if batch is not None:
            _close(batch)

    return predictions, r_dict, M_dict, outcome_dict, current_steps


def average_predictions(predictions: list[np.ndarray]) -> np.ndarray:
    """Average per-split-group prediction arrays into a single combined forecast.

    Groups extend their prediction window independently (each driven by its
    own VPT saturation), so they may end up with different lengths. The
    combined average is truncated to the shortest group's length before
    averaging elementwise.

    Args:
        predictions: One array of shape (input_dim, T_i) per group.

    Returns:
        Array of shape (input_dim, min(T_i)), the elementwise mean across groups.
    """
    min_len = min(p.shape[1] for p in predictions)
    return np.mean([p[:, :min_len] for p in predictions], axis=0)


def _no_circ_measurement_matrix(
    meas_dim: int,
    n_steps: int,
    hyperparameters: Hyperparameters,
    key: str,
) -> np.ndarray:
    """Measurement matrix used by the no-circuit loops.

    Zeros for every strategy except 'rand', which substitutes uniform draws
    from [-1, +1] of the same shape (see
    :func:`~hqcrc.measurement.strategies.random_measurement_matrix`).
    """
    if hyperparameters.measurement_strategy == "rand":
        return random_measurement_matrix(
            meas_dim=meas_dim,
            n_steps=n_steps,
            seed=hyperparameters.seed,
            key=key,
        )
    return np.zeros((meas_dim, n_steps))


def fit_loop_no_circ(
    data: np.ndarray,
    hyperparameters: Hyperparameters,
    reservoirs: ReservoirCollection,
    meas_dim: int,
    target: np.ndarray | None = None,
    meas_key: str = "meas",
    reservoir_dim: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Classical-only counterpart of `fit_loop` — no quantum circuit is run.

    Identical to `fit_loop` except that the measurement matrix is synthesised
    rather than computed from circuit outcomes: zeros, or — under the 'rand'
    measurement strategy — entries drawn uniformly from [-1, +1]. The reservoir
    update and ridge regression are unchanged.

    Args:
        data: Input series, shape ``(n_dims, T)``, as in ``fit_loop``.
        hyperparameters: Run configuration.
        reservoirs: Reservoirs used in the update and the read-out.
        meas_dim: Row count of the synthesised measurement matrix. Taken from
            the "meas" reservoir's input_dim when one exists, otherwise from
            `HQCRC.meas_size_no_circ` (or the protocol collection's meas_size
            under the 'rand' strategy).
        target: Regression target; see `fit_loop`.
        meas_key: See `fit_loop`. Ignored when the reservoir is absent.
        reservoir_dim: Dimension of the shared recurrent state. Defaults to
            `meas_dim`.

    Returns:
        A tuple ``(W_out, states, r, M_array)`` as in `fit_loop`, with
        ``M_array`` of shape ``(meas_dim, train_length)``.
    """
    if target is None:
        target = data[:, hyperparameters.prune_length + 1 : hyperparameters.train_length + 1]

    M_array = _no_circ_measurement_matrix(
        meas_dim=meas_dim,
        n_steps=hyperparameters.train_length,
        hyperparameters=hyperparameters,
        key="fit",
    )
    if reservoir_dim is None:
        reservoir_dim = meas_dim
    r = create_reservoir_vector(
        r=np.zeros((reservoir_dim, 1)),
        data=data[:, : hyperparameters.train_length],
        M_arr=M_array,
        hyperparameters=hyperparameters,
        reservoirs=reservoirs,
        meas_key=meas_key,
    )
    states = create_reservoir_states(
        r=r,
        data=data[:, : hyperparameters.train_length],
        reservoirs=reservoirs,
    )
    W_out = ridge_regression(
        states=states[:, hyperparameters.prune_length :],
        target=target,
        regularization=hyperparameters.regularization,
    )

    return W_out, states, r, M_array


def predict_loop_no_circ(
    r: np.ndarray,
    data: np.ndarray,
    W_out: np.ndarray,
    hyperparameters: Hyperparameters,
    reservoirs: ReservoirCollection,
    meas_dim: int,
    meas_key: str = "meas",
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray], dict, int]:
    """Classical-only counterpart of `predict_loop` — no quantum circuit is run.

    Mirrors `predict_loop` step for step (including the VPT-saturation window
    extension) with a synthesised measurement vector at every step: zeros, or
    uniform draws from [-1, +1] under the 'rand' strategy. There is no
    checkpointing.

    Args:
        r: Reservoir state at the end of training, shape ``(reservoir_dim, 1)``.
        data: Full series, shape ``(n_dims, T)``, as in `predict_loop`.
        W_out: Read-out weights, shape ``(input_dim, dim_states)``.
        hyperparameters: Run configuration.
        reservoirs: Reservoirs used in the update and the read-out.
        meas_dim: Row count of the synthesised measurement vector.
        meas_key: See `fit_loop`.

    Returns:
        A tuple ``(predictions, r_dict, M_dict, outcome_dict, n_steps)`` as in
        `predict_loop`; ``outcome_dict`` is always empty.
    """
    predictions = np.zeros((data.shape[0], hyperparameters.test_length))
    xt = data[:, hyperparameters.train_length : hyperparameters.train_length + 1]
    r_dict = {}
    M_dict = {}

    def _step(t: int, r: np.ndarray, xt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        M_array = _no_circ_measurement_matrix(
            meas_dim=meas_dim,
            n_steps=1,
            hyperparameters=hyperparameters,
            key=f"predict_{t}",
        )
        M_dict[f"predict_{t}"] = M_array
        r = create_reservoir_vector(
            r=r,
            data=xt,
            M_arr=M_array,
            hyperparameters=hyperparameters,
            reservoirs=reservoirs,
            meas_key=meas_key,
        )
        r_dict[f"predict_{t}"] = r
        y = create_predict_step(r=r, x=xt, W_out=W_out, reservoirs=reservoirs)
        return r, y

    for t in tqdm(range(hyperparameters.test_length), desc="Prediction (classical)"):
        r, y = _step(t, r, xt)
        xt = y
        predictions[:, t : t + 1] = y

    current_steps = hyperparameters.test_length
    max_steps = hyperparameters.train_length

    vpt_val = compute_vpt(
        data=data[
            :,
            hyperparameters.train_length + 1 : hyperparameters.train_length + 1 + current_steps,
        ],
        pred=predictions,
        threshold=hyperparameters.vpt_threshold,
        dt=hyperparameters.dt,
    )

    while (
        isclose(vpt_val, current_steps * hyperparameters.dt)
        and current_steps < max_steps
        and hyperparameters.train_length + 1 + current_steps < data.shape[1]
    ):
        log.debug("VPT saturates window at %d steps; extending prediction.", current_steps)
        r, y = _step(current_steps, r, xt)
        xt = y
        predictions = np.hstack([predictions, y])
        current_steps += 1

        vpt_val = compute_vpt(
            data=data[
                :,
                hyperparameters.train_length
                + 1 : hyperparameters.train_length
                + 1
                + current_steps,
            ],
            pred=predictions,
            threshold=hyperparameters.vpt_threshold,
            dt=hyperparameters.dt,
        )

    return predictions, r_dict, M_dict, {}, current_steps
