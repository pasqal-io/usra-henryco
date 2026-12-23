"""Pasqal Cloud helpers: device login, batch submission, polling and recovery.

Read-only requests (polling, result fetches) are retried on transient errors by
``call_with_retry``; submissions never are. Every submitted batch can be logged
to ``cloud_batches.json`` with ``record_batch_jobs``, so the training outcomes of
an interrupted run can be rebuilt with ``recover_fit_outcomes``.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections import defaultdict
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, TypeVar

import pulser
import requests
from dotenv import load_dotenv
from emu_mps import MPSConfig
from pasqal_cloud import SDK
from pasqal_cloud.device import EmulatorType
from pasqal_cloud.errors import ExceptionWithResponseContext
from pulser import Sequence
from pulser.backend import BitStrings
from pulser.devices._device_datacls import Device

from hqcrc.config.hyperparams import MAX_JOBS_PER_BATCH  # noqa: F401  (re-exported)

log = logging.getLogger(__name__)

T = TypeVar("T")

# Job states that will never produce a result.
FAILED_JOB_STATUSES = frozenset({"ERROR", "CANCELED", "CANCELING", "TIMED_OUT"})

# Tolerance for transient errors in read-only cloud requests (polling, result fetches).
# The k-th consecutive failure is retried after min(BASE * 2**(k-1), MAX) seconds; the
# MAX_CONSECUTIVE_POLL_ERRORS-th raises. Submissions (create_batch, add_jobs) are never
# retried: a POST that failed after the server accepted it would be billed twice.
MAX_CONSECUTIVE_POLL_ERRORS = 10
POLL_ERROR_BACKOFF_BASE = 2.0
POLL_ERROR_BACKOFF_MAX = 60.0

# pasqal_cloud's exceptions derive from BaseException, so `except Exception` misses them.
# Their constructor also calls resp.json() on the error body, so a non-JSON body (e.g. a
# gateway's plain-text 503) surfaces as a JSONDecodeError, with the HTTPError only in
# the exception chain.
SDK_ERRORS = (ExceptionWithResponseContext,)
TRANSIENT_CLOUD_ERRORS = (requests.RequestException, json.JSONDecodeError, *SDK_ERRORS)

# File in Hyperparameters.path recording every submitted batch and the step of each job.
BATCH_LOG_NAME = "cloud_batches.json"


def create_batch(
    sdk: SDK,
    sequence: Sequence,
    jobs: list[dict],
    emulator: bool,
    bond_dim: int,
    shots: int,
    open_batch: bool = False,
    gpus: int = 4,
):
    """Create a Pasqal cloud batch and return the Batch object.

    The submission is a single request and is not retried.

    Args:
        sdk: Authenticated pasqal_cloud SDK instance.
        sequence: Pulser sequence, serialised to its abstract representation
            for submission.
        jobs: List of job dicts, each with keys ``'runs'`` (int) and
            ``'variables'`` (dict mapping variable name to value).
        emulator: If True, route to the cloud MPS emulator (EMU_MPS) with an
            MPSConfig; if False, submit directly to the QPU.
        bond_dim: Maximum MPS bond dimension. Only used when emulator=True.
        shots: Number of measurement shots per job. On the QPU path this is
            already carried by each job's 'runs' field; on the EMU_MPS path the
            shot count comes from the BitStrings observable instead, so it must
            be threaded into the MPSConfig here or the emulator would silently
            use its own value regardless of hyperparameters.shots.
        open_batch: If True, leave the batch open for subsequent add_jobs calls.
        gpus: Number of GPUs requested from the MPS emulator. Only used when
            emulator=True.

    Returns:
        Batch object exposing ordered_jobs, add_jobs, and refresh methods.

    Raises:
        ValueError: If ``shots <= 0``.
    """
    if shots <= 0:
        raise ValueError(
            f"Cloud execution requires shots > 0, got shots={shots}. "
            "Strategies 'exp_value'/'ev_noise'/'rand'/'dft_th'/'dft_th_sign' force "
            "shots=0 and are exact read-outs with no cloud counterpart; use "
            "backend='qutip' or backend='sv' for those, or pick a sampling "
            "strategy ('ev_samp'/'dft'/'dft2'/'dft_sign') and set shots.",
        )

    if emulator:
        config = MPSConfig(
            observables=[BitStrings(evaluation_times=[1.0], num_shots=shots)],
            max_bond_dim=bond_dim,
            num_gpus_to_use=gpus,
        )
        return sdk.create_batch(
            sequence.to_abstract_repr(),
            jobs,
            device_type=EmulatorType.EMU_MPS,
            open=open_batch,
            backend_configuration=config.to_abstract_repr(),
        )
    return sdk.create_batch(
        sequence.to_abstract_repr(),
        jobs,
        open=open_batch,
    )


def describe_cloud_error(exc: BaseException) -> str:
    """Return ``"HTTP <status>: <body>"`` from the first HTTP response in ``exc``'s chain.

    Recovers the real status hidden behind pasqal_cloud's JSONDecodeError (see
    ``SDK_ERRORS``). The chain is followed through ``__cause__`` and
    ``__context__``.

    Args:
        exc: Exception to describe.

    Returns:
        The status code and the first 200 characters of the response body, or
        ``"<type>: <message>"`` of ``exc`` when no exception in the chain
        carries a response.
    """
    seen = set()
    e = exc
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        resp = getattr(e, "response", None)
        if resp is not None:
            return f"HTTP {resp.status_code}: {(resp.text or '')[:200].strip()}"
        e = e.__cause__ or e.__context__
    return f"{type(exc).__name__}: {exc}"


def call_with_retry(fn: Callable[[], T], what: str) -> T:
    """Call ``fn``, retrying ``TRANSIENT_CLOUD_ERRORS`` with capped exponential backoff.

    Use only for read-only requests. The k-th consecutive failure is retried after
    ``min(POLL_ERROR_BACKOFF_BASE * 2**(k-1), POLL_ERROR_BACKOFF_MAX)`` seconds.

    Args:
        fn: Function of no arguments that makes the request.
        what: Description of the request, used in log and error messages.

    Returns:
        The return value of ``fn``.

    Raises:
        RuntimeError: After ``MAX_CONSECUTIVE_POLL_ERRORS`` consecutive transient
            failures, chained to the last one. Any other exception propagates at
            once.
    """
    errors = 0
    while True:
        try:
            return fn()
        except TRANSIENT_CLOUD_ERRORS as exc:
            errors += 1
            detail = describe_cloud_error(exc)
            if errors >= MAX_CONSECUTIVE_POLL_ERRORS:
                raise RuntimeError(
                    f"{what} failed {errors} times in a row; last error: {detail}",
                ) from exc
            delay = min(POLL_ERROR_BACKOFF_BASE * 2 ** (errors - 1), POLL_ERROR_BACKOFF_MAX)
            log.warning(
                "%s failed (%s); retry %d/%d in %.0fs.",
                what,
                detail,
                errors,
                MAX_CONSECUTIVE_POLL_ERRORS - 1,
                delay,
            )
            time.sleep(delay)


def wait_for_job(
    batch,
    iteration: int = 0,
    poll_interval: float = 1.0,
    timeout: int = 1000000,
) -> None:
    """Block until the job at position ``iteration`` of the batch is DONE.

    Transient errors while refreshing the batch are retried by ``call_with_retry``.

    Args:
        batch: pasqal_cloud ``Batch`` holding the job.
        iteration: Position of the job in ``batch.ordered_jobs``.
        poll_interval: Seconds to sleep between status checks.
        timeout: Number of status checks after which to give up.

    Raises:
        RuntimeError: If the job reaches one of ``FAILED_JOB_STATUSES``, if
            ``timeout`` checks pass without it being DONE, or if refreshing the
            batch keeps failing.
    """
    what = f"Refreshing batch {getattr(batch, 'id', '<unknown>')} (job {iteration})"
    cycle = 0
    while True:
        call_with_retry(batch.refresh, what)
        status = batch.ordered_jobs[iteration].status
        if status == "DONE":
            return
        if status in FAILED_JOB_STATUSES:
            raise RuntimeError(f"Job failed with status: {status}")
        time.sleep(poll_interval)
        cycle += 1
        if cycle >= timeout:
            raise RuntimeError(
                f"Job timed out after {cycle * poll_interval:.0f}s",
            )


def collapse_replicas(
    count_dict: dict[str, int],
    n_qubits: int,
    replicas: int,
) -> dict[str, int]:
    """Fold a k*NQ-bit count dict down to NQ-bit keys.

    Replica ``i`` occupies physical qubits ``[i*NQ, (i+1)*NQ)``, so each physical
    shot yields ``replicas`` logical shots, e.g. for NQ=2, k=2: '0110' -> '01', '10'.

    Args:
        count_dict: Counts of the physical bitstrings, each ``replicas * n_qubits``
            bits long.
        n_qubits: Number of qubits NQ of one replica.
        replicas: Number of replicas k.

    Returns:
        Counts of the logical ``n_qubits``-bit strings; they sum to ``replicas``
        times the physical total.

    Raises:
        ValueError: If a bitstring is not exactly ``replicas * n_qubits`` long;
            slicing it would silently produce malformed logical outcomes.
    """
    out: dict[str, int] = defaultdict(int)
    for bits, count in count_dict.items():
        if len(bits) != replicas * n_qubits:
            raise ValueError(
                f"Bitstring '{bits}' has {len(bits)} bits, expected replicas * n_qubits "
                f"= {replicas} * {n_qubits} = {replicas * n_qubits}. Check that the "
                "register holds exactly that many atoms (replica-major order) and that "
                "`replicas` matches the run the outcomes came from.",
            )
        for i in range(replicas):
            out[bits[i * n_qubits : (i + 1) * n_qubits]] += count
    return dict(out)


def record_batch_jobs(path: Path, stage: str, run: str, batch_id: str, steps: list[int]) -> None:
    """Append ``steps`` to batch ``batch_id``'s entry in ``path / BATCH_LOG_NAME``.

    ``steps[i]`` is the time step of the batch's i-th job. Entries are keyed by batch ID
    and hold ``stage`` (checkpoint stage, e.g. "fit"), ``run`` (start time of the loop
    that submitted the batch), ``created`` and ``steps``. The log is kept with or without
    a checkpoint, so completed batches can be recovered with recover_fit_outcomes. The
    file is rewritten atomically (temporary file, then ``os.replace``).

    Args:
        path: Directory holding the log (``Hyperparameters.path``).
        stage: Stage name stored when the entry is created.
        run: Run identifier stored when the entry is created.
        batch_id: ID of the batch the jobs belong to.
        steps: Time steps of the jobs, in the order they were added to the batch.
    """
    file = Path(path) / BATCH_LOG_NAME
    entries = load_batch_log(file) if file.exists() else {}
    entry = entries.setdefault(
        batch_id,
        {
            "stage": stage,
            "run": run,
            "created": datetime.now(timezone.utc).isoformat(),
            "steps": [],
        },
    )
    entry["steps"].extend(int(t) for t in steps)
    tmp = file.with_name(file.name + ".tmp")
    tmp.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    os.replace(tmp, file)


def load_batch_log(file: Path) -> dict[str, dict]:
    """Read a batch log written by record_batch_jobs, in submission order.

    Args:
        file: Path of the ``cloud_batches.json`` file.

    Returns:
        The log, mapping each batch ID to its entry.
    """
    return json.loads(Path(file).read_text(encoding="utf-8"))


def recover_fit_outcomes(
    sdk: SDK,
    train_length: int,
    batch_ids: list[str] | None = None,
    batch_log: str | Path | None = None,
    run: str | None = None,
    stage: str = "fit",
) -> dict[str, dict[str, int]]:
    """Rebuild the training outcomes ``{"fit_t": counts}`` from completed cloud batches.

    Pass the result to ``HQCRC.fit(outcome_dict=...)`` to train without re-running the
    circuit, then call ``HQCRC.predict()``. Only reads from the cloud. Give exactly one of:

    - ``batch_ids``: batches in submission order whose jobs, concatenated, are steps
      ``0 .. train_length-1``, as an uninterrupted fit submits them.
    - ``batch_log``: a ``cloud_batches.json`` (or the directory holding it). Uses the
      ``stage`` batches of one fit run (``run``, by default the latest), which submits
      each step once. A run resumed from a checkpoint logs only the steps it resubmitted,
      so it cannot be recovered on its own; the checkpoint already holds the rest.

    Args:
        sdk: Authenticated pasqal_cloud SDK.
        train_length: Number of training steps to recover.
        batch_ids: Batch IDs in submission order.
        batch_log: Path of a batch log, or of the directory holding it.
        run: Run identifier in the batch log; defaults to the latest run.
        stage: Stage whose batches are read from the batch log.

    Returns:
        ``{"fit_<t>": counts}`` for ``t`` in ``0 .. train_length-1``.

    Raises:
        ValueError: If both or neither of ``batch_ids`` and ``batch_log`` are given,
            if the inputs are inconsistent with ``train_length``, if a step is
            logged twice, or if a step has no DONE job.
    """
    if (batch_ids is None) == (batch_log is None):
        raise ValueError("Pass exactly one of batch_ids or batch_log.")

    if batch_log is not None:
        file = Path(batch_log)
        if file.is_dir():
            file = file / BATCH_LOG_NAME
        entries = {b: e for b, e in load_batch_log(file).items() if e["stage"] == stage}
        if not entries:
            raise ValueError(f"No '{stage}' batches in {file}.")
        runs = [e["run"] for e in entries.values()]
        if run is None:
            run = max(runs)
        elif run not in runs:
            raise ValueError(f"No '{stage}' batches of run {run!r} in {file}; runs: {runs}.")
        plan = [(b, e["steps"]) for b, e in entries.items() if e["run"] == run]
    else:
        plan = [(b, None) for b in batch_ids]

    fetched = []
    next_step = 0
    for batch_id, steps in plan:
        batch = call_with_retry(lambda b=batch_id: sdk.get_batch(b), f"Fetching batch {batch_id}")
        jobs = batch.ordered_jobs
        if steps is None:
            steps = list(range(next_step, next_step + len(jobs)))
            next_step += len(jobs)
        elif len(steps) != len(jobs):
            raise ValueError(
                f"Batch {batch_id} holds {len(jobs)} jobs but the log records {len(steps)}.",
            )
        fetched.append((batch_id, jobs, steps))
    if batch_ids is not None and next_step != train_length:
        raise ValueError(
            f"The batches hold {next_step} jobs in total, expected train_length={train_length}.",
        )
    all_steps = [t for _, _, steps in fetched for t in steps]
    if len(all_steps) != len(set(all_steps)):
        raise ValueError(f"Some steps are logged more than once in run {run!r}.")

    outcomes = {}
    not_done = {}
    for batch_id, jobs, steps in fetched:
        for index, (t, job) in enumerate(zip(steps, jobs)):
            if job.status == "DONE":
                outcomes[t] = call_with_retry(
                    lambda j=job: j.result,
                    f"Fetching result of job {index} of batch {batch_id}",
                )
            else:
                not_done[t] = f"job {index} of batch {batch_id} is {job.status}"
    missing = [t for t in range(train_length) if t not in outcomes]
    if missing:
        details = "; ".join(f"step {t}: {not_done.get(t, 'no job')}" for t in missing[:10])
        raise ValueError(f"No DONE job for {len(missing)} step(s): {details}")
    return {f"fit_{t}": outcomes[t] for t in range(train_length)}


def create_device(device: Literal["fresnel", "fresnel_can"]) -> tuple[Device, SDK]:
    """Log in to Pasqal Cloud and fetch the specification of a device.

    Loads ``.env`` first, then reads the credentials from the environment
    variables ``USERNAME``, ``PROJECT_ID`` and ``PASSWORD``. Variables already
    set in the environment take precedence over ``.env``. This makes network
    calls.

    Args:
        device: ``"fresnel"`` (cloud device ``FRESNEL``) or ``"fresnel_can"``
            (``FRESNEL_CAN1``).

    Returns:
        The Pulser ``Device`` deserialised from the cloud specification, and the
        authenticated SDK.

    Raises:
        ValueError: If ``device`` is not one of the two names.
    """
    # Load .env here rather than at import time. Variables already set in the
    # environment win over .env.
    load_dotenv()
    if device == "fresnel":
        device = "FRESNEL"
    elif device == "fresnel_can":
        device = "FRESNEL_CAN1"
    else:
        raise ValueError(
            f"Unknown device: {device}. Currently supported: ['fresnel', 'fresnel_can']",
        )

    sdk = SDK(
        username=os.getenv("USERNAME"),
        project_id=os.getenv("PROJECT_ID"),
        password=os.getenv("PASSWORD"),
    )
    device_specs = sdk.get_device_specs_dict()[device]

    return pulser.json.abstract_repr.deserializer.deserialize_device(device_specs), sdk
