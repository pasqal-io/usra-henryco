"""The :class:`HQCRC` model, which wires the circuit, read-out and reservoirs together.

It also holds the private helper that derives the model's dimensions from the data and
the measurement protocols.
"""

from __future__ import annotations

import logging
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import qutip as qt
import torch
from pydantic import BaseModel, ConfigDict, Field, field_validator

# ── circuit ───────────────────────────────────────────────────────────────────
from hqcrc.circuit.composer import CircuitComposer
from hqcrc.circuit.pulse import LayerPulseCollection

# ── config ────────────────────────────────────────────────────────────────────
from hqcrc.config.hyperparams import Hyperparameters
from hqcrc.config.noise import Noise

# ── execution ─────────────────────────────────────────────────────────────────
from hqcrc.execution.cloud import BATCH_LOG_NAME

# ── io / callbacks ────────────────────────────────────────────────────────────
from hqcrc.flows.checkpoint import CallbackAdapter, RunCheckpoint, config_fingerprint

# ── measurement ───────────────────────────────────────────────────────────────
from hqcrc.measurement.protocol import MeasurementProtocolCollection

# ── reservoir ─────────────────────────────────────────────────────────────────
from hqcrc.reservoir.reservoir import ReservoirCollection

# ── task functions ────────────────────────────────────────────────────────────
from hqcrc.tasks.timeseries import (
    average_predictions,
    fit_circuit_loop,
    fit_loop,
    fit_loop_no_circ,
    predict_loop,
    predict_loop_no_circ,
)

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Derived-size helper (pure, no side effects)
# ─────────────────────────────────────────────────────────────────────────────


def _compute_dimensions(
    data: np.ndarray,
    measurement: MeasurementProtocolCollection,
) -> tuple[int, int, int, set, list[int] | None]:
    """Return ``(input_dim, meas_size, dim_states, bases, meas_sizes)``.

    ``input_dim`` is ``data.shape[0]``; ``meas_size`` is the sum of the protocol sizes;
    ``dim_states = 1 + input_dim + meas_size`` (bias, input, quantum features); ``bases``
    is the set of measurement bases. These are computed over the full, ungrouped
    collection whatever ``measurement.split`` is, because they size the shared recurrent
    reservoir state. ``meas_sizes`` is the per-group breakdown used to size each group's
    own ``"meas{i}"`` projection reservoir: ``None`` when ``measurement.split == "all"``,
    otherwise one entry per group.
    """
    input_dim = data.shape[0]
    meas_size = 0
    bases = []
    for M in measurement:
        meas_size += M.size
        bases.append(M.measurement_basis)
    dim_states = 1 + input_dim + meas_size

    meas_sizes = None
    if measurement.split != "all":
        meas_sizes = [sum(p.size for p in group) for group in measurement.groups.values()]

    return input_dim, meas_size, dim_states, set(bases), meas_sizes


# ─────────────────────────────────────────────────────────────────────────────
# Main class
# ─────────────────────────────────────────────────────────────────────────────


class HQCRC(BaseModel):
    """Hybrid quantum reservoir computer: the model and its composition root.

    The pipeline has three parts:

    1. Circuit construction, through :class:`~hqcrc.circuit.composer.CircuitComposer`.
    2. Training: drive the circuit with the data, turn each outcome into a measurement
       vector, update the leaky reservoir state and solve a ridge regression for
       ``W_out``.
    3. Autoregressive prediction with the learned ``W_out``.

    The algorithms live in the sub-modules: ``fit_circuit_loop``, ``fit_loop`` and
    ``predict_loop`` in ``tasks/timeseries.py``; ``create_reservoir_vector`` and
    ``create_reservoir_states`` in ``reservoir/dynamics.py``; ``ridge_regression`` in
    ``reservoir/regression.py``; ``compute_measurement_vector`` in
    ``measurement/strategies.py``; the backends in ``execution/backend.py``.

    Construction (``model_post_init``) seeds NumPy's global generator with
    ``hyperparameters.seed`` and then draws every random matrix, so the matrices depend
    on the order of construction.

    Attributes:
        hyperparameters: Run configuration. A ``dict`` is converted to
            :class:`~hqcrc.config.hyperparams.Hyperparameters`.
        layer_pulses: Pulse layers of the circuit. Their input dimensions and seed are
            set, and their ``W`` matrices drawn, at construction.
        measurement_collection: Measurement protocols that define the read-out
            (observables, or bitstring statistics for sampling strategies).
        reservoirs: Classical reservoirs keyed by role (``"input"``, ``"meas"``,
            ``"res"``, ...). Their dimensions are set at construction. With
            ``measurement_collection.split != "all"``, the ``"meas"`` reservoir is
            replaced by one ``"meas{i}"`` copy per group.
        data: Input time series, shape ``(n_dims, T)``; columns are time steps.
        noise: Optional noise model for the local backends. A ``dict`` is converted to
            :class:`~hqcrc.config.noise.Noise`.
        callbacks: Hooks called at the start and end of ``fit()`` and ``predict()``
            and on exceptions; see :class:`~hqcrc.flows.checkpoint.CallbackAdapter`.
        meas_size_no_circ: Row count of the synthesised measurement matrix on the
            classical-only path when no ``"meas"`` reservoir is supplied. Required in
            that case (unless the strategy is ``"rand"``) and ignored otherwise.
        checkpoint_dir: When set (and the run is not classical-only), every fit and
            predict step's circuit outcome, measurement vector and reservoir state is
            saved there as soon as it is available, through
            :class:`~hqcrc.flows.checkpoint.RunCheckpoint`. If the run dies, rebuild
            ``HQCRC`` with the same configuration and ``checkpoint_dir`` and call
            ``run()`` again: finished steps are loaded from disk, in-flight cloud jobs
            are re-attached, and the loops continue from the first missing step.
        circuit: The circuit composer; ``None`` on the classical-only path.
        checkpoint: The checkpoint store built from ``checkpoint_dir``, or ``None``.
        input_dim: Number of input dimensions, ``data.shape[0]``.
        meas_size: Length of the measurement vector (sum of the protocol sizes), or
            ``meas_size_no_circ`` on the classical-only path without a ``"meas"``
            reservoir.
        dim_states: ``1 + input_dim + meas_size``.
        bases: Set of measurement bases used by the protocols.
        meas_sizes: Per-group measurement sizes; ``None`` unless
            ``measurement_collection.split != "all"``.
        classical_only: ``True`` when no circuit is executed: the strategy is
            ``"rand"``, no ``"meas"`` reservoir was supplied, or the ``"meas"``
            reservoir has ``spectral_radius == 0``.
        W_out: Readout matrix of group 0, shape ``(input_dim, dim_states)``. Set by
            ``fit()``.
        states: Reservoir states of group 0, shape ``(dim_states, train_length)``.
        r_fit: Reservoir vectors of group 0 over the training window.
        M_arr_fit: Measurement vectors of group 0 over the training window.
        W_out_groups: ``W_out`` of every group (one entry when ``split == "all"``).
        states_groups: ``states`` of every group.
        r_fit_groups: ``r_fit`` of every group.
        M_arr_fit_groups: ``M_arr_fit`` of every group.
        outcome_fit: Circuit outcomes of the training steps, keyed ``"fit_{t}"``
            (empty on the classical-only path).
        predictions: Forecast of every group, each of shape ``(input_dim, T_i)``.
            Set by ``predict()``.
        predictions_avg: Elementwise mean of ``predictions``, truncated to the
            shortest group.
        r_pred_dict: Reservoir vectors recorded during prediction, one entry per group.
        M_pred_dict: Measurement vectors recorded during prediction, one entry per
            group.
        outcome_pred: Circuit outcomes of the prediction steps, one dict per group.
        test_lengths: Final prediction length of every group, after any VPT-based
            extension of the window.
        fitting_time: Wall-clock seconds spent in ``fit()``, set by ``run()``.
        prediction_time: Wall-clock seconds spent in ``predict()``, set by ``run()``.
    """

    # ── config fields (validated by Pydantic) ────────────────────────────────

    hyperparameters: Hyperparameters
    layer_pulses: LayerPulseCollection
    measurement_collection: MeasurementProtocolCollection
    reservoirs: ReservoirCollection
    data: np.ndarray
    noise: Noise | None = None
    callbacks: list[CallbackAdapter] = Field(default_factory=list)
    # Row count of the synthesised measurement matrix on the classical-only
    # path when no "meas" reservoir is supplied. Ignored whenever a "meas"
    # reservoir exists (its dimensions are used instead), and unnecessary under
    # the "rand" strategy, which sizes from the protocol collection.
    meas_size_no_circ: int | None = None
    checkpoint_dir: str | Path | None = None

    # ── derived at init, not supplied by user ─────────────────────────────────

    circuit: CircuitComposer | None = Field(default=None, exclude=True)
    checkpoint: RunCheckpoint | None = Field(default=None, exclude=True)

    # Scalar dimensions (computed from data + measurement)
    input_dim: int | None = None
    meas_size: int = 0
    dim_states: int | None = None
    bases: set | None = Field(default=None)
    # Per-group meas_size breakdown; None unless measurement_collection.split != "all"
    meas_sizes: list[int] | None = None
    # True when no quantum circuit is executed: the "rand" measurement strategy
    # is in use, no "meas" reservoir was supplied, or every
    # measurement-projection reservoir has spectral_radius 0.
    classical_only: bool = False

    # ── fit result state ───────────────────────────────────────────────────────
    # These are None until fit() is called.
    # W_out/states/r_fit/M_arr_fit always mirror group 0's result (the only
    # group when split == "all"); *_groups holds every group's result,
    # length 1 when split == "all".

    W_out: np.ndarray | None = None
    states: np.ndarray | None = None
    r_fit: np.ndarray | None = None
    M_arr_fit: np.ndarray | None = None
    W_out_groups: list[np.ndarray] | None = None
    states_groups: list[np.ndarray] | None = None
    r_fit_groups: list[np.ndarray] | None = None
    M_arr_fit_groups: list[np.ndarray] | None = None
    outcome_fit: dict[str, dict | qt.Qobj | torch.Tensor] | None = None

    # ── predict result state ───────────────────────────────────────────────────
    # These are None until predict() is called. One entry per split group
    # (length 1 when split == "all"); predictions_avg combines them.

    predictions: list[np.ndarray] | None = None
    predictions_avg: np.ndarray | None = None
    r_pred_dict: list[dict[str, np.ndarray]] | None = None
    M_pred_dict: list[dict[str, np.ndarray]] | None = None
    outcome_pred: list[dict[str, dict | qt.Qobj | torch.Tensor]] | None = None
    test_lengths: list[int] | None = None

    fitting_time: float | None = None
    prediction_time: float | None = None

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # ── validators ────────────────────────────────────────────────────────────

    @field_validator("hyperparameters", mode="before")
    @classmethod
    def _coerce_hyperparameters(cls, v: Any) -> Hyperparameters:
        if isinstance(v, dict):
            return Hyperparameters(**v)
        if isinstance(v, Hyperparameters):
            return v
        raise TypeError(f"Expected Hyperparameters or dict, got {type(v)}")

    @field_validator("noise", mode="before")
    @classmethod
    def _coerce_noise(cls, v: Any) -> Noise | None:
        if v is None:
            return None
        if isinstance(v, dict):
            return Noise(**v)
        if isinstance(v, Noise):
            return v
        raise TypeError(f"Expected Noise, dict, or None, got {type(v)}")

    @field_validator("data", mode="before")
    @classmethod
    def _coerce_data(cls, v: Any) -> np.ndarray:
        if isinstance(v, np.ndarray):
            return v
        raise TypeError("data must be a numpy array")

    # ── initialisation ────────────────────────────────────────────────────────

    def model_post_init(
        self,
        __context: Any,
    ) -> None:  # noqa: ANN001
        """Build every component that depends on the validated fields.

        Called by Pydantic after field validation. The order matters, because the
        random matrices are drawn from NumPy's global generator:

        1. Seed NumPy with ``hyperparameters.seed``.
        2. Compute the dimensions from the data and the measurement protocols, and
           decide whether the run is classical-only.
        3. When ``hyperparameters.save`` is set, create a time-stamped folder under
           ``hyperparameters.path`` and point ``path`` at it.
        4. Set the input dimensions and seed of the layer pulses and draw their ``W``
           matrices; then set the reservoir dimensions and draw theirs.
        5. With a split collection, replace the ``"meas"`` reservoir with one
           ``"meas{i}"`` copy per group.
        6. Build the checkpoint store (or warn on the cloud backend without one),
           create the observables for exact strategies, and build the circuit
           composer unless the run is classical-only.

        Args:
            __context: Pydantic's validation context (unused).

        Raises:
            ValueError: If no ``"meas"`` reservoir is supplied on the classical-only
                path and ``meas_size_no_circ`` is not set, or if a group's ``"meas{i}"``
                copy has no ``W_style`` but its size differs from ``meas_size``.
        """
        np.random.seed(self.hyperparameters.seed)

        # 1. Scalar dimensions
        (
            self.input_dim,
            self.meas_size,
            self.dim_states,
            self.bases,
            self.meas_sizes,
        ) = _compute_dimensions(
            self.data,
            self.measurement_collection,
        )

        # 1b. Classical-only detection (before any circuit/observable setup).
        #     Without a "meas" reservoir there is nothing to project the
        #     measurement vector with, so the recurrent state is sized from
        #     meas_size_no_circ instead of the measurement protocols. The "rand"
        #     strategy keeps the protocol-derived size — it only replaces the
        #     quantum features with uniform noise of the same shape.
        random_meas = self.hyperparameters.measurement_strategy == "rand"
        self.classical_only = (
            random_meas
            or "meas" not in self.reservoirs
            or self.reservoirs["meas"].spectral_radius == 0
        )
        if self.classical_only and "meas" not in self.reservoirs and not random_meas:
            if self.meas_size_no_circ is None:
                raise ValueError(
                    "No 'meas' reservoir was supplied, so the classical-only path cannot "
                    "infer the reservoir dimension; set meas_size_no_circ explicitly.",
                )
            self.meas_size = self.meas_size_no_circ
            self.dim_states = 1 + self.input_dim + self.meas_size

        # 2. Save path setup
        if self.hyperparameters.save:
            from datetime import datetime

            date = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            save_path = Path(self.hyperparameters.path) / date
            save_path.mkdir(parents=True, exist_ok=True)
            # Store on hyperparameters so downstream tasks can find it
            object.__setattr__(self.hyperparameters, "path", save_path)

        # 3. Layer pulses — assign input dimensions and seeds, build W matrices
        for L in self.layer_pulses:
            for key, source in L.input_data.items():
                if source == "rand":
                    L.input_dim[key] = 1 if L.channel == "G" else len(L.graph)
                else:
                    L.input_dim[key] = self.input_dim
            L.seed = self.hyperparameters.seed
            L.create_W_matrices()

        # 4. Reservoirs — assign dimensions and build W matrices, capture
        #    references to special roles used in the reservoir dynamics
        for R in self.reservoirs:
            R.output_dim = self.meas_size
            role = R.reservoir_type

            if role == "input":
                R.input_dim = self.input_dim
            elif role in ("res", "res2", "meas", "r_mem", "r_temp", "r_out"):
                R.input_dim = self.meas_size
            elif role == "x_out":
                R.input_dim = self.input_dim
                R.output_dim = self.input_dim

            if R.W_style is not None:
                R.create_W_matrices()

        # 4b. Split groups each need their own "meas" projection (group
        #     meas_size -> shared total meas_size); a single square "meas"
        #     reservoir can't serve groups of differing sizes.
        if self.measurement_collection.split != "all" and "meas" in self.reservoirs:
            meas_template = self.reservoirs.pop("meas")
            for i, group_size in enumerate(self.meas_sizes):
                clone = meas_template.model_copy(deep=True)
                clone.input_dim = group_size
                clone.output_dim = self.meas_size
                if clone.W_style is None and clone.input_dim != clone.output_dim:
                    raise ValueError(
                        f"meas reservoir has no W_style (passthrough) but group {i}'s "
                        f"meas_size ({group_size}) differs from the total meas_size "
                        f"({self.meas_size}); set a W_style so it can project between them.",
                    )
                if clone.W_style is not None:
                    clone.create_W_matrices()
                self.reservoirs.add(clone, key=f"meas{i}")

        # 4c. Checkpoint store. Fingerprinted before observables are attached
        #     (they are derived, and large), after every seeded W matrix exists,
        #     so resuming with a different config or data is refused.
        if self.checkpoint_dir is not None and not self.classical_only:
            fingerprint = config_fingerprint(
                self.hyperparameters.model_dump(
                    exclude={"path", "save", "poll_interval", "poll_timeout"},
                ),
                self.data,
                self.noise,
                self.layer_pulses,
                self.reservoirs,
                self.measurement_collection,
            )
            self.checkpoint = RunCheckpoint(self.checkpoint_dir, fingerprint=fingerprint)
        elif self.hyperparameters.backend == "cloud" and not self.classical_only:
            warnings.warn(
                "backend='cloud' without checkpoint_dir: if the run dies, it cannot resume "
                "and re-running submits (and bills) every job again. Submitted batches are "
                f"logged to {Path(self.hyperparameters.path) / BATCH_LOG_NAME}; rebuild the "
                "fit outcomes with hqcrc.execution.cloud.recover_fit_outcomes and pass them "
                "to fit(outcome_dict=...). Set checkpoint_dir to resume automatically.",
                stacklevel=2,
            )

        if not self.hyperparameters.sampling and not self.classical_only:
            self.measurement_collection.create_observables(self.hyperparameters.backend)

        # 5. Circuit — skipped entirely on the classical-only path, where it
        #    would never be executed.
        if self.classical_only:
            self.circuit = None
        else:
            self.circuit = CircuitComposer(
                n_qubits=self.hyperparameters.n_qubits,
                device=self.hyperparameters.device,
                layer_type=self.hyperparameters.layer_type,
                layer_pulses=self.layer_pulses,
                seed=self.hyperparameters.seed,
                replicas=self.hyperparameters.replicas,
                reg=self.hyperparameters.reg,
            )

        log.debug(
            "HQCRC initialised: %d qubits, meas_size=%d, dim_states=%d",
            self.hyperparameters.n_qubits,
            self.meas_size,
            self.dim_states,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    def fit(
        self,
        target: np.ndarray | None = None,
        outcome_dict: dict | None = None,
    ) -> None:
        """Train the readout.

        Drives the circuit with ``self.data``, turns the outcomes into measurement
        vectors, updates the reservoir and solves a ridge regression for ``W_out``. On
        the classical-only path no circuit runs and ``fit_loop_no_circ`` is used.

        When ``measurement_collection.split != "all"``, ``fit_loop`` runs once per group
        (same shared circuit outcomes, the group's own protocols and ``"meas{i}"``
        reservoir). Every group's result is stored in ``W_out_groups``,
        ``states_groups``, ``r_fit_groups`` and ``M_arr_fit_groups``; ``W_out``,
        ``states``, ``r_fit`` and ``M_arr_fit`` mirror group 0.

        With a checkpoint, each group's result is saved once computed. On resume (with
        the default ``target`` and ``outcome_dict``) the saved results, and the NumPy
        generator state saved with them, are reused, so ``predict()`` continues with the
        same ``W_out`` and ``r`` that already-saved prediction steps used.

        Callbacks' ``on_fit_start`` and ``on_fit_end`` run around the training;
        ``on_exception`` runs before an exception is re-raised.

        Args:
            target: Regression target, shape ``(input_dim, train_length - prune_length)``.
                Defaults to the data one step ahead,
                ``data[:, prune_length + 1 : train_length + 1]``.
            outcome_dict: Circuit outcomes keyed ``"fit_0"``, ``"fit_1"``, ... When
                given, the circuit is not run. Obtain it from
                ``hqcrc.flows.loading.load_outcome_dict(run_dir)`` or
                ``load_run(run_dir)["outcome_fit"]``. Ignored on the classical-only
                path.
        """
        # ── callback hook ────────────────────────────────────────────────────
        for cb in self.callbacks:
            cb.on_fit_start(self)

        try:
            reuse_saved = self.checkpoint is not None and target is None and outcome_dict is None
            if self.classical_only:
                outcome_dict = {}
            elif outcome_dict is None:
                outcome_dict = fit_circuit_loop(
                    data=self.data,
                    hyperparameters=self.hyperparameters,
                    circuit=self.circuit,
                    noise=self.noise,
                    sdk=self.circuit.sdk,
                    checkpoint=self.checkpoint,
                )
            self.outcome_fit = outcome_dict

            if self.measurement_collection.split == "all":
                groups = {0: self.measurement_collection}
            else:
                groups = self.measurement_collection.groups

            W_out_groups, states_groups, r_fit_groups, M_arr_fit_groups = [], [], [], []
            for i in sorted(groups):
                meas_key = self._meas_key(i)
                if self.classical_only:
                    W_out, states, r, M_array = fit_loop_no_circ(
                        data=self.data,
                        hyperparameters=self.hyperparameters,
                        reservoirs=self.reservoirs,
                        meas_dim=self._meas_dim(meas_key),
                        target=target,
                        meas_key=meas_key,
                        reservoir_dim=self.meas_size,
                    )
                else:
                    saved = self.checkpoint.load_result(f"fit_g{i}") if reuse_saved else None
                    if saved is not None:
                        W_out, states, r, M_array = (
                            saved["W_out"],
                            saved["states"],
                            saved["r"],
                            saved["M_arr"],
                        )
                        np.random.set_state(saved["rng_state"])
                    else:
                        W_out, states, r, M_array = fit_loop(
                            outcome_dict=outcome_dict,
                            data=self.data,
                            hyperparameters=self.hyperparameters,
                            measurement_collection=groups[i],
                            reservoirs=self.reservoirs,
                            target=target,
                            meas_key=meas_key,
                            reservoir_dim=self.meas_size,
                        )
                        if self.checkpoint is not None:
                            self.checkpoint.save_result(
                                f"fit_g{i}",
                                {
                                    "W_out": W_out,
                                    "states": states,
                                    "r": r,
                                    "M_arr": M_array,
                                    "rng_state": np.random.get_state(),
                                },
                            )
                W_out_groups.append(W_out)
                states_groups.append(states)
                r_fit_groups.append(r)
                M_arr_fit_groups.append(M_array)

            self.W_out_groups = W_out_groups
            self.states_groups = states_groups
            self.r_fit_groups = r_fit_groups
            self.M_arr_fit_groups = M_arr_fit_groups

            self.W_out = W_out_groups[0]
            self.states = states_groups[0]
            self.r_fit = r_fit_groups[0]
            self.M_arr_fit = M_arr_fit_groups[0]
        except Exception as exc:
            for cb in self.callbacks:
                cb.on_exception(self, exc)
            raise

        for cb in self.callbacks:
            cb.on_fit_end(self)

    def predict(self) -> tuple[np.ndarray, list[dict[str, dict | qt.Qobj | torch.Tensor]]]:
        """Forecast autoregressively with each group's ``W_out`` from ``fit()``.

        Each group starts from the last column of its ``r_fit`` and is driven by the
        same circuit but its own feedback, so groups are predicted independently, each
        with its own circuit executions and its own VPT-based extension of the window.
        ``split == "all"`` runs one group (reservoir key ``"meas"``); otherwise one run
        per group in ``measurement_collection.groups`` (key ``"meas{i}"``). The loops
        are ``predict_loop`` and ``predict_loop_no_circ`` in ``tasks/timeseries.py``.

        ``fit()`` must have been called first. ``hyperparameters.test_length`` is reset
        to its original value before each group and after the last.

        Per-group results are stored on the model, index-aligned with
        ``W_out_groups``: ``predictions``, ``r_pred_dict``, ``M_pred_dict``,
        ``outcome_pred`` and ``test_lengths``; ``predictions_avg`` combines them.

        Returns:
            ``(predictions_avg, outcome_dicts)``: the per-group forecasts truncated to
            the shortest group and averaged, shape ``(input_dim, min T_i)``, and one
            dict of circuit outcomes per group.
        """
        if self.measurement_collection.split == "all":
            groups = {0: self.measurement_collection}
        else:
            groups = self.measurement_collection.groups

        original_test_length = self.hyperparameters.test_length

        for cb in self.callbacks:
            cb.on_predict_start(self)

        predictions_groups, r_dicts, M_dicts, outcome_dicts, test_lengths = [], [], [], [], []
        try:
            for i in sorted(groups):
                meas_key = self._meas_key(i)
                r0 = self.r_fit_groups[i][:, -1].reshape(-1, 1)
                self.hyperparameters.test_length = original_test_length

                if self.classical_only:
                    predictions, r_dict, M_dict, outcome_dict, test_length = predict_loop_no_circ(
                        r=r0,
                        data=self.data,
                        W_out=self.W_out_groups[i],
                        hyperparameters=self.hyperparameters,
                        reservoirs=self.reservoirs,
                        meas_dim=self._meas_dim(meas_key),
                        meas_key=meas_key,
                    )
                else:
                    predictions, r_dict, M_dict, outcome_dict, test_length = predict_loop(
                        r=r0,
                        data=self.data,
                        W_out=self.W_out_groups[i],
                        hyperparameters=self.hyperparameters,
                        measurement_collection=groups[i],
                        reservoirs=self.reservoirs,
                        circuit=self.circuit,
                        noise=self.noise,
                        sdk=self.circuit.sdk,
                        meas_key=meas_key,
                        checkpoint=self.checkpoint,
                        stage=f"predict_g{i}",
                    )
                predictions_groups.append(predictions)
                r_dicts.append(r_dict)
                M_dicts.append(M_dict)
                outcome_dicts.append(outcome_dict)
                test_lengths.append(test_length)

            self.hyperparameters.test_length = original_test_length
            self.predictions = predictions_groups
            self.r_pred_dict = r_dicts
            self.M_pred_dict = M_dicts
            self.outcome_pred = outcome_dicts
            self.test_lengths = test_lengths
            self.predictions_avg = average_predictions(predictions_groups)
        except Exception as exc:
            for cb in self.callbacks:
                cb.on_exception(self, exc)
            raise

        for cb in self.callbacks:
            cb.on_predict_end(self)

        return self.predictions_avg, outcome_dicts

    def run(self) -> tuple[np.ndarray, list[dict[str, dict | qt.Qobj | torch.Tensor]]]:
        """Call ``fit()`` then ``predict()`` and record how long each took.

        Takes the classical-only path when no circuit is needed (see
        ``_is_classical_only``). The results are stored on the model as described in
        ``fit()`` and ``predict()``; ``fitting_time`` and ``prediction_time`` hold the
        wall-clock durations.

        With ``checkpoint_dir`` set, calling ``run()`` again on an identically
        configured model after a crash resumes from the last saved step.

        Returns:
            The result of ``predict()``: ``(predictions_avg, outcome_dicts)``.

        Raises:
            RuntimeError: If the circuit path is taken but ``meas_size`` is 0.
        """
        if self._is_classical_only():
            log.info("No effective 'meas' reservoir; running classical-only path.")
            return self._run_no_circ()

        if self.meas_size == 0:
            raise RuntimeError("meas_size is 0; measurement protocols are not configured.")

        tin = time.monotonic()
        _ = self.fit()
        self.fitting_time = time.monotonic() - tin
        log.info("Training completed in %.2fs", self.fitting_time)
        # Open batches are owned and closed by predict_loop(), which is the
        # only scope holding the Batch object.
        t_pred = time.monotonic()
        result = self.predict()
        self.prediction_time = time.monotonic() - t_pred
        return result  # noqa: R504

    def _is_classical_only(self) -> bool:
        """Return ``True`` if the quantum circuit is not needed.

        That is the case under the ``"rand"`` strategy, which replaces the quantum
        features with uniform noise; when there is no measurement-projection
        reservoir; or when every one has ``spectral_radius == 0``: the single
        ``"meas"`` reservoir when ``split == "all"``, or every per-group ``"meas{i}"``
        copy otherwise. One non-zero group still needs the circuit, so partial zeroing
        does not count as classical-only.
        """
        if self.hyperparameters.measurement_strategy == "rand":
            return True

        if self.measurement_collection.split == "all":
            meas_keys = ["meas"]
        else:
            meas_keys = [f"meas{i}" for i in range(self.measurement_collection.n_groups)]

        meas_reservoirs = [self.reservoirs[key] for key in meas_keys if key in self.reservoirs]
        if not meas_reservoirs:
            # No measurement-projection reservoir at all: nothing to feed the
            # circuit output into, so the run is classical by construction.
            return True
        return all(r.spectral_radius == 0 for r in meas_reservoirs)

    def _meas_key(self, i: int) -> str:
        """Reservoir key used to project group `i`'s measurement vector."""
        return "meas" if self.measurement_collection.split == "all" else f"meas{i}"

    def _meas_dim(self, meas_key: str) -> int:
        """Return the row count of the synthesised measurement matrix (classical-only path).

        Taken from the measurement-projection reservoir's ``input_dim`` when it exists,
        otherwise from ``meas_size_no_circ`` when set, otherwise ``meas_size``.
        """
        if meas_key in self.reservoirs:
            return self.reservoirs[meas_key].input_dim
        if self.meas_size_no_circ is not None:
            return self.meas_size_no_circ
        return self.meas_size

    def _run_no_circ(self) -> tuple[np.ndarray, list[dict[str, dict | qt.Qobj | torch.Tensor]]]:
        """Run the classical-only path (no quantum circuit).

        Mirrors ``run()`` (``fit()`` then ``predict()``), but both delegate to the
        no-circuit loops in tasks/timeseries.py, where the measurement matrix is
        synthesised instead of measured: zeros, or uniform draws from [-1, +1]
        under the "rand" strategy. Triggered by the "rand" strategy, by a
        missing "meas" reservoir, or when every measurement-projection reservoir
        has spectral_radius 0.
        """
        tin = time.monotonic()
        _ = self.fit()
        self.fitting_time = time.monotonic() - tin
        log.info("Training completed in %.2fs", self.fitting_time)

        t_pred = time.monotonic()
        result = self.predict()
        self.prediction_time = time.monotonic() - t_pred
        return result  # noqa: R504
