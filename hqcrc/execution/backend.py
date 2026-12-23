"""Backends that run a built Pulser sequence, and the factory that picks one.

``build_backend`` chooses the class from ``Hyperparameters.backend``:

- ``QutipBackend`` (``"qutip"``, the default) simulates with
  ``pulser_simulation.QutipEmulator``. It returns the final ``qt.Qobj`` state
  when ``shots == 0``, otherwise a count dictionary sampled from that state.
- ``StateVectorBackend`` (``"sv"``) wraps the emu-sv emulator ``emu_sv.SVBackend``.
  It returns the final state vector as a ``torch.Tensor`` of shape
  ``(2,) * n_qubits`` when ``shots == 0``, otherwise a count dictionary.
- ``PasqalCloudBackend`` (``"cloud"``) submits jobs to Pasqal Cloud (the EMU_MPS
  emulator or the QPU) and returns count dictionaries; no state is available.

Callers branch on the type of the result, not on the backend: the measurement
strategies in ``hqcrc/measurement/strategies.py`` turn either form into the
measurement vector.
"""

from __future__ import annotations

import logging
from typing import Protocol, Union, runtime_checkable

import numpy as np
import qutip as qt
import torch
from emu_sv import StateResult, SVBackend, SVConfig
from emu_sv.state_vector import StateVector
from pasqal_cloud import SDK
from pulser import Sequence
from pulser.backend import BitStrings
from pulser_simulation import QutipEmulator

from hqcrc.config.hyperparams import Hyperparameters
from hqcrc.config.noise import Noise
from hqcrc.execution.cloud import call_with_retry, create_batch, wait_for_job
from hqcrc.utils.sampling import count_bitstring_occurrences, sample_psi

# ──────────────────────────────────────────────────────────────────────────────
# Type alias
# ──────────────────────────────────────────────────────────────────────────────

# Declared result type of Backend.run: a QuTiP state, a count dict, or an emu-sv state.
# StateVectorBackend in fact returns a torch.Tensor (not a StateVector) when shots == 0.
QuantumResult = Union[qt.Qobj, dict[str, int], StateVector]


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────


def _noise_kwargs(noise: Noise | None) -> dict:
    """Translate a Noise config into emulator keyword arguments.

    Pulser >=1.6 takes a ``NoiseModel`` (``noise_model=``) instead of the
    deprecated ``SimConfig``, and the Monte-Carlo trajectory count moved to the
    emulation config (``n_trajectories=``). ``n_trajectories`` is only emitted
    for shot-to-shot noise, since Lindblad channels are integrated
    deterministically and the emulators reject/ignore it otherwise.

    Args:
        noise: Noise configuration, or None for a noiseless run.

    Returns:
        Keyword arguments for ``QutipEmulator.from_sequence`` / ``SVConfig``.
    """
    if noise is None:
        return {}
    kwargs: dict = {"noise_model": noise.noise_model}
    if noise.n_trajectories is not None and noise.is_stochastic:
        kwargs["n_trajectories"] = noise.n_trajectories
    return kwargs


# ──────────────────────────────────────────────────────────────────────────────
# Protocol
# ──────────────────────────────────────────────────────────────────────────────


@runtime_checkable
class Backend(Protocol):
    """Structural protocol: run a built Pulser sequence and return its result.

    Callers must not rely on the concrete backend class. They branch on the
    type of the result instead (a count dict, a ``qt.Qobj`` or a tensor).
    """

    def run(self, sequence: Sequence) -> QuantumResult:
        """Execute the sequence and return its result.

        Args:
            sequence: Built Pulser sequence.

        Returns:
            A ``dict[str, int]`` of bitstring counts when shots are taken,
            otherwise the final state (a ``qt.Qobj`` for QuTiP, a
            ``torch.Tensor`` for emu-sv).
        """
        ...


# ──────────────────────────────────────────────────────────────────────────────
# QutipBackend
# ──────────────────────────────────────────────────────────────────────────────


class QutipBackend:
    """Local simulation with ``pulser_simulation.QutipEmulator``.

    Args:
        noise: Optional noise model. When given, its ``NoiseModel`` (and, for
            stochastic noise, its trajectory count) is passed to
            ``QutipEmulator.from_sequence``.
        shots: Number of samples drawn from the final state. ``0`` returns the
            state itself.
    """

    def __init__(
        self,
        noise: Noise | None = None,
        shots: int = 0,
    ) -> None:
        self._noise = noise
        self._shots = shots

    def run(
        self,
        sequence: Sequence,
    ) -> qt.Qobj | dict[str, int]:
        """Simulate the sequence and return the final state or sampled counts.

        Args:
            sequence: Built Pulser sequence to simulate.

        Returns:
            With ``shots == 0``, the final state as a ``qt.Qobj`` (a density
            matrix instead of a ket under stochastic noise). Otherwise a dict
            mapping each bitstring to its count among ``shots`` samples of that
            state.
        """
        sim = QutipEmulator.from_sequence(sequence, **_noise_kwargs(self._noise))
        result = sim.run()
        if self._shots == 0:
            return result.get_final_state()

        _, bitstrings = sample_psi(result.get_final_state(), self._shots)
        return count_bitstring_occurrences(bitstrings)


# ──────────────────────────────────────────────────────────────────────────────
# StateVectorBackend
# ──────────────────────────────────────────────────────────────────────────────


class StateVectorBackend:
    """Local state-vector simulation with the emu-sv emulator ``emu_sv.SVBackend``.

    Runs on the CPU (``gpu=False``).

    Args:
        shots: Number of measurement shots (``Hyperparameters.shots``). ``0``
            returns the final state vector instead of counts.
        noise: Optional noise model, forwarded to ``SVConfig`` as
            ``noise_model`` (plus ``n_trajectories`` for stochastic noise).
    """

    def __init__(
        self,
        shots: int = 100,
        noise: Noise | None = None,
    ) -> None:

        self._n_shots = shots
        self._noise = noise

    def run(
        self,
        sequence: Sequence,
    ) -> dict[str, int] | torch.Tensor:
        """Simulate the sequence and return sampled counts or the final state.

        With ``shots > 0`` a ``BitStrings`` observable collects the samples at
        the end of the sequence. With ``shots == 0`` a ``StateResult``
        observable returns the final state.

        Args:
            sequence: Built Pulser sequence to simulate.

        Returns:
            With ``shots > 0``, a dict mapping each bitstring to its count.
            With ``shots == 0``, the final state vector as a ``torch.Tensor``
            reshaped to ``(2,) * n_qubits``.

        Raises:
            ValueError: If ``shots == 0`` and a noise model is set: emu-sv
                cannot return a pure final state under noise.
        """
        noise_kwargs = _noise_kwargs(self._noise)
        if self._n_shots == 0 and self._noise is not None:
            raise ValueError(
                "emu-sv cannot return a pure final state under noise "
                f"(active noise types: {self._noise.noise_types}). Use a sampling "
                "strategy ('ev_samp'/'dft', i.e. shots > 0) or backend='qutip', "
                "which returns the noisy density matrix.",
            )
        if self._n_shots == 0:
            state = StateResult(evaluation_times=[1])
            config = SVConfig(
                gpu=False,
                observables=[state],
                log_level=logging.WARN,
                **noise_kwargs,
            )
        else:
            config = SVConfig(
                observables=[
                    BitStrings(evaluation_times=[1.0], num_shots=self._n_shots),
                ],
                gpu=False,
                log_level=logging.WARN,
                **noise_kwargs,
            )
        sim = SVBackend(sequence, config=config)
        result = sim.run()
        if self._n_shots != 0:
            return dict(result.final_bitstrings)
        psi = result.state[-1].data
        n_qubits = int(np.log2(psi.shape[0]))
        return psi.reshape([2] * n_qubits)


# ──────────────────────────────────────────────────────────────────────────────
# PasqalCloudBackend
# ──────────────────────────────────────────────────────────────────────────────


class PasqalCloudBackend:
    """Submit jobs to Pasqal Cloud (the EMU_MPS emulator or the QPU).

    Every result is a ``dict[str, int]`` of bitstring counts: the cloud exposes
    no state. There are two ways to use it:

    1. ``run()``: submit one job, block until it is done and return its counts.
       This satisfies the ``Backend`` protocol.
    2. ``submit_batch()``, ``add_jobs()`` and ``collect_job()``: used by
       ``hqcrc/tasks/timeseries.py``. The fit loop submits the training steps
       in batches of ``Hyperparameters.batch_size`` jobs, then collects each
       job in turn; the predict loop keeps one open batch and adds one job per
       step.

    The settings are read from ``hyperparameters``: ``emulator`` (EMU_MPS if
    true, the QPU otherwise), ``bond_dim`` (EMU_MPS only), ``shots``,
    ``poll_interval`` (seconds between status checks) and ``poll_timeout``
    (number of poll cycles before giving up).

    Args:
        sdk: Authenticated ``pasqal_cloud.SDK``, as returned by
            ``hqcrc.execution.cloud.create_device``.
        hyperparameters: Run configuration; see above for the fields used.
        jobs: Job list submitted by ``run()``, each a dict with keys
            ``"runs"`` and ``"variables"``.

    Attributes:
        jobs: The ``jobs`` argument.
        sdk: The ``sdk`` argument.
        hyperparameters: The ``hyperparameters`` argument.
    """

    def __init__(
        self,
        sdk: SDK,
        hyperparameters: Hyperparameters,
        jobs: list[dict] | None = None,
    ) -> None:

        self.jobs = jobs
        self.sdk = sdk
        self.hyperparameters = hyperparameters
        self._emulator = hyperparameters.emulator
        self._bond_dim = hyperparameters.bond_dim
        self._n_shots = hyperparameters.shots
        self._poll_interval = hyperparameters.poll_interval
        self._poll_timeout = hyperparameters.poll_timeout

    # ── synchronous single-sequence interface (satisfies Backend protocol) ────

    def run(
        self,
        sequence: Sequence,
    ) -> dict[str, int]:
        """Submit ``self.jobs`` against the sequence and return the first job's counts.

        Blocks until the first job is done.

        Args:
            sequence: Built Pulser sequence (with variables, if ``jobs`` assigns any).

        Returns:
            Bitstring counts of the batch's first job.
        """
        batch = self.submit_batch(sequence, jobs=self.jobs, open_batch=False)
        return self.collect_job(batch, job_index=0)

    # ── bulk interface (used by tasks/timeseries.py) ──────────────────────────

    def submit_batch(
        self,
        sequence: Sequence,
        jobs: list[dict],
        open_batch: bool = False,
    ):
        """Create a cloud batch holding ``jobs`` against one sequence.

        Submission is not retried (see ``hqcrc.execution.cloud.create_batch``).

        Args:
            sequence: Pulser sequence with variables; it is serialised to its
                abstract representation for submission.
            jobs: Jobs to submit. Each is a dict with keys ``"runs"`` (int) and
                ``"variables"`` (dict mapping variable name to value), as
                ``pasqal_cloud.SDK.create_batch`` expects.
            open_batch: If true, leave the batch open for later ``add_jobs`` calls.

        Returns:
            The pasqal_cloud ``Batch`` object, for later ``add_jobs`` and
            ``collect_job`` calls.

        Raises:
            ValueError: If ``shots <= 0``.
        """
        return create_batch(
            sdk=self.sdk,
            sequence=sequence,
            jobs=jobs,
            emulator=self._emulator,
            bond_dim=self._bond_dim,
            shots=self._n_shots,
            open_batch=open_batch,
        )

    def add_jobs(
        self,
        batch,
        jobs: list[dict],
    ) -> None:
        """Append more jobs to an already-open batch.

        Submission is non-blocking (``wait=False``): waiting is done once, by
        ``collect_job()``, which is the single blocking point on both the fit
        and predict paths. Blocking here as well would wait twice per
        prediction step and hold the open batch idle for longer than
        necessary.

        Args:
            batch: Open pasqal_cloud ``Batch``.
            jobs: Jobs to add, in the format of ``submit_batch``.
        """
        batch.add_jobs(jobs, wait=False)

    def close_batch(self, batch) -> None:
        """Close an open batch so the cloud stops holding it for more jobs.

        Args:
            batch: Open pasqal_cloud ``Batch``.
        """
        batch.close()

    def get_batch(self, batch_id: str):
        """Re-attach to a previously submitted batch (e.g. after a crash) by its ID.

        Args:
            batch_id: ID of the batch.

        Returns:
            The pasqal_cloud ``Batch`` object.
        """
        return self.sdk.get_batch(batch_id)

    def collect_job(
        self,
        batch,
        job_index: int,
    ) -> dict[str, int]:
        """Poll until the job at ``job_index`` is DONE and return its counts.

        Args:
            batch: pasqal_cloud ``Batch`` holding the job.
            job_index: Position of the job in ``batch.ordered_jobs``.

        Returns:
            The job's result, a dict mapping each bitstring to its count.

        Raises:
            RuntimeError: If the job fails, is cancelled or times out, or if
                polling or fetching the result keeps failing (see
                ``hqcrc.execution.cloud.call_with_retry``).
        """
        wait_for_job(
            batch,
            iteration=job_index,
            poll_interval=self._poll_interval,
            timeout=self._poll_timeout,
        )
        # Reading .result downloads it: a separate request, retried like polling.
        return call_with_retry(
            lambda: batch.ordered_jobs[job_index].result,
            f"Fetching result of job {job_index} of batch {getattr(batch, 'id', '<unknown>')}",
        )


# ──────────────────────────────────────────────────────────────────────────────
# Factory
# ──────────────────────────────────────────────────────────────────────────────


def build_backend(
    hyperparameters: Hyperparameters,
    noise: Noise | None = None,
    sdk: SDK | None = None,
) -> Backend:
    """Construct the backend named by ``hyperparameters.backend``.

    ``"cloud"`` gives a ``PasqalCloudBackend``, ``"sv"`` a
    ``StateVectorBackend``, and any other value a ``QutipBackend``. The local
    backends receive ``hyperparameters.shots`` and ``noise``; the cloud backend
    takes all its settings from ``hyperparameters`` and ignores ``noise``.

    Args:
        hyperparameters: Run configuration.
        noise: Optional noise model for the local backends.
        sdk: Authenticated Pasqal Cloud SDK; required for ``"cloud"``.

    Returns:
        The backend instance.

    Raises:
        ValueError: If ``backend`` is ``"cloud"`` and no SDK is given. The SDK
            is created only when ``Hyperparameters.device`` is the string
            ``"fresnel"`` or ``"fresnel_can"``.
    """
    if hyperparameters.backend == "cloud":
        if sdk is None:
            device = getattr(hyperparameters.device, "name", hyperparameters.device)
            raise ValueError(
                "backend='cloud' requires a cloud device: set Hyperparameters.device to "
                f"'fresnel' or 'fresnel_can' (got {device!r}).",
            )
        return PasqalCloudBackend(
            hyperparameters=hyperparameters,
            sdk=sdk,
        )
    if hyperparameters.backend == "sv":
        return StateVectorBackend(
            shots=hyperparameters.shots,
            noise=noise,
        )

    return QutipBackend(
        noise=noise,
        shots=hyperparameters.shots,
    )
