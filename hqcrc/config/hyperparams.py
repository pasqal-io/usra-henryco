"""Run-level hyperparameters of an HQCRC experiment and their validation."""

from pathlib import Path
from typing import Any, Literal

from pulser import Register
from pulser.devices import DigitalAnalogDevice
from pulser.devices._device_datacls import Device, VirtualDevice
from pydantic import BaseModel, ConfigDict, field_validator

# Pasqal cloud limit on the number of jobs one batch may hold.
MAX_JOBS_PER_BATCH = 1000


class Hyperparameters(BaseModel):
    """Run-level settings for one HQCRC experiment.

    Holds the data split, the backend and device choice, the read-out strategy,
    the reservoir update and regression constants, and the cloud submission
    settings. ``__init__`` adjusts ``sampling`` and ``shots`` from
    ``measurement_strategy`` and validates combinations of fields; validation is
    not repeated on assignment.

    Attributes:
        n_qubits: Number of qubits in one reservoir copy.
        seed: Seed for NumPy's global generator; ``HQCRC`` and the layer pulses
            reseed with it, so it fixes the random matrices.
        measurement_strategy: Read-out strategy. ``'ev_samp'``, ``'dft'``,
            ``'dft2'``, ``'dft_sign'`` and ``'dft_closed'`` set ``sampling=True``
            but leave ``shots`` unchanged, so set ``shots`` yourself.
            ``'exp_value'``, ``'ev_noise'``, ``'rand'``, ``'dft_th'`` and
            ``'dft_th_sign'`` force ``shots=0`` and ``sampling=False``.
        backend: Execution backend: ``'qutip'`` (QuTiP), ``'sv'`` (emu-sv state
            vector) or ``'cloud'`` (Pasqal Cloud).
        path: Output directory, coerced to ``Path`` and created if absent. With
            ``save=True``, ``HQCRC`` replaces it by a timestamped subfolder.
        save: Whether ``HQCRC`` creates a timestamped output subfolder under
            ``path``.
        device: Pulser device, or the name ``'fresnel'`` or ``'fresnel_can'``
            (case-insensitive). A name makes the circuit composer fetch the device
            from Pasqal Cloud, which needs credentials and the network; it is also
            the only way to get the SDK that ``backend='cloud'`` needs.
        reg: Qubit register. When given, it must hold ``replicas * n_qubits``
            atoms.
        qpu: Declares a hardware run. It routes nothing; it is only checked
            against ``emulator``.
        emulator: With ``backend='cloud'``, run on the EMU_MPS emulator when
            ``True`` and on the QPU when ``False``.
        layer_type: Pulse channels declared on the sequence: ``'G'`` (global
            Rydberg), ``'L'`` (local Rydberg), ``'R'`` (local Raman) or ``'All'``
            (all three).
        sampling: Whether the read-out uses bitstring counts. Set by ``__init__``
            from ``measurement_strategy``.
        train_length: Number of training time steps.
        prune_length: Number of initial training steps dropped from the
            regression (warm-up).
        test_length: Number of forecast time steps.
        leak_rate: Leak rate ``alpha`` of the reservoir update: the new state is
            ``1 - alpha`` times the (optionally feature-mapped) old state plus
            ``alpha`` times the driven term.
        regularization: Ridge (Tikhonov) coefficient of the read-out regression.
        poll_interval: Seconds between status polls of a cloud job.
        poll_timeout: Maximum number of poll cycles before a cloud job is
            declared timed out.
        batch_size: Maximum number of training jobs per Pasqal cloud batch. The fit
            loop submits consecutive batches of ``batch_size`` jobs, the last one
            holding the remainder, all up front. Must lie in
            ``[1, MAX_JOBS_PER_BATCH]``. Prediction always rotates its open batch
            at ``MAX_JOBS_PER_BATCH``. Ignored by the local backends.
        dft_reps: Number of random shot orderings averaged by the ``'dft'``,
            ``'dft_sign'`` and ``'dft2'`` read-outs.
        dft_M: Shot count assumed by the theoretical read-out of the ``dft_th`` and
            ``dft_th_sign`` strategies.
        shots: Number of physical measurement shots per circuit execution.
            With ``replicas > 1`` the pipeline sees ``shots * replicas`` logical shots.
        replicas: Number of non-interacting copies of the ``n_qubits`` reservoir in
            ``reg``, which must then hold ``replicas * n_qubits`` atoms in
            replica-major order. Each physical bitstring is folded into ``replicas``
            logical ones before read-out. Requires a sampling strategy.
        checkpoint: Unused by the pipeline; kept for configuration compatibility.
            It still enters the checkpoint fingerprint.
            Checkpointing is configured on ``HQCRC`` instead.
        bond_dim: Maximum MPS bond dimension of the cloud EMU_MPS emulator.
        ev_noise: Standard deviation of the Gaussian noise added to expectation
            values by the ``'ev_noise'`` strategy.
        rolling: Unused by the pipeline; kept for configuration compatibility.
            It still enters the checkpoint fingerprint.
        lpf: Unused by the pipeline; kept for configuration compatibility.
            It still enters the checkpoint fingerprint.
        lpf_cutoff: Unused by the pipeline; kept for configuration compatibility.
            It still enters the checkpoint fingerprint.
        lpf_dt: Unused by the pipeline; kept for configuration compatibility.
            It still enters the checkpoint fingerprint.
            It is not the data time step (that is ``dt``).
        wiener: Unused by the pipeline; kept for configuration compatibility.
            It still enters the checkpoint fingerprint.
        wiener_dft: Unused by the pipeline; kept for configuration compatibility.
            It still enters the checkpoint fingerprint.
        dt: Time step of the data, in system time units; converts VPT from steps
            to time.
        vpt_threshold: Normalised-error threshold that ends the valid prediction
            time.

    Raises:
        ValueError: From ``__init__`` if ``replicas < 1``; if ``replicas > 1``
            with an exact read-out strategy; if ``reg`` does not hold
            ``replicas * n_qubits`` atoms; if ``batch_size`` lies outside
            ``[1, MAX_JOBS_PER_BATCH]``; if ``qpu`` and ``emulator`` are both
            ``True``; if ``backend='cloud'`` with ``shots == 0``.
        pydantic.ValidationError: If ``path`` is an existing file (raised by the
            ``path`` validators; a subclass of ``ValueError``).
    """

    n_qubits: int
    seed: int = 1569
    measurement_strategy: Literal[
        "exp_value",
        "ev_noise",
        "ev_samp",
        "dft",
        "dft2",
        "dft_th",
        "dft_sign",
        "dft_th_sign",
        "dft_closed",
        "rand",
    ] = "exp_value"
    backend: Literal["qutip", "sv", "cloud"] = "qutip"
    path: str | Path = Path(".")
    save: bool = False

    device: Device | VirtualDevice | Literal["fresnel", "fresnel_can"] = DigitalAnalogDevice
    reg: Register | None = None
    qpu: bool = False
    emulator: bool = True
    layer_type: Literal["All", "G", "L", "R"] = "G"
    sampling: bool = False

    # Training parameters
    train_length: int = 1000
    prune_length: int = 100
    test_length: int = 1000

    # Global reservoir hyperparameters
    leak_rate: float = 0.7
    regularization: float = 1e-8

    poll_interval: float | int = 5
    poll_timeout: int = 1000000
    batch_size: int = MAX_JOBS_PER_BATCH
    dft_reps: int = 1000
    dft_M: int = 100
    shots: int = 0
    replicas: int = 1

    checkpoint: tuple | None = None

    bond_dim: int = 128
    ev_noise: float = 0.0

    # filtering
    rolling: int = 0
    lpf: bool = False
    lpf_cutoff: float = 50.0
    lpf_dt: float = 0.01
    wiener: bool = False
    wiener_dft: float = 20.0

    # data and metrics
    dt: float = 0.01
    vpt_threshold: float = 0.3

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @field_validator("path")
    @classmethod
    def ensure_folder_exists(cls, v: Path) -> Path:
        """Create ``path`` if it does not exist.

        Args:
            v: The output directory, already coerced to ``Path``.

        Returns:
            The same path.

        Raises:
            ValueError: If ``v`` exists and is not a directory.
        """
        if not v.exists():
            v.mkdir(parents=True, exist_ok=True)
        elif not v.is_dir():
            raise ValueError(f"Expected a directory, but got a file: {v}")
        return v

    @field_validator("path", mode="before")
    @classmethod
    def coerce_path(cls, v: str | Path) -> Path:
        """Convert ``path`` to ``Path`` before the other validators run.

        Args:
            v: The output directory as given.

        Returns:
            ``Path(v)``.
        """
        return Path(v)

    @field_validator("path")
    @classmethod
    def reject_non_directory(cls, v: Path) -> Path:
        """Reject a ``path`` that exists but is not a directory.

        Args:
            v: The output directory, already coerced to ``Path``.

        Returns:
            The same path.

        Raises:
            ValueError: If ``v`` exists and is not a directory.
        """
        if v.exists() and not v.is_dir():
            raise ValueError(f"Expected a directory, but got a file: {v}")
        return v

    @field_validator("device", mode="before")
    @classmethod
    def normalize_device_name(cls, v: Any) -> Any:
        """Casefold a device given by name; pass a device object through unchanged.

        Args:
            v: A device name or a Pulser device object.

        Returns:
            ``v.casefold()`` if ``v`` is a string, otherwise ``v``.
        """
        if isinstance(v, str):
            return v.casefold()
        return v

    def __init__(self, **data: Any) -> None:
        super().__init__(**data)

        if self.measurement_strategy in ["ev_samp", "dft", "dft2", "dft_sign", "dft_closed"]:
            self.sampling = True
        if self.measurement_strategy in [
            "ev_noise",
            "exp_value",
            "rand",
            "dft_th",
            "dft_th_sign",
        ]:
            self.shots = 0
            self.sampling = False

        if self.replicas < 1:
            raise ValueError(f"replicas must be >= 1, got replicas={self.replicas}.")
        if self.replicas > 1 and not self.sampling:
            raise ValueError(
                f"replicas={self.replicas} requires a sampling strategy, but "
                f"measurement_strategy='{self.measurement_strategy}' is an exact read-out: "
                "replica outcomes are folded from bitstring counts. Use "
                "'ev_samp'/'dft'/'dft2'/'dft_sign'/'dft_closed', or set replicas=1.",
            )
        if self.reg is not None and len(self.reg.qubits) != self.replicas * self.n_qubits:
            raise ValueError(
                f"Register has {len(self.reg.qubits)} atoms, but replicas * n_qubits = "
                f"{self.replicas} * {self.n_qubits} = {self.replicas * self.n_qubits}.",
            )

        if not 1 <= self.batch_size <= MAX_JOBS_PER_BATCH:
            raise ValueError(
                f"batch_size must lie in [1, {MAX_JOBS_PER_BATCH}] (the Pasqal cloud "
                f"limit on jobs per batch), got batch_size={self.batch_size}.",
            )

        if self.qpu and self.emulator:
            raise ValueError(
                "qpu=True and emulator=True are contradictory: with emulator=True "
                "the cloud backend routes to the EMU_MPS emulator, not the QPU. "
                "Set emulator=False to run on hardware, or qpu=False to emulate.",
            )

        if self.backend == "cloud" and self.shots == 0:
            raise ValueError(
                f"backend='cloud' requires shots > 0, but measurement_strategy="
                f"'{self.measurement_strategy}' gives shots=0. Exact read-out "
                "strategies have no cloud counterpart: use backend='qutip' or "
                "backend='sv', or pick a sampling strategy "
                "('ev_samp'/'dft'/'dft2'/'dft_sign') and set shots.",
            )
