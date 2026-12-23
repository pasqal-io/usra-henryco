"""Noise configuration for the local emulators, built on ``pulser.noise_model.NoiseModel``.

Pulser ≥1.6 deprecated ``pulser_simulation.SimConfig`` in favour of
``pulser.noise_model.NoiseModel`` (see
https://pulser.readthedocs.io/en/v1.8.0/noise_model.html).  Two consequences
drive the design of this module:

1. **Noise types are no longer declared, they are deduced.**  ``NoiseModel``
   inspects which parameters were given a non-default value and derives
   ``noise_types`` from them (``temperature`` → ``'doppler'``,
   ``dephasing_rate`` → ``'dephasing'``, ``p_false_pos``/``p_false_neg``/
   ``state_prep_error`` → ``'SPAM'``, …).  Passing a parameter that no active
   noise type uses raises a warning from Pulser itself.

2. **``runs``/``samples_per_run`` are deprecated.**  The number of Monte-Carlo
   trajectories now belongs to the emulation config
   (``EmulationConfig.n_trajectories``), not to the noise model, so it is
   exposed here as :attr:`Noise.n_trajectories` and consumed by
   ``execution/backend.py``.

The legacy field names of the previous implementation (``noise``, ``temp``,
``eta``, ``epsilon``, ``epsilon_prime``, ``runs``, ``samples_per_run``) are
still accepted; they are translated to the modern ones with a
``DeprecationWarning`` so existing configs and notebooks keep working.
"""

from __future__ import annotations

import warnings
from typing import Any, get_args

from pulser.noise_model import NoiseModel, NoiseTypes
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

VALID_NOISE_TYPES: tuple[str, ...] = get_args(NoiseTypes)

# Old field name → NoiseModel/Noise field name.
_LEGACY_ALIASES: dict[str, str] = {
    "temp": "temperature",
    "eta": "state_prep_error",
    "epsilon": "p_false_pos",
    "epsilon_prime": "p_false_neg",
    "runs": "n_trajectories",
}

# Fields forwarded to NoiseModel, with the value that means "leave it alone".
# Only non-default entries are forwarded, so NoiseModel never warns about a
# parameter that no active noise type consumes.
_NOISE_MODEL_FIELDS: dict[str, Any] = {
    "state_prep_error": 0.0,
    "p_false_pos": 0.0,
    "p_false_neg": 0.0,
    "temperature": 0.0,
    "disable_doppler": False,
    "trap_waist": 0.0,
    "trap_depth": None,
    "laser_waist": None,
    "amp_sigma": 0.0,
    "detuning_sigma": 0.0,
    "detuning_hf_psd": (),
    "detuning_hf_omegas": (),
    "relaxation_rate": 0.0,
    "dephasing_rate": 0.0,
    "hyperfine_dephasing_rate": 0.0,
    "depolarizing_rate": 0.0,
    "eff_noise_rates": (),
    "eff_noise_opers": (),
    "with_leakage": False,
    "dmm_sigma": 0.0,
    "detuning_map_spot_waist": None,
}


class Noise(BaseModel):
    """Declarative noise configuration wrapping ``pulser.noise_model.NoiseModel``.

    Set only the physical parameters you care about; the active noise types are
    deduced from them and exposed through :attr:`noise_types`.

    Attributes:
        state_prep_error: Probability of an atom being badly prepared (SPAM).
        p_false_pos: Probability of measuring a false positive (SPAM).
        p_false_neg: Probability of measuring a false negative (SPAM).
        temperature: Atom temperature in µK — drives Doppler detuning, and
            register position fluctuations when combined with ``trap_waist``
            and ``trap_depth``.
        disable_doppler: Keep the temperature-driven register noise but switch
            off the Doppler contribution.
        trap_waist: Optical-trap waist in µm (register fluctuations).
        trap_depth: Trap potential depth in µK (register fluctuations).
        laser_waist: Gaussian waist of the global laser in µm (amplitude).
        amp_sigma: Relative amplitude fluctuation, std of a normal centred on 1.
        detuning_sigma: Shot-to-shot detuning offset std in rad/µs.
        detuning_hf_psd: Power spectral density of high-frequency detuning
            fluctuations, in rad/µs.
        detuning_hf_omegas: Angular-frequency support of ``detuning_hf_psd``.
        relaxation_rate: Rydberg → ground decay rate (1/T1) in rad/µs.
        dephasing_rate: Rydberg dephasing rate (1/T2*) in rad/µs.
        hyperfine_dephasing_rate: Dephasing rate of the hyperfine ground states.
        depolarizing_rate: Depolarizing channel rate in rad/µs.
        eff_noise_rates: Rates of the custom collapse operators, in rad/µs.
        eff_noise_opers: Custom collapse operators (require ``eff_noise_rates``).
        with_leakage: Add the error state ``'x'``; requires an effective noise
            channel and is incompatible with dephasing/depolarizing.
        dmm_sigma: Relative fluctuation of the DMM detuning.
        detuning_map_spot_waist: Waist of each detuning spot in µm (crosstalk).
        n_trajectories: Monte-Carlo trajectories used by the emulators for
            stochastic noise. It is passed on only when :attr:`is_stochastic` is
            ``True``; ``None`` lets the backend pick its default.
        noise_params: Escape hatch — extra keyword arguments forwarded verbatim
            to ``NoiseModel``; they override the fields above.
        noise: Deprecated. Explicit noise-type tuple. Kept only for backward
            compatibility; the requested types are checked against the deduced
            ones and a warning is raised on mismatch.
        noise_model: The ``NoiseModel`` built from the fields above after
            validation.

    Legacy field names (``temp``, ``eta``, ``epsilon``, ``epsilon_prime``,
    ``runs``) are translated to the names above with a ``DeprecationWarning``;
    ``samples_per_run`` is dropped with a warning.

    Raises:
        TypeError: If ``noise`` is not a string, list, tuple or set.
        pydantic.ValidationError: If ``noise`` names an unknown noise type.
    """

    # ── SPAM ──────────────────────────────────────────────────────────────
    state_prep_error: float = 0.0
    p_false_pos: float = 0.0
    p_false_neg: float = 0.0

    # ── doppler / register ────────────────────────────────────────────────
    temperature: float = 0.0
    disable_doppler: bool = False
    trap_waist: float = 0.0
    trap_depth: float | None = None

    # ── amplitude ─────────────────────────────────────────────────────────
    laser_waist: float | None = None
    amp_sigma: float = 0.0

    # ── detuning ──────────────────────────────────────────────────────────
    detuning_sigma: float = 0.0
    detuning_hf_psd: tuple[float, ...] = ()
    detuning_hf_omegas: tuple[float, ...] = ()

    # ── decoherence channels ──────────────────────────────────────────────
    relaxation_rate: float = 0.0
    dephasing_rate: float = 0.0
    hyperfine_dephasing_rate: float = 0.0
    depolarizing_rate: float = 0.0
    eff_noise_rates: tuple[float, ...] = ()
    eff_noise_opers: tuple[Any, ...] = ()
    with_leakage: bool = False

    # ── DMM ───────────────────────────────────────────────────────────────
    dmm_sigma: float = 0.0
    detuning_map_spot_waist: float | None = None

    # ── emulation-level knobs ─────────────────────────────────────────────
    n_trajectories: int | None = None
    noise_params: dict[str, Any] = Field(default_factory=dict)

    # ── deprecated ────────────────────────────────────────────────────────
    noise: tuple[str, ...] = Field(default=())

    noise_model: NoiseModel = None  # built in model_post_init

    model_config = ConfigDict(arbitrary_types_allowed=True, validate_assignment=False)

    # ── validation ────────────────────────────────────────────────────────

    @model_validator(mode="before")
    @classmethod
    def _translate_legacy_fields(cls, data: Any) -> Any:
        """Map the pre-1.6 field names onto the NoiseModel ones."""
        if not isinstance(data, dict):
            return data
        data = dict(data)
        for old, new in _LEGACY_ALIASES.items():
            if old not in data:
                continue
            value = data.pop(old)
            warnings.warn(
                f"'{old}' is deprecated; use '{new}' instead " "(pulser >=1.6 NoiseModel naming).",
                DeprecationWarning,
                stacklevel=3,
            )
            data.setdefault(new, value)
        if "samples_per_run" in data:
            data.pop("samples_per_run")
            warnings.warn(
                "'samples_per_run' was removed in pulser >=1.6 and is ignored.",
                DeprecationWarning,
                stacklevel=3,
            )
        return data

    @field_validator("noise", mode="before")
    @classmethod
    def _coerce_noise_types(cls, v: Any) -> tuple[str, ...]:
        if isinstance(v, str):
            types: tuple[str, ...] = (v,)
        elif isinstance(v, (list, tuple, set)):
            types = tuple(v)
        else:
            raise TypeError(f"Expected str, list, or tuple for noise, got {type(v)}")
        unknown = set(types) - set(VALID_NOISE_TYPES)
        if unknown:
            raise ValueError(
                f"Unknown noise type(s) {sorted(unknown)}; "
                f"valid types are {VALID_NOISE_TYPES}.",
            )
        return types

    @field_validator("detuning_hf_psd", "detuning_hf_omegas", "eff_noise_rates", mode="before")
    @classmethod
    def _coerce_float_tuple(cls, v: Any) -> tuple[float, ...]:
        if isinstance(v, (list, tuple)):
            return tuple(float(x) for x in v)
        return v

    @field_validator("eff_noise_opers", mode="before")
    @classmethod
    def _coerce_oper_tuple(cls, v: Any) -> tuple[Any, ...]:
        if isinstance(v, list):
            return tuple(v)
        return v

    def model_post_init(self, __context: Any) -> None:
        """Build :attr:`noise_model` and check the deprecated ``noise`` tuple against it."""
        self.noise_model = self.create_noise_model()
        self._check_requested_noise_types()

    # ── construction ──────────────────────────────────────────────────────

    def create_noise_model(self) -> NoiseModel:
        """Build the ``NoiseModel`` from the non-default fields.

        Returns:
            A ``pulser.noise_model.NoiseModel`` whose ``noise_types`` are
            deduced from the parameters that were actually set.
        """
        params = {
            name: getattr(self, name)
            for name, default in _NOISE_MODEL_FIELDS.items()
            if getattr(self, name) != default
        }
        params.update(self.noise_params)
        return NoiseModel(**params)

    def _check_requested_noise_types(self) -> None:
        """Warn when the deprecated ``noise`` tuple disagrees with the deduction."""
        if not self.noise:
            return
        warnings.warn(
            "Declaring noise types explicitly via 'noise' is deprecated: pulser "
            ">=1.6 deduces them from the parameters that are set.",
            DeprecationWarning,
            stacklevel=3,
        )
        missing = set(self.noise) - set(self.noise_types)
        if missing:
            warnings.warn(
                f"Requested noise type(s) {sorted(missing)} are not active because "
                "their parameters were left at their default values. Active types: "
                f"{self.noise_types}.",
                UserWarning,
                stacklevel=3,
            )

    # ── accessors ─────────────────────────────────────────────────────────

    @property
    def noise_types(self) -> tuple[str, ...]:
        """Noise types deduced by pulser from the configured parameters."""
        return tuple(self.noise_model.noise_types)

    @property
    def is_stochastic(self) -> bool:
        """Whether the model needs Monte-Carlo trajectories (shot-to-shot noise).

        Lindblad channels (``relaxation``, ``dephasing``, ``depolarizing``,
        ``eff_noise``) are integrated deterministically, so they do not require
        trajectory averaging on their own.
        """
        deterministic = {"relaxation", "dephasing", "depolarizing", "eff_noise", "leakage"}
        return bool(set(self.noise_types) - deterministic)

    @property
    def sim_config(self) -> Any:
        """Deprecated ``SimConfig`` view of this model, for legacy callers."""
        from pulser_simulation import SimConfig

        warnings.warn(
            "'Noise.sim_config' is deprecated; pass 'Noise.noise_model' to the "
            "emulator instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return SimConfig.from_noise_model(self.noise_model)
