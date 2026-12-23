"""Build the parametrised Pulser sequence of a run and assign its variables per input sample."""

from typing import Literal

import numpy as np
from pasqal_cloud import SDK
from pulser import Pulse, Register, Sequence
from pulser.devices._device_datacls import Device, VirtualDevice
from pulser.waveforms import (
    BlackmanWaveform,
    ConstantWaveform,
    InterpolatedWaveform,
    RampWaveform,
    Waveform,
)
from pydantic import BaseModel, ConfigDict, Field

from hqcrc.circuit.pulse import LayerPulseCollection
from hqcrc.execution.cloud import create_device
from hqcrc.reservoir.dynamics import apply_feature_map


class CircuitComposer(BaseModel):
    """Composes a parametrised Pulser sequence from a collection of LayerPulse configurations.

    ``__init__`` seeds NumPy's global generator, resolves the device, builds
    ``sequence``, declares its channels and one variable per layer parameter
    (``memory_map``), and adds every layer's pulses. :meth:`create_memory_map`
    then gives the variable values for one input sample.

    Attributes:
        layer_pulses: Pulse layers, added to the sequence in order.
        reg: Register; replaced in ``__init__`` by
            ``reg.with_automatic_layout(device)``.
        device: Pulser device, or ``"fresnel"`` / ``"fresnel_can"``, which
            ``__init__`` resolves with
            :func:`~hqcrc.execution.cloud.create_device` (Pasqal Cloud login).
        n_qubits: Number of qubits; used only to draw random detuning-map
            weights.
        layer_type: Channels to declare: each character of ``'G'``, ``'L'``,
            ``'R'``, ``'GL'``, ``'RG'``, ``'LR'``, ``'LGR'`` selects
            ``rydberg_global``, ``rydberg_local`` or ``raman_local``; ``'All'``
            declares all three.
        sequence: The Pulser sequence, built in ``__init__``.
        max_amplitude: Before ``__init__``, the maximum Rabi amplitude (float).
            :meth:`declare_channels` replaces it with
            ``{channel: {"r": max_amplitude, "d": max_detuning}}`` for ``'G'``
            and ``'L'``.
        memory_map: Pulser variable per parameter name, filled by
            :meth:`declare_params`.
        seed: Seed of NumPy's global generator, applied in ``__init__``.
        detuning_weights: Weights of the detuning map, used only when
            ``layer_type`` contains ``'D'`` (none of the declared values does).
        replicas: Number of register replicas; stored, not read here.
        max_detuning: Maximum detuning amplitude.
        sdk: Pasqal Cloud SDK, set when ``device`` is given as a string.
    """

    layer_pulses: LayerPulseCollection = Field(...)
    reg: Register
    device: Device | VirtualDevice | Literal["fresnel", "fresnel_can"]
    n_qubits: int | None = None
    layer_type: Literal["G", "L", "R", "All", "GL", "RG", "LR", "LGR"] | None = "G"
    sequence: Sequence | None = None
    max_amplitude: dict = Field(...)
    memory_map: dict = {}
    seed: int = 1569
    detuning_weights: list[float] | np.ndarray | None = None
    replicas: int = 1
    max_amplitude: float = 10.0
    max_detuning: float = 10.0
    sdk: SDK | None = None

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def __init__(self, **data) -> None:
        """Seed NumPy, resolve the device and register, then build the full sequence.

        Args:
            **data: Field values; see the class attributes.
        """
        super().__init__(**data)
        np.random.seed(self.seed)

        if isinstance(self.device, str):
            self.device, self.sdk = create_device(self.device)
        self.reg = self.reg.with_automatic_layout(self.device)
        if "D" in self.layer_type:
            self.detuning_map = self.define_detuning_map(self.detuning_weights)
        self.sequence = self.create_sequence()
        self.declare_channels()
        self.declare_params()
        self.create_circuit()

    def define_detuning_map(
        self,
        weights: list[float] | np.ndarray | None = None,
    ):
        """Build a detuning map on ``reg``, drawing ``n_qubits`` uniform weights when none are given.

        Args:
            weights: Weights, passed to Pulser keyed by their index.

        Returns:
            The Pulser detuning map.
        """
        if weights is None:
            weights = np.random.random(size=self.n_qubits)
        return self.reg.define_detuning_map(dict(enumerate(weights)))

    def create_sequence(self) -> Sequence:
        """Return a new, empty Pulser sequence on ``reg`` and ``device``."""
        return Sequence(self.reg, self.device)

    def declare_channels(self) -> None:
        """Declare the channels selected by ``layer_type`` and turn ``max_amplitude`` into a dict.

        ``'G'``, ``'L'`` and ``'R'`` declare ``rydberg_global``, ``rydberg_local``
        and ``raman_local`` under those names. Amplitude bounds are set for
        ``'G'`` and ``'L'`` only.
        """
        if self.layer_type == "All":
            self.sequence.declare_channel("G", "rydberg_global")
            self.sequence.declare_channel("L", "rydberg_local")
            self.sequence.declare_channel("R", "raman_local")

        else:
            for channel_type in self.layer_type:
                if channel_type == "G":
                    self.sequence.declare_channel("G", "rydberg_global")
                elif channel_type == "L":
                    self.sequence.declare_channel("L", "rydberg_local")
                elif channel_type == "R":
                    self.sequence.declare_channel("R", "raman_local")
                elif channel_type == "D":
                    self.sequence.config_detuning_map(self.detuning_map, "dmm_0")

        self.max_amplitude = {
            "G": {"r": self.max_amplitude, "d": self.max_detuning},
            "L": {"r": self.max_amplitude, "d": self.max_detuning},
        }

    def cap_to_range(
        self,
        params: dict,
    ) -> dict:
        """Clip parameter values to ``[-1, 1]``, except those whose key has ``"phi"`` at ``[-4:-1]``.

        The exempt keys are phase names with a one-character suffix, such as
        ``<layer_id>_phiG``. Local phase names such as ``0_phi[1]`` do not match
        and are clipped too.

        Args:
            params: Scalar value per parameter name.

        Returns:
            A new dict with the clipped values.
        """
        return {k: max(-1, min(1, v)) if k[-4:-1] != "phi" else v for k, v in params.items()}

    def create_waveform(
        self,
        duration: float,
        params: list | np.ndarray | float | int,
        pulse_type: str,
        channel: str,
        pulse_scheme: str,
    ) -> Waveform:
        """Return a Pulser waveform of the requested shape, scaled to the channel's max amplitude.

        With ``A = max_amplitude[channel][pulse_scheme]``: ``'constant'`` has
        value ``params[0] * A``; ``'ramp'`` goes from ``params[0] * A`` to
        ``params[1] * A``; ``'blackman'`` is the area-1 Blackman shape scaled by
        ``A * params[0]``, as an interpolated waveform.

        Args:
            duration: Duration in nanoseconds.
            params: Waveform parameters (Pulser variables or numbers); a scalar
                is treated as ``[params]``.
            pulse_type: ``'constant'``, ``'ramp'`` or ``'blackman'``.
            channel: Channel name, a key of ``max_amplitude``.
            pulse_scheme: ``'r'`` (Rabi) or ``'d'`` (detuning).

        Returns:
            The waveform.

        Raises:
            ValueError: If ``pulse_type`` is not one of the three shapes.
        """
        max_amplitude = self.max_amplitude[channel][pulse_scheme]

        if isinstance(params, (float, int)):
            params = [params]

        if pulse_type == "blackman":
            p = BlackmanWaveform(duration=duration, area=1)
            samples = p._norm_samples * max_amplitude
            return InterpolatedWaveform(
                duration=duration,
                values=params[0] * samples,
            )
        if pulse_type == "ramp":

            return RampWaveform(
                duration=duration,
                start=params[0] * max_amplitude,
                stop=params[1] * max_amplitude,
            )
        if pulse_type == "constant":
            return ConstantWaveform(
                duration=duration,
                value=params[0] * max_amplitude,
            )

        raise ValueError(f"Invalid pulse type: {pulse_type}")

    def create_pulses(
        self,
        rabi_wave: Waveform,
        detuning_wave: Waveform,
        phase: float,
    ) -> Pulse:
        """Combine Rabi, detuning and phase into a single Pulse.

        Args:
            rabi_wave: Amplitude waveform.
            detuning_wave: Detuning waveform.
            phase: Phase in radians (a number or a Pulser variable).

        Returns:
            The pulse.
        """
        return Pulse(
            amplitude=rabi_wave,
            detuning=detuning_wave,
            phase=phase,
        )

    def declare_params(self) -> None:
        """Declare one sequence variable per layer parameter and store it in ``memory_map``.

        Each variable has the size given by the layer's ``param_dict``, except
        names ending in ``phiG``, which are declared as scalars.
        """
        for L in self.layer_pulses:
            param_dict = L.parameters.param_dict
            self.memory_map.update(
                {
                    k: self.sequence.declare_variable(name=k, size=v if k[-4:] != "phiG" else None)
                    for k, v in param_dict.items()
                },
            )

    def redistribute_params(
        self,
        param_vector: np.ndarray,
        param_dict: dict,
        positive: bool = False,
    ) -> dict:
        """Slice a flat parameter vector into the named values of ``param_dict``, then clip them.

        Consecutive slices of ``param_vector`` are assigned to the names of
        ``param_dict`` in order, each as long as the name's size; size-1 slices
        become Python scalars. The result goes through :meth:`cap_to_range`.

        Args:
            param_vector: Parameter values, at least ``sum(param_dict.values())``
                long along the first axis.
            param_dict: Parameter name to size, in order.
            positive: Replace each value by ``|value| + 0.5654866776461628``
                before clipping (commented in the code as the minimal value
                allowed on the QPU).

        Returns:
            Parameter name to value.
        """
        memory_map_assigned = {}
        idx_0 = 0
        idx_1 = 0
        for k, v in param_dict.items():
            idx_1 += v
            if positive:
                memory_map_assigned[k] = (
                    np.abs(param_vector[idx_0:idx_1]) + 0.5654866776461628
                )  # minimal allowed value on QPU
            else:
                memory_map_assigned[k] = param_vector[idx_0:idx_1]
            if v == 1:
                memory_map_assigned[k] = memory_map_assigned[k].item()
            idx_0 = idx_1
        return self.cap_to_range(memory_map_assigned)

    def create_circuit(self) -> None:
        """Add every layer's pulses, then a delay of ``L.delay``, to the sequence.

        A global layer (``'G'``) adds one pulse on its channel. Any other layer
        adds, for each entry ``q`` of its ``graph``, a ``target(q)`` followed by a
        pulse and a delay. Waveform amplitudes and phases are the variables of
        ``memory_map``.
        """
        for L in self.layer_pulses:
            idx = L.layer_id
            if L.channel == "G":
                rabi_wave = self.create_waveform(
                    duration=L.duration,
                    params=self.memory_map[f"{idx}_rG"],
                    pulse_type=L.pulse_types["r"],
                    channel=L.channel,
                    pulse_scheme="r",
                )
                detuning_wave = self.create_waveform(
                    duration=L.duration,
                    params=self.memory_map[f"{idx}_dG"],
                    pulse_type=L.pulse_types["d"],
                    channel=L.channel,
                    pulse_scheme="d",
                )
                phase = self.memory_map[f"{idx}_phiG"]
                pulse = self.create_pulses(
                    rabi_wave=rabi_wave,
                    detuning_wave=detuning_wave,
                    phase=phase,
                )
                self.sequence.add(
                    pulse=pulse,
                    channel=L.channel,
                )
                self.sequence.delay(
                    duration=L.delay,
                    channel=L.channel,
                )
            elif L.channel == "D":
                detuning_wave = self.create_waveform(
                    duration=L.duration,
                    params=self.memory_map[f"{idx}_dD"],
                    pulse_type=L.pulse_types["d"],
                    channel=L.channel,
                    pulse_scheme="d",
                )
                self.sequence.add_dmm_detuning(
                    waveform=detuning_wave,
                    dmm_name=L.channel,
                )
            else:
                for q in L.graph:
                    rabi_wave = self.create_waveform(
                        duration=L.duration,
                        params=self.memory_map[f"{idx}_r{q}"],
                        pulse_type=L.pulse_types["r"],
                        channel=L.channel,
                        pulse_scheme="r",
                    )
                    detuning_wave = self.create_waveform(
                        duration=L.duration,
                        params=self.memory_map[f"{idx}_d{q}"],
                        pulse_type=L.pulse_types["d"],
                        channel=L.channel,
                        pulse_scheme="d",
                    )
                    phase = self.memory_map[f"{idx}_phi{q}"]
                    pulse = self.create_pulses(
                        rabi_wave=rabi_wave,
                        detuning_wave=detuning_wave,
                        phase=phase,
                    )
                    self.sequence.target(qubits=q, channel=L.channel)
                    self.sequence.add(
                        pulse=pulse,
                        channel=L.channel,
                    )
                    self.sequence.delay(
                        duration=L.delay,
                        channel=L.channel,
                    )

    def create_memory_map(
        self,
        data: np.ndarray,
    ) -> dict:
        """Return the value of every sequence variable for one input sample.

        For each layer and parameter type, the values are
        ``feature_map(W @ data)`` when ``input_data`` is ``'data'``, or the stored
        ``W_rabi``, ``W_det`` or ``W_phase`` itself when it is ``'rand'``. They
        are then split by :meth:`redistribute_params`; Rabi values are made
        positive (``positive=True``).

        Args:
            data: Input sample, shape ``(input_dim, 1)``.

        Returns:
            Parameter name to value, for every layer.
        """
        mem_map_assigned = {}
        for L in self.layer_pulses:
            if L.input_data["r"] == "data":
                param_vector_rabi = apply_feature_map(
                    x=data,
                    W=L.W_rabi,
                    feature_map=L.feature_map["r"],
                )
            elif L.input_data["r"] == "rand":
                param_vector_rabi = L.W_rabi

            if L.input_data["d"] == "data":
                param_vector_det = apply_feature_map(
                    x=data,
                    W=L.W_det,
                    feature_map=L.feature_map["d"],
                )
            elif L.input_data["d"] == "rand":
                param_vector_det = L.W_det

            if L.input_data["p"] == "data":
                phase_param = apply_feature_map(
                    x=data,
                    W=L.W_phase,
                    feature_map=L.feature_map["p"],
                )
            elif L.input_data["p"] == "rand":
                phase_param = L.W_phase

            mem_map_rabi = self.redistribute_params(
                param_vector=param_vector_rabi,
                param_dict=L.parameters.rabi_dict,
                positive=True,
            )
            mem_map_assigned.update(mem_map_rabi)
            mem_map_det = self.redistribute_params(
                param_vector=param_vector_det,
                param_dict=L.parameters.detuning_dict,
            )
            mem_map_assigned.update(mem_map_det)
            mem_map_phase = self.redistribute_params(
                param_vector=phase_param,
                param_dict=L.parameters.phase_dict,
            )
            mem_map_assigned.update(mem_map_phase)

        return mem_map_assigned
