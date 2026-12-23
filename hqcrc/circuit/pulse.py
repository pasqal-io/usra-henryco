"""Pulse-layer configuration: parameter layout, input projections and feature maps per layer."""

from collections.abc import Callable, Iterator
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator

from hqcrc.utils.feature_maps import feature_map
from hqcrc.utils.random_matrices import random_matrices, random_phases

ParamType = Literal["r", "d", "p"]
ValueInputType = Literal["data", "rand"]
WStyleType = Literal["rand", "sparse", "rand2", "gauss", "id", "id2", "ones", "None"]
FeatureValue = Literal[
    "sin",
    "tanh",
    "cos",
    "exp",
    "expm",
    "arcsin",
    "arccos",
    "sigmoid",
    "arcsintan",
    "sigmoid_pi",
    "zero",
    "id",
    "sinhinv",
    "coshinv",
]
PulseValue = Literal["constant", "ramp", "blackman"]


class Parameters(BaseModel):
    """Parameter counts and name-to-size mappings of one pulse layer.

    Names have the form ``<layer_id>_<type><q>``, with ``<type>`` one of ``r``
    (Rabi), ``d`` (detuning), ``phi`` (phase) and ``<q>`` either ``G`` (global
    channel) or an entry of the layer's ``graph`` (e.g. ``0_r[1]``). Sizes are 2 for a ramp
    waveform and 1 otherwise; phases always have size 1.

    Attributes:
        total_params: Number of Rabi plus detuning scalar values (phases excluded).
        rabi_params: Number of Rabi scalar values (sum of ``rabi_dict`` sizes).
        detuning_params: Number of detuning scalar values.
        phase_params: Number of phase values (one per qubit target).
        param_dict: Mapping from parameter name to size for all types, phases included.
        rabi_dict: Mapping from parameter name to size for Rabi parameters only.
        detuning_dict: Mapping from parameter name to size for detuning parameters only.
        phase_dict: Mapping from parameter name to size for phase parameters only.
        rabi_det_dict: Mapping from parameter name to size for Rabi and detuning parameters.
    """

    total_params: int | None = None
    rabi_params: int | None = None
    detuning_params: int | None = None
    phase_params: int | None = None
    param_dict: dict | None = None
    rabi_dict: dict | None = None
    detuning_dict: dict | None = None
    phase_dict: dict | None = None
    rabi_det_dict: dict | None = None


class LayerPulse(BaseModel):
    """One pulse layer: channel, waveform shapes, input projections and parameter layout.

    Several fields accept a shorthand that a validator expands to a dict keyed
    by parameter type ``'r'`` (Rabi), ``'d'`` (detuning), ``'p'`` (phase): a
    single value applies to every type, a list gives ``[r, d, p]``.

    ``__init__`` seeds NumPy's global generator with ``seed``, then builds
    ``parameters`` (if absent), the projection matrices (if ``input_dim`` is
    set) and ``feature_map``.

    Attributes:
        layer_id: Identifier of the layer; prefix of its parameter names.
        channel: ``'G'`` (``rydberg_global``), ``'L'`` (``rydberg_local``) or
            ``'R'`` (``raman_local``), as declared by
            :class:`~hqcrc.circuit.composer.CircuitComposer`.
        duration: Pulse duration in nanoseconds.
        input_data: Source of each parameter type: ``'data'`` (project the input
            sample) or ``'rand'`` (use the fixed random values in ``W_*``).
            Shorthand allowed.
        input_dim: Number of columns of each projection matrix. Shorthand
            allowed (an int applies to every type). ``HQCRC`` sets it.
        graph: Qubit targets of a local channel, one entry per pulse (e.g.
            ``[[0], [1], [2]]``). Set to ``None`` for the global channel.
        W_style: Style of each projection, passed to
            :func:`~hqcrc.utils.random_matrices.random_matrices` (or, for
            ``input_data['p'] == 'rand'``, to
            :func:`~hqcrc.utils.random_matrices.random_phases`). Shorthand
            allowed; required by :meth:`create_W_matrices`.
        W_rabi: Rabi projection, shape ``(rabi_params, input_dim['r'])``.
        W_det: Detuning projection, shape ``(detuning_params, input_dim['d'])``.
        W_phase: Phase projection. A scalar given by the user is expanded to a
            vector of length ``phase_params``; otherwise a vector of random
            phases (``input_data['p'] == 'rand'``) or a matrix of shape
            ``(phase_params, input_dim['p'])`` scaled by ``spectral_radius['p'] * pi``.
        spectral_radius: Scale of each projection after normalisation.
            Shorthand allowed; required by :meth:`create_W_matrices`.
        pulse_types: Waveform per parameter type, ``'constant'``, ``'ramp'`` or
            ``'blackman'``. A single value or a list ``[r, d]`` expands to the
            keys ``'r'`` and ``'d'`` only. Validators do not run on defaults, so
            the default ``'constant'`` stays a string and :meth:`define_parameters`
            fails on it; pass ``pulse_types`` explicitly.
        feature_map: Callable per parameter type (``None`` for none), applied to
            the projected input. Built from ``feature_map_style`` in ``__init__``.
        feature_map_style: Name per parameter type, passed to
            :func:`~hqcrc.utils.feature_maps.feature_map`. Shorthand allowed.
        delay: Delay added after each pulse of the layer, in nanoseconds.
        parameters: Parameter counts and name-to-size dicts; built in
            ``__init__`` when not given.
        n_qubits: ``len(graph)`` for a local channel, 1 for the global channel.
            Set in ``__init__``.
        seed: Seed of NumPy's global generator, applied in ``__init__``.
    """

    layer_id: int | str
    channel: Literal["G", "L", "R"]
    duration: float

    input_data: ValueInputType | list[ValueInputType] | dict[ParamType, ValueInputType] | None = {
        "r": "data",
        "d": "data",
        "p": "data",
    }  # input type?
    input_dim: int | list[int] | dict[ParamType, int] | None = None
    graph: list[list[int]] | None = None
    W_style: WStyleType | list[WStyleType] | dict[ParamType, WStyleType] | None = None
    W_rabi: np.ndarray | None = None
    W_det: np.ndarray | None = None
    W_phase: np.ndarray | float | int | None = None
    spectral_radius: float | dict[ParamType, float] | list[float] | None = None
    pulse_types: PulseValue | dict[ParamType, PulseValue] | list[PulseValue] = "constant"
    feature_map: dict[ParamType, Callable] | None = None
    feature_map_style: FeatureValue | list[FeatureValue] | dict[ParamType, FeatureValue] | None = (
        None
    )
    delay: float = 16.0
    parameters: Parameters | None = None
    n_qubits: int | None = None
    seed: int = 1569

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @field_validator("input_data")
    def convert_input_data(cls, v):
        """Normalize str/list shorthand to a per-parameter-type dict."""
        if isinstance(v, str):
            return {"r": v, "d": v, "p": v}
        if isinstance(v, list):
            return {"r": v[0], "d": v[1], "p": v[2]}
        return v

    @field_validator("input_dim")
    def convert_input_dim(cls, v):
        """Normalize int/list shorthand to a per-parameter-type dict."""
        if isinstance(v, int):
            return {"r": v, "d": v, "p": v}
        if isinstance(v, list):
            return {"r": v[0], "d": v[1], "p": v[2]}
        return v

    @field_validator("pulse_types")
    def convert_pulse_types(cls, v):
        """Normalize str/list shorthand to a dict with keys ``'r'`` and ``'d'``."""
        if isinstance(v, str):
            return {"r": v, "d": v}
        if isinstance(v, list):
            return {"r": v[0], "d": v[1]}
        return v

    @field_validator("feature_map_style")
    def convert_feature_map_style(cls, v):
        """Normalize str/list shorthand to a per-parameter-type dict."""
        if isinstance(v, str):
            return {"r": v, "d": v, "p": v}
        if isinstance(v, list):
            return {"r": v[0], "d": v[1], "p": v[2]}
        return v

    @field_validator("W_style")
    def convert_W_style(cls, v):
        """Normalize str/list shorthand to a per-parameter-type dict."""
        if isinstance(v, str):
            return {"r": v, "d": v, "p": v}
        if isinstance(v, list):
            return {"r": v[0], "d": v[1], "p": v[2]}
        return v

    @field_validator("spectral_radius")
    def convert_spectral_radius(cls, v):
        """Normalize float/list shorthand to a per-parameter-type dict."""
        if isinstance(v, float):
            return {"r": v, "d": v, "p": v}
        if isinstance(v, list):
            return {"r": v[0], "d": v[1], "p": v[2]}
        return v

    def __init__(self, **data) -> None:
        """Seed NumPy, set ``n_qubits``, then build parameters, projections and feature maps.

        Args:
            **data: Field values; see the class attributes.
        """
        super().__init__(**data)
        np.random.seed(self.seed)

        if self.graph is not None and self.channel != "G":
            self.n_qubits = len(self.graph)
        elif self.graph is not None and self.channel == "G":
            self.graph = None
            self.n_qubits = 1
        else:
            self.n_qubits = 1

        if self.parameters is None:
            self.define_parameters()
        if self.input_dim is not None:
            self.create_W_matrices()
        if self.feature_map_style is not None:
            self.feature_map = {
                "r": feature_map(self.feature_map_style["r"]),
                "d": feature_map(self.feature_map_style["d"]),
                "p": feature_map(self.feature_map_style["p"]),
            }
        else:
            self.feature_map = {
                "r": None,
                "d": None,
                "p": None,
            }

    def define_parameters(self) -> None:
        """Build ``parameters`` from ``pulse_types``, ``n_qubits`` and ``graph``.

        Each entry of ``pulse_types`` contributes ``n_qubits`` parameters of
        size 2 (``'ramp'``) or 1 (otherwise); the phase contributes ``n_qubits``
        parameters of size 1. See :class:`Parameters` for the naming scheme.
        """
        total_params = 0
        rabi_params = 0
        detuning_params = 0

        param_dict = {}
        rabi_dict = {}
        detuning_dict = {}
        rabi_det_dict = {}
        for cls, pulse_type in self.pulse_types.items():
            if pulse_type == "ramp":
                n_params = 2
            else:
                n_params = 1
            total_params += n_params * self.n_qubits
            if cls == "r":
                rabi_params += n_params * self.n_qubits

                rabi_dict.update(
                    (
                        {f"{self.layer_id}_r{q}": n_params for q in self.graph}
                        if self.graph is not None
                        else {f"{self.layer_id}_rG": n_params}
                    ),
                )

            elif cls == "d":
                detuning_params += n_params * self.n_qubits
                detuning_dict.update(
                    (
                        {f"{self.layer_id}_d{q}": n_params for q in self.graph}
                        if self.graph is not None
                        else {f"{self.layer_id}_dG": n_params}
                    ),
                )
            param_dict.update(
                (
                    {f"{self.layer_id}_{cls}{q}": n_params for q in self.graph}
                    if self.graph is not None
                    else {f"{self.layer_id}_{cls}G": n_params}
                ),
            )
            rabi_det_dict.update(
                (
                    {f"{self.layer_id}_{cls}{q}": n_params for q in self.graph}
                    if self.graph is not None
                    else {f"{self.layer_id}_{cls}G": n_params}
                ),
            )

        phase_params = self.n_qubits
        phase_dict = (
            {f"{self.layer_id}_phi{q}": 1 for q in self.graph if self.graph}
            if self.graph is not None
            else {f"{self.layer_id}_phiG": 1}
        )
        param_dict.update(phase_dict)
        self.parameters = Parameters(
            total_params=total_params,
            rabi_params=rabi_params,
            detuning_params=detuning_params,
            param_dict=param_dict,
            rabi_dict=rabi_dict,
            detuning_dict=detuning_dict,
            phase_params=phase_params,
            phase_dict=phase_dict,
            rabi_det_dict=rabi_det_dict,
        )

    def create_W_matrices(self) -> None:
        """Build ``W_rabi``, ``W_det`` and ``W_phase`` from ``W_style`` and ``spectral_radius``.

        Draws from NumPy's global generator (not reseeded here). ``W_phase``:
        a scalar is expanded to a vector of length ``phase_params``; else, with
        ``input_data['p'] == 'rand'``, it is ``random_phases(W_style['p'])``;
        else a projection matrix scaled by ``spectral_radius['p'] * pi``.
        """
        rabi_params = self.parameters.rabi_params
        detuning_params = self.parameters.detuning_params
        phase_params = self.parameters.phase_params

        self.W_rabi = random_matrices(
            style=self.W_style["r"],
            output_dim=rabi_params,
            input_dim=self.input_dim["r"],
            spectral_radius=self.spectral_radius["r"],
        )
        self.W_det = random_matrices(
            style=self.W_style["d"],
            output_dim=detuning_params,
            input_dim=self.input_dim["d"],
            spectral_radius=self.spectral_radius["d"],
        )

        if isinstance(self.W_phase, (float, int)):
            self.W_phase = np.array([self.W_phase] * phase_params)
        elif self.input_data["p"] == "rand":
            self.W_phase = random_phases(
                style=self.W_style["p"],
                output_dim=phase_params,
            )
        else:

            self.W_phase = random_matrices(
                style=self.W_style["p"],
                output_dim=phase_params,
                input_dim=self.input_dim["p"],
                spectral_radius=self.spectral_radius["p"] * np.pi,
            )


class LayerPulseCollection(BaseModel):
    """Ordered container for LayerPulse layers.

    Layers are stored in insertion order and can be accessed by ``layer_id`` or
    by integer position. Each ``layer_id`` must be unique within the collection.

    Attributes:
        layers: Ordered list of ``LayerPulse`` instances.

    Example:
        Create a collection::

            collection = LayerPulseCollection(layers=[layer0, layer1])

        Access by position::

            collection[0]
            collection[1]

        Access by layer_id::

            collection["enc"]
            collection.get(0)

        Iterate in order::

            for layer in collection:
                pass
    """

    layers: list[LayerPulse] = Field(default_factory=list)
    _index: dict[int | str, int] = PrivateAttr(default_factory=dict)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def __init__(self, layers: list[LayerPulse] | None = None, **data) -> None:
        """Index the ``layers`` field, then append the ``layers`` argument.

        Args:
            layers: Layers to append, in order.
            **data: Other field values, forwarded to ``BaseModel``.

        Raises:
            ValueError: If two appended layers share a ``layer_id``.
        """
        super().__init__(**data)
        for i, layer in enumerate(self.layers):
            self._index[layer.layer_id] = i
        if layers:
            for layer in layers:
                self.add(layer)

    def add(self, layer: LayerPulse) -> None:
        """Append a layer to the collection.

        Args:
            layer: The ``LayerPulse`` instance to append.

        Raises:
            ValueError: If a layer with the same ``layer_id`` already exists.
        """
        if layer.layer_id in self._index:
            raise ValueError(f"Duplicate layer_id: {layer.layer_id}")
        self._index[layer.layer_id] = len(self.layers)
        self.layers.append(layer)

    def get(self, layer_id: int | str) -> LayerPulse:
        """Return the layer with the given ``layer_id``.

        Args:
            layer_id: The identifier of the layer to retrieve.

        Returns:
            The ``LayerPulse`` instance whose ``layer_id`` matches the argument.

        Raises:
            KeyError: If no layer has this ``layer_id``.
        """
        return self.layers[self._index[layer_id]]

    def __getitem__(self, key: int | str) -> LayerPulse:
        """Access a layer by ``layer_id`` or, for an int that is not a ``layer_id``, by position.

        Args:
            key: A ``layer_id``, or an integer position in insertion order.

        Returns:
            The matching ``LayerPulse`` instance.
        """
        if isinstance(key, int) and key not in self._index:
            return self.layers[key]
        return self.get(key)

    def __contains__(self, layer_id: int | str) -> bool:
        return layer_id in self._index

    def __iter__(self) -> Iterator[LayerPulse]:
        return iter(self.layers)

    def __len__(self) -> int:
        return len(self.layers)
