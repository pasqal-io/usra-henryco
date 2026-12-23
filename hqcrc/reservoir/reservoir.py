"""Reservoir layers (a weight matrix plus a feature map) and their keyed collection."""

from collections.abc import Callable, Iterator
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from hqcrc.utils.feature_maps import feature_map
from hqcrc.utils.random_matrices import random_matrices

FeatureValue = Literal[
    "sin",
    "tanh",
    "cos",
    "exp",
    "expm",
    "log",
    "arcsin",
    "arccos",
    "lin",
    "sigmoid",
    "arcsintan",
    "sigmoid_pi",
    "sin_pi",
    "log_2",
    "zero",
    "id",
    "sinhinv",
    "coshinv",
    "gauss",
    "logit",
    "tanhlogit",
    "tanhlogit2",
    "power_stretch",
    "lin_stretch",
    "unit",
    "square",
    "cube",
]


class Reservoir(BaseModel):
    """A single reservoir layer: an optional weight matrix and an optional feature map.

    The layer maps a column vector ``v`` to ``feature_map(W @ v)``; a missing
    ``W`` or ``feature_map`` is skipped (see
    :func:`hqcrc.reservoir.dynamics.apply_feature_map`).

    Attributes:
        reservoir_type: Role of the layer in the echo-state update. One of
            ``'res'`` (recurrent), ``'res2'`` (recurrent, fed with input plus
            memory), ``'meas'`` (projects the measurement vector), ``'input'``
            (projects the input data), ``'r_out'`` (projects the reservoir state
            into the readout), ``'x_out'`` (projects the input into the
            readout), ``'r_temp'`` (applied to the candidate update) and
            ``'r_mem'`` (applied to the previous state in the memory term).
        W: Weight matrix, shape ``(output_dim, input_dim)``. Overwritten by
            :meth:`create_W_matrices`, which ``HQCRC`` calls whenever
            ``W_style`` is not ``None``. ``None`` means no projection.
        W_style: Style passed to :func:`hqcrc.utils.random_matrices.random_matrices`
            to build ``W``. ``None`` leaves ``W`` unset (pass-through). The
            string ``'None'`` is accepted here but rejected by
            ``random_matrices``.
        output_dim: Number of rows of ``W``. ``HQCRC`` sets it.
        input_dim: Number of columns of ``W``. ``HQCRC`` sets it.
        feature_map: Callable applied to the projected array. Resolved from
            ``feature_map_style`` in ``__init__`` when not supplied.
        feature_map_style: Name passed to :func:`hqcrc.utils.feature_maps.feature_map`
            (one of the ``FeatureValue`` names). ``'id'`` sets ``feature_map``
            to ``None``, even if one was supplied.
        spectral_radius: Factor that multiplies ``W`` after the style's own
            normalisation (largest singular value 1 for ``'rand'``,
            ``'sparse'`` and ``'gauss'``).
    """

    reservoir_type: Literal["res", "res2", "meas", "input", "r_out", "x_out", "r_temp", "r_mem"]

    W: np.ndarray | None = None
    W_style: Literal["rand", "sparse", "rand2", "gauss", "id", "id2", "ones", "None"] | None = None
    output_dim: int | None = None
    input_dim: int | None = None
    feature_map: Callable | None = None
    feature_map_style: FeatureValue | None = None
    spectral_radius: float = 1.0

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def __init__(self, **data) -> None:
        """Initialise the reservoir and resolve the feature map callable.

        After the Pydantic model is constructed, ``feature_map`` is looked up
        from ``feature_map_style`` when not supplied directly. The style
        ``'id'`` sets ``feature_map`` to ``None`` (no transformation).

        Args:
            **data: Field values; see the class attributes.
        """
        super().__init__(**data)

        if self.feature_map is None and self.feature_map_style is not None:
            self.feature_map = feature_map(self.feature_map_style)
        if self.feature_map_style == "id":
            self.feature_map = None

    def create_W_matrices(
        self,
        density: float = 0.001,
    ) -> None:
        """Build and store the weight matrix ``W`` using the configured style.

        Delegates to :func:`hqcrc.utils.random_matrices.random_matrices` with
        ``W_style``, ``output_dim``, ``input_dim`` and ``spectral_radius``, and
        stores the result in ``self.W``. Draws from NumPy's global generator.

        Args:
            density: Fraction of non-zero entries, used only when
                ``W_style='sparse'``.
        """
        self.W = random_matrices(
            style=self.W_style,
            output_dim=self.output_dim,
            input_dim=self.input_dim,
            spectral_radius=self.spectral_radius,
            density=density,
        )


class ReservoirCollection(BaseModel):
    """Container of reservoirs stored under unique string keys.

    By default a reservoir is stored under its ``reservoir_type``; :meth:`add`
    accepts an explicit key (``HQCRC`` stores per-group measurement reservoirs
    as ``"meas0"``, ``"meas1"``, ...). Keys are unique.

    Examples:
        Create a collection:

        >>> collection = ReservoirCollection(
        ...     reservoirs=[res, meas]
        ... )

        Access by type:

        >>> collection["res"]
        >>> collection["meas"]

        Access via convenience properties:

        >>> collection.res
        >>> collection.meas

    Attributes:
        reservoirs: Mapping from key to reservoir.
    """

    reservoirs: dict[str, Reservoir] = Field(default_factory=dict)

    def __init__(self, reservoirs: list[Reservoir] | None = None, **data) -> None:
        """Build the collection and add ``reservoirs`` under their types.

        Args:
            reservoirs: Reservoirs to add, each under its ``reservoir_type``.
            **data: Other field values, forwarded to ``BaseModel``.

        Raises:
            ValueError: If two reservoirs share a ``reservoir_type``.
        """
        super().__init__(**data)

        if reservoirs:
            for reservoir in reservoirs:
                self.add(reservoir)

    def add(self, reservoir: Reservoir, key: str | None = None) -> None:
        """Add a reservoir to the collection.

        Args:
            reservoir: Reservoir to add.
            key: Dict key to store the reservoir under. Defaults to
                ``reservoir.reservoir_type``. Use an explicit key (e.g.
                ``"meas0"``, ``"meas1"``) to store multiple reservoirs that
                share the same ``reservoir_type``.

        Raises:
            ValueError: If a reservoir is already stored under this key.
        """
        key = key if key is not None else reservoir.reservoir_type

        if key in self.reservoirs:
            raise ValueError(f"Duplicate reservoir key: {key}")

        self.reservoirs[key] = reservoir

    def get(self, reservoir_type: str) -> Reservoir:
        """Return the reservoir stored under ``reservoir_type``; raise ``KeyError`` if absent."""
        return self.reservoirs[reservoir_type]

    def pop(self, key: str) -> Reservoir:
        """Remove and return the reservoir stored under ``key``; raise ``KeyError`` if absent."""
        return self.reservoirs.pop(key)

    def __getitem__(self, reservoir_type: str) -> Reservoir:
        return self.reservoirs[reservoir_type]

    def __contains__(self, reservoir_type: str) -> bool:
        return reservoir_type in self.reservoirs

    def __iter__(self) -> Iterator[Reservoir]:
        return iter(self.reservoirs.values())

    @property
    def res(self) -> Reservoir:
        """Recurrent reservoir."""
        return self["res"]

    @property
    def res2(self) -> Reservoir:
        """Recurrent reservoir fed with the input term plus the memory term."""
        return self["res2"]

    @property
    def meas(self) -> Reservoir:
        """Measurement reservoir (key ``"meas"``)."""
        return self["meas"]

    @property
    def input_(self) -> Reservoir:
        """Input encoding reservoir (key ``"input"``)."""
        return self["input"]

    @property
    def r_out(self) -> Reservoir:
        """Reservoir readout."""
        return self["r_out"]

    @property
    def x_out(self) -> Reservoir:
        """Input readout."""
        return self["x_out"]

    @property
    def r_temp(self) -> Reservoir:
        """Reservoir applied to the candidate update before leaking."""
        return self["r_temp"]

    @property
    def r_mem(self) -> Reservoir:
        """Reservoir applied to the previous state in the memory term."""
        return self["r_mem"]

    def fill_defaults(self) -> None:
        """Add a pass-through :class:`Reservoir` for each missing non-recurrent type.

        The types considered are ``meas``, ``input``, ``r_out``, ``x_out``,
        ``r_temp`` and ``r_mem``; ``res`` and ``res2`` are never added. Missing
        ones are created with the field defaults (``W_style=None``, no feature
        map), so they pass their input through unchanged.
        """
        all_types: list[str] = ["meas", "input", "r_out", "x_out", "r_temp", "r_mem"]
        for reservoir_type in all_types:
            if reservoir_type not in self.reservoirs:
                self.add(Reservoir(reservoir_type=reservoir_type))
