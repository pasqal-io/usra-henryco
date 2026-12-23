"""Measurement protocols (Pauli observables over qubit groups) and their ordered collection."""

from collections.abc import Callable
from typing import Literal

import numpy as np
import qutip as qt
import torch
from pydantic import BaseModel, ConfigDict, Field, field_validator

from hqcrc.measurement.graph import chain_graph, fully_connected, ring_graph
from hqcrc.utils.feature_maps import feature_map

X = qt.sigmax()
Y = qt.sigmay()
Z = qt.sigmaz()
Id = qt.identity(2)

Xt = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128)
Yt = torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex128)
Zt = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128)

graphValues = Literal[
    "ring",
    "chain",
    "chain3",
    "fully_connected",
    "fully_connected3",
]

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


class MeasurementProtocol(BaseModel):
    """A set of Pauli-product observables, one per edge of a qubit graph.

    Each edge is a list of qubit indices; its observable is the product of the
    ``measurement_basis`` Pauli on those qubits. The protocol turns a quantum
    state (exact expectation values) or a shot count dict (sampled estimates)
    into one feature per edge, and :meth:`project` optionally mixes them.

    Attributes:
        graph: Edges. A list of ints becomes one single-qubit edge per int; a
            list of lists is used as is; a name (``'ring'``, ``'chain'``,
            ``'chain3'``, ``'fully_connected'``, ``'fully_connected3'``) is
            expanded in ``__init__`` over qubits ``0 .. measurement_qubits - 1``
            with the functions of :mod:`hqcrc.measurement.graph`.
        n_qubits: Number of qubits of the state being measured.
        measurement_qubits: Number of qubits a named graph spans. ``0`` (the
            default) is replaced by ``n_qubits``.
        size: Number of features the protocol emits after :meth:`project`. Set
            in ``__init__`` to ``len(graph)``, or to ``measurement.shape[0]``
            when ``measurement`` is given.
        measurement: Optional mixing matrix, shape ``(size, len(graph))``,
            applied by :meth:`project`. A list is converted to an array.
        measurement_basis: Pauli basis of the observables (``'Z'`` by default).
            Used only by :meth:`create_observable`; sampled estimates always
            assume the computational basis.
        observables: Set by :meth:`create_observable`: a list of ``qt.Qobj``,
            one per edge, for the QuTiP backend, or a single local operator
            tensor of rank ``2k`` (``k = len(graph[0])``) for the others.
        feature_map: Callable applied to exact expectation values in
            :meth:`exp_value`. Overwritten from ``feature_map_style`` when that
            is set.
        feature_map_style: Name passed to
            :func:`hqcrc.utils.feature_maps.feature_map`. ``'id'`` resolves to
            the identity function.
        backend: Stored but not read by the library; :meth:`create_observable`
            takes the backend as an argument.
    """

    graph: list[int] | list[list[int]] | graphValues
    n_qubits: int
    measurement_qubits: int = Field(default=0)
    size: int = Field(default=0)
    measurement: np.ndarray | list | None = None
    measurement_basis: Literal["Z", "X", "Y"] = "Z"
    observables: list[qt.Qobj | torch.Tensor] = Field(default_factory=list)
    feature_map: Callable | None = None
    feature_map_style: FeatureValue | None = None
    backend: str = "qutip"

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @field_validator("measurement")
    def convert_measurement(cls, v):
        """Convert a list ``measurement`` to a NumPy array."""
        if isinstance(v, list):
            return np.array(v)
        return v

    @field_validator("graph")
    def convert_graph(cls, v):
        """Turn a flat list of qubit indices into single-qubit edges ``[[q], ...]``."""
        if isinstance(v[0], int):
            return [[g] for g in v]
        return v

    def __init__(self, **data) -> None:
        """Validate the fields, expand a named graph and set ``size``.

        Args:
            **data: Field values; see the class attributes.

        Raises:
            ValueError: If ``measurement`` is not 2-D with ``len(graph)`` columns.
        """
        super().__init__(**data)
        if self.measurement_qubits == 0:
            self.measurement_qubits = self.n_qubits

        if self.graph == "ring":
            self.graph = ring_graph(NQ=self.measurement_qubits)
        elif self.graph == "chain":
            self.graph = chain_graph(
                NQ=self.measurement_qubits,
                degree=2,
            )
        elif self.graph == "chain3":
            self.graph = chain_graph(
                NQ=self.measurement_qubits,
                degree=3,
            )
        elif self.graph == "fully_connected":
            self.graph = fully_connected(
                NQ=self.measurement_qubits,
                degree=2,
            )
        elif self.graph == "fully_connected3":
            self.graph = fully_connected(
                NQ=self.measurement_qubits,
                degree=3,
            )

        if self.feature_map_style is not None:
            self.feature_map = feature_map(self.feature_map_style)

        self.size = len(self.graph)

        if self.measurement is not None:
            if self.measurement.ndim != 2 or self.measurement.shape[1] != len(self.graph):
                raise ValueError(
                    f"measurement must have shape (out_dim, {len(self.graph)}), "
                    f"got {self.measurement.shape}",
                )
            self.size = self.measurement.shape[0]

    def exp_value_sampled(
        self,
        count_dict: dict[str, int],
    ) -> np.ndarray:
        """Estimate each edge's Z-parity from shot counts.

        For every edge, each bitstring contributes ``(-1)^(number of '1' bits on
        the edge's qubits)`` weighted by its count, and the sum is divided by the
        total number of shots. ``measurement_basis``, ``feature_map`` and
        ``measurement`` are not applied.

        Args:
            count_dict: Bitstring to count; character ``q`` of a bitstring is
                the outcome of qubit ``q``.

        Returns:
            Estimates, shape ``(len(graph), 1)``.
        """
        total_obs = sum(count_dict.values())
        outcomes = []
        for edge in self.graph:
            expectation = 0
            for key, value in count_dict.items():
                coef = 1
                for node in edge:
                    if key[node] == "1":
                        coef *= -1
                expectation += coef * value
            expectation /= total_obs
            outcomes.append(expectation)

        return np.array(outcomes).reshape((-1, 1))

    def exp_value(
        self,
        psi: qt.Qobj | torch.Tensor,
    ) -> np.ndarray:
        """Return the exact expectation value of every edge observable, after the feature map.

        A ``qt.Qobj`` state is evaluated with ``qt.expect`` against the list in
        ``observables``. Any other state is taken as a torch state tensor and
        evaluated edge by edge with :meth:`expval_local` (real part kept).
        ``measurement`` is not applied; see :meth:`project`.

        Args:
            psi: State, a QuTiP ket or density matrix, or a torch tensor of shape
                ``(2,) * n_qubits``. :meth:`create_observable` must have run
                for the matching backend.

        Returns:
            Feature values, shape ``(len(graph), 1)``.
        """
        if type(psi) is qt.Qobj:
            ev = np.array([qt.expect(ob, psi) for ob in self.observables]).reshape(-1, 1)
            return self.apply_feature_map(ev)
        ev = torch.stack([self.expval_local(psi, edge).real for edge in self.graph])
        if ev.device == "cuda":
            return self.apply_feature_map(ev.cpu().numpy().reshape((-1, 1)))
        return self.apply_feature_map(ev.numpy().reshape((-1, 1)))

    def expval_local(
        self,
        psi: torch.Tensor,
        edge: list[int],
    ) -> torch.Tensor:
        """Return ``<psi|O|psi>`` for the local operator ``observables`` acting on ``edge``.

        Args:
            psi: State tensor, shape ``(2,) * n_qubits``.
            edge: Indices of the ``k`` qubits the operator acts on; ``observables``
                must be a rank-``2k`` tensor (output legs first).

        Returns:
            The complex expectation value, a 0-dimensional tensor.
        """
        k = len(edge)

        # einsum: contract op's 'input' legs with psi, leave 'output' legs
        psi_letters = [chr(97 + i) for i in range(self.n_qubits)]  # a,b,c,...
        out_letters = [chr(65 + i) for i in range(k)]  # A,B,... for new outputs
        op_in = [psi_letters[s] for s in edge]
        op_legs = out_letters + op_in  # op = (out..., in...)
        new_psi = psi_letters.copy()
        for j, s in enumerate(edge):
            new_psi[s] = out_letters[j]
        Opsi = torch.einsum(
            f"{''.join(op_legs)},{''.join(psi_letters)}->{''.join(new_psi)}",
            self.observables,
            psi,
        )
        return torch.vdot(psi.reshape(-1), Opsi.reshape(-1))  # <psi|O|psi>

    def project(self, features: np.ndarray) -> np.ndarray:
        """Left-multiply a feature vector by the optional ``measurement`` matrix.

        With ``measurement = None`` (the default) the features pass through
        unchanged. Otherwise the protocol emits ``measurement @ features``, a
        linear mixture of its own observables of length ``measurement.shape[0]``
        (which is what ``size`` reports).

        Args:
            features: Feature vector, shape ``(len(graph), 1)``.

        Returns:
            Projected features, shape ``(size, 1)``.
        """
        if self.measurement is None:
            return features
        return self.measurement @ features

    def apply_feature_map(
        self,
        x: np.ndarray,
    ) -> np.ndarray:
        """Return ``feature_map(x)``, or ``x`` unchanged when there is no feature map."""
        if self.feature_map is None:
            return x
        return self.feature_map(x)

    def make_local_op(
        self,
        pauli_strings: list[torch.Tensor],
        dtype: torch.dtype = torch.complex128,
    ) -> torch.Tensor:
        """Return the Kronecker product of single-qubit operators as a rank-``2k`` tensor.

        Args:
            pauli_strings: ``k`` single-qubit operators, each of shape ``(2, 2)``.
            dtype: Data type of the result.

        Returns:
            Tensor of shape ``(2,) * (2 * k)``, output legs first.
        """
        op = pauli_strings[0]
        for p in pauli_strings[1:]:
            op = torch.kron(op, p)
        k = len(pauli_strings)
        return op.reshape([2] * (2 * k)).to(dtype)

    def expand_obsrevable(
        self,
        observable: qt.Qobj,
        edge: list[int] | int,
    ) -> qt.Qobj:
        """Place ``observable`` on each qubit of ``edge`` and the identity elsewhere.

        Args:
            observable: Single-qubit operator.
            edge: One qubit index or a list of them.

        Returns:
            The tensor product over ``n_qubits`` qubits.
        """
        obs = [Id] * self.n_qubits
        if isinstance(edge, int):
            obs[edge] = observable
            return qt.tensor(obs)

        for node in edge:
            obs[node] = observable
        return qt.tensor(obs)

    def create_observable(
        self,
        backend: str,
    ) -> None:
        """Build ``observables`` in ``measurement_basis`` for the given backend.

        With ``backend == "qutip"``, ``observables`` becomes a list of
        ``qt.Qobj``, one per edge. With any other backend it becomes a single
        local operator tensor for ``len(graph[0])`` qubits (so all edges must
        have the same size), applied edge by edge in :meth:`expval_local`.

        Args:
            backend: Execution backend name, as in ``Hyperparameters.backend``.
        """
        if backend == "qutip":
            if self.measurement_basis == "X":
                self.observables = [self.expand_obsrevable(X, edge) for edge in self.graph]
            elif self.measurement_basis == "Y":
                self.observables = [self.expand_obsrevable(Y, edge) for edge in self.graph]
            elif self.measurement_basis == "Z":
                self.observables = [self.expand_obsrevable(Z, edge) for edge in self.graph]
        else:
            if self.measurement_basis == "X":
                self.observables = self.make_local_op([Xt] * len(self.graph[0]))
            elif self.measurement_basis == "Y":
                self.observables = self.make_local_op([Yt] * len(self.graph[0]))
            elif self.measurement_basis == "Z":
                self.observables = self.make_local_op([Zt] * len(self.graph[0]))


class MeasurementProtocolCollection(BaseModel):
    """Container of MeasurementProtocol instances keyed by distinct integer order numbers.

    Iteration and :meth:`order_keys` go in ascending order number. ``split``
    optionally partitions the order numbers into groups that are read out
    separately.

    Examples:
        Create a collection from a list (auto-assigned order 0, 1, 2, ...):

        >>> collection = MeasurementProtocolCollection(protocols=[p0, p1, p2])

        Create a collection with explicit order numbers:

        >>> collection = MeasurementProtocolCollection(
        ...     protocols=[(0, p0), (2, p1), (5, p2)]
        ... )

        Access by order number:

        >>> collection[0]
        >>> collection[2]

        Iterate in ascending order:

        >>> for protocol in collection:
        ...     ...

    Attributes:
        protocols: Mapping from integer order number to MeasurementProtocol.
        split: ``"all"`` (one group holding every protocol) or a partition of
            the order numbers into groups, e.g. ``[[0, 1], [2]]``.
    """

    protocols: dict[int, MeasurementProtocol] = Field(default_factory=dict)
    split: Literal["all"] | list[list[int]] = "all"

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def __init__(
        self,
        protocols: list[MeasurementProtocol] | list[tuple[int, MeasurementProtocol]] | None = None,
        **data,
    ) -> None:
        """Build the collection and check that ``split`` partitions the order numbers.

        Args:
            protocols: Protocols, either bare (order ``max(existing) + 1``, or 0
                for the first) or as ``(order, protocol)`` tuples.
            **data: Other field values, e.g. ``split``.

        Raises:
            ValueError: If an order number repeats, or ``split`` is not a strict
                partition of the order numbers.
        """
        super().__init__(**data)
        if protocols:
            for item in protocols:
                if isinstance(item, tuple):
                    order, protocol = item
                else:
                    order = max(self.protocols.keys()) + 1 if self.protocols else 0
                    protocol = item
                if order in self.protocols:
                    raise ValueError(f"Duplicate order number: {order}")
                self.protocols[order] = protocol
        self._validate_split()

    def _validate_split(self) -> None:
        """Verifies `split` is a strict partition of the current protocol keys."""
        if self.split == "all":
            return

        flat = [key for group in self.split for key in group]
        seen = set()
        duplicates = set()
        for key in flat:
            (duplicates if key in seen else seen).add(key)

        expected = set(self.protocols.keys())
        missing = expected - seen
        unknown = seen - expected

        if duplicates or missing or unknown:
            raise ValueError(
                f"split must be a strict partition of protocol keys {sorted(expected)}: "
                f"duplicates={sorted(duplicates)}, missing={sorted(missing)}, "
                f"unknown={sorted(unknown)}",
            )

    def add(
        self,
        protocol: MeasurementProtocol,
        order: int | None = None,
        group: int | None = None,
    ) -> None:
        """Add a protocol to the collection.

        Args:
            protocol: The MeasurementProtocol to add.
            order: Explicit order number. If omitted, uses ``max(existing) + 1``
                (or 0 for the first entry).
            group: Which group in `split` to extend with the new order number.
                Required when `split != "all"`; must not be passed otherwise.
                Passing `group == n_groups` creates a new group.

        Raises:
            ValueError: If the order number is already occupied, if `group` is
                missing/invalid/out of range, or `split == "all"` and `group`
                is given.
        """
        if order is None:
            order = max(self.protocols.keys()) + 1 if self.protocols else 0

        if order in self.protocols:
            raise ValueError(f"Duplicate order number: {order}")

        if self.split == "all":
            if group is not None:
                raise ValueError("group is only meaningful when split != 'all'")
        else:
            if group is None:
                raise ValueError("group is required when split != 'all'")
            if not (0 <= group <= self.n_groups):
                raise ValueError(f"group index {group} out of range (0..{self.n_groups})")
            if group == self.n_groups:
                self.split.append([order])
            else:
                self.split[group].append(order)

        self.protocols[order] = protocol

    @property
    def n_groups(self) -> int:
        """Number of parallel groups defined by `split`."""
        return 1 if self.split == "all" else len(self.split)

    def group(self, index: int) -> "MeasurementProtocolCollection":
        """Return the sub-collection for the group at `index`.

        With ``split == "all"`` the only group is 0 and the collection itself
        is returned. Otherwise a new collection (with ``split="all"``) holds
        the same MeasurementProtocol instances (no deep copies) under their
        original order numbers.

        Args:
            index: Group position in ``split``.

        Returns:
            The group's collection.

        Raises:
            ValueError: If ``index`` is out of range.
        """
        if self.split == "all":
            if index != 0:
                raise ValueError(f"group index {index} out of range (0..0)")
            return self

        if not (0 <= index < self.n_groups):
            raise ValueError(f"group index {index} out of range (0..{self.n_groups - 1})")

        keys = self.split[index]
        return MeasurementProtocolCollection(
            protocols=[(key, self.protocols[key]) for key in keys],
        )

    @property
    def groups(self) -> dict[int, "MeasurementProtocolCollection"]:
        """All groups defined by `split`, keyed by their position."""
        return {i: self.group(i) for i in range(self.n_groups)}

    def get(self, order: int) -> MeasurementProtocol:
        """Return the protocol at the given order number; raise ``KeyError`` if absent."""
        return self.protocols[order]

    def __getitem__(self, order: int) -> MeasurementProtocol:
        return self.protocols[order]

    def __contains__(self, order: int) -> bool:
        return order in self.protocols

    def __len__(self) -> int:
        return len(self.protocols)

    def __iter__(self):
        """Iterate over protocols in ascending order-number order."""
        for key in sorted(self.protocols.keys()):
            yield self.protocols[key]

    def order_keys(self) -> list[int]:
        """Return all order numbers in ascending order."""
        return sorted(self.protocols.keys())

    def create_observables(self, backend: str) -> None:
        """Call :meth:`MeasurementProtocol.create_observable` on every protocol.

        Args:
            backend: Execution backend name, as in ``Hyperparameters.backend``.
        """
        for protocol in self.protocols.values():
            protocol.create_observable(backend)
