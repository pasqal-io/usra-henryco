"""Unit tests for hqcrc.measurement.protocol.

Tests cover MeasurementProtocol initialisation, graph-string resolution,
expectation values from shot counts (exp_value_sampled) and from exact states
(exp_value on a QuTiP Qobj or a torch state tensor), observable expansion, and
observable creation across all three Pauli bases on the 'qutip' and 'sv' backends.
"""

import numpy as np
import pytest
import qutip as qt
import torch

from hqcrc.measurement.graph import chain_graph, fully_connected, ring_graph
from hqcrc.measurement.protocol import MeasurementProtocol, MeasurementProtocolCollection

X = qt.sigmax()
Y = qt.sigmay()
Z = qt.sigmaz()
Id = qt.identity(2)


def _qobj(bits: str) -> qt.Qobj:
    """Builds the computational-basis ket |bits> as a QuTiP state with per-qubit dims."""
    return qt.tensor([qt.basis(2, int(b)) for b in bits])


def _state_tensor(bits: str) -> torch.Tensor:
    """Builds |bits> as the (2,)*n complex tensor that StateVectorBackend.run returns."""
    psi = torch.zeros((2,) * len(bits), dtype=torch.complex128)
    psi[tuple(int(b) for b in bits)] = 1.0
    return psi


class TestMeasurementProtocolInit:
    """Tests for MeasurementProtocol.__init__ configuration logic.

    Covers graph-string resolution, measurement_qubits defaulting,
    custom graph formats, and feature_map_style wiring.
    """

    def test_measurement_qubits_defaults_to_n_qubits(self):
        """Verifies measurement_qubits is set to n_qubits when not provided."""
        mp = MeasurementProtocol(graph="chain", n_qubits=4)
        assert mp.measurement_qubits == 4

    def test_measurement_qubits_explicit_overrides_default(self):
        """Verifies an explicit measurement_qubits value is preserved."""
        mp = MeasurementProtocol(graph="chain", n_qubits=4, measurement_qubits=3)
        assert mp.measurement_qubits == 3

    def test_graph_string_ring_resolves_to_ring_graph(self):
        """Verifies the 'ring' string resolves to the ring_graph edge list."""
        mp = MeasurementProtocol(graph="ring", n_qubits=4)
        assert mp.graph == ring_graph(4)

    def test_graph_string_chain_resolves_to_chain_graph(self):
        """Verifies the 'chain' string resolves to a degree-2 chain_graph."""
        mp = MeasurementProtocol(graph="chain", n_qubits=4)
        assert mp.graph == chain_graph(4, degree=2)

    def test_graph_string_chain3_resolves_to_degree3_chain(self):
        """Verifies the 'chain3' string resolves to a degree-3 chain_graph."""
        mp = MeasurementProtocol(graph="chain3", n_qubits=4)
        assert mp.graph == chain_graph(4, degree=3)

    def test_graph_string_fully_connected_resolves(self):
        """Verifies 'fully_connected' resolves to a degree-2 fully_connected graph."""
        mp = MeasurementProtocol(graph="fully_connected", n_qubits=4)
        assert mp.graph == fully_connected(4, degree=2)

    def test_graph_string_fully_connected3_resolves(self):
        """Verifies 'fully_connected3' resolves to a degree-3 fully_connected graph."""
        mp = MeasurementProtocol(graph="fully_connected3", n_qubits=4)
        assert mp.graph == fully_connected(4, degree=3)

    def test_graph_string_uses_measurement_qubits_not_n_qubits(self):
        """Verifies graph resolution uses measurement_qubits, not n_qubits."""
        mp = MeasurementProtocol(graph="chain", n_qubits=5, measurement_qubits=3)
        assert mp.graph == chain_graph(3, degree=2)

    def test_graph_list_of_ints_wrapped_as_singletons(self):
        """Verifies a flat list of ints is wrapped into singleton sublists."""
        mp = MeasurementProtocol(graph=[0, 1, 2], n_qubits=3)
        assert mp.graph == [[0], [1], [2]]

    def test_graph_list_of_lists_passed_through_unchanged(self):
        """Verifies a list-of-lists graph is used as-is without modification."""
        custom = [[0, 1], [1, 2]]
        mp = MeasurementProtocol(graph=custom, n_qubits=3)
        assert mp.graph == custom

    def test_feature_map_style_sets_callable(self):
        """Verifies that feature_map_style wires up the corresponding callable."""
        mp = MeasurementProtocol(
            graph="chain",
            n_qubits=3,
            feature_map_style="tanh",
        )
        assert callable(mp.feature_map)
        assert np.isclose(mp.feature_map(0.5), np.tanh(0.5))

    def test_measurement_list_converted_to_ndarray(self):
        """Verifies that a list passed as measurement is converted to an ndarray."""
        mp = MeasurementProtocol(graph=[[0]], n_qubits=1, measurement=[[1.0], [0.0]])
        assert isinstance(mp.measurement, np.ndarray)

    def test_measurement_matrix_sets_size(self):
        """A measurement matrix replaces the raw observables, so size is its row count."""
        mp = MeasurementProtocol(graph=[[0], [1]], n_qubits=2, measurement=np.ones((5, 2)))
        assert mp.size == 5
        assert mp.project(np.array([[1.0], [2.0]])).shape == (5, 1)

    def test_measurement_matrix_shape_must_match_graph(self):
        """A measurement matrix whose columns do not match the graph is rejected."""
        with pytest.raises(ValueError):
            MeasurementProtocol(graph=[[0], [1]], n_qubits=2, measurement=np.ones((5, 3)))


class TestExpValueSampled:
    """Tests for MeasurementProtocol.exp_value_sampled.

    exp_value_sampled computes Z-basis expectation values from a shot count dict,
    returning a column vector with one entry per graph edge. Bit "0" of a key is
    the Rydberg state (<Z> = +1) and bit "1" the ground state (<Z> = -1).
    """

    def test_all_zeros_gives_plus_one(self):
        """Verifies that all |0⟩ shots produce expectation value +1."""
        mp = MeasurementProtocol(graph=[[0]], n_qubits=1)
        result = mp.exp_value_sampled({"0": 10})
        assert np.isclose(result[0, 0], 1.0)

    def test_all_ones_single_qubit_gives_minus_one(self):
        """Verifies that all |1⟩ shots produce expectation value -1."""
        mp = MeasurementProtocol(graph=[[0]], n_qubits=1)
        result = mp.exp_value_sampled({"1": 10})
        assert np.isclose(result[0, 0], -1.0)

    def test_balanced_shots_give_zero(self):
        """Verifies that equal |0⟩ and |1⟩ shots produce expectation value 0."""
        mp = MeasurementProtocol(graph=[[0]], n_qubits=1)
        result = mp.exp_value_sampled({"0": 5, "1": 5})
        assert np.isclose(result[0, 0], 0.0)

    def test_two_qubit_edge_both_zeros_gives_plus_one(self):
        """Verifies ZZ expectation for |00⟩ is +1 (both spins up)."""
        mp = MeasurementProtocol(graph=[[0, 1]], n_qubits=2)
        result = mp.exp_value_sampled({"00": 10})
        assert np.isclose(result[0, 0], 1.0)

    def test_two_qubit_edge_both_ones_gives_plus_one(self):
        """Verifies ZZ expectation for |11⟩ is +1: (-1)(-1) = +1."""
        mp = MeasurementProtocol(graph=[[0, 1]], n_qubits=2)
        result = mp.exp_value_sampled({"11": 10})
        assert np.isclose(result[0, 0], 1.0)

    def test_two_qubit_edge_antiparallel_gives_minus_one(self):
        """Verifies ZZ expectation for |01⟩ is -1: (+1)(-1) = -1."""
        mp = MeasurementProtocol(graph=[[0, 1]], n_qubits=2)
        result = mp.exp_value_sampled({"01": 10})
        assert np.isclose(result[0, 0], -1.0)

    def test_returns_column_vector(self):
        """Verifies the output is a 2-D array with a single column."""
        mp = MeasurementProtocol(graph="chain", n_qubits=3)
        result = mp.exp_value_sampled({"000": 10})
        assert result.ndim == 2
        assert result.shape[1] == 1

    def test_shape_matches_number_of_edges(self):
        """Verifies the output length equals the number of graph edges."""
        mp = MeasurementProtocol(graph="chain", n_qubits=3)
        result = mp.exp_value_sampled({"000": 10})
        assert result.shape == (2, 1)

    def test_all_zeros_multi_edge_all_plus_one(self):
        """Verifies all edges give +1 when every shot is |000...0⟩."""
        mp = MeasurementProtocol(graph="chain", n_qubits=3)
        result = mp.exp_value_sampled({"000": 10})
        assert np.allclose(result, 1.0)

    def test_weighted_shots_correct_expectation(self):
        """Verifies expectation value is correctly weighted by shot counts.

        With 3 shots of |0⟩ and 1 shot of |1⟩ the expectation is (3-1)/4 = 0.5.
        """
        mp = MeasurementProtocol(graph=[[0]], n_qubits=1)
        result = mp.exp_value_sampled({"0": 3, "1": 1})
        assert np.isclose(result[0, 0], 0.5)


class TestExpValueExact:
    """Tests for MeasurementProtocol.exp_value on a QuTiP state (backend 'qutip').

    exp_value takes the final state and returns one exact expectation value per
    graph edge as a column vector, after applying the optional feature map. The
    observables must have been built first with create_observable("qutip").
    """

    def test_ket_zero_gives_plus_one(self):
        """Verifies <Z> = +1 on |0> (bit 0 is the Rydberg state)."""
        mp = MeasurementProtocol(graph=[[0]], n_qubits=1)
        mp.create_observable("qutip")
        assert np.isclose(mp.exp_value(_qobj("0"))[0, 0], 1.0)

    def test_ket_one_gives_minus_one(self):
        """Verifies <Z> = -1 on |1> (bit 1 is the ground state)."""
        mp = MeasurementProtocol(graph=[[0]], n_qubits=1)
        mp.create_observable("qutip")
        assert np.isclose(mp.exp_value(_qobj("1"))[0, 0], -1.0)

    def test_two_qubit_edge_antiparallel_gives_minus_one(self):
        """Verifies <ZZ> = -1 on |01>."""
        mp = MeasurementProtocol(graph=[[0, 1]], n_qubits=2)
        mp.create_observable("qutip")
        assert np.isclose(mp.exp_value(_qobj("01"))[0, 0], -1.0)

    def test_two_qubit_edge_both_ones_gives_plus_one(self):
        """Verifies <ZZ> = +1 on |11>."""
        mp = MeasurementProtocol(graph=[[0, 1]], n_qubits=2)
        mp.create_observable("qutip")
        assert np.isclose(mp.exp_value(_qobj("11"))[0, 0], 1.0)

    def test_returns_one_row_per_edge(self):
        """Verifies a (n_edges, 1) column of +1 for |000> on a 3-qubit chain."""
        mp = MeasurementProtocol(graph="chain", n_qubits=3)
        mp.create_observable("qutip")
        result = mp.exp_value(_qobj("000"))
        assert result.shape == (2, 1)
        assert np.allclose(result, 1.0)

    def test_feature_map_is_applied(self):
        """Verifies the feature map is applied to the exact expectation values."""
        mp = MeasurementProtocol(graph=[[0]], n_qubits=1, feature_map_style="tanh")
        mp.create_observable("qutip")
        assert np.isclose(mp.exp_value(_qobj("0"))[0, 0], np.tanh(1.0))

    def test_x_basis_on_plus_state_gives_plus_one(self):
        """Verifies <X> = +1 on |+> when measurement_basis='X'."""
        mp = MeasurementProtocol(graph=[[0]], n_qubits=1, measurement_basis="X")
        mp.create_observable("qutip")
        plus = (qt.basis(2, 0) + qt.basis(2, 1)).unit()
        assert np.isclose(mp.exp_value(plus)[0, 0], 1.0)


class TestExpValueStateVector:
    """Tests for MeasurementProtocol.exp_value on a torch state (backend 'sv').

    StateVectorBackend.run returns the final state as a (2,)*n complex tensor;
    create_observable("sv") builds one rank-2k local operator for the k-qubit
    edges and exp_value contracts it with the state through expval_local.
    """

    def test_ket_zero_gives_plus_one(self):
        """Verifies <Z> = +1 on |0>."""
        mp = MeasurementProtocol(graph=[[0]], n_qubits=1)
        mp.create_observable("sv")
        assert np.isclose(mp.exp_value(_state_tensor("0"))[0, 0], 1.0)

    def test_ket_one_gives_minus_one(self):
        """Verifies <Z> = -1 on |1>."""
        mp = MeasurementProtocol(graph=[[0]], n_qubits=1)
        mp.create_observable("sv")
        assert np.isclose(mp.exp_value(_state_tensor("1"))[0, 0], -1.0)

    def test_two_qubit_edge_antiparallel_gives_minus_one(self):
        """Verifies <ZZ> = -1 on |01>."""
        mp = MeasurementProtocol(graph=[[0, 1]], n_qubits=2)
        mp.create_observable("sv")
        assert np.isclose(mp.exp_value(_state_tensor("01"))[0, 0], -1.0)

    def test_two_qubit_edge_both_ones_gives_plus_one(self):
        """Verifies <ZZ> = +1 on |11>."""
        mp = MeasurementProtocol(graph=[[0, 1]], n_qubits=2)
        mp.create_observable("sv")
        assert np.isclose(mp.exp_value(_state_tensor("11"))[0, 0], 1.0)

    def test_returns_float_column_per_edge(self):
        """Verifies the result is a real (n_edges, 1) NumPy column, +1 for |000>."""
        mp = MeasurementProtocol(graph="chain", n_qubits=3)
        mp.create_observable("sv")
        result = mp.exp_value(_state_tensor("000"))
        assert isinstance(result, np.ndarray)
        assert result.shape == (2, 1)
        assert result.dtype == np.float64
        assert np.allclose(result, 1.0)

    def test_feature_map_is_applied(self):
        """Verifies the feature map is applied on the torch path too."""
        mp = MeasurementProtocol(graph=[[0]], n_qubits=1, feature_map_style="tanh")
        mp.create_observable("sv")
        assert np.isclose(mp.exp_value(_state_tensor("0"))[0, 0], np.tanh(1.0))

    def test_x_basis_on_plus_state_gives_plus_one(self):
        """Verifies <X> = +1 on |+> when measurement_basis='X'."""
        mp = MeasurementProtocol(graph=[[0]], n_qubits=1, measurement_basis="X")
        mp.create_observable("sv")
        plus = (_state_tensor("0") + _state_tensor("1")) / np.sqrt(2)
        assert np.isclose(mp.exp_value(plus)[0, 0], 1.0)

    def test_agrees_with_qutip_on_random_state(self):
        """Verifies the torch and QuTiP paths agree on a random 3-qubit state."""
        n = 3
        rng = np.random.default_rng(0)
        vec = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
        vec /= np.linalg.norm(vec)
        psi_qt = qt.Qobj(vec.reshape(-1, 1), dims=[[2] * n, [1] * n])
        psi_sv = torch.tensor(vec.reshape((2,) * n), dtype=torch.complex128)
        mp_qt = MeasurementProtocol(graph="chain", n_qubits=n)
        mp_qt.create_observable("qutip")
        mp_sv = MeasurementProtocol(graph="chain", n_qubits=n)
        mp_sv.create_observable("sv")
        assert np.allclose(mp_qt.exp_value(psi_qt), mp_sv.exp_value(psi_sv), atol=1e-12)


class TestExpandObservable:
    """Tests for MeasurementProtocol.expand_obsrevable.

    expand_obsrevable embeds a single-qubit Pauli operator into the full
    n-qubit Hilbert space, placing it at the specified qubit position(s)
    and identity everywhere else.
    """

    def test_single_qubit_at_position_zero(self):
        """Verifies Z placed at qubit 0 gives Z⊗I for a 2-qubit system."""
        mp = MeasurementProtocol(graph=[[0]], n_qubits=2)
        obs = mp.expand_obsrevable(Z, 0)
        assert obs == qt.tensor(Z, Id)

    def test_single_qubit_at_position_one(self):
        """Verifies Z placed at qubit 1 gives I⊗Z for a 2-qubit system."""
        mp = MeasurementProtocol(graph=[[1]], n_qubits=2)
        obs = mp.expand_obsrevable(Z, 1)
        assert obs == qt.tensor(Id, Z)

    def test_multi_qubit_edge_places_observable_at_both(self):
        """Verifies Z on edge [0,1] gives Z⊗Z for a 2-qubit system."""
        mp = MeasurementProtocol(graph=[[0, 1]], n_qubits=2)
        obs = mp.expand_obsrevable(Z, [0, 1])
        assert obs == qt.tensor(Z, Z)

    def test_three_qubit_system_observable_on_middle(self):
        """Verifies Z placed at qubit 1 gives I⊗Z⊗I for a 3-qubit system."""
        mp = MeasurementProtocol(graph=[[1]], n_qubits=3)
        obs = mp.expand_obsrevable(Z, 1)
        assert obs == qt.tensor(Id, Z, Id)

    def test_observable_has_correct_hilbert_space_dimension(self):
        """Verifies the expanded observable spans the full 2^n dimensional space."""
        n = 3
        mp = MeasurementProtocol(graph=[[0]], n_qubits=n)
        obs = mp.expand_obsrevable(Z, 0)
        assert obs.shape == (2**n, 2**n)


class TestCreateObservable:
    """Tests for MeasurementProtocol.create_observable(backend).

    On backend 'qutip' create_observable populates self.observables with one
    expanded Pauli operator per graph edge in the selected measurement basis.
    On backend 'sv' it stores a single rank-2k torch tensor acting on k-qubit edges.
    """

    def test_z_basis_creates_z_observables(self):
        """Verifies that measurement_basis='Z' produces Z-based observables."""
        mp = MeasurementProtocol(graph=[[0]], n_qubits=2, measurement_basis="Z")
        mp.create_observable("qutip")
        assert mp.observables[0] == qt.tensor(Z, Id)

    def test_x_basis_creates_x_observables(self):
        """Verifies that measurement_basis='X' produces X-based observables."""
        mp = MeasurementProtocol(graph=[[0]], n_qubits=2, measurement_basis="X")
        mp.create_observable("qutip")
        assert mp.observables[0] == qt.tensor(X, Id)

    def test_y_basis_creates_y_observables(self):
        """Verifies that measurement_basis='Y' produces Y-based observables."""
        mp = MeasurementProtocol(graph=[[0]], n_qubits=2, measurement_basis="Y")
        mp.create_observable("qutip")
        assert mp.observables[0] == qt.tensor(Y, Id)

    def test_default_basis_is_z(self):
        """Verifies the default measurement_basis is 'Z'."""
        mp_default = MeasurementProtocol(graph=[[0]], n_qubits=2)
        mp_default.create_observable("qutip")
        mp_z = MeasurementProtocol(graph=[[0]], n_qubits=2, measurement_basis="Z")
        mp_z.create_observable("qutip")
        assert mp_default.observables[0] == mp_z.observables[0]

    def test_observable_count_matches_graph_edge_count(self):
        """Verifies one observable is created per graph edge."""
        mp = MeasurementProtocol(graph="chain", n_qubits=4)
        mp.create_observable("qutip")
        assert len(mp.observables) == len(chain_graph(4, degree=2))

    def test_observables_are_hermitian(self):
        """Verifies every created observable is a Hermitian operator."""
        mp = MeasurementProtocol(graph="chain", n_qubits=3, measurement_basis="Z")
        mp.create_observable("qutip")
        for obs in mp.observables:
            assert obs.isherm

    def test_sv_backend_builds_rank_2k_tensor(self):
        """Verifies backend 'sv' stores one (2,)*2k torch operator for k-qubit edges."""
        mp = MeasurementProtocol(graph=[[0, 1], [1, 2]], n_qubits=3)
        mp.create_observable("sv")
        assert isinstance(mp.observables, torch.Tensor)
        assert tuple(mp.observables.shape) == (2, 2, 2, 2)

    def test_collection_create_observables_passes_backend(self):
        """Verifies the collection forwards the backend to every protocol."""
        protocols = [
            MeasurementProtocol(graph=[[0]], n_qubits=2),
            MeasurementProtocol(graph=[[0, 1]], n_qubits=2),
        ]
        collection = MeasurementProtocolCollection(protocols=protocols)
        collection.create_observables("qutip")
        assert protocols[0].observables[0] == qt.tensor(Z, Id)
        assert protocols[1].observables[0] == qt.tensor(Z, Z)


def _make_protocols(n):
    """Builds n distinct single-qubit MeasurementProtocol instances."""
    return [MeasurementProtocol(graph=[[0]], n_qubits=1) for _ in range(n)]


class TestMeasurementProtocolCollectionSplit:
    """Tests for the `split` attribute controlling parallel sub-collections."""

    def test_default_split_is_all(self):
        """Verifies split defaults to 'all' when not specified."""
        collection = MeasurementProtocolCollection(protocols=_make_protocols(2))
        assert collection.split == "all"

    def test_n_groups_is_one_when_split_all(self):
        """Verifies n_groups is 1 when split == 'all'."""
        collection = MeasurementProtocolCollection(protocols=_make_protocols(2))
        assert collection.n_groups == 1

    def test_group_zero_is_self_when_split_all(self):
        """Verifies group(0) returns the same collection object when split == 'all'."""
        collection = MeasurementProtocolCollection(protocols=_make_protocols(2))
        assert collection.group(0) is collection

    def test_groups_property_when_split_all(self):
        """Verifies the groups property is {0: self} when split == 'all'."""
        collection = MeasurementProtocolCollection(protocols=_make_protocols(2))
        assert collection.groups == {0: collection}

    def test_n_groups_matches_split_length(self):
        """Verifies n_groups equals the number of groups in an explicit split."""
        p0, p1, p2, p3 = _make_protocols(4)
        collection = MeasurementProtocolCollection(
            protocols=[p0, p1, p2, p3],
            split=[[0, 1], [2, 3]],
        )
        assert collection.n_groups == 2

    def test_group_zero_contains_correct_protocols(self):
        """Verifies group(0) wraps the protocols named by split[0], preserving keys."""
        p0, p1, p2, p3 = _make_protocols(4)
        collection = MeasurementProtocolCollection(
            protocols=[p0, p1, p2, p3],
            split=[[0, 1], [2, 3]],
        )
        group0 = collection.group(0)
        assert set(group0.order_keys()) == {0, 1}
        assert group0[0] is p0
        assert group0[1] is p1

    def test_group_one_contains_correct_protocols(self):
        """Verifies group(1) wraps the protocols named by split[1], preserving keys."""
        p0, p1, p2, p3 = _make_protocols(4)
        collection = MeasurementProtocolCollection(
            protocols=[p0, p1, p2, p3],
            split=[[0, 1], [2, 3]],
        )
        group1 = collection.group(1)
        assert set(group1.order_keys()) == {2, 3}
        assert group1[2] is p2
        assert group1[3] is p3

    def test_groups_property_matches_individual_group_calls(self):
        """Verifies the groups property returns {i: group(i)} for all i."""
        p0, p1, p2, p3 = _make_protocols(4)
        collection = MeasurementProtocolCollection(
            protocols=[p0, p1, p2, p3],
            split=[[0, 1], [2, 3]],
        )
        groups = collection.groups
        assert set(groups.keys()) == {0, 1}
        assert set(groups[0].order_keys()) == {0, 1}
        assert set(groups[1].order_keys()) == {2, 3}

    def test_split_missing_key_raises(self):
        """Verifies a split omitting an existing protocol key raises ValueError."""
        p0, p1, p2 = _make_protocols(3)
        with pytest.raises(ValueError):
            MeasurementProtocolCollection(
                protocols=[p0, p1, p2],
                split=[[0, 1]],
            )

    def test_split_duplicate_key_raises(self):
        """Verifies a split with the same key in two groups raises ValueError."""
        p0, p1, p2 = _make_protocols(3)
        with pytest.raises(ValueError):
            MeasurementProtocolCollection(
                protocols=[p0, p1, p2],
                split=[[0, 1], [1, 2]],
            )

    def test_split_unknown_key_raises(self):
        """Verifies a split referencing a key not in protocols raises ValueError."""
        p0, p1 = _make_protocols(2)
        with pytest.raises(ValueError):
            MeasurementProtocolCollection(
                protocols=[p0, p1],
                split=[[0, 1, 5]],
            )

    def test_add_with_group_when_split_all_raises(self):
        """Verifies passing group= is rejected when split == 'all'."""
        p0, p1 = _make_protocols(2)
        collection = MeasurementProtocolCollection(protocols=[p0, p1])
        with pytest.raises(ValueError):
            collection.add(_make_protocols(1)[0], group=0)

    def test_add_without_group_when_split_not_all_raises(self):
        """Verifies omitting group= is rejected when split != 'all'."""
        p0, p1 = _make_protocols(2)
        collection = MeasurementProtocolCollection(protocols=[p0, p1], split=[[0, 1]])
        with pytest.raises(ValueError):
            collection.add(_make_protocols(1)[0])

    def test_add_to_existing_group_extends_split(self):
        """Verifies add(group=i) appends the new key into split[i]."""
        p0, p1, p2 = _make_protocols(3)
        collection = MeasurementProtocolCollection(protocols=[p0, p1], split=[[0, 1]])
        collection.add(p2, group=0)
        assert collection.split == [[0, 1, 2]]
        assert collection.group(0)[2] is p2

    def test_add_new_group_extends_partition(self):
        """Verifies add(group=n_groups) creates a new group in split."""
        p0, p1, p2 = _make_protocols(3)
        collection = MeasurementProtocolCollection(protocols=[p0, p1], split=[[0, 1]])
        collection.add(p2, group=1)
        assert collection.n_groups == 2
        assert collection.split == [[0, 1], [2]]
        assert collection.group(1)[2] is p2

    def test_add_group_out_of_range_raises(self):
        """Verifies add(group=i) with i > n_groups raises ValueError."""
        p0, p1 = _make_protocols(2)
        collection = MeasurementProtocolCollection(protocols=[p0, p1], split=[[0, 1]])
        with pytest.raises(ValueError):
            collection.add(_make_protocols(1)[0], group=5)
