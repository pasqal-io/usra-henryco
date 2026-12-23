"""Unit tests for hqcrc.measurement.graph.

Tests cover ring_graph, chain_graph, and fully_connected for correctness
of edge lists, ordering invariants, and boundary cases.
"""

from hqcrc.measurement.graph import chain_graph, fully_connected, ring_graph


class TestRingGraph:
    """Tests for ring_graph(NQ).

    ring_graph builds edges by pairing even-indexed adjacent nodes first,
    closing the ring (only for even NQ), then pairing odd-indexed adjacent nodes.
    """

    def test_two_qubits_returns_single_edge(self):
        """Verifies the special two-qubit case returns exactly [[0, 1]]."""
        assert ring_graph(2) == [[0, 1]]

    def test_even_qubits_edge_order(self):
        """Verifies the full edge ordering for a 4-qubit ring.

        Expected order: even pairs, ring-closure edge, odd pairs.
        """
        assert ring_graph(4) == [[0, 1], [2, 3], [0, 3], [1, 2]]

    def test_even_qubits_includes_ring_closure(self):
        """Verifies that an even-NQ ring contains the wrap-around edge [0, NQ-1]."""
        result = ring_graph(6)
        assert [0, 5] in result

    def test_odd_qubits_no_ring_closure(self):
        """Verifies that an odd-NQ ring does not close with [0, NQ-1]."""
        result = ring_graph(5)
        assert [0, 4] not in result

    def test_odd_qubits_edge_order(self):
        """Verifies the full edge ordering for a 5-qubit ring.

        Expected order: even pairs, then odd pairs (no ring closure).
        """
        assert ring_graph(5) == [[0, 1], [2, 3], [1, 2], [3, 4]]

    def test_three_qubits_equals_chain(self):
        """Verifies that a 3-qubit ring degenerates to a simple chain."""
        assert ring_graph(3) == [[0, 1], [1, 2]]

    def test_all_edges_are_pairs(self):
        """Verifies every edge in the ring is a 2-element list."""
        for edge in ring_graph(6):
            assert len(edge) == 2

    def test_six_qubits_edge_count(self):
        """Verifies a 6-qubit ring has 6 edges: 3 even pairs + 1 closure + 2 odd pairs."""
        assert len(ring_graph(6)) == 6


class TestChainGraph:
    """Tests for chain_graph(NQ, degree).

    chain_graph generates consecutive k-node edges along a linear chain.
    """

    def test_degree2_consecutive_pairs(self):
        """Verifies degree-2 chain produces consecutive adjacent pairs."""
        assert chain_graph(4) == [[0, 1], [1, 2], [2, 3]]

    def test_degree2_is_default(self):
        """Verifies that the default degree is 2."""
        assert chain_graph(4) == chain_graph(4, degree=2)

    def test_degree3_consecutive_triplets(self):
        """Verifies degree-3 chain produces consecutive overlapping triplets."""
        assert chain_graph(4, degree=3) == [[0, 1, 2], [1, 2, 3]]

    def test_degree2_single_node_returns_empty(self):
        """Verifies a single-node chain has no edges."""
        assert chain_graph(1) == []

    def test_degree3_two_nodes_returns_empty(self):
        """Verifies a 2-node degree-3 chain has no edges (need at least 3 nodes)."""
        assert chain_graph(2, degree=3) == []

    def test_degree2_edge_count(self):
        """Verifies a degree-2 chain of N nodes has N-1 edges."""
        assert len(chain_graph(5)) == 4

    def test_degree3_edge_count(self):
        """Verifies a degree-3 chain of N nodes has N-2 edges."""
        assert len(chain_graph(5, degree=3)) == 3

    def test_degree3_all_edges_are_triplets(self):
        """Verifies every edge in a degree-3 chain is a 3-element list."""
        for edge in chain_graph(6, degree=3):
            assert len(edge) == 3


class TestFullyConnected:
    """Tests for fully_connected(NQ, degree).

    fully_connected generates all unique k-node subsets of NQ nodes,
    with nodes within each edge listed in strictly ascending order.
    """

    def test_degree2_all_pairs_three_qubits(self):
        """Verifies all three pairs are present for a 3-node complete graph."""
        result = fully_connected(3)
        assert sorted(result) == [[0, 1], [0, 2], [1, 2]]

    def test_degree2_pair_count(self):
        """Verifies the number of degree-2 edges equals C(NQ, 2)."""
        n = 5
        assert len(fully_connected(n)) == n * (n - 1) // 2

    def test_degree3_triplet_count(self):
        """Verifies the number of degree-3 edges equals C(NQ, 3)."""
        n = 5
        assert len(fully_connected(n, degree=3)) == 10

    def test_degree2_all_pairs_strictly_ordered(self):
        """Verifies each degree-2 edge has its nodes in strictly ascending order."""
        for edge in fully_connected(5):
            assert edge[0] < edge[1]

    def test_degree3_all_triplets_strictly_ordered(self):
        """Verifies each degree-3 edge has its nodes in strictly ascending order."""
        for edge in fully_connected(5, degree=3):
            assert edge[0] < edge[1] < edge[2]

    def test_degree2_single_node_returns_empty(self):
        """Verifies a single-node graph has no edges."""
        assert fully_connected(1) == []

    def test_degree3_two_nodes_returns_empty(self):
        """Verifies a 2-node graph has no degree-3 edges."""
        assert fully_connected(2, degree=3) == []

    def test_degree2_no_self_loops(self):
        """Verifies no edge connects a node to itself."""
        for edge in fully_connected(5):
            assert edge[0] != edge[1]
