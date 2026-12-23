"""Tests for ``hqcrc.circuit.layouts``: native layouts and replicated clusters."""

import numpy as np
import pytest

from hqcrc.circuit.layouts import get_layout, grid4x5, replicate_cluster_to_centers


def _positions(reg) -> np.ndarray:
    return np.array([reg.qubits[q].as_array() for q in reg.qubit_ids])


class TestReplicateClusterToCenters:
    def test_com_of_each_replica_lies_at_its_center(self):
        base = {"a": (0.0, 0.0), "b": (2.0, 0.0), "c": (1.0, 3.0)}
        centers = [(10.0, 10.0), (-5.0, 7.5)]
        out = replicate_cluster_to_centers(base, centers)
        pts = np.array(list(out.values())).reshape(len(centers), len(base), 2)
        np.testing.assert_allclose(pts.mean(axis=1), centers)

    def test_renumbered_replica_major_preserving_point_order(self):
        base = {"a": (0.0, 0.0), "b": (1.0, 0.0)}
        out = replicate_cluster_to_centers(base, [(0.5, 0.0), (10.5, 0.0)])
        assert out == {
            "q0": (0.0, 0.0),
            "q1": (1.0, 0.0),
            "q2": (10.0, 0.0),
            "q3": (11.0, 0.0),
        }

    def test_accepts_named_layout(self):
        out = replicate_cluster_to_centers(grid4x5, [(0.0, 0.0), (50.0, 0.0)])
        assert len(out) == 2 * len(grid4x5)

    def test_empty_centers_raises(self):
        with pytest.raises(ValueError, match="centers"):
            replicate_cluster_to_centers({"a": (0.0, 0.0)}, [])

    def test_empty_base_raises(self):
        with pytest.raises(ValueError, match="base_coords"):
            replicate_cluster_to_centers({}, [(0.0, 0.0)])


class TestGetLayout:
    def test_native_layout_uses_first_n_atoms(self):
        reg = get_layout("grid4x5", 3)
        assert list(reg.qubit_ids) == ["q0", "q1", "q2"]
        np.testing.assert_allclose(_positions(reg), [grid4x5[f"q{i}"] for i in range(3)])

    def test_replicated_layout_size_and_com(self):
        centers = [(0.0, 0.0), (40.0, 0.0), (0.0, 40.0)]
        reg = get_layout("grid4x5", 4, centers=centers)
        assert list(reg.qubit_ids) == [f"q{i}" for i in range(12)]
        pts = _positions(reg).reshape(len(centers), 4, 2)
        np.testing.assert_allclose(pts.mean(axis=1), centers, atol=1e-9)

    def test_replicas_keep_cluster_shape(self):
        base = np.array([grid4x5[f"q{i}"] for i in range(4)])
        reg = get_layout("grid4x5", 4, centers=[(0.0, 0.0), (40.0, 0.0)])
        pts = _positions(reg).reshape(2, 4, 2)
        for replica in pts:
            np.testing.assert_allclose(replica - replica[0], base - base[0], atol=1e-9)

    @pytest.mark.parametrize("n_qubits", [0, -1, 21])
    def test_invalid_n_qubits_raises(self, n_qubits):
        with pytest.raises(ValueError, match="n_qubits"):
            get_layout("grid4x5", n_qubits)

    def test_min_distance_violation_between_replicas_raises(self):
        with pytest.raises(ValueError, match="min_distance"):
            get_layout("grid4x5", 2, centers=[(0.0, 0.0), (3.0, 0.0)], min_distance=5.0)

    def test_min_distance_violation_within_native_layout_raises(self):
        with pytest.raises(ValueError, match="min_distance"):
            get_layout("grid4x5", 2, min_distance=10.0)

    def test_min_distance_satisfied_passes(self):
        reg = get_layout("grid4x5", 2, centers=[(0.0, 0.0), (40.0, 0.0)], min_distance=5.0)
        assert len(reg.qubit_ids) == 4
