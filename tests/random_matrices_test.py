"""Unit tests for hqcrc.utils.random_matrices."""

import numpy as np
import pytest
from scipy import sparse

from hqcrc.utils.random_matrices import goe_matrix, random_matrices, random_phases, uniform_minus


def _top_singular_value(W) -> float:
    return float(np.linalg.svd(np.asarray(W), compute_uv=False)[0])


class TestRandomPhases:
    @pytest.mark.parametrize(
        ("style", "value"),
        [
            ("ones", 1.0),
            ("pi", np.pi),
            ("pi_half", np.pi / 2),
            ("pi_quarter", np.pi / 4),
            ("2pi", 2 * np.pi),
            ("two_pi", 2 * np.pi),
        ],
    )
    def test_constant_styles(self, style, value):
        np.testing.assert_allclose(random_phases(style, 5), np.full(5, value))

    def test_rand_is_uniform_in_zero_to_two_pi(self):
        np.random.seed(0)
        phases = random_phases("rand", 1000)
        assert phases.shape == (1000,)
        assert phases.min() >= 0.0 and phases.max() < 2 * np.pi
        assert phases.mean() == pytest.approx(np.pi, rel=0.05)

    def test_rand_follows_the_global_seed(self):
        np.random.seed(3)
        a = random_phases("rand", 4)
        np.random.seed(3)
        np.testing.assert_array_equal(a, random_phases("rand", 4))

    def test_unknown_style(self):
        with pytest.raises(ValueError, match="Unknown phase style"):
            random_phases("zero", 3)


class TestHelpers:
    def test_goe_matrix_is_symmetric(self):
        np.random.seed(0)
        A = goe_matrix(6)
        assert A.shape == (6, 6)
        np.testing.assert_array_equal(A, A.T)

    def test_goe_matrix_scale(self):
        np.random.seed(0)
        a = goe_matrix(4)
        np.random.seed(0)
        np.testing.assert_allclose(goe_matrix(4, scale=3.0), 3.0 * a)

    def test_uniform_minus_range_and_shape(self):
        np.random.seed(0)
        x = uniform_minus((50, 4))
        assert x.shape == (50, 4)
        assert x.min() >= -1.0 and x.max() < 1.0
        assert x.min() < -0.5 and x.max() > 0.5


class TestRandomMatrices:
    @pytest.mark.parametrize(
        ("style", "shape"),
        [("rand", (5, 3)), ("gauss", (4, 4)), ("gauss", (3, 6))],
    )
    def test_normalised_to_unit_top_singular_value(self, style, shape):
        np.random.seed(1)
        W = random_matrices(style, *shape)
        assert W.shape == shape
        assert _top_singular_value(W) == pytest.approx(1.0)

    @pytest.mark.parametrize("style", ["rand", "gauss", "sparse"])
    def test_spectral_radius_scales_the_top_singular_value(self, style):
        np.random.seed(2)
        W = random_matrices(style, 6, 6, spectral_radius=0.7, density=0.5)
        assert _top_singular_value(W.toarray() if sparse.issparse(W) else W) == pytest.approx(
            0.7,
        )

    def test_rand_entries_before_scaling_are_in_minus_one_one(self):
        np.random.seed(4)
        raw = 2 * np.random.rand(5, 3) - 1
        np.random.seed(4)
        W = random_matrices("rand", 5, 3)
        np.testing.assert_allclose(W, raw / _top_singular_value(raw))

    def test_gauss_square_is_symmetric(self):
        np.random.seed(5)
        W = random_matrices("gauss", 5, 5)
        np.testing.assert_allclose(W, W.T)

    def test_sparse_density(self):
        np.random.seed(6)
        W = random_matrices("sparse", 40, 50, density=0.1)
        assert sparse.issparse(W)
        assert W.shape == (40, 50)
        assert W.nnz == 200
        assert _top_singular_value(W.toarray()) == pytest.approx(1.0)

    def test_rand2_rows_sum_to_one(self):
        np.random.seed(7)
        W = random_matrices("rand2", 4, 3)
        np.testing.assert_allclose(W.sum(axis=1), np.ones(4))

    def test_id_tiles_the_identity(self):
        W = random_matrices("id", 5, 2)
        np.testing.assert_array_equal(W, [[1, 0], [0, 1], [1, 0], [0, 1], [1, 0]])
        np.testing.assert_array_equal(random_matrices("id", 2, 3), np.eye(3)[:2])

    def test_id_with_spectral_radius(self):
        np.testing.assert_array_equal(
            random_matrices("id", 2, 2, spectral_radius=3.0),
            3 * np.eye(2),
        )

    def test_id2_keeps_the_rows_after_output_dim(self):
        # Rows [output_dim:] of the identity tiled ceil(output_dim / input_dim) times.
        np.testing.assert_array_equal(random_matrices("id2", 3, 2), [[0, 1]])

    @pytest.mark.xfail(
        strict=True,
        reason="'id2' returns rows [output_dim:] of the tiled identity, so its shape is not "
        "(output_dim, input_dim) as the docstring says (empty when input_dim divides "
        "output_dim). No shipped config uses 'id2'.",
    )
    def test_id2_has_the_documented_shape(self):
        assert random_matrices("id2", 4, 2).shape == (4, 2)

    def test_ones(self):
        np.testing.assert_array_equal(random_matrices("ones", 2, 3), np.ones((2, 3)))
        np.testing.assert_array_equal(
            random_matrices("ones", 2, 3, spectral_radius=0.5),
            np.full((2, 3), 0.5),
        )

    def test_none_style_returns_none(self):
        assert random_matrices(None, 3, 3) is None

    def test_unknown_style(self):
        with pytest.raises(ValueError, match="Invalid encoding style: spase"):
            random_matrices("spase", 3, 3)

    def test_follows_the_global_seed(self):
        np.random.seed(9)
        a = random_matrices("rand", 3, 3)
        np.random.seed(9)
        np.testing.assert_array_equal(a, random_matrices("rand", 3, 3))
