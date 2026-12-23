"""Unit tests for hqcrc.reservoir.

Covers ridge_regression, Reservoir, ReservoirCollection, apply_feature_map,
create_reservoir_vector, and create_reservoir_states.
"""

import numpy as np
import pytest

from hqcrc.config.hyperparams import Hyperparameters
from hqcrc.reservoir.dynamics import (
    apply_feature_map,
    create_reservoir_states,
    create_reservoir_vector,
)
from hqcrc.reservoir.regression import ridge_regression
from hqcrc.reservoir.reservoir import Reservoir, ReservoirCollection

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_reservoir(reservoir_type: str, output_dim: int, input_dim: int, **kw) -> Reservoir:
    r = Reservoir(
        reservoir_type=reservoir_type,
        W_style="rand",
        output_dim=output_dim,
        input_dim=input_dim,
        **kw,
    )
    r.create_W_matrices()
    return r


def _minimal_hyperparameters(**kw) -> Hyperparameters:
    defaults = {
        "n_qubits": 4,
        "train_length": 20,
        "predict_length": 5,
        "leak_rate": 0.3,
    }
    defaults.update(kw)
    return Hyperparameters(**defaults)


# ---------------------------------------------------------------------------
# ridge_regression
# ---------------------------------------------------------------------------


class TestRidgeRegression:
    """Tests for ridge_regression(target, states, regularization)."""

    def test_output_shape(self):
        """Verifies the returned weight matrix has shape (n_outputs, n_features)."""
        target = np.random.randn(3, 50)
        states = np.random.randn(8, 50)
        W = ridge_regression(target, states, regularization=1e-4)
        assert W.shape == (3, 8)

    def test_perfect_reconstruction_zero_regularization(self):
        """With λ≈0 and a square invertible state matrix W_out @ S ≈ Y."""
        rng = np.random.default_rng(0)
        S = rng.standard_normal((5, 5))
        Y = rng.standard_normal((2, 5))
        W = ridge_regression(Y, S, regularization=1e-12)
        assert np.allclose(W @ S, Y, atol=1e-6)

    def test_returns_ndarray(self):
        """Verifies the return type is a numpy ndarray."""
        target = np.ones((2, 10))
        states = np.eye(4, 10)
        W = ridge_regression(target, states, regularization=1.0)
        assert isinstance(W, np.ndarray)

    def test_high_regularization_shrinks_weights(self):
        """Verifies that large λ produces smaller weight norms than small λ."""
        rng = np.random.default_rng(1)
        S = rng.standard_normal((6, 30))
        Y = rng.standard_normal((2, 30))
        W_small_reg = ridge_regression(Y, S, regularization=1e-6)
        W_large_reg = ridge_regression(Y, S, regularization=1e3)
        assert np.linalg.norm(W_large_reg) < np.linalg.norm(W_small_reg)

    def test_single_output_single_feature(self):
        """Verifies a 1×1 regression recovers the scale factor between Y and S."""
        S = np.array([[1.0, 1.0]])
        Y = np.array([[3.0, 3.0]])
        W = ridge_regression(Y, S, regularization=0.0)
        assert np.isclose(W[0, 0], 3.0, atol=1e-8)

    def test_regularization_zero_exact_solution(self):
        """With λ=0 and overdetermined system the solution is the pseudoinverse."""
        rng = np.random.default_rng(2)
        S = rng.standard_normal((4, 20))
        Y = rng.standard_normal((3, 20))
        W = ridge_regression(Y, S, regularization=0.0)
        W_pinv = Y @ np.linalg.pinv(S)
        assert np.allclose(W, W_pinv, atol=1e-8)


# ---------------------------------------------------------------------------
# Reservoir
# ---------------------------------------------------------------------------


class TestReservoirInit:
    """Tests for Reservoir construction and feature-map resolution."""

    def test_feature_map_tanh_resolves_to_callable(self):
        """Verifies that feature_map_style='tanh' wires up a callable."""
        r = Reservoir(reservoir_type="res", feature_map_style="tanh")
        assert callable(r.feature_map)

    def test_feature_map_tanh_computes_correctly(self):
        """Verifies the resolved tanh callable matches np.tanh."""
        r = Reservoir(reservoir_type="res", feature_map_style="tanh")
        assert np.isclose(r.feature_map(0.5), np.tanh(0.5))

    def test_feature_map_id_leaves_none(self):
        """Verifies that feature_map_style='id' results in feature_map=None."""
        r = Reservoir(reservoir_type="res", feature_map_style="id")
        assert r.feature_map is None

    def test_no_feature_map_style_leaves_none(self):
        """Verifies that omitting feature_map_style leaves feature_map as None."""
        r = Reservoir(reservoir_type="meas")
        assert r.feature_map is None

    def test_explicit_callable_is_preserved(self):
        """Verifies a directly supplied callable is not overwritten."""

        def fn(x):
            return x * 2

        r = Reservoir(reservoir_type="res", feature_map=fn)
        assert r.feature_map is fn

    def test_w_is_none_before_create(self):
        """Verifies W is None before create_W_matrices is called."""
        r = Reservoir(reservoir_type="res", W_style="rand", output_dim=4, input_dim=4)
        assert r.W is None

    def test_create_w_matrices_populates_w(self):
        """Verifies create_W_matrices assigns a numpy array to W."""
        r = Reservoir(reservoir_type="res", W_style="rand", output_dim=4, input_dim=3)
        r.create_W_matrices()
        assert isinstance(r.W, np.ndarray)

    def test_create_w_matrices_correct_shape(self):
        """Verifies the created W has shape (output_dim, input_dim)."""
        r = Reservoir(reservoir_type="res", W_style="rand", output_dim=5, input_dim=3)
        r.create_W_matrices()
        assert r.W.shape == (5, 3)

    def test_spectral_radius_scales_w(self):
        """Verifies that a spectral_radius of 2.0 doubles the matrix entries."""
        _ = np.random.default_rng(42)
        r1 = Reservoir(
            reservoir_type="res",
            W_style="rand",
            output_dim=4,
            input_dim=4,
            spectral_radius=1.0,
        )
        r1.create_W_matrices()
        r2 = Reservoir(
            reservoir_type="res",
            W_style="rand",
            output_dim=4,
            input_dim=4,
            spectral_radius=2.0,
        )
        r2.create_W_matrices()
        # spectral_radius=2 should give larger overall norm than spectral_radius=1
        assert np.linalg.norm(r2.W) > np.linalg.norm(r1.W)

    def test_w_style_ones_all_entries_one(self):
        """Verifies that W_style='ones' produces a matrix of all ones."""
        r = Reservoir(reservoir_type="res", W_style="ones", output_dim=3, input_dim=3)
        r.create_W_matrices()
        assert np.all(r.W == 1.0)

    def test_w_style_id_identity_rows(self):
        """Verifies that W_style='id' with equal dims produces the identity."""
        r = Reservoir(reservoir_type="res", W_style="id", output_dim=3, input_dim=3)
        r.create_W_matrices()
        assert np.allclose(r.W, np.eye(3))

    def test_w_style_sparse_is_accepted_and_builds_w(self):
        """Verifies W_style='sparse' validates and yields a unit-radius sparse matrix."""
        np.random.seed(0)
        r = Reservoir(reservoir_type="res", W_style="sparse", output_dim=6, input_dim=5)
        r.create_W_matrices(density=0.5)
        dense = r.W.toarray()
        assert dense.shape == (6, 5)
        assert 0 < np.count_nonzero(dense) < dense.size
        assert np.isclose(np.linalg.svd(dense)[1].max(), 1.0)

    def test_w_style_spase_typo_is_rejected(self):
        """Verifies the old misspelling 'spase' is no longer an accepted W_style."""
        with pytest.raises(ValueError, match="W_style"):
            Reservoir(reservoir_type="res", W_style="spase", output_dim=3, input_dim=3)


# ---------------------------------------------------------------------------
# ReservoirCollection
# ---------------------------------------------------------------------------


class TestReservoirCollectionInit:
    """Tests for ReservoirCollection construction and reservoir management."""

    def test_empty_collection_has_no_reservoirs(self):
        """Verifies a collection created without arguments has an empty dict."""
        rc = ReservoirCollection()
        assert len(rc.reservoirs) == 0

    def test_add_reservoir_stores_it(self):
        """Verifies add() makes the reservoir retrievable by type."""
        rc = ReservoirCollection()
        res = Reservoir(reservoir_type="res")
        rc.add(res)
        assert "res" in rc

    def test_add_duplicate_raises(self):
        """Verifies adding two reservoirs of the same type raises ValueError."""
        rc = ReservoirCollection()
        rc.add(Reservoir(reservoir_type="res"))
        with pytest.raises(ValueError, match="Duplicate"):
            rc.add(Reservoir(reservoir_type="res"))

    def test_getitem_returns_correct_reservoir(self):
        """Verifies __getitem__ returns the reservoir for the given type."""
        rc = ReservoirCollection()
        r = Reservoir(reservoir_type="meas")
        rc.add(r)
        assert rc["meas"] is r

    def test_contains_true_for_added_type(self):
        """Verifies __contains__ returns True for an added reservoir type."""
        rc = ReservoirCollection(reservoirs=[Reservoir(reservoir_type="input")])
        assert "input" in rc

    def test_contains_false_for_missing_type(self):
        """Verifies __contains__ returns False for a type that was not added."""
        rc = ReservoirCollection()
        assert "res" not in rc

    def test_init_with_list_adds_all_reservoirs(self):
        """Verifies that passing a list to __init__ adds every reservoir."""
        res = Reservoir(reservoir_type="res")
        meas = Reservoir(reservoir_type="meas")
        rc = ReservoirCollection(reservoirs=[res, meas])
        assert "res" in rc and "meas" in rc

    def test_iter_yields_all_reservoirs(self):
        """Verifies iteration yields every reservoir in the collection."""
        reservoirs = [Reservoir(reservoir_type=t) for t in ["res", "meas", "input"]]
        rc = ReservoirCollection(reservoirs=reservoirs)
        collected = list(rc)
        assert len(collected) == 3

    def test_property_res_returns_reservoir(self):
        """Verifies the .res convenience property works."""
        r = Reservoir(reservoir_type="res")
        rc = ReservoirCollection(reservoirs=[r])
        assert rc.res is r

    def test_property_meas_returns_reservoir(self):
        """Verifies the .meas convenience property works."""
        r = Reservoir(reservoir_type="meas")
        rc = ReservoirCollection(reservoirs=[r])
        assert rc.meas is r

    def test_property_input_returns_reservoir(self):
        """Verifies the .input_ convenience property works."""
        r = Reservoir(reservoir_type="input")
        rc = ReservoirCollection(reservoirs=[r])
        assert rc.input_ is r

    def test_property_r_out_returns_reservoir(self):
        """Verifies the .r_out convenience property works."""
        r = Reservoir(reservoir_type="r_out")
        rc = ReservoirCollection(reservoirs=[r])
        assert rc.r_out is r

    def test_property_x_out_returns_reservoir(self):
        """Verifies the .x_out convenience property works."""
        r = Reservoir(reservoir_type="x_out")
        rc = ReservoirCollection(reservoirs=[r])
        assert rc.x_out is r

    def test_fill_defaults_adds_missing_types(self):
        """Verifies fill_defaults populates every standard type not already present."""
        rc = ReservoirCollection()
        rc.fill_defaults()
        for t in ["meas", "input", "r_out", "x_out", "r_temp", "r_mem"]:
            assert t in rc

    def test_fill_defaults_does_not_overwrite_existing(self):
        """Verifies fill_defaults leaves already-present reservoirs untouched."""
        original = Reservoir(reservoir_type="meas", feature_map_style="tanh")
        rc = ReservoirCollection(reservoirs=[original])
        rc.fill_defaults()
        assert rc["meas"] is original

    def test_get_returns_reservoir(self):
        """Verifies the get() method returns the reservoir for the given type."""
        r = Reservoir(reservoir_type="r_temp")
        rc = ReservoirCollection(reservoirs=[r])
        assert rc.get("r_temp") is r

    def test_add_with_explicit_key_stores_under_that_key(self):
        """Verifies add(key=...) stores the reservoir under the given key, not reservoir_type."""
        rc = ReservoirCollection()
        r = Reservoir(reservoir_type="meas")
        rc.add(r, key="meas0")
        assert "meas0" in rc
        assert rc["meas0"] is r
        assert "meas" not in rc

    def test_add_with_explicit_key_duplicate_key_raises(self):
        """Verifies add(key=...) raises when the key (not reservoir_type) already exists."""
        rc = ReservoirCollection()
        rc.add(Reservoir(reservoir_type="meas"), key="meas0")
        with pytest.raises(ValueError, match="Duplicate"):
            rc.add(Reservoir(reservoir_type="meas"), key="meas0")

    def test_add_without_key_defaults_to_reservoir_type(self):
        """Verifies omitting key still uses reservoir_type as the key (backward compatible)."""
        rc = ReservoirCollection()
        r = Reservoir(reservoir_type="res")
        rc.add(r)
        assert rc["res"] is r

    def test_pop_removes_and_returns_reservoir(self):
        """Verifies pop() removes the reservoir under key and returns it."""
        rc = ReservoirCollection()
        r = Reservoir(reservoir_type="meas")
        rc.add(r)
        popped = rc.pop("meas")
        assert popped is r
        assert "meas" not in rc


# ---------------------------------------------------------------------------
# apply_feature_map
# ---------------------------------------------------------------------------


class TestApplyFeatureMap:
    """Tests for apply_feature_map(x, W, feature_map, R)."""

    def test_no_w_no_feature_map_returns_x(self):
        """With W=None and feature_map=None the input is returned unchanged."""
        x = np.array([[1.0], [2.0]])
        result = apply_feature_map(x)
        assert np.allclose(result, x)

    def test_w_applied_without_feature_map(self):
        """Verifies W @ x is computed when feature_map is None."""
        W = np.array([[1.0, 0.0], [0.0, 2.0]])
        x = np.array([[3.0], [4.0]])
        result = apply_feature_map(x, W=W)
        assert np.allclose(result, np.dot(W, x))

    def test_feature_map_applied_without_w(self):
        """Verifies the feature map is applied to x directly when W=None."""
        x = np.array([[0.5], [1.0]])
        result = apply_feature_map(x, feature_map=np.tanh)
        assert np.allclose(result, np.tanh(x))

    def test_w_and_feature_map_both_applied(self):
        """Verifies W @ x is computed first, then the feature map applied."""
        W = np.array([[2.0, 0.0]])
        x = np.array([[1.0], [0.0]])
        result = apply_feature_map(x, W=W, feature_map=np.tanh)
        assert np.allclose(result, np.tanh(np.dot(W, x)))

    def test_reservoir_takes_precedence_over_w_and_feature_map(self):
        """Verifies R.W and R.feature_map override the standalone W/feature_map args."""
        R = _make_reservoir("res", 2, 2)
        R.feature_map = np.tanh
        x = np.random.randn(2, 1)
        result_r = apply_feature_map(x, R=R)
        result_manual = apply_feature_map(x, W=R.W, feature_map=np.tanh)
        assert np.allclose(result_r, result_manual)

    def test_output_shape_matches_w_output_dim(self):
        """Verifies the output has rows equal to W's output dimension."""
        W = np.random.randn(5, 3)
        x = np.random.randn(3, 1)
        result = apply_feature_map(x, W=W)
        assert result.shape == (5, 1)

    def test_reservoir_with_none_w_and_none_feature_map_returns_x(self):
        """Verifies a reservoir with W=None and feature_map=None passes x through."""
        R = Reservoir(reservoir_type="r_temp")
        x = np.array([[1.0], [2.0], [3.0]])
        result = apply_feature_map(x, R=R)
        assert np.allclose(result, x)


# ---------------------------------------------------------------------------
# create_reservoir_vector
# ---------------------------------------------------------------------------


class TestCreateReservoirVector:
    """Tests for create_reservoir_vector(r, data, M_arr, hyperparameters, reservoirs).

    The function allocates the output array from M_arr.shape, so the caller
    must ensure reservoir_dim == meas_dim (matching the pattern in timeseries.py
    where reservoir_dim = M_array.shape[0]).
    """

    def _build_rc(self, reservoir_dim: int, input_dim: int) -> ReservoirCollection:
        """Minimal ReservoirCollection with res, input, and meas sub-reservoirs.

        meas reservoir has no W so M vectors pass through unchanged, which
        requires M_arr to already have shape (reservoir_dim, T).
        """
        res = _make_reservoir("res", reservoir_dim, reservoir_dim)
        inp = _make_reservoir("input", reservoir_dim, input_dim)
        meas = Reservoir(reservoir_type="meas")
        return ReservoirCollection(reservoirs=[res, inp, meas])

    def test_output_shape(self):
        """Verifies output shape is (reservoir_dim, T)."""
        reservoir_dim, input_dim, T = 6, 3, 10
        rc = self._build_rc(reservoir_dim, input_dim)
        hp = _minimal_hyperparameters()
        r = np.zeros((reservoir_dim, 1))
        data = np.random.randn(input_dim, T)
        M_arr = np.random.randn(reservoir_dim, T)
        result = create_reservoir_vector(r, data, M_arr, hp, rc)
        assert result.shape == (reservoir_dim, T)

    def test_single_step_output_shape(self):
        """Verifies shape (reservoir_dim, 1) for a single measurement step."""
        reservoir_dim, input_dim = 4, 2
        rc = self._build_rc(reservoir_dim, input_dim)
        hp = _minimal_hyperparameters()
        r = np.zeros((reservoir_dim, 1))
        data = np.random.randn(input_dim, 1)
        M_arr = np.random.randn(reservoir_dim, 1)
        result = create_reservoir_vector(r, data, M_arr, hp, rc)
        assert result.shape == (reservoir_dim, 1)

    def test_without_res_or_res2_raises_value_error(self):
        """Verifies a collection with neither 'res' nor 'res2' fails with a clear error."""
        reservoir_dim, input_dim = 4, 2
        inp = _make_reservoir("input", reservoir_dim, input_dim)
        rc = ReservoirCollection(reservoirs=[inp, Reservoir(reservoir_type="meas")])
        hp = _minimal_hyperparameters()
        r = np.zeros((reservoir_dim, 1))
        data = np.random.randn(input_dim, 1)
        M_arr = np.random.randn(reservoir_dim, 1)
        with pytest.raises(ValueError, match="reservoir_type='res' or 'res2'"):
            create_reservoir_vector(r, data, M_arr, hp, rc)

    def test_zero_initial_state_produces_nonzero_output(self):
        """Verifies that a non-trivial input drives the reservoir away from zero."""
        reservoir_dim, input_dim, T = 5, 2, 5
        rc = self._build_rc(reservoir_dim, input_dim)
        hp = _minimal_hyperparameters()
        r = np.zeros((reservoir_dim, 1))
        data = np.ones((input_dim, T))
        M_arr = np.ones((reservoir_dim, T))
        result = create_reservoir_vector(r, data, M_arr, hp, rc)
        assert not np.allclose(result, 0.0)

    def test_leak_rate_one_ignores_previous_state(self):
        """With leak_rate=1 the new state does not depend on the previous state."""
        reservoir_dim, input_dim, T = 4, 2, 3
        rc = self._build_rc(reservoir_dim, input_dim)
        hp = _minimal_hyperparameters(leak_rate=1.0)
        r_zero = np.zeros((reservoir_dim, 1))
        r_one = np.ones((reservoir_dim, 1))
        data = np.random.randn(input_dim, T)
        M_arr = np.random.randn(reservoir_dim, T)
        result_zero = create_reservoir_vector(r_zero, data, M_arr, hp, rc)
        result_one = create_reservoir_vector(r_one, data, M_arr, hp, rc)
        assert np.allclose(result_zero, result_one)

    def test_different_inputs_produce_different_states(self):
        """Verifies that distinct input sequences yield distinct reservoir states."""
        reservoir_dim, input_dim, T = 4, 2, 5
        rc = self._build_rc(reservoir_dim, input_dim)
        hp = _minimal_hyperparameters()
        r = np.zeros((reservoir_dim, 1))
        data_a = np.zeros((input_dim, T))
        data_b = np.ones((input_dim, T))
        M_arr = np.zeros((reservoir_dim, T))
        result_a = create_reservoir_vector(r, data_a, M_arr, hp, rc)
        result_b = create_reservoir_vector(r, data_b, M_arr, hp, rc)
        assert not np.allclose(result_a, result_b)

    def test_meas_key_defaults_to_meas(self):
        """Verifies omitting meas_key uses the 'meas' reservoir (backward compatible)."""
        reservoir_dim, input_dim, T = 4, 2, 5
        rc = self._build_rc(reservoir_dim, input_dim)
        hp = _minimal_hyperparameters()
        r = np.zeros((reservoir_dim, 1))
        data = np.random.randn(input_dim, T)
        M_arr = np.random.randn(reservoir_dim, T)
        result_default = create_reservoir_vector(r, data, M_arr, hp, rc)
        result_explicit = create_reservoir_vector(r, data, M_arr, hp, rc, meas_key="meas")
        assert np.allclose(result_default, result_explicit)

    def test_output_shape_uses_reservoir_dim_not_meas_dim(self):
        """Verifies output rows match r's reservoir_dim even when M_arr has fewer
        rows than reservoir_dim (a non-square meas projection, as used when a
        split group's meas vector is smaller than the shared recurrent state)."""
        reservoir_dim, input_dim, meas_dim, T = 6, 3, 2, 4
        res = _make_reservoir("res", reservoir_dim, reservoir_dim)
        inp = _make_reservoir("input", reservoir_dim, input_dim)
        meas = _make_reservoir("meas", reservoir_dim, meas_dim)  # meas_dim -> reservoir_dim
        rc = ReservoirCollection(reservoirs=[res, inp, meas])
        hp = _minimal_hyperparameters()
        r = np.zeros((reservoir_dim, 1))
        data = np.random.randn(input_dim, T)
        M_arr = np.random.randn(meas_dim, T)
        result = create_reservoir_vector(r, data, M_arr, hp, rc)
        assert result.shape == (reservoir_dim, T)

    def test_meas_key_selects_named_reservoir(self):
        """Verifies meas_key picks a differently-keyed measurement reservoir."""
        reservoir_dim, input_dim, T = 4, 2, 5
        res = _make_reservoir("res", reservoir_dim, reservoir_dim)
        inp = _make_reservoir("input", reservoir_dim, input_dim)
        meas0 = _make_reservoir("meas", reservoir_dim, reservoir_dim)
        meas1 = _make_reservoir("meas", reservoir_dim, reservoir_dim)
        rc = ReservoirCollection()
        rc.add(res)
        rc.add(inp)
        rc.add(meas0, key="meas0")
        rc.add(meas1, key="meas1")

        hp = _minimal_hyperparameters()
        r = np.zeros((reservoir_dim, 1))
        data = np.random.randn(input_dim, T)
        M_arr = np.random.randn(reservoir_dim, T)
        result_0 = create_reservoir_vector(r, data, M_arr, hp, rc, meas_key="meas0")
        result_1 = create_reservoir_vector(r, data, M_arr, hp, rc, meas_key="meas1")
        assert not np.allclose(result_0, result_1)


# ---------------------------------------------------------------------------
# create_reservoir_states
# ---------------------------------------------------------------------------


class TestCreateReservoirStates:
    """Tests for create_reservoir_states(r, data, reservoirs)."""

    def _build_rc(
        self,
        r_out_dim: int,
        x_out_dim: int,
        reservoir_dim: int,
        input_dim: int,
    ) -> ReservoirCollection:
        r_out = _make_reservoir("r_out", r_out_dim, reservoir_dim)
        x_out = _make_reservoir("x_out", x_out_dim, input_dim)
        return ReservoirCollection(reservoirs=[r_out, x_out])

    def test_output_shape(self):
        """Verifies output shape is (1 + r_out_dim + x_out_dim, T)."""
        T, reservoir_dim, input_dim, r_out_dim, x_out_dim = 10, 6, 3, 4, 2
        rc = self._build_rc(r_out_dim, x_out_dim, reservoir_dim, input_dim)
        r = np.random.randn(reservoir_dim, T)
        data = np.random.randn(input_dim, T)
        result = create_reservoir_states(r, data, rc)
        assert result.shape == (1 + r_out_dim + x_out_dim, T)

    def test_first_row_is_all_ones(self):
        """Verifies the bias row (first row) is always 1."""
        T, reservoir_dim, input_dim = 5, 4, 2
        rc = self._build_rc(3, 2, reservoir_dim, input_dim)
        r = np.random.randn(reservoir_dim, T)
        data = np.random.randn(input_dim, T)
        result = create_reservoir_states(r, data, rc)
        assert np.allclose(result[0, :], 1.0)

    def test_output_has_three_stacked_sections(self):
        """Verifies the state matrix has three sections: bias, r-projection, x-projection."""
        T, reservoir_dim, input_dim, r_out_dim, x_out_dim = 8, 5, 3, 4, 2
        rc = self._build_rc(r_out_dim, x_out_dim, reservoir_dim, input_dim)
        r = np.random.randn(reservoir_dim, T)
        data = np.random.randn(input_dim, T)
        result = create_reservoir_states(r, data, rc)
        assert result.shape[0] == 1 + r_out_dim + x_out_dim

    def test_single_timestep_shape(self):
        """Verifies shape is correct for T=1."""
        reservoir_dim, input_dim, r_out_dim, x_out_dim = 4, 2, 3, 2
        rc = self._build_rc(r_out_dim, x_out_dim, reservoir_dim, input_dim)
        r = np.random.randn(reservoir_dim, 1)
        data = np.random.randn(input_dim, 1)
        result = create_reservoir_states(r, data, rc)
        assert result.shape == (1 + r_out_dim + x_out_dim, 1)

    def test_different_data_changes_x_section(self):
        """Verifies that changing input data alters the x_out section of the state."""
        T, reservoir_dim, input_dim, r_out_dim, x_out_dim = 5, 4, 2, 3, 2
        rc = self._build_rc(r_out_dim, x_out_dim, reservoir_dim, input_dim)
        r = np.zeros((reservoir_dim, T))
        data_a = np.zeros((input_dim, T))
        data_b = np.ones((input_dim, T))
        result_a = create_reservoir_states(r, data_a, rc)
        result_b = create_reservoir_states(r, data_b, rc)
        # x_out section is the last x_out_dim rows
        assert not np.allclose(result_a[1 + r_out_dim :, :], result_b[1 + r_out_dim :, :])

    def test_different_r_changes_r_section(self):
        """Verifies that changing the reservoir vector alters the r_out section."""
        T, reservoir_dim, input_dim, r_out_dim, x_out_dim = 5, 4, 2, 3, 2
        rc = self._build_rc(r_out_dim, x_out_dim, reservoir_dim, input_dim)
        r_zero = np.zeros((reservoir_dim, T))
        r_rand = np.random.randn(reservoir_dim, T)
        data = np.zeros((input_dim, T))
        result_zero = create_reservoir_states(r_zero, data, rc)
        result_rand = create_reservoir_states(r_rand, data, rc)
        assert not np.allclose(
            result_zero[1 : 1 + r_out_dim, :],
            result_rand[1 : 1 + r_out_dim, :],
        )
