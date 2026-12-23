import numpy as np
import pytest

from hqcrc.data.chaotic import double_scroll, mackey_glass, narma, normalize_l2


class TestDoubleScroll:
    def test_shape_and_finite(self):
        x = double_scroll(100, transient=50.0)
        assert x.shape == (3, 100)
        assert np.all(np.isfinite(x))

    def test_deterministic(self):
        assert np.allclose(double_scroll(50, transient=10.0), double_scroll(50, transient=10.0))

    def test_params_override_defaults(self):
        a = double_scroll(50, transient=10.0)
        b = double_scroll(50, transient=10.0, R4=0.2)
        assert not np.allclose(a, b)


class TestNormalizeL2:
    def test_max_l2_norm_on_training_window_equals_s(self):
        rng = np.random.default_rng(0)
        data = rng.normal(size=(3, 200))
        u = normalize_l2(data, 0.3, t_train=150)
        assert np.isclose(np.linalg.norm(u[:, :150], axis=0).max(), 0.3)

    def test_single_global_scale(self):
        rng = np.random.default_rng(1)
        data = rng.normal(size=(3, 50))
        u = normalize_l2(data, 1.0, t_train=50)
        ratio = u / data
        assert np.allclose(ratio, ratio.flat[0])


class TestMackeyGlass:
    def test_shape_and_range(self):
        x = mackey_glass(200, discard=100)
        assert x.shape == (1, 200)
        assert np.all(np.isfinite(x))
        # Standard parameters keep the orbit in a bounded positive band.
        assert x.min() > 0.0 and x.max() < 2.0

    def test_deterministic(self):
        assert np.allclose(mackey_glass(50, discard=10), mackey_glass(50, discard=10))

    def test_rejects_delay_smaller_than_step(self):
        with pytest.raises(ValueError):
            mackey_glass(10, tau=0.0)


class TestNarma:
    def test_shape_and_input_support(self):
        d = narma(300, seed=0)
        assert d.shape == (2, 300)
        u, y = d
        assert u.min() >= 0.0 and u.max() <= 0.5
        assert np.all(np.isfinite(y))

    def test_seed_controls_reproducibility(self):
        assert np.allclose(narma(50, seed=1), narma(50, seed=1))
        assert not np.allclose(narma(50, seed=1), narma(50, seed=2))

    def test_recurrence_matches_definition(self):
        u, y = narma(60, order=10, seed=3, discard=0)
        t = 40
        expected = 0.3 * y[t] + 0.05 * y[t] * y[t - 9 : t + 1].sum() + 1.5 * u[t - 9] * u[t] + 0.1
        assert y[t + 1] == pytest.approx(expected)
