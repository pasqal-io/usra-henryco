"""Unit tests for hqcrc.utils.signals on hand-computed cases."""

import numpy as np
import pytest

from hqcrc.utils.signals import (
    dft_corr_graphs,
    dft_graphs,
    lowpass_filter,
    rolling_mean,
    wiener_filter_smooth,
)

# Eight shots of three qubits: qubit 0 always 1, qubit 1 always 0, qubit 2 alternates.
_OUTCOMES = np.array([[1, 0, i % 2] for i in range(8)], dtype=float)


class TestDftGraphs:
    def test_single_qubit_entries(self):
        # ifft of a constant column of ones is (1, 0, ..., 0); of zeros, all zeros; of
        # 0,1,0,1,... it is 0.5 at k=0 and -0.5 at k=n/2. The mean over the 8 rows gives
        # 1/8, 0 and 1/8.
        out = dft_graphs(_OUTCOMES, [0, 1, 2])
        assert out.shape == (3, 1)
        np.testing.assert_allclose(out.ravel(), [1 / 8, 0.0, 1 / 8], atol=1e-15)

    def test_order_raises_the_magnitudes(self):
        out = dft_graphs(_OUTCOMES, [2], order=2)
        np.testing.assert_allclose(out.ravel(), [2 * 0.25 / 8])

    def test_groups_average_their_qubits(self):
        out = dft_graphs(_OUTCOMES, [[0, 1], [0, 2], [1]])
        assert out.shape == (3, 1)
        np.testing.assert_allclose(out.ravel(), [1 / 16, 1 / 8, 0.0], atol=1e-15)

    def test_entry_order_follows_the_graph(self):
        np.testing.assert_allclose(dft_graphs(_OUTCOMES, [1, 0]).ravel(), [0.0, 1 / 8])


class TestDftCorrGraphs:
    def test_constant_columns(self):
        # The 2-D ifft of an all-ones (8, 2) block is 1 at (0, 0) and 0 elsewhere; of
        # [ones, zeros] it is 0.5 at (0, 0) and (0, 1). The mean of |.| over the 16
        # entries is 1/16 in both cases.
        out = dft_corr_graphs(_OUTCOMES, [[0, 0], [1, 1], [0, 1]])
        assert out.shape == (3, 1)
        np.testing.assert_allclose(out.ravel(), [1 / 16, 0.0, 1 / 16], atol=1e-15)

    def test_alternating_column(self):
        # Column 2 alternates 0,1: its 1-D ifft is 0.5 at k=0 and -0.5 at k=4; paired with
        # itself, the (8, 2) block's 2-D ifft is 0.5 at (0, 0) and -0.5 at (4, 0).
        out = dft_corr_graphs(_OUTCOMES, [[2, 2]])
        np.testing.assert_allclose(out.ravel(), [1 / 16], atol=1e-15)


class TestRollingMean:
    def test_one_dimensional(self):
        np.testing.assert_allclose(rolling_mean(np.array([1.0, 2, 3, 4]), 2), [1.5, 2.5, 3.5])

    def test_along_an_axis(self):
        arr = np.array([[1.0, 2, 3, 4], [0, 0, 3, 3]])
        np.testing.assert_allclose(rolling_mean(arr, 3, axis=1), [[2, 3], [1, 2]])
        np.testing.assert_allclose(rolling_mean(arr, 2, axis=0), [[0.5, 1, 3, 3.5]])


class TestLowpassFilter:
    def test_step_response_is_an_exponential_approach(self):
        cutoff, dt = 2.0, 0.1
        x = np.ones(20)
        x[0] = 0.0
        t = np.arange(20) * dt
        np.testing.assert_allclose(lowpass_filter(x, cutoff, dt), 1 - np.exp(-cutoff * t))

    def test_constant_signal_is_unchanged(self):
        np.testing.assert_allclose(lowpass_filter(np.full(5, 3.0), 1.0, 0.1), 3.0)

    def test_initial_value(self):
        out = lowpass_filter(np.zeros(4), 1.0, 1.0, x0=2.0)
        np.testing.assert_allclose(out, 2.0 * np.exp(-np.arange(4.0)))

    def test_rows_of_a_2d_signal_are_filtered_independently(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal((3, 30))
        out = lowpass_filter(x, 5.0, 0.01)
        for row in range(3):
            np.testing.assert_allclose(out[row], lowpass_filter(x[row], 5.0, 0.01))

    def test_2d_initial_values(self):
        out = lowpass_filter(np.zeros((2, 3)), 1.0, 1.0, x0=np.array([1.0, -1.0]))
        np.testing.assert_allclose(out[:, 0], [1.0, -1.0])
        np.testing.assert_allclose(out[1], -np.exp(-np.arange(3.0)))

    def test_accepts_lists_and_returns_floats(self):
        out = lowpass_filter([0, 1, 1], 1.0, 1.0)
        assert out.dtype == float

    @pytest.mark.parametrize(("cutoff", "dt", "message"), [(0, 1, "cutoff"), (1, -1, "dt")])
    def test_rejects_non_positive_parameters(self, cutoff, dt, message):
        with pytest.raises(ValueError, match=f"{message} must be positive"):
            lowpass_filter(np.ones(3), cutoff, dt)


class TestWienerFilterSmooth:
    _X = np.sin(np.linspace(0, 8 * np.pi, 64)).reshape(1, -1) * np.array([[1.0], [2.0]])

    def test_shape_is_kept(self):
        assert wiener_filter_smooth(self._X, dt=0.1, sigma=0.1).shape == self._X.shape

    def test_noise_floor_above_the_signal_removes_everything(self):
        np.testing.assert_array_equal(wiener_filter_smooth(self._X, dt=0.1, sigma=1e3), 0.0)

    def test_zero_noise_returns_the_signal(self):
        out = wiener_filter_smooth(self._X, dt=0.1, sigma=0.0)
        np.testing.assert_allclose(out, self._X, atol=1e-6)
