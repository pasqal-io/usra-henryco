"""Unit tests for hqcrc.utils.metrics (vpt and detect_divergence) on hand-computed cases."""

import numpy as np
import pytest

from hqcrc.utils.metrics import detect_divergence, vpt

# One-dimensional series with mean 0 and population std exactly 1, so the normalised
# error at a step is just |pred - data| there.
_UNIT_STD = np.array([[-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0]])
_N = _UNIT_STD.shape[1]


def _diverge_from(data: np.ndarray, step: int, offset: float = 10.0) -> np.ndarray:
    """Copy of data with `offset` added to every dimension from `step` onwards."""
    pred = data.copy()
    pred[:, step:] += offset
    return pred


class TestVPT:
    def test_unit_std_fixture(self):
        assert np.std(_UNIT_STD, axis=1) == pytest.approx([1.0])

    def test_exact_match_returns_full_horizon(self):
        assert vpt(_UNIT_STD, _UNIT_STD.copy(), dt=0.01) == pytest.approx(_N * 0.01)

    def test_error_below_threshold_everywhere_returns_full_horizon(self):
        pred = _UNIT_STD + 0.25
        assert vpt(_UNIT_STD, pred, threshold=0.3, dt=0.01) == pytest.approx(_N * 0.01)

    def test_immediate_divergence_returns_zero(self):
        assert vpt(_UNIT_STD, _UNIT_STD + 10.0, dt=0.01) == 0.0

    @pytest.mark.parametrize("step", [1, 3, _N - 1])
    def test_first_crossing_step_times_dt(self, step):
        pred = _diverge_from(_UNIT_STD, step)
        assert vpt(_UNIT_STD, pred, dt=0.01) == pytest.approx(step * 0.01)

    def test_dt_scales_the_result(self):
        pred = _diverge_from(_UNIT_STD, 5)
        assert vpt(_UNIT_STD, pred, dt=0.5) == pytest.approx(2.5)
        assert vpt(_UNIT_STD, _UNIT_STD, dt=0.5) == pytest.approx(_N * 0.5)

    def test_first_crossing_counts_even_if_the_error_recovers(self):
        pred = _UNIT_STD.copy()
        pred[0, 3] += 10.0
        assert vpt(_UNIT_STD, pred, dt=1.0) == 3.0

    def test_crossing_is_strict(self):
        # Error 0.5 exactly at the threshold is not a crossing; 0.75 later is.
        pred = _UNIT_STD.copy()
        pred[0, 2] += 0.5
        pred[0, 6] += 0.75
        assert vpt(_UNIT_STD, pred, threshold=0.5, dt=1.0) == 6.0

    def test_threshold_moves_the_crossing(self):
        pred = _UNIT_STD + np.linspace(0.0, 0.7, _N)
        # errors: 0, 0.1, 0.2, ..., 0.7
        assert vpt(_UNIT_STD, pred, threshold=0.25, dt=1.0) == 3.0
        assert vpt(_UNIT_STD, pred, threshold=0.45, dt=1.0) == 5.0

    def test_error_is_normalised_per_dimension_and_averaged(self):
        # Dimension 1 is 1000x larger; normalising by each dimension's std makes the
        # scale irrelevant. An error of e (in std units) in one of two dimensions
        # gives a normalised RMSE of e / sqrt(2).
        data = np.vstack([_UNIT_STD[0], 1000.0 * _UNIT_STD[0]])
        small = data.copy()
        small[0, 4:] += 0.4  # 0.4 / sqrt(2) = 0.283 < 0.3
        large = data.copy()
        large[1, 4:] += 1000.0 * 0.5  # 0.5 / sqrt(2) = 0.354 > 0.3
        assert vpt(data, small, dt=1.0) == float(_N)
        assert vpt(data, large, dt=1.0) == 4.0

    @pytest.mark.xfail(
        strict=True,
        reason="vpt returns the full horizon when the error exceeds the threshold at step 0 "
        "but is back below it at the last step (the argmax==0 test cannot tell the cases "
        "apart); the docstring says VPT is the first crossing, here 0.",
    )
    def test_divergence_at_step_zero_then_recovery_returns_zero(self):
        pred = _UNIT_STD.copy()
        pred[0, 0] += 10.0
        assert vpt(_UNIT_STD, pred, dt=1.0) == 0.0

    @pytest.mark.xfail(
        strict=True,
        reason="vpt returns 0 when the error never exceeds the threshold but equals it at "
        "the last step (the full-horizon branch tests a[-1] < threshold, not <=).",
    )
    def test_error_equal_to_threshold_at_the_end_returns_full_horizon(self):
        pred = _UNIT_STD.copy()
        pred[0, -1] += 0.25
        assert vpt(_UNIT_STD, pred, threshold=0.25, dt=1.0) == float(_N)


class TestDetectDivergence:
    # Two dimensions, each with mean 0 and std 1.
    _TRAIN = np.array([[-1.0, 1.0, -1.0, 1.0], [1.0, -1.0, 1.0, -1.0]])

    def test_prediction_inside_the_band_does_not_diverge(self):
        pred = np.full((2, 5), 7.9)
        assert detect_divergence(self._TRAIN, pred, kappa=8.0) == (False, None)

    def test_escape_is_strict(self):
        pred = np.full((2, 5), 8.0)
        assert detect_divergence(self._TRAIN, pred, kappa=8.0) == (False, None)

    def test_first_escape_in_any_dimension(self):
        pred = np.zeros((2, 6))
        pred[1, 3] = -9.0
        pred[0, 5] = 9.0
        assert detect_divergence(self._TRAIN, pred, kappa=8.0) == (True, 3)

    def test_escape_is_measured_from_the_training_mean(self):
        train = self._TRAIN + np.array([[100.0], [0.0]])
        pred = np.array([[100.0, 107.0, 109.0], [0.0, 0.0, 0.0]])
        assert detect_divergence(train, pred, kappa=8.0) == (True, 2)

    def test_kappa_scales_the_band(self):
        pred = np.array([[0.0, 3.0, 0.0], [0.0, 0.0, 0.0]])
        assert detect_divergence(self._TRAIN, pred, kappa=2.0) == (True, 1)
        assert detect_divergence(self._TRAIN, pred, kappa=4.0) == (False, None)

    def test_constant_training_dimension_uses_machine_epsilon(self):
        train = np.vstack([self._TRAIN[0], np.zeros(4)])
        assert detect_divergence(train, np.zeros((2, 3))) == (False, None)
        pred = np.zeros((2, 3))
        pred[1, 2] = 1e-6
        assert detect_divergence(train, pred) == (True, 2)

    def test_accepts_lists_and_returns_builtin_types(self):
        diverged, step = detect_divergence(self._TRAIN.tolist(), [[0.0, 50.0], [0.0, 0.0]])
        assert diverged is True
        assert type(step) is int and step == 1
