"""Round-trip tests for hqcrc.flows.saving.save_run and hqcrc.flows.loading.load_run.

A tiny HQCRC is fitted with ``fit(outcome_dict=...)`` (no circuit execution), saved with
``save_run`` into ``tmp_path`` and read back with ``load_run``.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from hqcrc.flows.loading import load_outcome_dict, load_run
from hqcrc.flows.saving import save_run
from hqcrc.hqcrc import HQCRC
from hqcrc.utils.metrics import vpt
from tests.hqcrc_test import (
    _make_fit_hyperparams,
    _make_fit_outcome_dict,
    _make_layers,
    _make_measurement,
    _make_reservoirs,
)

_N_QUBITS = 4
_TEST_LENGTH = 8
_DIVERGE_AT = 5

# Files listed in the README's "Outputs" section.
_METRIC_KEYS = {
    "vpt",
    "vpt_steps",
    "dt",
    "vpt_threshold",
    "mse",
    "fitting_time",
    "prediction_time",
}
_DEFAULT_ARRAYS = {"W_out", "predictions", "test_ground_truth", "r_fit"}


def _fitted_model(tmp_path: Path, **hp_kwargs) -> HQCRC:
    hp = _make_fit_hyperparams(_N_QUBITS, path=str(tmp_path / "hp"), **hp_kwargs)
    model = HQCRC(
        hyperparameters=hp,
        layer_pulses=_make_layers(input_dim=1),
        measurement_collection=_make_measurement(_N_QUBITS),
        reservoirs=_make_reservoirs(),
        data=np.random.default_rng(3).standard_normal((1, 20)),
    )
    model.fit(outcome_dict=_make_fit_outcome_dict(hp.train_length, _N_QUBITS))
    return model


def _forecast() -> tuple[np.ndarray, np.ndarray]:
    """(predictions, ground truth): exact up to step _DIVERGE_AT, far off after it."""
    truth = np.random.default_rng(0).standard_normal((1, _TEST_LENGTH))
    pred = truth.copy()
    pred[:, _DIVERGE_AT:] += 100.0
    return pred, truth


def _save(model: HQCRC, run_dir: Path, **flags) -> dict:
    pred, truth = _forecast()
    plot_data = np.random.default_rng(1).standard_normal((1, 20))
    params = {"dataset": {"name": "synthetic"}, "s": 0.5, "where": Path("somewhere")}
    return save_run(model, pred, truth, plot_data, run_dir, params, **flags)


def _tree(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


@pytest.fixture(autouse=True)
def _agg_backend(monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")


@pytest.fixture
def model(tmp_path):
    return _fitted_model(tmp_path)


class TestSaveRun:
    def test_default_outputs(self, model, tmp_path):
        run_dir = tmp_path / "run" / "nested"
        _save(model, run_dir)
        assert _tree(run_dir) == {
            "params.json",
            "metrics.json",
            "arrays/W_out.npy",
            "arrays/predictions.npy",
            "arrays/test_ground_truth.npy",
            "arrays/r_fit.npy",
            "arrays/outcome_fit.pkl",
            "plots/timeseries.png",
        }
        assert (run_dir / "plots" / "timeseries.png").stat().st_size > 0

    def test_metrics(self, model, tmp_path):
        model.fitting_time, model.prediction_time = 1.5, 2.5
        metrics = _save(model, tmp_path / "run")
        assert set(metrics) == _METRIC_KEYS
        assert metrics["vpt"] == pytest.approx(_DIVERGE_AT * 0.01)
        assert metrics["vpt_steps"] == _DIVERGE_AT
        assert metrics["dt"] == 0.01
        assert metrics["vpt_threshold"] == 0.3
        pred, truth = _forecast()
        assert metrics["mse"] == pytest.approx(np.mean((truth - pred) ** 2))
        assert metrics["fitting_time"] == 1.5 and metrics["prediction_time"] == 2.5
        assert json.loads((tmp_path / "run" / "metrics.json").read_text()) == metrics

    def test_vpt_uses_hyperparameters_dt_and_threshold(self, tmp_path):
        model = _fitted_model(tmp_path, dt=0.5, lpf_dt=0.01, vpt_threshold=1e6)
        metrics = _save(model, tmp_path / "run")
        pred, truth = _forecast()
        assert metrics["vpt"] == pytest.approx(vpt(truth, pred, threshold=1e6, dt=0.5))
        assert metrics["vpt"] == pytest.approx(_TEST_LENGTH * 0.5)
        assert metrics["vpt_steps"] == _TEST_LENGTH

    def test_params_are_written_with_non_json_values_as_strings(self, model, tmp_path):
        _save(model, tmp_path / "run")
        params = json.loads((tmp_path / "run" / "params.json").read_text())
        assert params == {"dataset": {"name": "synthetic"}, "s": 0.5, "where": "somewhere"}

    def test_no_plots(self, model, tmp_path):
        _save(model, tmp_path / "run", save_plots=False)
        assert not (tmp_path / "run" / "plots").exists()
        assert (tmp_path / "run" / "arrays" / "W_out.npy").exists()

    def test_no_arrays_skips_outcome_fit_too(self, model, tmp_path):
        _save(model, tmp_path / "run", save_arrays=False, save_M_arr=True)
        assert not (tmp_path / "run" / "arrays").exists()
        assert _tree(tmp_path / "run") == {"params.json", "metrics.json", "plots/timeseries.png"}

    def test_no_outcome_fit(self, model, tmp_path):
        _save(model, tmp_path / "run", save_outcome_fit=False)
        assert not (tmp_path / "run" / "arrays" / "outcome_fit.pkl").exists()
        assert load_outcome_dict(tmp_path / "run") is None

    def test_outcome_fit_skipped_when_the_model_has_none(self, model, tmp_path):
        model.outcome_fit = None
        _save(model, tmp_path / "run")
        assert not (tmp_path / "run" / "arrays" / "outcome_fit.pkl").exists()

    def test_M_arr_only_on_request(self, model, tmp_path):
        _save(model, tmp_path / "default")
        assert not (tmp_path / "default" / "arrays" / "M_arr_fit.npy").exists()
        _save(model, tmp_path / "with_M", save_M_arr=True)
        saved = np.load(tmp_path / "with_M" / "arrays" / "M_arr_fit.npy")
        np.testing.assert_array_equal(saved, model.M_arr_fit)


class TestLoadRun:
    def test_round_trip(self, model, tmp_path):
        model.fitting_time = 0.25
        metrics = _save(model, tmp_path / "run", save_M_arr=True)
        loaded = load_run(tmp_path / "run")

        assert set(loaded) == {"params", "metrics", "arrays", "outcome_fit"}
        assert loaded["metrics"] == metrics
        assert loaded["params"]["s"] == 0.5
        assert set(loaded["arrays"]) == _DEFAULT_ARRAYS | {"M_arr_fit"}
        pred, truth = _forecast()
        np.testing.assert_array_equal(loaded["arrays"]["W_out"], model.W_out)
        np.testing.assert_array_equal(loaded["arrays"]["r_fit"], model.r_fit)
        np.testing.assert_array_equal(loaded["arrays"]["M_arr_fit"], model.M_arr_fit)
        np.testing.assert_array_equal(loaded["arrays"]["predictions"], pred)
        np.testing.assert_array_equal(loaded["arrays"]["test_ground_truth"], truth)
        assert loaded["outcome_fit"] == model.outcome_fit

    def test_loaded_outcome_fit_replays_fit(self, model, tmp_path):
        _save(model, tmp_path / "run")
        outcome = load_run(tmp_path / "run")["outcome_fit"]
        replay = _fitted_model(tmp_path / "replay")
        replay.fit(outcome_dict=outcome)
        np.testing.assert_array_equal(replay.W_out, model.W_out)
        np.testing.assert_array_equal(replay.states, model.states)

    def test_missing_files_are_left_out(self, model, tmp_path):
        _save(model, tmp_path / "run", save_arrays=False)
        loaded = load_run(tmp_path / "run")
        assert set(loaded) == {"params", "metrics", "outcome_fit"}
        assert loaded["outcome_fit"] is None

    def test_empty_directory(self, tmp_path):
        assert load_run(tmp_path) == {"outcome_fit": None}
