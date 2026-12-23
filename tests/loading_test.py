"""Tests for the sweep helpers in hqcrc.flows.loading, on synthetic folders under tmp_path.

load_run and load_outcome_dict are covered by the save/load round trip in saving_test.py.
"""

import json

import numpy as np
import pytest

from hqcrc.flows.loading import _flatten, aggregate_arrays, collect_arrays, collect_runs


def _run_dir(root, ic, combo, seed):
    path = root / f"ic_{ic:02d}" / f"combo_{combo:04d}" / f"seed_{seed}"
    path.mkdir(parents=True, exist_ok=True)
    return path


class TestFlatten:
    def test_nested_scalars_get_dotted_keys(self):
        nested = {"a": 1, "b": {"c": "x", "d": {"e": None, "f": True}}}
        assert _flatten(nested) == {"a": 1, "b.c": "x", "b.d.e": None, "b.d.f": True}

    def test_lists_and_other_values_are_dropped(self):
        assert _flatten({"a": [1, 2], "b": (3,), "c": 2.5}) == {"c": 2.5}


class TestCollectRuns:
    def test_one_row_per_completed_run(self, tmp_path):
        for ic, combo, seed in [(0, 0, 1), (0, 1, 1), (1, 0, 7)]:
            run = _run_dir(tmp_path, ic, combo, seed)
            (run / "metrics.json").write_text(json.dumps({"vpt": 0.1 * combo, "mse": 1.0}))
            (run / "params.json").write_text(
                json.dumps({"s": 0.5, "hyperparameters": {"seed": seed, "layers": [1, 2]}}),
            )
        rows = collect_runs(tmp_path)
        assert [(r["ic_idx"], r["combo_idx"], r["seed"]) for r in rows] == [
            (0, 0, 1),
            (0, 1, 1),
            (1, 0, 7),
        ]
        assert rows[1] == {
            "ic_idx": 0,
            "combo_idx": 1,
            "seed": 1,
            "run_dir": str(tmp_path / "ic_00" / "combo_0001" / "seed_1"),
            "vpt": 0.1,
            "mse": 1.0,
            "p.s": 0.5,
            "p.hyperparameters.seed": 1,
        }

    def test_incomplete_and_unreadable_runs_are_skipped(self, tmp_path):
        _run_dir(tmp_path, 0, 0, 1)  # no metrics.json: still running
        (_run_dir(tmp_path, 0, 1, 1) / "metrics.json").write_text("{not json")
        (_run_dir(tmp_path, 0, 2, 1) / "metrics.json").write_text('{"vpt": 2.0}')
        rows = collect_runs(tmp_path)
        assert [r["combo_idx"] for r in rows] == [2]

    def test_missing_or_unreadable_params_give_metrics_only(self, tmp_path):
        (_run_dir(tmp_path, 0, 0, 1) / "metrics.json").write_text('{"vpt": 1.0}')
        run = _run_dir(tmp_path, 0, 1, 1)
        (run / "metrics.json").write_text('{"vpt": 2.0}')
        (run / "params.json").write_text("{broken")
        rows = collect_runs(tmp_path)
        assert [sorted(r) for r in rows] == [["combo_idx", "ic_idx", "run_dir", "seed", "vpt"]] * 2

    def test_other_folders_are_ignored(self, tmp_path):
        (tmp_path / "summary_plots").mkdir()
        (tmp_path / "manifest.json").write_text("{}")
        other = tmp_path / "ic_00" / "notes" / "seed_1"
        other.mkdir(parents=True)
        (other / "metrics.json").write_text('{"vpt": 1.0}')
        assert collect_runs(tmp_path) == []


@pytest.fixture
def results_tree(tmp_path, monkeypatch):
    """collect_arrays reads ``../results/<data_set>/<sweep_dir>`` relative to the cwd.

    The cwd is set to tmp_path/work, so that resolves to tmp_path/results. Returns the
    sweep folder ``tmp_path/results/lorenz/sweep``.
    """
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    return tmp_path / "results" / "lorenz" / "sweep"


def _write_array(sweep, ic, combo, seed, value, params=None, name="M_arr_fit"):
    run = _run_dir(sweep, ic, combo, seed)
    (run / "arrays").mkdir(exist_ok=True)
    np.save(run / "arrays" / f"{name}.npy", np.full((2, 3), float(value)))
    if params is not None:
        (run / "params.json").write_text(json.dumps(params))


class TestCollectArrays:
    def test_nested_by_combo_then_seed(self, results_tree):
        _write_array(results_tree, 0, 1, 20, 1.0, params={"s": 1.0})
        _write_array(results_tree, 0, 1, 3, 2.0, params={"s": 0.5})
        _write_array(results_tree, 0, 0, 3, 3.0)
        out = collect_arrays("sweep")
        assert list(out) == [0, 1]
        assert list(out[1]) == [3, 20]
        np.testing.assert_array_equal(out[1][20]["M"], np.full((2, 3), 1.0))
        assert out[1][3]["params"] == {"s": 0.5}
        assert out[0][3]["params"] == {}

    def test_runs_without_the_array_are_skipped(self, results_tree):
        _write_array(results_tree, 0, 0, 1, 1.0)
        _run_dir(results_tree, 0, 1, 1)
        _write_array(results_tree, 0, 2, 1, 1.0, name="W_out")
        assert list(collect_arrays("sweep")) == [0]
        assert list(collect_arrays("sweep", name="W_out")) == [2]

    def test_ic_filter_and_later_ics_overwrite(self, results_tree):
        _write_array(results_tree, 0, 0, 1, 1.0)
        _write_array(results_tree, 1, 0, 1, 2.0)
        assert collect_arrays("sweep", ic=0)[0][1]["M"][0, 0] == 1.0
        assert collect_arrays("sweep", ic=1)[0][1]["M"][0, 0] == 2.0
        assert collect_arrays("sweep")[0][1]["M"][0, 0] == 2.0

    def test_data_set_selects_the_results_subfolder(self, results_tree, tmp_path):
        ds = tmp_path / "results" / "doublescroll" / "sweep"
        _write_array(ds, 0, 5, 1, 1.0)
        assert collect_arrays("sweep") == {}
        assert list(collect_arrays("sweep", data_set="doublescroll")) == [5]


def _entry(value, s, n_layers):
    return {
        "M": np.array([[value, value + 1.0]]),
        "params": {"s": s, "layer_pulses": {"n_layers": n_layers}},
    }


_NESTED = {
    0: {1: _entry(0.0, 1.0, 1), 2: _entry(10.0, 0.5, 1)},
    1: {1: _entry(20.0, 1.0, 2), 2: _entry(30.0, 0.5, 2)},
}


class TestAggregateArrays:
    def test_all(self):
        out = aggregate_arrays(_NESTED)
        np.testing.assert_array_equal(out, [0, 1, 10, 11, 20, 21, 30, 31])

    def test_by_combo(self):
        out = aggregate_arrays(_NESTED, by="combo")
        assert list(out) == [0, 1]
        np.testing.assert_array_equal(out[1], [20, 21, 30, 31])

    def test_by_seed(self):
        out = aggregate_arrays(_NESTED, by="seed")
        assert list(out) == [1, 2]
        np.testing.assert_array_equal(out[2], [10, 11, 30, 31])

    def test_by_s(self):
        out = aggregate_arrays(_NESTED, by="s")
        assert list(out) == [0.5, 1.0]
        np.testing.assert_array_equal(out[0.5], [10, 11, 30, 31])

    def test_by_n_layers(self):
        out = aggregate_arrays(_NESTED, by="n_layers")
        assert list(out) == [1, 2]
        np.testing.assert_array_equal(out[1], [0, 1, 10, 11])

    def test_stack_instead_of_flatten(self):
        out = aggregate_arrays(_NESTED, by="combo", flatten=False)
        assert out[0].shape == (2, 1, 2)
        assert aggregate_arrays(_NESTED, flatten=False).shape == (4, 1, 2)

    def test_unknown_grouping(self):
        with pytest.raises(ValueError, match="by must be one of"):
            aggregate_arrays(_NESTED, by="ic")
