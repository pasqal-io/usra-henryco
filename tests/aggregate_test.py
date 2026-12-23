"""Tests for scripts/aggregate.py, on small synthetic sweep folders under tmp_path."""

import json
import logging
import sys

import numpy as np
import pandas as pd
import pytest

from hqcrc.flows.loading import collect_runs
from scripts import aggregate
from scripts.aggregate import _sweep_param_cols


def _params(seed, leak_rate, n_layers, s, meas_radius):
    return {
        "output_dir": f"run_seed{seed}",
        "dataset": {"name": "lorenz", "dt": 0.01, "total_steps": 50},
        "normalization": "abs",
        "s": s,
        "hyperparameters": {"n_qubits": 2, "seed": seed, "leak_rate": leak_rate},
        "layer_pulses": {"n_layers": n_layers},
        "measurement_collection": {"meas_style": "full"},
        "reservoirs": {"meas_radius": meas_radius, "res": "res"},
        "normalization_constant": 1.0,
    }


def _write_sweep(root, combos, seeds, vpt):
    """Write ic_00/combo_*/seed_*/{metrics,params}.json; vpt(combo_idx, seed) -> float."""
    for combo_idx, combo in enumerate(combos):
        for seed in seeds:
            run_dir = root / "ic_00" / f"combo_{combo_idx:04d}" / f"seed_{seed}"
            run_dir.mkdir(parents=True)
            (run_dir / "metrics.json").write_text(
                json.dumps({"vpt": vpt(combo_idx, seed), "mse": 0.1, "fitting_time": 1.0}),
            )
            (run_dir / "params.json").write_text(json.dumps(_params(seed, **combo)))
    return root


def _frame(sweep_dir):
    df = pd.DataFrame(collect_runs(sweep_dir))
    df.columns = [c[2:] if c.startswith("p.") else c for c in df.columns]
    return df


_COMBOS = [
    {"leak_rate": 0.5, "n_layers": 1, "s": 1.0, "meas_radius": 15},
    {"leak_rate": 0.5, "n_layers": 2, "s": 0.045, "meas_radius": 15},
    {"leak_rate": 0.7, "n_layers": 1, "s": 1.0, "meas_radius": 5},
]


class TestSweepParamCols:
    def test_seed_is_not_an_axis(self, tmp_path):
        df = _frame(_write_sweep(tmp_path, _COMBOS, [1, 2, 3], lambda c, s: 1.0))
        assert "hyperparameters.seed" in df.columns
        assert "hyperparameters.seed" not in _sweep_param_cols(df)

    def test_axes_outside_hyperparameters_are_found(self, tmp_path):
        df = _frame(_write_sweep(tmp_path, _COMBOS, [1, 2], lambda c, s: 1.0))
        assert set(_sweep_param_cols(df)) == {
            "s",
            "hyperparameters.leak_rate",
            "layer_pulses.n_layers",
            "reservoirs.meas_radius",
        }

    def test_constant_and_bookkeeping_columns_are_not_axes(self, tmp_path):
        df = _frame(_write_sweep(tmp_path, _COMBOS, [1, 2], lambda c, s: 1.0))
        axes = _sweep_param_cols(df)
        for col in [
            "hyperparameters.n_qubits",
            "measurement_collection.meas_style",
            "reservoirs.res",
            "output_dir",
            "seed",
            "combo_idx",
            "vpt",
        ]:
            assert col not in axes

    def test_grouping_averages_over_seeds(self, tmp_path):
        def vpt(combo_idx, seed):
            return 10.0 * combo_idx + seed

        df = _frame(_write_sweep(tmp_path, _COMBOS, [1, 2, 3], vpt))
        means = df.groupby(_sweep_param_cols(df), dropna=False)["vpt"].mean()
        assert len(means) == len(_COMBOS)
        assert sorted(means.to_list()) == [2.0, 12.0, 22.0]


class TestMain:
    def test_top_combos_are_means_over_seeds(self, tmp_path, monkeypatch, capsys):
        def vpt(combo_idx, seed):
            return 10.0 * combo_idx + seed

        sweep = _write_sweep(tmp_path / "sweep", _COMBOS, [1, 2, 3], vpt)
        monkeypatch.setattr(sys, "argv", ["aggregate.py", "--sweep-dir", str(sweep)])
        aggregate.main()

        out = capsys.readouterr().out
        top = out.split("averaged over seeds & ICs):")[1].split("Summary plots")[0]
        rows = [line for line in top.strip().splitlines()[1:] if line.strip()]
        assert len(rows) == len(_COMBOS)
        assert rows[0].split()[-1] == "22.0"
        assert (sweep / "summary.csv").exists()
        assert (sweep / "summary_plots" / "vpt_vs_layer_pulses_n_layers.png").exists()
        assert not (sweep / "summary_plots" / "vpt_vs_hyperparameters_seed.png").exists()


def _aggregate(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["aggregate.py", *argv])
    aggregate.main()


def _vpt(combo_idx, seed):
    return 10.0 * combo_idx + seed


class TestMainOutputs:
    def test_plot_files(self, tmp_path, monkeypatch):
        sweep = _write_sweep(tmp_path / "sweep", _COMBOS, [1, 2, 3], _vpt)
        _aggregate(monkeypatch, "--sweep-dir", str(sweep))
        assert sorted(p.name for p in (sweep / "summary_plots").iterdir()) == [
            "fitting_time_hist.png",
            "vpt_heatmap.png",
            "vpt_seed_variance.png",
            "vpt_vs_hyperparameters_leak_rate.png",
            "vpt_vs_layer_pulses_n_layers.png",
            "vpt_vs_reservoirs_meas_radius.png",
            "vpt_vs_s.png",
        ]

    def test_summary_csv(self, tmp_path, monkeypatch):
        sweep = _write_sweep(tmp_path / "sweep", _COMBOS, [1, 2], _vpt)
        _aggregate(monkeypatch, "--sweep-dir", str(sweep))
        summary = pd.read_csv(sweep / "summary.csv")
        assert len(summary) == len(_COMBOS) * 2
        assert {"vpt", "mse", "combo_idx", "seed", "s", "hyperparameters.leak_rate"} <= set(
            summary.columns,
        )
        assert not any(c.startswith("p.") for c in summary.columns)
        assert sorted(summary["vpt"]) == sorted(_vpt(c, s) for c in range(3) for s in (1, 2))

    def test_output_plots_folder(self, tmp_path, monkeypatch):
        sweep = _write_sweep(tmp_path / "sweep", _COMBOS, [1, 2], _vpt)
        plots = tmp_path / "elsewhere" / "plots"
        _aggregate(monkeypatch, "--sweep-dir", str(sweep), "--output-plots", str(plots))
        assert (plots / "vpt_heatmap.png").exists()
        assert not (sweep / "summary_plots").exists()
        assert (sweep / "summary.csv").exists()

    def test_one_axis_gives_no_heatmap(self, tmp_path, monkeypatch):
        combos = [dict(_COMBOS[0], leak_rate=lr) for lr in (0.1, 0.2)]
        sweep = _write_sweep(tmp_path / "sweep", combos, [1, 2], _vpt)
        _aggregate(monkeypatch, "--sweep-dir", str(sweep))
        names = {p.name for p in (sweep / "summary_plots").iterdir()}
        assert "vpt_vs_hyperparameters_leak_rate.png" in names
        assert "vpt_heatmap.png" not in names

    def test_no_axes_gives_no_ranking_and_no_axis_plots(self, tmp_path, monkeypatch, capsys):
        sweep = _write_sweep(tmp_path / "sweep", _COMBOS[:1], [1, 2], _vpt)
        _aggregate(monkeypatch, "--sweep-dir", str(sweep))
        assert "Top-10" not in capsys.readouterr().out
        assert sorted(p.name for p in (sweep / "summary_plots").iterdir()) == [
            "fitting_time_hist.png",
        ]

    def test_single_seed_gives_no_seed_variance_plot(self, tmp_path, monkeypatch):
        sweep = _write_sweep(tmp_path / "sweep", _COMBOS, [1], _vpt)
        _aggregate(monkeypatch, "--sweep-dir", str(sweep))
        assert not (sweep / "summary_plots" / "vpt_seed_variance.png").exists()

    def test_too_few_runs_aborts(self, tmp_path, monkeypatch, caplog):
        sweep = _write_sweep(tmp_path / "sweep", _COMBOS, [1], _vpt)
        with caplog.at_level(logging.ERROR), pytest.raises(SystemExit) as exc:
            _aggregate(monkeypatch, "--sweep-dir", str(sweep), "--min-jobs", "4")
        assert exc.value.code == 1
        assert "Only 3 completed runs found (--min-jobs=4)" in caplog.text
        assert not (sweep / "summary.csv").exists()

    def test_empty_sweep_aborts(self, tmp_path, monkeypatch):
        (tmp_path / "sweep").mkdir()
        with pytest.raises(SystemExit):
            _aggregate(monkeypatch, "--sweep-dir", str(tmp_path / "sweep"))


class TestPlotBestK:
    def test_top_k_runs_by_vpt(self, tmp_path, monkeypatch, caplog):
        sweep = _write_sweep(tmp_path / "sweep", _COMBOS, [1, 2, 3], _vpt)
        for seed in (3, 2):  # the two best runs: combo 2, seeds 3 and 2
            arrays = sweep / "ic_00" / "combo_0002" / f"seed_{seed}" / "arrays"
            arrays.mkdir()
            np.save(arrays / "predictions.npy", np.zeros((3, 5)))
        with caplog.at_level(logging.WARNING):
            _aggregate(monkeypatch, "--sweep-dir", str(sweep), "--plot-best-k", "3")
        best = sorted(p.name for p in (sweep / "summary_plots").glob("best_pred_*"))
        assert best == ["best_pred_combo0002_seed2.png", "best_pred_combo0002_seed3.png"]
        assert "predictions.npy not found" in caplog.text
        assert "seed_1" in caplog.text

    def test_off_by_default(self, tmp_path, monkeypatch):
        sweep = _write_sweep(tmp_path / "sweep", _COMBOS, [1], _vpt)
        arrays = sweep / "ic_00" / "combo_0002" / "seed_1" / "arrays"
        arrays.mkdir()
        np.save(arrays / "predictions.npy", np.zeros((3, 5)))
        _aggregate(monkeypatch, "--sweep-dir", str(sweep))
        assert not list((sweep / "summary_plots").glob("best_pred_*"))


def test_missing_pandas_raises_import_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "pandas", None)
    with pytest.raises(ImportError, match="pandas is required"):
        aggregate._require_pandas()


@pytest.fixture(autouse=True)
def _no_results_dir(tmp_path, monkeypatch):
    """Never let these tests touch the repository's results/ folder."""
    monkeypatch.chdir(tmp_path)
