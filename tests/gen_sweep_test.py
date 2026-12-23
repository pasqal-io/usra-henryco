"""Tests for scripts/gen_sweep.py."""

import json
import logging
import sys
from pathlib import Path

import pytest

from scripts import gen_sweep
from scripts.gen_sweep import _deep_merge, _set_dotted, expand_grid, generate_sweep

_BASE_CFG = {
    "dataset": {"total_steps": 50},
    "hyperparameters": {"n_qubits": 2, "train_length": 20},
}


def _spec(seeds, output_root):
    return {
        "sweep_name": "unit",
        "base_config": "unused.yaml",
        "output_root": str(output_root),
        "seeds": seeds,
        "grid": {"hyperparameters.n_qubits": [2, 3]},
    }


class TestGenerateSweep:
    def test_writes_one_config_per_job_and_a_manifest(self, tmp_path):
        out = tmp_path / "gen"
        out.mkdir()
        manifest = generate_sweep(_spec([1, 2], tmp_path / "res"), _BASE_CFG, out)
        assert manifest["n_jobs"] == 4
        assert sorted(p.name for p in out.glob("job_*.json")) == [
            f"job_{i:04d}.json" for i in range(4)
        ]
        on_disk = json.loads((out / "manifest.json").read_text())
        assert on_disk["n_jobs"] == 4

    def test_regenerating_a_smaller_sweep_removes_stale_jobs(self, tmp_path, caplog):
        out = tmp_path / "gen"
        out.mkdir()
        generate_sweep(_spec([1, 2, 3], tmp_path / "res"), _BASE_CFG, out)
        assert len(list(out.glob("job_*.json"))) == 6

        with caplog.at_level(logging.WARNING, logger="scripts.gen_sweep"):
            manifest = generate_sweep(_spec([1], tmp_path / "res"), _BASE_CFG, out)

        assert manifest["n_jobs"] == 2
        assert sorted(p.name for p in out.glob("job_*.json")) == ["job_0000.json", "job_0001.json"]
        assert json.loads((out / "manifest.json").read_text())["n_jobs"] == 2
        assert "Removed 6 existing job_*.json file(s) and manifest.json" in caplog.text

    def test_other_files_in_the_output_folder_are_kept(self, tmp_path):
        out = tmp_path / "gen"
        out.mkdir()
        (out / "notes.txt").write_text("keep me")
        (out / "job_extra.yaml").write_text("keep me too")
        generate_sweep(_spec([1], tmp_path / "res"), _BASE_CFG, out)
        assert (out / "notes.txt").read_text() == "keep me"
        assert (out / "job_extra.yaml").exists()

    def test_first_run_into_an_empty_folder_logs_no_warning(self, tmp_path, caplog):
        out = tmp_path / "gen"
        out.mkdir()
        with caplog.at_level(logging.WARNING, logger="scripts.gen_sweep"):
            generate_sweep(_spec([1], tmp_path / "res"), _BASE_CFG, out)
        assert "Removed" not in caplog.text

    def test_dry_run_neither_writes_nor_removes(self, tmp_path):
        out = tmp_path / "gen"
        out.mkdir()
        generate_sweep(_spec([1, 2, 3], tmp_path / "res"), _BASE_CFG, out)
        before = sorted(p.name for p in out.iterdir())
        manifest = generate_sweep(_spec([1], tmp_path / "res"), _BASE_CFG, out, dry_run=True)
        assert manifest["n_jobs"] == 2
        assert sorted(p.name for p in out.iterdir()) == before


class TestExpandGrid:
    def test_empty_grid_is_one_empty_combo(self):
        assert expand_grid({}) == [{}]
        assert expand_grid(None, None) == [{}]

    def test_grid_is_a_cartesian_product(self):
        combos = expand_grid({"a": [1, 2], "b": ["x", "y", "z"]})
        assert len(combos) == 6
        assert combos[:3] == [{"a": 1, "b": "x"}, {"a": 1, "b": "y"}, {"a": 1, "b": "z"}]

    def test_paired_keys_are_zipped(self):
        paired = [{"t": [1430, 1480], "p": [250, 200]}]
        assert expand_grid({}, paired) == [{"t": 1430, "p": 250}, {"t": 1480, "p": 200}]

    def test_paired_groups_combine_with_the_grid_and_each_other(self):
        paired = [{"t": [1, 2], "p": [3, 4]}, {"u": [5, 6, 7]}]
        combos = expand_grid({"a": [0, 1]}, paired)
        assert len(combos) == 2 * 2 * 3
        assert combos[0] == {"a": 0, "t": 1, "p": 3, "u": 5}
        assert {"a": 1, "t": 2, "p": 4, "u": 7} in combos
        assert {"a": 0, "t": 1, "p": 4, "u": 5} not in combos

    def test_paired_lists_must_have_equal_lengths(self):
        with pytest.raises(ValueError, match="paired group 1 has mismatched list lengths"):
            expand_grid({}, [{"a": [1]}, {"b": [1, 2], "c": [1]}])


class TestMergeHelpers:
    def test_set_dotted_creates_missing_levels(self):
        d = {"a": {"keep": 1}}
        _set_dotted(d, "a.b.c", 5)
        _set_dotted(d, "top", 6)
        assert d == {"a": {"keep": 1, "b": {"c": 5}}, "top": 6}

    def test_deep_merge_does_not_touch_the_base(self):
        base = {"a": {"x": 1, "y": 2}, "b": [1]}
        merged = _deep_merge(base, {"a": {"y": 3, "z": 4}, "b": [2], "c": 5})
        assert merged == {"a": {"x": 1, "y": 3, "z": 4}, "b": [2], "c": 5}
        assert base == {"a": {"x": 1, "y": 2}, "b": [1]}

    def test_deep_merge_replaces_a_scalar_with_a_dict(self):
        assert _deep_merge({"a": 1}, {"a": {"b": 2}}) == {"a": {"b": 2}}


def _job(out: Path, job_id: int) -> dict:
    return json.loads((out / f"job_{job_id:04d}.json").read_text())


class TestGenerateSweepJobs:
    _BASE = {
        "dataset": {"name": "lorenz", "initial_conditions": [1.0, 2.0, 3.0]},
        "hyperparameters": {"n_qubits": 2, "train_length": 20, "leak_rate": 0.6},
        "reservoirs": {"meas_radius": 15, "res": "res"},
    }

    def _spec(self, tmp_path, **extra):
        spec = {
            "sweep_name": "unit",
            "base_config": "base.yaml",
            "output_root": str(tmp_path / "res"),
            "seeds": [5, 6],
            "grid": {"hyperparameters.leak_rate": [0.3, 0.7]},
        }
        spec.update(extra)
        return spec

    def test_job_order_is_ic_then_combo_then_seed(self, tmp_path):
        spec = self._spec(tmp_path, initial_conditions=[[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]])
        manifest = generate_sweep(spec, self._BASE, tmp_path)
        order = [(j["ic_idx"], j["combo_idx"], j["seed"]) for j in manifest["jobs"]]
        assert order == [(i, c, s) for i in (0, 1) for c in (0, 1) for s in (5, 6)]
        assert [j["job_id"] for j in manifest["jobs"]] == list(range(8))

    def test_job_config_contents(self, tmp_path):
        generate_sweep(self._spec(tmp_path), self._BASE, tmp_path)
        job = _job(tmp_path, 3)  # combo 1, seed 6
        assert job["hyperparameters"] == {
            "n_qubits": 2,
            "train_length": 20,
            "leak_rate": 0.7,
            "seed": 6,
        }
        assert job["reservoirs"] == self._BASE["reservoirs"]
        assert job["output_dir"] == str(
            tmp_path / "res" / "unit" / "ic_00" / "combo_0001" / "seed_6",
        )
        assert self._BASE["hyperparameters"]["leak_rate"] == 0.6  # base left untouched

    def test_swept_initial_conditions_replace_the_base_ones(self, tmp_path):
        spec = self._spec(tmp_path, initial_conditions=[[9.0, 9.0, 9.0]], seeds=[1])
        generate_sweep(spec, self._BASE, tmp_path)
        assert _job(tmp_path, 0)["dataset"]["initial_conditions"] == [9.0, 9.0, 9.0]

    def test_base_initial_conditions_kept_when_not_swept(self, tmp_path):
        manifest = generate_sweep(self._spec(tmp_path), self._BASE, tmp_path)
        assert manifest["n_ics"] == 1
        assert _job(tmp_path, 0)["dataset"]["initial_conditions"] == [1.0, 2.0, 3.0]

    def test_total_steps_default_is_twice_train_length_plus_ten(self, tmp_path):
        generate_sweep(self._spec(tmp_path), self._BASE, tmp_path)
        assert _job(tmp_path, 0)["dataset"]["total_steps"] == 50

    def test_total_steps_from_the_grid_is_kept(self, tmp_path):
        spec = self._spec(tmp_path, grid={"dataset.total_steps": [77]})
        generate_sweep(spec, self._BASE, tmp_path)
        assert _job(tmp_path, 0)["dataset"]["total_steps"] == 77

    def test_static_overrides_are_merged_into_every_job(self, tmp_path):
        spec = self._spec(
            tmp_path,
            measurement_collection={"meas_style": "1"},
            reservoirs={"meas_radius": 5},
        )
        manifest = generate_sweep(spec, self._BASE, tmp_path)
        for job_id in range(manifest["n_jobs"]):
            job = _job(tmp_path, job_id)
            assert job["measurement_collection"] == {"meas_style": "1"}
            assert job["reservoirs"] == {"meas_radius": 5, "res": "res"}
            assert "sweep_name" not in job and "grid" not in job and "seeds" not in job

    def test_paired_axes_in_jobs_and_manifest(self, tmp_path):
        spec = self._spec(
            tmp_path,
            seeds=[1],
            paired=[
                {"hyperparameters.train_length": [30, 40], "hyperparameters.prune_length": [3, 4]},
            ],
        )
        manifest = generate_sweep(spec, self._BASE, tmp_path)
        assert manifest["n_jobs"] == 4 and manifest["n_combos"] == 4
        assert manifest["parameters"] == [
            "hyperparameters.leak_rate",
            "hyperparameters.train_length",
            "hyperparameters.prune_length",
        ]
        assert manifest["jobs"][1]["params"] == {
            "hyperparameters.leak_rate": 0.3,
            "hyperparameters.train_length": 40,
            "hyperparameters.prune_length": 4,
        }
        job = _job(tmp_path, 1)
        assert (
            job["hyperparameters"]["train_length"],
            job["hyperparameters"]["prune_length"],
        ) == (
            40,
            4,
        )
        assert job["dataset"]["total_steps"] == 90

    def test_manifest_fields(self, tmp_path):
        manifest = generate_sweep(self._spec(tmp_path), self._BASE, tmp_path)
        assert {
            k: manifest[k] for k in ("sweep_name", "n_jobs", "n_ics", "n_combos", "n_seeds")
        } == {
            "sweep_name": "unit",
            "n_jobs": 4,
            "n_ics": 1,
            "n_combos": 2,
            "n_seeds": 2,
        }
        assert manifest["jobs"][2]["config_path"] == str(tmp_path / "job_0002.json")
        assert json.loads((tmp_path / "manifest.json").read_text()) == manifest

    def test_default_seed(self, tmp_path):
        spec = self._spec(tmp_path)
        del spec["seeds"]
        manifest = generate_sweep(spec, self._BASE, tmp_path)
        assert [j["seed"] for j in manifest["jobs"]] == [1569, 1569]


class TestMain:
    """The CLI, with the base config given relative to the spec's folder."""

    def _write(self, tmp_path):
        configs = tmp_path / "configs"
        (configs / "bases").mkdir(parents=True)
        (configs / "bases" / "base.yaml").write_text(
            "dataset:\n  name: lorenz\n  total_steps: 50\n"
            "hyperparameters:\n  n_qubits: 2\n  train_length: 20\n",
        )
        (configs / "spec.yaml").write_text(
            "sweep_name: cli\n"
            "base_config: bases/base.yaml\n"
            f"output_root: {tmp_path / 'res'}\n"
            "seeds: [1, 2]\n"
            "grid:\n  hyperparameters.n_qubits: [2, 3, 4]\n",
        )
        return configs / "spec.yaml"

    def _main(self, monkeypatch, *argv):
        monkeypatch.setattr(sys, "argv", ["gen_sweep.py", *argv])
        gen_sweep.main()

    def test_writes_jobs_from_a_relative_base_config(self, tmp_path, monkeypatch, capsys):
        monkeypatch.chdir(tmp_path)
        spec = self._write(tmp_path)
        out = tmp_path / "generated" / "cli"
        self._main(monkeypatch, "--spec", str(spec), "--output", str(out))

        assert len(list(out.glob("job_*.json"))) == 6
        job = _job(out, 5)
        assert job["hyperparameters"] == {"n_qubits": 4, "train_length": 20, "seed": 2}
        assert job["dataset"] == {"name": "lorenz", "total_steps": 50}
        printed = capsys.readouterr().out
        assert '"n_jobs": 6' in printed and '"jobs"' not in printed
        assert f"Wrote 6 configs to {out}/" in printed

    def test_dry_run_writes_nothing(self, tmp_path, monkeypatch, capsys):
        monkeypatch.chdir(tmp_path)
        spec = self._write(tmp_path)
        out = tmp_path / "generated" / "cli"
        self._main(monkeypatch, "--spec", str(spec), "--output", str(out), "--dry-run")

        assert not out.exists()
        assert "[dry-run] Would create 6 job config files." in capsys.readouterr().out

    def test_spec_path_relative_to_the_cwd(self, tmp_path, monkeypatch):
        spec = self._write(tmp_path)
        monkeypatch.chdir(spec.parent)
        self._main(monkeypatch, "--spec", "spec.yaml", "--output", "gen")
        assert (spec.parent / "gen" / "manifest.json").exists()
