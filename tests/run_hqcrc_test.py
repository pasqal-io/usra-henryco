"""Tests for the cloud/QPU handling of scripts/run_hqcrc.py.

Nothing here contacts Pasqal Cloud: `create_device` is patched to return a local
device and a mock SDK, and the tests check that no batch is submitted.
"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import yaml
from pulser.devices import DigitalAnalogDevice

from hqcrc.config.hyperparams import Hyperparameters
from hqcrc.flows.checkpoint import RunCheckpoint
from hqcrc.hqcrc import HQCRC
from scripts import run_hqcrc
from scripts.run_hqcrc import (
    check_run_config,
    cloud_job_plan,
    compare_variables,
    resolve_checkpoint_dir,
    resolve_cloud_settings,
)
from tests.cloud_test import clear_credentials, fake_dotenv

CREDENTIALS = {"PROJECT_ID": "project", "USERNAME": "user@example.com", "PASSWORD": "pw"}


@pytest.fixture(autouse=True)
def _no_real_dotenv(monkeypatch):
    """Never read the developer's .env (resolve_cloud_settings loads it)."""
    monkeypatch.setattr(run_hqcrc, "load_dotenv", lambda *args, **kwargs: False)


@pytest.fixture
def credentials(monkeypatch):
    for name, value in CREDENTIALS.items():
        monkeypatch.setenv(name, value)


class TestCheckRunConfig:
    def _cfg(self, **hp):
        sections = ["dataset", "layer_pulses", "measurement_collection", "reservoirs"]
        return {**{name: {} for name in sections}, "hyperparameters": hp}

    def test_valid(self):
        check_run_config(self._cfg(train_length=20, prune_length=2))

    @pytest.mark.parametrize("key", ["base_config", "grid"])
    def test_sweep_spec_rejected(self, key):
        with pytest.raises(ValueError, match="sweep spec"):
            check_run_config({**self._cfg(), key: {}})

    def test_missing_section(self):
        cfg = self._cfg()
        del cfg["dataset"]
        with pytest.raises(ValueError, match=r"\['dataset'\]"):
            check_run_config(cfg)

    def test_prune_not_below_train(self):
        with pytest.raises(ValueError, match="prune_length=150 >= train_length=3"):
            check_run_config(self._cfg(train_length=3, prune_length=150))

    def test_prune_uses_defaults(self):
        # Hyperparameters defaults: prune_length=100.
        with pytest.raises(ValueError, match="prune_length=100 >= train_length=50"):
            check_run_config(self._cfg(train_length=50))


class TestResolveCloudSettings:
    def test_local_backend_untouched(self):
        hp_cfg = {"backend": "qutip"}
        resolve_cloud_settings(hp_cfg)
        assert hp_cfg == {"backend": "qutip"}

    def test_qpu_requires_cloud_backend(self):
        with pytest.raises(ValueError, match="qpu: true needs backend: cloud"):
            resolve_cloud_settings({"backend": "sv", "qpu": True})

    def test_qpu_defaults_emulator_to_false(self, credentials):
        hp_cfg = {"backend": "cloud", "qpu": True, "device": "fresnel"}
        resolve_cloud_settings(hp_cfg)
        assert hp_cfg["emulator"] is False

    def test_explicit_emulator_kept(self, credentials):
        hp_cfg = {"backend": "cloud", "qpu": True, "emulator": True, "device": "fresnel"}
        resolve_cloud_settings(hp_cfg)
        assert hp_cfg["emulator"] is True  # Hyperparameters then rejects qpu + emulator

    def test_emulator_false_without_qpu_rejected(self, credentials):
        hp_cfg = {"backend": "cloud", "emulator": False, "device": "fresnel"}
        with pytest.raises(ValueError, match="Set qpu: true"):
            resolve_cloud_settings(hp_cfg)

    def test_emu_mps_allowed_without_qpu(self, credentials):
        hp_cfg = {"backend": "cloud", "device": "Fresnel_CAN"}
        resolve_cloud_settings(hp_cfg)
        assert "emulator" not in hp_cfg

    @pytest.mark.parametrize("device", [None, "analog", DigitalAnalogDevice])
    def test_cloud_needs_named_device(self, credentials, device):
        hp_cfg = {"backend": "cloud", "qpu": True}
        if device is not None:
            hp_cfg["device"] = device
        with pytest.raises(ValueError, match="needs device"):
            resolve_cloud_settings(hp_cfg)

    def test_missing_credentials(self, credentials, monkeypatch):
        monkeypatch.delenv("PASSWORD")
        with pytest.raises(ValueError, match=r"\['PASSWORD'\] are not set"):
            resolve_cloud_settings({"backend": "cloud", "qpu": True, "device": "fresnel"})

    def test_shell_username_warns(self, credentials, monkeypatch):
        monkeypatch.setenv("USERNAME", "localuser")
        with pytest.warns(UserWarning, match="USERNAME has no '@'"):
            resolve_cloud_settings({"backend": "cloud", "qpu": True, "device": "fresnel"})

    def test_credentials_from_dotenv_environment_wins(self, tmp_path, monkeypatch):
        clear_credentials(monkeypatch)
        monkeypatch.setenv("USERNAME", "shell@example.com")
        monkeypatch.setattr(run_hqcrc, "load_dotenv", fake_dotenv(tmp_path))
        resolve_cloud_settings({"backend": "cloud", "qpu": True, "device": "fresnel"})
        assert os.environ["PROJECT_ID"] == "project-from-file"
        assert os.environ["PASSWORD"] == "pw-from-file"
        assert os.environ["USERNAME"] == "shell@example.com"


class TestResolveCheckpointDir:
    def test_cli_wins(self, tmp_path):
        cfg = {"checkpoint_dir": "from_cfg"}
        assert resolve_checkpoint_dir(cfg, "from_cli", tmp_path, "cloud") == Path("from_cli")

    def test_config_value(self, tmp_path):
        assert resolve_checkpoint_dir({"checkpoint_dir": "c"}, None, tmp_path, "qutip") == Path(
            "c",
        )

    def test_config_null_disables(self, tmp_path):
        assert resolve_checkpoint_dir({"checkpoint_dir": None}, None, tmp_path, "cloud") is None

    def test_cloud_default(self, tmp_path):
        assert resolve_checkpoint_dir({}, None, tmp_path, "cloud") == tmp_path / "checkpoint"

    def test_local_default_none(self, tmp_path):
        assert resolve_checkpoint_dir({}, None, tmp_path, "sv") is None


class TestCloudJobPlan:
    def _hp(self, tmp_path, **kwargs):
        defaults = {
            "n_qubits": 2,
            "backend": "cloud",
            "measurement_strategy": "dft",
            "shots": 10,
            "qpu": True,
            "emulator": False,
            "device": "fresnel_can",
            "train_length": 25,
            "test_length": 5,
            "prune_length": 2,
            "batch_size": 10,
            "path": tmp_path,
        }
        return Hyperparameters(**{**defaults, **kwargs})

    def test_counts_with_vpt_extension(self, tmp_path):
        # 60 data steps: prediction may run to min(train_length, 60 - 25 - 1) = 25 steps.
        plan = cloud_job_plan(self._hp(tmp_path), n_groups=1, n_data_steps=60)
        assert plan == {
            "target": "QPU FRESNEL_CAN1",
            "shots_per_job": 10,
            "fit_jobs": 25,
            "fit_batches": 3,
            "predict_jobs_min": 5,
            "predict_jobs_max": 25,
            "total_shots_max": 500,
        }

    def test_total_steps_caps_prediction(self, tmp_path):
        plan = cloud_job_plan(self._hp(tmp_path), n_groups=2, n_data_steps=25 + 5 + 1)
        assert plan["predict_jobs_min"] == plan["predict_jobs_max"] == 10
        assert plan["total_shots_max"] == (25 + 10) * 10

    def test_emulator_target(self, tmp_path):
        plan = cloud_job_plan(self._hp(tmp_path, qpu=False, emulator=True), 1, 60)
        assert plan["target"] == "EMU_MPS emulator"


# ── main(): end to end, with the cloud login patched out ──────────────────────


def _write_qpu_config(tmp_path: Path) -> Path:
    cfg = {
        "output_dir": str(tmp_path / "run"),
        "dataset": {
            "name": "lorenz",
            "params": {"s": 10.0, "r": 28.0, "b": 2.667},
            "initial_conditions": [17.67715816276679, 12.931379185960404, 43.91404334248268],
            "dt": 0.01,
            "total_steps": 40,
        },
        "normalization": "abs",
        "s": 1.0,
        "hyperparameters": {
            "n_qubits": 2,
            "backend": "cloud",
            "qpu": True,
            "device": "fresnel_can",
            "measurement_strategy": "dft",
            "shots": 10,
            "train_length": 20,
            "prune_length": 2,
            "test_length": 5,
        },
        "layer_pulses": {"n_layers": 1},
        "measurement_collection": {},
        "reservoirs": {"meas_radius": 15, "res": "res"},
    }
    path = tmp_path / "qpu.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.fixture
def fake_cloud(monkeypatch, tmp_path, credentials):
    """Patch the cloud login; return the mock SDK."""
    monkeypatch.chdir(tmp_path)
    sdk = MagicMock(name="SDK")
    monkeypatch.setattr(
        "hqcrc.circuit.composer.create_device",
        lambda name: (DigitalAnalogDevice, sdk),
    )
    return sdk


def _main(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["run_hqcrc.py", *argv])
    run_hqcrc.main()


def test_qpu_without_confirm_submits_nothing(fake_cloud, monkeypatch, tmp_path, caplog):
    config = _write_qpu_config(tmp_path)
    caplog.set_level("INFO")
    with pytest.raises(SystemExit, match="--confirm-qpu"):
        _main(monkeypatch, "--config", str(config))
    fake_cloud.create_batch.assert_not_called()
    assert not (tmp_path / "run" / "checkpoint").exists()
    assert "target=QPU FRESNEL_CAN1" in caplog.text
    assert "fit: 20 jobs in 1 batch(es)" in caplog.text
    assert "predict: 5 jobs, up to 19 if VPT saturates" in caplog.text
    assert "Preflight OK: all 20 training sequences build." in caplog.text


def test_qpu_dry_run_returns_without_submitting(fake_cloud, monkeypatch, tmp_path, caplog):
    config = _write_qpu_config(tmp_path)
    caplog.set_level("INFO")
    _main(monkeypatch, "--config", str(config), "--dry-run", "--confirm-qpu")
    fake_cloud.create_batch.assert_not_called()
    assert not (tmp_path / "run" / "checkpoint").exists()
    assert "Dry-run complete" in caplog.text


def test_dry_run_does_not_create_the_output_dir(fake_cloud, monkeypatch, tmp_path, caplog):
    config = _write_qpu_config(tmp_path)
    caplog.set_level("INFO")
    _main(monkeypatch, "--config", str(config), "--dry-run")
    assert "Dry-run complete" in caplog.text
    assert not (tmp_path / "run").exists()


def test_dry_run_leaves_an_existing_output_dir_untouched(fake_cloud, monkeypatch, tmp_path):
    config = _write_qpu_config(tmp_path)
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "notes.txt").write_text("keep")
    _main(monkeypatch, "--config", str(config), "--dry-run")
    assert sorted(p.name for p in (tmp_path / "run").iterdir()) == ["notes.txt"]


def test_qpu_confirmed_runs_with_checkpoint(fake_cloud, monkeypatch, tmp_path):
    config = _write_qpu_config(tmp_path)
    seen = {}

    def fake_run(self):
        seen["hp"] = self.hyperparameters
        seen["checkpoint"] = self.checkpoint
        raise RuntimeError("stop before fit")

    monkeypatch.setattr(HQCRC, "run", fake_run)
    with pytest.raises(RuntimeError, match="stop before fit"):
        _main(monkeypatch, "--config", str(config), "--confirm-qpu")
    hp = seen["hp"]
    assert (hp.backend, hp.qpu, hp.emulator, hp.shots) == ("cloud", True, False, 10)
    assert seen["checkpoint"].root == tmp_path / "run" / "checkpoint"
    assert (tmp_path / "run" / "checkpoint" / "manifest.json").exists()


# ── Resuming: fingerprint check and job verification (dry run) ────────────────


def _start_confirmed_run(monkeypatch, config):
    """Start a confirmed QPU run that stops before fit; return the HQCRC it built."""
    seen = {}

    def fake_run(self):
        seen["hqcrc"] = self
        raise RuntimeError("stop before fit")

    monkeypatch.setattr(HQCRC, "run", fake_run)
    with pytest.raises(RuntimeError, match="stop before fit"):
        _main(monkeypatch, "--config", str(config), "--confirm-qpu")
    return seen["hqcrc"]


def _tree(path):
    return sorted((p.relative_to(path), p.stat().st_mtime_ns) for p in path.rglob("*"))


def test_dry_run_accepts_matching_checkpoint(fake_cloud, monkeypatch, tmp_path, caplog):
    config = _write_qpu_config(tmp_path)
    _start_confirmed_run(monkeypatch, config)
    checkpoint = tmp_path / "run" / "checkpoint"
    RunCheckpoint(checkpoint).save_step("fit", 0, {"outcome": {"00": 10}})
    before = _tree(checkpoint)
    caplog.set_level("INFO")
    _main(monkeypatch, "--config", str(config), "--dry-run")
    assert "matches this config and data: resuming it will be accepted" in caplog.text
    assert "Checkpoint stage fit: 1 saved steps, 0 recorded jobs." in caplog.text
    assert _tree(checkpoint) == before


def test_dry_run_refuses_changed_config(fake_cloud, monkeypatch, tmp_path):
    config = _write_qpu_config(tmp_path)
    _start_confirmed_run(monkeypatch, config)
    override = '{"hyperparameters": {"leak_rate": 0.5}}'
    with pytest.raises(ValueError, match="would be refused"):
        _main(monkeypatch, "--config", str(config), "--dry-run", "--override", override)


def _recorded_jobs(hqcrc, checkpoint, n_steps):
    """Record fit jobs 0..n_steps-1 in batch b0; return jobs carrying their variables."""
    ckpt = RunCheckpoint(checkpoint)
    jobs = []
    for t in range(n_steps):
        ckpt.record_job("fit", t, "b0", t)
        memory_map = hqcrc.circuit.create_memory_map(data=hqcrc.data[:, t : t + 1])
        # As returned by the cloud: JSON lists, not numpy arrays.
        jobs.append(
            SimpleNamespace(variables={k: np.asarray(v).tolist() for k, v in memory_map.items()}),
        )
    return jobs


def test_verify_jobs(fake_cloud, monkeypatch, tmp_path, caplog):
    config = _write_qpu_config(tmp_path)
    hqcrc = _start_confirmed_run(monkeypatch, config)
    jobs = _recorded_jobs(hqcrc, tmp_path / "run" / "checkpoint", 20)
    fake_cloud.get_batch.return_value = SimpleNamespace(
        status="DONE",
        jobs_count_per_status={},
        ordered_jobs=jobs,
    )
    caplog.set_level("INFO")
    _main(monkeypatch, "--config", str(config), "--dry-run", "--verify-jobs")
    assert "Verified: all 20 recorded training jobs" in caplog.text
    fake_cloud.create_batch.assert_not_called()

    jobs[3], jobs[4] = jobs[4], jobs[3]
    with pytest.raises(ValueError, match=r"2 recorded training job\(s\) do not match"):
        _main(monkeypatch, "--config", str(config), "--dry-run", "--verify-jobs")


def test_verify_jobs_only_with_dry_run(fake_cloud, monkeypatch, tmp_path):
    config = _write_qpu_config(tmp_path)
    with pytest.raises(ValueError, match="use it with --dry-run"):
        _main(monkeypatch, "--config", str(config), "--confirm-qpu", "--verify-jobs")


def test_compare_variables():
    expected = {"a": np.array([1.0, 2.0]), "b": 0.5}
    assert compare_variables({"a": [1.0, 2.0], "b": [0.5]}, expected) == []
    assert compare_variables({"a": [1.0, 2.1], "b": 0.5}, expected) == ["a differs"]
    assert compare_variables({"a": [1.0, 2.0]}, expected) == [
        "variables ['a'], expected ['a', 'b']",
    ]
    assert compare_variables(None, expected) == ["the cloud returned no variables"]
