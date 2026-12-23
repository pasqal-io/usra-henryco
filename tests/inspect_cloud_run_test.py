"""Tests for scripts/inspect_cloud_run.py, against a fake Pasqal Cloud SDK."""

import json
import sys
from collections import Counter

import numpy as np
import pasqal_cloud
import pytest

from hqcrc.execution.cloud import record_batch_jobs
from hqcrc.flows.checkpoint import RunCheckpoint
from scripts import inspect_cloud_run
from scripts.inspect_cloud_run import (
    _ranges,
    check_batch_log,
    check_outcomes,
    common_rng_state,
    read_stage,
)
from tests.cloud_test import DOTENV_CREDENTIALS, clear_credentials, fake_dotenv

COUNTS = {"01": 6, "10": 4}


class _Job:
    def __init__(self, status, result=None, errors=None, runs=10):
        self.status, self.result, self.errors, self.runs = status, result, errors, runs
        self.id = None
        self.variables = {"x": [0.5]}

    @property
    def full_result(self):
        return {"counter": self.result}


class _Batch:
    def __init__(self, batch_id, jobs):
        self.id, self.ordered_jobs = batch_id, jobs
        self.status = "RUNNING"
        self.jobs_count_per_status = dict(Counter(j.status for j in jobs))


class _SDK:
    """Read-only fake: any attempt to submit fails the test."""

    def __init__(self, batches):
        self.batches = batches

    def get_batch(self, batch_id):
        return self.batches[batch_id]

    def create_batch(self, *a, **kw):
        raise AssertionError("inspect_cloud_run must not submit")


def _run(tmp_path, n_jobs=10, n_saved=4):
    """A fit that submitted n_jobs steps to batch b0 and saved the first n_saved."""
    run_dir = tmp_path / "run"
    ckpt = RunCheckpoint(run_dir / "checkpoint", fingerprint="f")
    record_batch_jobs(run_dir, "fit", "run-1", "b0", list(range(n_jobs)))
    np.random.seed(3)
    state = np.random.get_state()
    for t in range(n_jobs):
        ckpt.record_job("fit", t, "b0", t)
    for t in range(n_saved):
        ckpt.save_step("fit", t, {"outcome": dict(COUNTS), "rng_state": state})
    return run_dir, state


def _cloud(results=None):
    """Jobs of b0: 0-6 DONE, 7 ERROR, 8-9 RUNNING."""
    jobs = [_Job("DONE", dict(COUNTS)) for _ in range(7)]
    jobs += [_Job("ERROR", errors=["calibration failed"]), _Job("RUNNING"), _Job("RUNNING")]
    for t, result in (results or {}).items():
        jobs[t].result = result
    for index, job in enumerate(jobs):
        job.id = f"job-{index}"
    return _SDK({"b0": _Batch("b0", jobs)})


def _main(monkeypatch, *argv, sdk=None):
    if sdk is not None:
        monkeypatch.setattr(inspect_cloud_run, "make_sdk", lambda: sdk)
    monkeypatch.setattr(sys, "argv", ["inspect_cloud_run.py", *argv])
    inspect_cloud_run.main()


def _files(path):
    return sorted((p.relative_to(path), p.stat().st_mtime_ns) for p in path.rglob("*"))


class TestHelpers:
    def test_ranges(self):
        assert _ranges([0, 1, 2, 5, 7, 8]) == "0-2, 5, 7-8"
        assert _ranges([]) == "none"

    def test_check_outcomes_flags_odd_steps(self):
        steps = {
            0: {"outcome": COUNTS},
            1: {"outcome": COUNTS},
            2: {"outcome": {"01": 3}},
            3: {"outcome": None},
            4: {"outcome": {"0": 5, "10": 5}},
        }
        expected, problems = check_outcomes(steps)
        assert expected == (2, 10)
        assert [p.split(":")[0] for p in problems] == ["step 2", "step 3", "step 4"]

    def test_common_rng_state(self):
        a = np.random.RandomState(1).get_state()
        b = np.random.RandomState(2).get_state()
        assert common_rng_state({0: {"rng_state": a}, 1: {"rng_state": a}})[0] == "MT19937"
        assert common_rng_state({0: {"rng_state": a}, 1: {"rng_state": b}}) is None
        assert common_rng_state({0: {}}) is None

    def test_check_batch_log(self):
        entries = {"b0": {"steps": [0, 1, 2]}}
        refs = {0: ("b0", 0), 1: ("b0", 2), 2: ("b9", 0)}
        assert check_batch_log(refs, entries) == [
            "step 1: job 2 of batch b0 is logged as 2",
            "step 2: batch b9 is not in cloud_batches.json",
        ]

    def test_read_stage(self, tmp_path):
        run_dir, _ = _run(tmp_path)
        (run_dir / "checkpoint" / "fit" / "step_000009.pkl").write_bytes(b"truncated")
        steps, refs, unreadable = read_stage(run_dir / "checkpoint", "fit")
        assert sorted(steps) == [0, 1, 2, 3]
        assert refs[5] == ("b0", 5)
        assert [p.name for p in unreadable] == ["step_000009.pkl"]


class TestMain:
    def test_offline_report_writes_nothing(self, tmp_path, monkeypatch, capsys):
        run_dir, _ = _run(tmp_path)
        before = _files(run_dir)
        _main(monkeypatch, "--run-dir", str(run_dir), "--train-length", "12")
        out = capsys.readouterr().out
        assert _files(run_dir) == before
        assert "[fit] saved steps: 0-3 | submitted jobs: 10" in out
        assert "submitted, no result saved: 6 (4-9)" in out
        assert "never submitted: 2 (10-11)" in out
        assert "saved outcomes: 2 bits x 10 shots" in out
        assert "job refs disagreeing with the batch log: 0" in out

    def test_online_reports_statuses_without_saving(self, tmp_path, monkeypatch, capsys):
        run_dir, _ = _run(tmp_path)
        before = _files(run_dir)
        _main(monkeypatch, "--run-dir", str(run_dir), "--online", sdk=_cloud())
        out = capsys.readouterr().out
        assert _files(run_dir) == before
        assert "DONE 3 (4-6) | queued/running 2 | failed 1 (7)" in out
        assert "step 7: ERROR errors=['calibration failed']" in out

    def test_fetch_saves_done_steps_as_the_fit_loop_would(self, tmp_path, monkeypatch):
        run_dir, state = _run(tmp_path)
        _main(monkeypatch, "--run-dir", str(run_dir), "--online", "--fetch", sdk=_cloud())
        steps = RunCheckpoint(run_dir / "checkpoint").load_steps("fit")
        assert sorted(steps) == [0, 1, 2, 3, 4, 5, 6]
        assert steps[5]["outcome"] == COUNTS
        assert np.array_equal(steps[5]["rng_state"][1], state[1])

    def test_fetch_sets_mismatched_results_aside(self, tmp_path, monkeypatch, capsys):
        run_dir, _ = _run(tmp_path)
        sdk = _cloud(results={5: {"01": 7, "10": 4}})
        _main(monkeypatch, "--run-dir", str(run_dir), "--online", "--fetch", sdk=sdk)
        steps = RunCheckpoint(run_dir / "checkpoint").load_steps("fit")
        assert sorted(steps) == [0, 1, 2, 3, 4, 6]
        rejected = json.loads((run_dir / "fetch_rejected.json").read_text())
        assert rejected == [
            {
                "step": 5,
                "batch_id": "b0",
                "index": 5,
                "job_id": "job-5",
                "requested_runs": 10,
                "bits_shots": [2, 11],
                "counts": {"01": 7, "10": 4},
            },
        ]
        out = capsys.readouterr().out
        assert "step 5: (bits, shots) [2, 11], requested runs 10, job job-5" in out
        assert "requested runs per job: {10: 10}" in out

    def test_accept_shots_saves_as_delivered(self, tmp_path, monkeypatch, capsys):
        run_dir, _ = _run(tmp_path)
        sdk = _cloud(results={5: {"01": 7, "10": 4}, 6: {"011": 10}})
        argv = ["--run-dir", str(run_dir), "--online", "--fetch", "--accept-shots", "5", "6"]
        _main(monkeypatch, *argv, sdk=sdk)
        steps = RunCheckpoint(run_dir / "checkpoint").load_steps("fit")
        # Step 5 (11 shots) is kept with all its shots; step 6 has the wrong width.
        assert steps[5]["outcome"] == {"01": 7, "10": 4}
        assert 6 not in steps
        accepted = json.loads((run_dir / "fetch_accepted.json").read_text())
        assert [(r["step"], r["bits_shots"]) for r in accepted] == [(5, [2, 11])]
        rejected = json.loads((run_dir / "fetch_rejected.json").read_text())
        assert [r["step"] for r in rejected] == [6]

        capsys.readouterr()
        _main(monkeypatch, "--run-dir", str(run_dir))
        assert "step 5: outcome has (bits, shots) (2, 11) [accepted]" in capsys.readouterr().out

    def test_accept_shots_needs_fetch(self, tmp_path, monkeypatch):
        run_dir, _ = _run(tmp_path)
        with pytest.raises(SystemExit, match="--accept-shots needs --fetch"):
            _main(monkeypatch, "--run-dir", str(run_dir), "--online", "--accept-shots", "5")

    def test_fetch_twice_only_reports_remaining(self, tmp_path, monkeypatch):
        run_dir, _ = _run(tmp_path)
        sdk = _cloud(results={5: {"01": 7, "10": 4}})
        for _ in range(2):
            _main(monkeypatch, "--run-dir", str(run_dir), "--online", "--fetch", sdk=sdk)
        rejected = json.loads((run_dir / "fetch_rejected.json").read_text())
        assert [r["step"] for r in rejected] == [5]

    def test_show_step(self, tmp_path, monkeypatch, capsys):
        run_dir, _ = _run(tmp_path)
        sdk = _cloud(results={5: {"01": 7, "10": 4}})
        _main(monkeypatch, "--run-dir", str(run_dir), "--online", "--show-step", "5", sdk=sdk)
        out = capsys.readouterr().out
        assert "[fit] step 5: job job-5 = job 5 of batch b0" in out
        assert "runs: 10" in out
        assert "counts (sum 11)" in out
        assert "full_result['counter']: dict, len 2" in out

    def test_unreferenced_batches_reported(self, tmp_path, monkeypatch, capsys):
        run_dir, _ = _run(tmp_path)
        record_batch_jobs(run_dir, "fit", "run-0", "old-batch", [0, 1])
        _main(monkeypatch, "--run-dir", str(run_dir))
        assert "not used): old-batch" in capsys.readouterr().out

    @pytest.mark.parametrize("flag", [["--fetch"], ["--show-step", "1"]])
    def test_cloud_flags_need_online(self, tmp_path, monkeypatch, flag):
        run_dir, _ = _run(tmp_path)
        with pytest.raises(SystemExit, match="need --online"):
            _main(monkeypatch, "--run-dir", str(run_dir), *flag)


def test_show_step_of_a_predict_stage(tmp_path, monkeypatch, capsys):
    run_dir, _ = _run(tmp_path)
    ckpt = RunCheckpoint(run_dir / "checkpoint")
    ckpt.record_job("predict_g0", 0, "p0", 0)
    ckpt.save_step("predict_g0", 0, {"outcome": dict(COUNTS)})
    ckpt.record_job("predict_g0", 1, "p0", 1)
    jobs = [_Job("DONE", dict(COUNTS)), _Job("CANCELED")]
    jobs[1].id = "job-p1"
    sdk = _cloud()
    sdk.batches["p0"] = _Batch("p0", jobs)
    argv = ["--run-dir", str(run_dir), "--online", "--stage", "predict_g0", "--show-step", "1"]
    _main(monkeypatch, *argv, sdk=sdk)
    out = capsys.readouterr().out
    assert "[predict_g0] step 1: job job-p1 = job 1 of batch p0" in out
    assert "status: CANCELED" in out
    assert "failed 1 (1)" in out


def test_make_sdk_loads_dotenv_and_environment_wins(tmp_path, monkeypatch):
    clear_credentials(monkeypatch)
    monkeypatch.setenv("USERNAME", "shell@example.com")
    monkeypatch.setattr(inspect_cloud_run, "load_dotenv", fake_dotenv(tmp_path))
    seen = {}
    monkeypatch.setattr(pasqal_cloud, "SDK", lambda **kwargs: seen.update(kwargs) or "sdk")

    assert inspect_cloud_run.make_sdk() == "sdk"
    assert seen == {**DOTENV_CREDENTIALS, "username": "shell@example.com"}
