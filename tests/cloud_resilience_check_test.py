"""Tests for scripts/cloud_resilience_check.py, offline.

``Client.get_batch`` and ``recover_fit_outcomes`` are replaced by local fakes; nothing
contacts Pasqal Cloud.
"""

from types import SimpleNamespace

import pytest
import requests
from pasqal_cloud.client import Client

from hqcrc.execution.cloud import BATCH_LOG_NAME, MAX_CONSECUTIVE_POLL_ERRORS, record_batch_jobs
from scripts import cloud_resilience_check as crc


@pytest.fixture
def fake_get_batch(monkeypatch):
    """Replace Client.get_batch with a local fake that records its calls."""
    calls = []

    def get_batch(self, batch_id, *args, **kwargs):
        calls.append(batch_id)
        return {"id": batch_id}

    monkeypatch.setattr(Client, "get_batch", get_batch)
    yield calls


class TestInjectPollFailures:
    def test_first_requests_of_each_batch_fail_with_a_503(self, fake_get_batch):
        with crc.inject_poll_failures(failures_per_batch=2) as injected:
            for _ in range(2):
                with pytest.raises(requests.HTTPError) as exc:
                    Client.get_batch(None, "b1")
                assert exc.value.response.status_code == 503
                assert "upstream connect error" in exc.value.response.text
            assert Client.get_batch(None, "b1") == {"id": "b1"}
            with pytest.raises(requests.HTTPError):
                Client.get_batch(None, "b2")
        assert injected == {"b1": 2, "b2": 1}
        assert fake_get_batch == ["b1"]

    def test_original_method_restored_after_an_exception(self, fake_get_batch):
        original = Client.get_batch
        with pytest.raises(RuntimeError), crc.inject_poll_failures(1):
            assert Client.get_batch is not original
            raise RuntimeError("boom")
        assert Client.get_batch is original

    @pytest.mark.parametrize("n", [0, MAX_CONSECUTIVE_POLL_ERRORS])
    def test_failure_count_must_stay_below_the_poll_limit(self, n, fake_get_batch):
        original = Client.get_batch
        with (
            pytest.raises(ValueError, match="failures_per_batch must lie in"),
            crc.inject_poll_failures(n),
        ):
            pass
        assert Client.get_batch is original


_OUTCOMES = {f"fit_{t}": {"00": t + 1} for t in range(5)}


def _model(path, outcome_fit=_OUTCOMES, batch_size=2):
    hp = SimpleNamespace(path=str(path), train_length=5, batch_size=batch_size)
    return SimpleNamespace(
        hyperparameters=hp,
        outcome_fit=outcome_fit,
        circuit=SimpleNamespace(sdk="sdk"),
    )


def _log_fit_run(path, run, sizes):
    step = 0
    for i, size in enumerate(sizes):
        record_batch_jobs(path, "fit", run, f"{run}-{i}", list(range(step, step + size)))
        step += size


@pytest.fixture
def recovered(monkeypatch):
    """Fake recover_fit_outcomes; records its arguments and returns ``state["value"]``."""
    state = {"value": dict(_OUTCOMES), "calls": []}

    def fake(sdk, train_length, batch_log=None, **kwargs):
        state["calls"].append((sdk, train_length, batch_log))
        return state["value"]

    monkeypatch.setattr(crc, "recover_fit_outcomes", fake)
    yield state


class TestVerifyRecovery:
    def test_matching_batches_and_outcomes(self, tmp_path, recovered, capsys):
        _log_fit_run(tmp_path, "run-a", [2, 2, 1])
        record_batch_jobs(tmp_path, "predict", "run-a", "p-0", [0, 1])
        assert crc.verify_recovery(_model(tmp_path)) == _OUTCOMES
        assert recovered["calls"] == [("sdk", 5, tmp_path / BATCH_LOG_NAME)]
        out = capsys.readouterr().out
        assert "batch sizes [2, 2, 1] (expected [2, 2, 1] for batch_size=2)" in out
        assert "predict batch p-0: 2 jobs" in out
        assert "Recovered 5 fit outcomes" in out

    def test_only_the_latest_fit_run_is_checked(self, tmp_path, recovered):
        _log_fit_run(tmp_path, "2026-01-01", [1, 1, 1, 1, 1])
        _log_fit_run(tmp_path, "2026-02-01", [2, 2, 1])
        crc.verify_recovery(_model(tmp_path))

    def test_batch_log_argument_file_or_folder(self, tmp_path, recovered):
        log_dir = tmp_path / "elsewhere"
        log_dir.mkdir()
        _log_fit_run(log_dir, "r", [5])
        model = _model(tmp_path / "hp", batch_size=1000)
        crc.verify_recovery(model, batch_log=log_dir)
        crc.verify_recovery(model, batch_log=log_dir / BATCH_LOG_NAME)
        assert [c[2] for c in recovered["calls"]] == [log_dir / BATCH_LOG_NAME] * 2

    def test_unexpected_batch_sizes(self, tmp_path, recovered):
        _log_fit_run(tmp_path, "r", [3, 2])
        with pytest.raises(
            AssertionError,
            match=r"Fit batch sizes \[3, 2\] differ from \[2, 2, 1\]",
        ):
            crc.verify_recovery(_model(tmp_path))
        assert recovered["calls"] == []

    def test_different_outcomes(self, tmp_path, recovered):
        _log_fit_run(tmp_path, "r", [2, 2, 1])
        recovered["value"] = {**_OUTCOMES, "fit_3": {"11": 1}}
        with pytest.raises(AssertionError, match=r"differ from outcome_fit at \['fit_3'\]"):
            crc.verify_recovery(_model(tmp_path))

    def test_missing_log(self, tmp_path, recovered):
        with pytest.raises(FileNotFoundError, match="No batch log at"):
            crc.verify_recovery(_model(tmp_path))

    def test_model_not_fitted(self, tmp_path, recovered):
        _log_fit_run(tmp_path, "r", [2, 2, 1])
        with pytest.raises(ValueError, match="outcome_fit is None"):
            crc.verify_recovery(_model(tmp_path, outcome_fit=None))
