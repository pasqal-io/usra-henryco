"""Tests for the cloud error handling in hqcrc.execution.cloud: transient-error retry,
the batch log and fit-outcome recovery.

Everything runs against in-process fakes; nothing is sent to Pasqal Cloud. The SDK
failure seen on Fresnel (a gateway 503 with a plain-text body, which pasqal_cloud
0.22-0.24 turns into a JSONDecodeError) is reproduced with the real pasqal_cloud
error class wrapping a fake HTTP response.
"""

import functools
import json
import logging
import os
import subprocess
import sys
import typing
import warnings
from pathlib import Path

import dotenv
import numpy as np
import pytest
import requests
from pasqal_cloud.errors import BatchClosingError, BatchFetchingError
from pulser.devices import AnalogDevice
from pulser.devices._device_datacls import Device

from hqcrc.config.hyperparams import Hyperparameters
from hqcrc.execution import cloud
from hqcrc.execution.backend import PasqalCloudBackend, build_backend
from hqcrc.execution.cloud import (
    BATCH_LOG_NAME,
    MAX_CONSECUTIVE_POLL_ERRORS,
    call_with_retry,
    describe_cloud_error,
    load_batch_log,
    recover_fit_outcomes,
    wait_for_job,
)
from hqcrc.flows.checkpoint import RunCheckpoint
from hqcrc.hqcrc import HQCRC
from hqcrc.tasks.timeseries import _reattach_job, fit_circuit_loop
from tests.checkpoint_test import (
    _DATA,
    TestPredictLoopCloudResume,
    _cloud_hp,
    _FakeCircuit,
    _FakeCloud,
)
from tests.hqcrc_test import _make_layers, _make_measurement, _make_register, _make_reservoirs

_ENVOY_503 = (
    "upstream connect error or disconnect/reset before headers. "
    "reset reason: connection termination"
)


@pytest.fixture(autouse=True)
def _fast_and_isolated(tmp_path, monkeypatch):
    """No backoff sleeps; the batch log lands in tmp_path (Hyperparameters.path is ".")."""
    monkeypatch.setattr(cloud, "POLL_ERROR_BACKOFF_BASE", 0.0)
    monkeypatch.chdir(tmp_path)


def _http_error(status: int, body: str, content_type: str = "text/plain") -> requests.HTTPError:
    resp = requests.Response()
    resp.status_code = status
    resp._content = body.encode()
    resp.headers["Content-Type"] = content_type
    return requests.HTTPError(f"{status} Error", response=resp)


def _sdk_error(cls=BatchFetchingError, status: int = 503, body: str = _ENVOY_503):
    """Raise what pasqal_cloud raises for this HTTP error, e.g. in Batch.refresh."""
    try:
        raise _http_error(status, body)
    except requests.HTTPError as e:
        raise cls(e) from e


class _ScriptedBatch:
    """One-job batch whose refresh() follows `script`: "fail" raises the Fresnel 503
    (or `error`), anything else becomes the job's status."""

    def __init__(self, script, error=_sdk_error):
        self.id = "scripted"
        self.script = list(script)
        self.error = error
        self.refreshes = 0
        self.ordered_jobs = [type("Job", (), {"status": "PENDING", "result": {"0": 1}})()]

    def refresh(self):
        step = self.script[min(self.refreshes, len(self.script) - 1)]
        self.refreshes += 1
        if step == "fail":
            self.error()
        else:
            self.ordered_jobs[0].status = step


# ── the SDK failure itself ────────────────────────────────────────────────────


class TestSdkErrorBehaviour:
    def test_non_json_body_masks_http_error_as_json_decode_error(self):
        """Pins the pasqal_cloud bug the retry works around; if this starts failing,
        the SDK has fixed it."""
        with pytest.raises(requests.exceptions.JSONDecodeError):
            _sdk_error()

    def test_sdk_errors_are_not_exceptions(self):
        with pytest.raises(BatchFetchingError) as info:
            _sdk_error(status=404, body='{"code": 404, "message": "not found"}')
        assert not isinstance(info.value, Exception)

    def test_describe_recovers_status_behind_json_decode_error(self):
        with pytest.raises(BaseException) as info:
            _sdk_error()
        assert describe_cloud_error(info.value) == f"HTTP 503: {_ENVOY_503}"

    def test_describe_without_response(self):
        assert describe_cloud_error(KeyError("x")) == "KeyError: 'x'"


# ── retrying reads ────────────────────────────────────────────────────────────


class TestWaitForJobRetry:
    def test_recovers_after_transient_failures(self, caplog):
        batch = _ScriptedBatch(["fail"] * (MAX_CONSECUTIVE_POLL_ERRORS - 1) + ["DONE"])
        with caplog.at_level(logging.WARNING, logger="hqcrc.execution.cloud"):
            wait_for_job(batch, poll_interval=0)
        assert batch.refreshes == MAX_CONSECUTIVE_POLL_ERRORS
        assert "HTTP 503: upstream connect error" in caplog.text

    def test_gives_up_after_consecutive_failures(self):
        batch = _ScriptedBatch(["fail"])
        with pytest.raises(RuntimeError, match="scripted.*HTTP 503") as info:
            wait_for_job(batch, poll_interval=0)
        assert batch.refreshes == MAX_CONSECUTIVE_POLL_ERRORS
        assert info.value.__cause__ is not None

    def test_success_resets_the_failure_count(self):
        n = MAX_CONSECUTIVE_POLL_ERRORS - 1
        batch = _ScriptedBatch(["fail"] * n + ["RUNNING"] + ["fail"] * n + ["DONE"])
        wait_for_job(batch, poll_interval=0)
        assert batch.refreshes == 2 * n + 2

    @pytest.mark.parametrize(
        "exc",
        [
            requests.ConnectionError("reset"),
            requests.Timeout("slow"),
            json.JSONDecodeError("Expecting value", "", 0),
        ],
    )
    def test_other_transient_errors_are_retried(self, exc):
        def boom():
            raise exc

        batch = _ScriptedBatch(["fail", "DONE"], error=boom)
        wait_for_job(batch, poll_interval=0)
        assert batch.refreshes == 2

    def test_sdk_error_with_json_body_is_retried(self):
        batch = _ScriptedBatch(
            ["fail", "DONE"],
            error=lambda: _sdk_error(status=503, body='{"code": 503, "message": "busy"}'),
        )
        wait_for_job(batch, poll_interval=0)
        assert batch.refreshes == 2

    def test_non_transient_error_propagates_at_once(self):
        def boom():
            raise KeyError("bug")

        batch = _ScriptedBatch(["fail"], error=boom)
        with pytest.raises(KeyError):
            wait_for_job(batch, poll_interval=0)
        assert batch.refreshes == 1

    def test_failed_job_status_still_raises(self):
        with pytest.raises(RuntimeError, match="ERROR"):
            wait_for_job(_ScriptedBatch(["fail", "ERROR"]), poll_interval=0)


class TestCollectJobRetry:
    def test_result_download_is_retried(self):
        class _Job:
            status = "DONE"
            downloads = 0

            @property
            def result(self):
                _Job.downloads += 1
                if _Job.downloads <= 2:
                    _sdk_error()
                return {"01": 5}

        batch = _ScriptedBatch(["DONE"])
        batch.ordered_jobs = [_Job()]
        backend = PasqalCloudBackend(sdk=None, hyperparameters=_cloud_hp(poll_interval=0))
        assert backend.collect_job(batch, job_index=0) == {"01": 5}
        assert _Job.downloads == 3

    def test_call_with_retry_returns_value(self):
        assert call_with_retry(lambda: 7, "noop") == 7


# ── SDK errors in the loops' own handlers ─────────────────────────────────────


class TestSdkErrorsInHandlers:
    def test_reattach_treats_sdk_error_as_not_reattachable(self, tmp_path):
        class _Backend:
            def get_batch(self, batch_id):
                _sdk_error(status=404, body='{"code": 404, "message": "gone"}')

        ckpt = RunCheckpoint(tmp_path / "ckpt")
        ckpt.record_job("fit", 0, "batch-x", 0)
        assert _reattach_job(_Backend(), ckpt, "fit", 0, {}) is None

    def test_predict_survives_sdk_error_when_closing(self, monkeypatch):
        class _Cloud(_FakeCloud):
            def close_batch(self, batch):
                _sdk_error(BatchClosingError, status=409, body='{"code": 409, "message": "x"}')

        preds, *_ = TestPredictLoopCloudResume()._predict(_Cloud(), None, monkeypatch)
        assert preds.shape[1] >= 1


# ── batch log ─────────────────────────────────────────────────────────────────


def _fit(cloud_, monkeypatch, **hp_kw):
    monkeypatch.setattr("hqcrc.tasks.timeseries.build_backend", lambda **kw: cloud_)
    return fit_circuit_loop(data=_DATA, hyperparameters=_cloud_hp(**hp_kw), circuit=_FakeCircuit())


class TestBatchLog:
    def test_fit_records_every_batch_and_step(self, monkeypatch):
        _fit(_FakeCloud(), monkeypatch, batch_size=3)
        entries = load_batch_log(BATCH_LOG_NAME)
        assert list(entries) == ["batch-0", "batch-1", "batch-2"]
        assert [e["steps"] for e in entries.values()] == [[0, 1, 2], [3, 4, 5], [6, 7]]
        assert {e["stage"] for e in entries.values()} == {"fit"}
        assert len({e["run"] for e in entries.values()}) == 1

    def test_predict_records_steps_of_open_batches(self, monkeypatch):
        monkeypatch.setattr("hqcrc.tasks.timeseries.MAX_JOBS_PER_BATCH", 3)
        TestPredictLoopCloudResume()._predict(_FakeCloud(), None, monkeypatch, test_length=7)
        entries = load_batch_log(BATCH_LOG_NAME)
        assert [e["steps"] for e in entries.values()] == [[0, 1, 2], [3, 4, 5], [6]]
        assert {e["stage"] for e in entries.values()} == {"predict_g0"}

    def test_log_write_failure_does_not_stop_the_run(self, monkeypatch, caplog):
        def broken(*args, **kwargs):
            raise OSError("disk full")

        monkeypatch.setattr("hqcrc.tasks.timeseries.record_batch_jobs", broken)
        with caplog.at_level(logging.ERROR, logger="hqcrc.tasks.timeseries"):
            out = _fit(_FakeCloud(), monkeypatch, batch_size=3)
        assert len(out) == 8
        assert "Could not record batch batch-0" in caplog.text

    def test_batch_ids_are_logged_at_info(self, monkeypatch, caplog):
        with caplog.at_level(logging.INFO, logger="hqcrc.tasks.timeseries"):
            _fit(_FakeCloud(), monkeypatch, batch_size=5)
        assert "Submitted fit batch batch-0: 5 jobs, steps 0-4." in caplog.text
        assert "Submitted fit batch batch-1: 3 jobs, steps 5-7." in caplog.text


# ── recover_fit_outcomes ──────────────────────────────────────────────────────


class TestRecoverFitOutcomes:
    def test_from_batch_ids(self, monkeypatch):
        cloud_ = _FakeCloud()
        reference = _fit(cloud_, monkeypatch, batch_size=3)
        out = recover_fit_outcomes(cloud_, 8, batch_ids=["batch-0", "batch-1", "batch-2"])
        assert out == reference
        assert list(out) == [f"fit_{t}" for t in range(8)]

    def test_from_batch_log(self, monkeypatch, tmp_path):
        cloud_ = _FakeCloud()
        reference = _fit(cloud_, monkeypatch, batch_size=3)
        assert recover_fit_outcomes(cloud_, 8, batch_log=tmp_path) == reference
        assert recover_fit_outcomes(cloud_, 8, batch_log=tmp_path / BATCH_LOG_NAME) == reference

    def test_log_uses_latest_run_unless_told_otherwise(self, monkeypatch):
        cloud_ = _FakeCloud()
        first = _fit(cloud_, monkeypatch, batch_size=3)  # batch-0..2
        second = _fit(cloud_, monkeypatch, batch_size=4)  # batch-3..4
        for job in cloud_.batches["batch-3"].ordered_jobs:
            job.result = {"0": 0, "1": 10}  # make the runs distinguishable
        entries = load_batch_log(BATCH_LOG_NAME)
        first_run = entries["batch-0"]["run"]

        latest = recover_fit_outcomes(cloud_, 8, batch_log=".")
        assert latest["fit_0"] == {"0": 0, "1": 10}
        assert latest["fit_7"] == second["fit_7"]
        assert recover_fit_outcomes(cloud_, 8, batch_log=".", run=first_run) == first
        with pytest.raises(ValueError, match="No 'fit' batches of run"):
            recover_fit_outcomes(cloud_, 8, batch_log=".", run="nope")

    def test_unfinished_job_raises(self, monkeypatch):
        cloud_ = _FakeCloud()
        _fit(cloud_, monkeypatch, batch_size=3)
        cloud_.batches["batch-1"].ordered_jobs[2].status = "RUNNING"
        with pytest.raises(ValueError, match="step 5: job 2 of batch batch-1 is RUNNING"):
            recover_fit_outcomes(cloud_, 8, batch_log=".")

    def test_job_count_mismatch_raises(self, monkeypatch):
        cloud_ = _FakeCloud()
        _fit(cloud_, monkeypatch, batch_size=3)
        with pytest.raises(ValueError, match="hold 6 jobs in total, expected train_length=8"):
            recover_fit_outcomes(cloud_, 8, batch_ids=["batch-0", "batch-1"])

    def test_missing_steps_in_log_raise(self, monkeypatch):
        cloud_ = _FakeCloud()
        _fit(cloud_, monkeypatch, batch_size=3)
        with pytest.raises(ValueError, match="No DONE job for 2 step"):
            recover_fit_outcomes(cloud_, 10, batch_log=".")

    @pytest.mark.parametrize("kw", [{}, {"batch_ids": ["b"], "batch_log": "."}])
    def test_exactly_one_source(self, kw):
        with pytest.raises(ValueError, match="exactly one"):
            recover_fit_outcomes(_FakeCloud(), 8, **kw)

    def test_fetches_are_retried(self, monkeypatch):
        cloud_ = _FakeCloud()
        reference = _fit(cloud_, monkeypatch, batch_size=8)
        real_get = cloud_.get_batch
        calls = []

        def flaky_get(batch_id):
            calls.append(batch_id)
            if len(calls) == 1:
                _sdk_error()
            return real_get(batch_id)

        cloud_.get_batch = flaky_get
        assert recover_fit_outcomes(cloud_, 8, batch_ids=["batch-0"]) == reference
        assert calls == ["batch-0", "batch-0"]


# ── HQCRC end to end (fake cloud) ─────────────────────────────────────────────


class _CountsCloud(_FakeCloud):
    """Fake cloud for a real CircuitComposer: results are 4-qubit counts that depend
    only on submission order (the memory map has no "x" variable)."""

    def submit_batch(self, sequence, jobs, open_batch=False):
        batch = type("B", (), {})()
        batch.id = f"batch-{len(self.batches)}"
        batch.closed = False
        batch.refresh = lambda: None
        batch.ordered_jobs = []
        for _ in jobs:
            k = (self.jobs_submitted % 9) + 1
            job = type("J", (), {})()
            job.status, job.result = "DONE", {"0000": k, "1111": 10 - k}
            batch.ordered_jobs.append(job)
            self.jobs_submitted += 1
        self.batches[batch.id] = batch
        return batch


def _model(**kw):
    hp = {
        "n_qubits": 4,
        "reg": _make_register(4),
        "measurement_strategy": "dft",
        "backend": "cloud",
        "shots": 10,
        "train_length": 10,
        "prune_length": 2,
        "test_length": 3,
        "batch_size": 4,
    }
    return HQCRC(
        hyperparameters=Hyperparameters(**hp),
        layer_pulses=_make_layers(),
        reservoirs=_make_reservoirs(),
        measurement_collection=_make_measurement(4),
        data=np.sin(np.linspace(0, 8, 40)).reshape(1, -1),
        **kw,
    )


class TestHQCRCCloud:
    def test_warns_without_checkpoint_dir(self):
        with pytest.warns(UserWarning, match="without checkpoint_dir.*recover_fit_outcomes"):
            _model()

    def test_no_warning_with_checkpoint_dir(self, tmp_path):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _model(checkpoint_dir=tmp_path / "ckpt")

    def test_recovered_outcomes_reproduce_the_fit(self, monkeypatch):
        cloud_ = _CountsCloud()
        monkeypatch.setattr("hqcrc.tasks.timeseries.build_backend", lambda **kw: cloud_)
        with pytest.warns(UserWarning):
            model = _model()
        model.fit()
        assert [len(b.ordered_jobs) for b in cloud_.batches.values()] == [4, 4, 2]

        outcomes = recover_fit_outcomes(cloud_, 10, batch_log=".")
        with pytest.warns(UserWarning):
            rebuilt = _model()
        rebuilt.fit(outcome_dict=outcomes)

        assert outcomes == model.outcome_fit
        np.testing.assert_array_equal(rebuilt.W_out, model.W_out)

    def test_cloud_backend_without_cloud_device_raises_clear_error(self, tmp_path):
        # The default device is a pulser Device object, so no SDK is created.
        model = _model(checkpoint_dir=tmp_path / "ckpt")
        assert model.circuit.sdk is None
        with pytest.raises(ValueError, match="requires a cloud device.*'fresnel'"):
            model.fit()


class TestBuildBackend:
    def test_cloud_without_sdk_raises(self):
        hp = Hyperparameters(n_qubits=2, backend="cloud", measurement_strategy="dft", shots=10)
        with pytest.raises(ValueError, match="requires a cloud device"):
            build_backend(hyperparameters=hp, sdk=None)

    def test_cloud_with_sdk_builds_cloud_backend(self):
        hp = Hyperparameters(n_qubits=2, backend="cloud", measurement_strategy="dft", shots=10)
        assert isinstance(build_backend(hyperparameters=hp, sdk=object()), PasqalCloudBackend)


# ── .env loading ──────────────────────────────────────────────────────────────

CREDENTIAL_NAMES = ("PROJECT_ID", "USERNAME", "PASSWORD")
DOTENV_CREDENTIALS = {
    "project_id": "project-from-file",
    "username": "file@example.com",
    "password": "pw-from-file",
}


def clear_credentials(monkeypatch) -> None:
    """Unset the credential variables for one test; the originals come back afterwards."""
    for name in CREDENTIAL_NAMES:
        monkeypatch.setenv(name, "placeholder")  # records the original for teardown
        monkeypatch.delenv(name)


def fake_dotenv(tmp_path):
    """A stand-in for `load_dotenv` that reads a temporary .env with test credentials.

    Arguments passed by the code under test are forwarded, so an `override=True` would
    show up as the file beating the environment.
    """
    path = tmp_path / ".env"
    path.write_text("".join(f"{k.upper()}={v}\n" for k, v in DOTENV_CREDENTIALS.items()))
    return functools.partial(dotenv.load_dotenv, path)


class TestDotenv:
    def test_import_does_not_load_dotenv(self, tmp_path):
        # `python -c` makes python-dotenv search the working directory, so an
        # import-time load_dotenv() would pick this file up.
        (tmp_path / ".env").write_text("HENRYCO_PROBE=1\n")
        env = {k: v for k, v in os.environ.items() if k != "HENRYCO_PROBE"}
        repo_root = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [repo_root, env.get("PYTHONPATH")]))
        code = "import os, hqcrc.execution.cloud; print(os.environ.get('HENRYCO_PROBE'))"
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert result.stdout.strip() == "None"

    def test_create_device_loads_dotenv_and_environment_wins(self, tmp_path, monkeypatch):
        clear_credentials(monkeypatch)
        monkeypatch.setenv("USERNAME", "shell@example.com")
        monkeypatch.setattr(cloud, "load_dotenv", fake_dotenv(tmp_path))
        seen = {}

        class FakeSDK:
            def __init__(self, **kwargs):
                seen.update(kwargs)

            def get_device_specs_dict(self):
                return {"FRESNEL": AnalogDevice.to_abstract_repr()}

        monkeypatch.setattr(cloud, "SDK", FakeSDK)
        device, sdk = cloud.create_device("fresnel")

        assert isinstance(sdk, FakeSDK)
        assert device.name == AnalogDevice.name
        assert seen == {**DOTENV_CREDENTIALS, "username": "shell@example.com"}

    def test_create_device_is_annotated_as_returning_device_and_sdk(self):
        hints = typing.get_type_hints(cloud.create_device)
        assert hints["return"] == tuple[Device, cloud.SDK]
