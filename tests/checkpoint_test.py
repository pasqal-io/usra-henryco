"""Tests for crash-safe checkpointing and resume (hqcrc.flows.checkpoint).

The cloud tests use a fake cloud whose batches outlive a simulated crash (as
real Pasqal batches do), so they can assert that a resumed run re-attaches to
already-submitted jobs instead of paying for them twice. The end-to-end test
runs a real 2-qubit QuTiP HQCRC and checks that crash + resume reproduces the
uninterrupted run exactly.
"""

import warnings

import numpy as np
import pytest

from hqcrc.config.hyperparams import MAX_JOBS_PER_BATCH, Hyperparameters
from hqcrc.flows.checkpoint import CallbackAdapter, RunCheckpoint, config_fingerprint
from hqcrc.hqcrc import HQCRC
from hqcrc.measurement.protocol import MeasurementProtocol, MeasurementProtocolCollection
from hqcrc.reservoir.reservoir import Reservoir, ReservoirCollection
from hqcrc.tasks.timeseries import fit_circuit_loop, predict_loop
from tests.hqcrc_test import (
    _make_fit_hyperparams,
    _make_fit_outcome_dict,
    _make_layers,
    _make_measurement,
    _make_register,
    _make_reservoirs,
)


class _Crash(RuntimeError):
    pass


@pytest.fixture(autouse=True)
def _isolated_cwd(tmp_path, monkeypatch):
    """Hyperparameters.path defaults to ".", where the cloud loops write their batch log."""
    monkeypatch.chdir(tmp_path)


# ── RunCheckpoint store ───────────────────────────────────────────────────────


class TestRunCheckpoint:
    def test_steps_round_trip(self, tmp_path):
        ckpt = RunCheckpoint(tmp_path)
        ckpt.save_step("fit", 3, {"outcome": {"01": 4}})
        ckpt.save_step("fit", 0, {"outcome": {"10": 2}})
        assert ckpt.load_steps("fit") == {0: {"outcome": {"10": 2}}, 3: {"outcome": {"01": 4}}}
        assert ckpt.load_steps("predict_g0") == {}

    def test_unreadable_step_is_skipped(self, tmp_path):
        ckpt = RunCheckpoint(tmp_path)
        ckpt.save_step("fit", 0, {"outcome": 1})
        (tmp_path / "fit" / "step_000001.pkl").write_bytes(b"truncated")
        assert list(ckpt.load_steps("fit")) == [0]

    def test_no_temp_files_left_behind(self, tmp_path):
        ckpt = RunCheckpoint(tmp_path)
        ckpt.save_step("fit", 0, {"outcome": 1})
        ckpt.record_job("fit", 0, "batch-a", 7)
        assert not list(tmp_path.rglob("*.tmp"))

    def test_job_round_trip(self, tmp_path):
        ckpt = RunCheckpoint(tmp_path)
        assert ckpt.load_job("fit", 0) is None
        ckpt.record_job("fit", 0, "batch-a", 7)
        assert ckpt.load_job("fit", 0) == ("batch-a", 7)

    def test_resume_flag_and_fingerprint_guard(self, tmp_path):
        assert not RunCheckpoint(tmp_path, fingerprint="abc").resumed
        assert RunCheckpoint(tmp_path, fingerprint="abc").resumed
        with pytest.raises(ValueError, match="different"):
            RunCheckpoint(tmp_path, fingerprint="xyz")

    def test_fingerprint_sensitive_to_array_content(self):
        a = np.zeros((2, 3))
        b = a.copy()
        b[1, 2] = 1e-12
        assert config_fingerprint({"k": 1}, a) == config_fingerprint({"k": 1}, a.copy())
        assert config_fingerprint({"k": 1}, a) != config_fingerprint({"k": 1}, b)


# ── fake cloud ────────────────────────────────────────────────────────────────


class _Job:
    def __init__(self, variables):
        x = variables["x"]
        p = int(abs(x) * 100) % 9 + 1  # deterministic in the circuit input
        self.result = {"0": p, "1": 10 - p}
        self.status = "DONE"


class _Batch:
    def __init__(self, batch_id, jobs):
        self.id = batch_id
        self.ordered_jobs = [_Job(j["variables"]) for j in jobs]
        self.closed = False

    def refresh(self):
        pass


class _FakeCloud:
    """Stands in for both the PasqalCloudBackend and the server: batches persist
    across a simulated process crash, like real cloud batches do."""

    def __init__(self):
        self.batches = {}
        self.jobs_submitted = 0
        self.crash_after_collects = None
        self.collects = 0

    def submit_batch(self, sequence, jobs, open_batch=False):
        batch = _Batch(f"batch-{len(self.batches)}", jobs)
        self.batches[batch.id] = batch
        self.jobs_submitted += len(jobs)
        return batch

    def add_jobs(self, batch, jobs):
        assert not batch.closed, "cannot add jobs to a closed batch"
        batch.ordered_jobs += [_Job(j["variables"]) for j in jobs]
        self.jobs_submitted += len(jobs)

    def collect_job(self, batch, job_index):
        if self.crash_after_collects is not None and self.collects >= self.crash_after_collects:
            raise _Crash("connection lost while waiting for job")
        self.collects += 1
        return batch.ordered_jobs[job_index].result

    def close_batch(self, batch):
        batch.closed = True

    def get_batch(self, batch_id):
        return self.batches[batch_id]


class _FakeCircuit:
    sequence = None

    def create_memory_map(self, data):
        return {"x": float(np.asarray(data).ravel()[0])}


def _cloud_hp(**kw):
    defaults = {
        "n_qubits": 1,
        "measurement_strategy": "ev_samp",
        "backend": "cloud",
        "shots": 10,
        "train_length": 8,
        "test_length": 5,
        "vpt_threshold": 0.0,
    }
    defaults.update(kw)
    return Hyperparameters(**defaults)


def _reservoirs(dim):
    reservoirs = ReservoirCollection()
    reservoirs.add(Reservoir(reservoir_type="res", W_style="rand", output_dim=dim, input_dim=dim))
    reservoirs.add(Reservoir(reservoir_type="input", W_style="rand", output_dim=dim, input_dim=1))
    reservoirs.add(Reservoir(reservoir_type="r_out", output_dim=dim, input_dim=dim))
    reservoirs.add(Reservoir(reservoir_type="x_out", output_dim=1, input_dim=1))
    reservoirs.add(Reservoir(reservoir_type="meas", W_style="rand", output_dim=dim, input_dim=1))
    np.random.seed(0)
    for r in reservoirs:
        if r.W_style is not None:
            r.create_W_matrices()
    return reservoirs


_DATA = np.sin(np.linspace(0, 6, 30)).reshape(1, -1)


class TestWaitForJob:
    @pytest.mark.parametrize("status", ["ERROR", "CANCELED", "CANCELING", "TIMED_OUT"])
    def test_terminal_failure_raises_instead_of_polling_forever(self, status):
        from hqcrc.execution.cloud import wait_for_job

        batch = _Batch("b", [{"variables": {"x": 0.0}}])
        batch.ordered_jobs[0].status = status
        with pytest.raises(RuntimeError, match=status):
            wait_for_job(batch, iteration=0, poll_interval=0, timeout=3)


class TestBatchSplitting:
    """Fit batches hold at most ``hyperparameters.batch_size`` jobs (default
    MAX_JOBS_PER_BATCH). Predict rotates its open batch at MAX_JOBS_PER_BATCH,
    which is patched down to 3 so its rotation is exercised with a handful of steps."""

    @pytest.fixture(autouse=True)
    def _small_batches(self, monkeypatch):
        monkeypatch.setattr("hqcrc.tasks.timeseries.MAX_JOBS_PER_BATCH", 3)

    def test_fit_submits_consecutive_batches_of_batch_size(self, tmp_path, monkeypatch):
        reference = TestFitCircuitLoopCloudResume()._fit(_FakeCloud(), None, monkeypatch)

        cloud = _FakeCloud()
        out = TestFitCircuitLoopCloudResume()._fit(
            cloud,
            RunCheckpoint(tmp_path),
            monkeypatch,
            batch_size=3,
        )

        assert [len(b.ordered_jobs) for b in cloud.batches.values()] == [3, 3, 2]
        assert out == reference
        ckpt = RunCheckpoint(tmp_path)
        assert [ckpt.load_job("fit", t) for t in range(8)] == [
            ("batch-0", 0),
            ("batch-0", 1),
            ("batch-0", 2),
            ("batch-1", 0),
            ("batch-1", 1),
            ("batch-1", 2),
            ("batch-2", 0),
            ("batch-2", 1),
        ]

    @pytest.mark.parametrize(
        "hp_kw, sizes",
        [
            ({}, [8]),  # default MAX_JOBS_PER_BATCH: one batch
            ({"batch_size": 1}, [1] * 8),
            ({"batch_size": 5}, [5, 3]),
            ({"batch_size": 8}, [8]),
        ],
    )
    def test_fit_batch_sizes(self, monkeypatch, hp_kw, sizes):
        reference = TestFitCircuitLoopCloudResume()._fit(_FakeCloud(), None, monkeypatch)
        cloud = _FakeCloud()
        out = TestFitCircuitLoopCloudResume()._fit(cloud, None, monkeypatch, **hp_kw)

        assert [len(b.ordered_jobs) for b in cloud.batches.values()] == sizes
        assert out == reference

    def test_fit_resume_reattaches_across_split_batches(self, tmp_path, monkeypatch):
        cloud = _FakeCloud()
        cloud.crash_after_collects = 4  # dies inside the second batch
        with pytest.raises(_Crash):
            TestFitCircuitLoopCloudResume()._fit(
                cloud,
                RunCheckpoint(tmp_path),
                monkeypatch,
                batch_size=3,
            )

        cloud.crash_after_collects = None
        out = TestFitCircuitLoopCloudResume()._fit(
            cloud,
            RunCheckpoint(tmp_path),
            monkeypatch,
            batch_size=3,
        )

        assert cloud.jobs_submitted == 8  # nothing paid for twice
        assert [len(b.ordered_jobs) for b in cloud.batches.values()] == [3, 3, 2]
        assert out == TestFitCircuitLoopCloudResume()._fit(_FakeCloud(), None, monkeypatch)

    def test_predict_rotates_full_open_batch(self, monkeypatch):
        loop = TestPredictLoopCloudResume()
        cloud = _FakeCloud()
        preds, *_ = loop._predict(cloud, None, monkeypatch, test_length=7)

        assert [len(b.ordered_jobs) for b in cloud.batches.values()] == [3, 3, 1]
        assert all(b.closed for b in cloud.batches.values())
        monkeypatch.setattr("hqcrc.tasks.timeseries.MAX_JOBS_PER_BATCH", 1000)
        ref, *_ = loop._predict(_FakeCloud(), None, monkeypatch, test_length=7)
        np.testing.assert_array_equal(preds, ref)

    def test_predict_ignores_batch_size(self, monkeypatch):
        cloud = _FakeCloud()
        TestPredictLoopCloudResume()._predict(
            cloud,
            None,
            monkeypatch,
            test_length=7,
            batch_size=2,
        )
        assert [len(b.ordered_jobs) for b in cloud.batches.values()] == [3, 3, 1]


class TestBatchSizeValidation:
    @pytest.mark.parametrize("batch_size", [0, -1, MAX_JOBS_PER_BATCH + 1])
    def test_out_of_range_raises(self, batch_size):
        with pytest.raises(ValueError, match="batch_size"):
            _cloud_hp(batch_size=batch_size)

    @pytest.mark.parametrize("batch_size", [1, MAX_JOBS_PER_BATCH])
    def test_bounds_accepted(self, batch_size):
        assert _cloud_hp(batch_size=batch_size).batch_size == batch_size

    def test_default_is_cloud_limit(self):
        assert MAX_JOBS_PER_BATCH == 1000
        assert _cloud_hp().batch_size == MAX_JOBS_PER_BATCH

    def test_local_backend_ignores_it_silently(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            hp = Hyperparameters(n_qubits=1, backend="qutip", batch_size=7)
        assert hp.batch_size == 7


class TestFitCircuitLoopCloudResume:
    def _fit(self, cloud, ckpt, monkeypatch, **hp_kw):
        monkeypatch.setattr("hqcrc.tasks.timeseries.build_backend", lambda **kw: cloud)
        return fit_circuit_loop(
            data=_DATA,
            hyperparameters=_cloud_hp(**hp_kw),
            circuit=_FakeCircuit(),
            checkpoint=ckpt,
        )

    def test_resume_collects_from_original_batch_without_resubmitting(
        self,
        tmp_path,
        monkeypatch,
    ):
        reference = self._fit(_FakeCloud(), None, monkeypatch)

        cloud = _FakeCloud()
        cloud.crash_after_collects = 3
        with pytest.raises(_Crash):
            self._fit(cloud, RunCheckpoint(tmp_path), monkeypatch)
        assert cloud.jobs_submitted == 8

        cloud.crash_after_collects = None
        resumed = self._fit(cloud, RunCheckpoint(tmp_path), monkeypatch)

        assert cloud.jobs_submitted == 8  # nothing paid for twice
        assert cloud.collects == 8  # 3 before the crash + only the 5 missing after
        assert list(resumed) == [f"fit_{t}" for t in range(8)]  # ordered for column_stack
        assert resumed == reference

    def test_failed_job_is_resubmitted_alone(self, tmp_path, monkeypatch):
        cloud = _FakeCloud()
        cloud.crash_after_collects = 3
        with pytest.raises(_Crash):
            self._fit(cloud, RunCheckpoint(tmp_path), monkeypatch)
        cloud.batches["batch-0"].ordered_jobs[5].status = "ERROR"

        cloud.crash_after_collects = None
        resumed = self._fit(cloud, RunCheckpoint(tmp_path), monkeypatch)

        assert cloud.jobs_submitted == 9  # 8 original + the failed one
        assert RunCheckpoint(tmp_path).load_job("fit", 5) == ("batch-1", 0)
        assert resumed == self._fit(_FakeCloud(), None, monkeypatch)

    def test_completed_checkpoint_needs_no_cloud(self, tmp_path, monkeypatch):
        self._fit(_FakeCloud(), RunCheckpoint(tmp_path), monkeypatch)
        idle = _FakeCloud()
        idle.crash_after_collects = 0
        self._fit(idle, RunCheckpoint(tmp_path), monkeypatch)
        assert idle.jobs_submitted == 0


class TestPredictLoopCloudResume:
    def _predict(self, cloud, ckpt, monkeypatch, **hp_kw):
        monkeypatch.setattr("hqcrc.tasks.timeseries.build_backend", lambda **kw: cloud)
        dim = 2
        return predict_loop(
            r=np.full((dim, 1), 0.1),
            data=_DATA,
            W_out=np.random.default_rng(1).standard_normal((1, 1 + dim + 1)),
            measurement_collection=MeasurementProtocolCollection(
                protocols=[MeasurementProtocol(graph=[[0]], n_qubits=1)],
            ),
            hyperparameters=_cloud_hp(**hp_kw),
            reservoirs=_reservoirs(dim),
            circuit=_FakeCircuit(),
            sdk=object(),
            checkpoint=ckpt,
            stage="predict_g0",
        )

    @pytest.mark.parametrize("hp_kw", [{}, {"test_length": 2, "vpt_threshold": 1e12}])
    def test_crash_mid_job_resumes_identically(self, tmp_path, monkeypatch, hp_kw):
        """Second case forces the VPT-extension loop, so the crash lands past test_length."""
        ref_cloud = _FakeCloud()
        ref = self._predict(ref_cloud, None, monkeypatch, **hp_kw)

        cloud = _FakeCloud()
        cloud.crash_after_collects = 3  # step 3's job is submitted, then the run dies
        with pytest.raises(_Crash):
            self._predict(cloud, RunCheckpoint(tmp_path), monkeypatch, **hp_kw)
        assert sorted(RunCheckpoint(tmp_path).load_steps("predict_g0")) == [0, 1, 2]

        cloud.crash_after_collects = None
        resumed = self._predict(cloud, RunCheckpoint(tmp_path), monkeypatch, **hp_kw)

        preds, r_dict, M_dict, outcome_dict, steps = resumed
        ref_preds, ref_r, ref_M, ref_outcomes, ref_steps = ref
        assert steps == ref_steps
        np.testing.assert_array_equal(preds, ref_preds)
        assert list(r_dict) == list(ref_r)
        for key in ref_r:
            np.testing.assert_array_equal(r_dict[key], ref_r[key])
            np.testing.assert_array_equal(M_dict[key], ref_M[key])
        assert outcome_dict == ref_outcomes
        # The in-flight job of step 3 was collected, not resubmitted.
        assert cloud.jobs_submitted == ref_cloud.jobs_submitted

    def test_canceled_job_is_resubmitted_alone(self, tmp_path, monkeypatch):
        """A job canceled on the cloud side (e.g. QPU stopped) costs one resubmission."""
        ref_cloud = _FakeCloud()
        ref = self._predict(ref_cloud, None, monkeypatch)

        cloud = _FakeCloud()
        cloud.crash_after_collects = 3
        with pytest.raises(_Crash):
            self._predict(cloud, RunCheckpoint(tmp_path), monkeypatch)
        batch_id, index = RunCheckpoint(tmp_path).load_job("predict_g0", 3)
        cloud.batches[batch_id].ordered_jobs[index].status = "CANCELED"

        cloud.crash_after_collects = None
        resumed = self._predict(cloud, RunCheckpoint(tmp_path), monkeypatch)
        np.testing.assert_array_equal(resumed[0], ref[0])
        assert cloud.jobs_submitted == ref_cloud.jobs_submitted + 1
        assert RunCheckpoint(tmp_path).load_job("predict_g0", 3)[0] != batch_id


# ── end-to-end: HQCRC on local QuTiP ─────────────────────────────────────────


def _build(checkpoint_dir, seed=7):
    n_qubits = 2
    return HQCRC(
        hyperparameters=Hyperparameters(
            n_qubits=n_qubits,
            reg=_make_register(n_qubits),
            measurement_strategy="ev_samp",
            shots=50,  # local shot sampling draws from the global RNG
            train_length=8,
            prune_length=2,
            test_length=3,
            seed=seed,
        ),
        layer_pulses=_make_layers(input_dim=1),
        measurement_collection=MeasurementProtocolCollection(
            protocols=[MeasurementProtocol(graph=list(range(n_qubits)), n_qubits=n_qubits)],
        ),
        reservoirs=_make_reservoirs(),
        data=np.sin(np.linspace(0, 4, 20)).reshape(1, -1),
        checkpoint_dir=checkpoint_dir,
    )


class TestHQCRCResume:
    @pytest.mark.parametrize("crash_at_call", [4, 11])  # mid-fit, mid-predict
    def test_crash_and_resume_matches_uninterrupted_run(
        self,
        tmp_path,
        monkeypatch,
        crash_at_call,
    ):
        from hqcrc.execution import backend as backend_mod

        reference = _build(tmp_path / "ref")
        ref_pred, _ = reference.run()

        real_run = backend_mod.QutipBackend.run
        calls = {"n": 0, "crash_at": crash_at_call}

        def counting_run(self, sequence):
            calls["n"] += 1
            if calls["n"] == calls["crash_at"]:
                raise _Crash("simulated crash")
            return real_run(self, sequence)

        monkeypatch.setattr(backend_mod.QutipBackend, "run", counting_run)

        with pytest.raises(_Crash):
            _build(tmp_path / "run").run()

        calls["n"], calls["crash_at"] = 0, None
        resumed = _build(tmp_path / "run")
        assert resumed.checkpoint.resumed
        pred, _ = resumed.run()

        np.testing.assert_array_equal(pred, ref_pred)
        np.testing.assert_array_equal(resumed.W_out, reference.W_out)
        np.testing.assert_array_equal(resumed.r_fit, reference.r_fit)
        # Only the steps missing at the crash were executed again.
        total_calls = 8 + reference.test_lengths[0]
        assert calls["n"] == total_calls - (crash_at_call - 1)

    def test_different_config_refuses_to_resume(self, tmp_path):
        _build(tmp_path)
        with pytest.raises(ValueError, match="different configuration"):
            _build(tmp_path, seed=8)


# ── CallbackAdapter ───────────────────────────────────────────────────────────


def _model_with_callbacks(callbacks):
    n_qubits = 2
    return HQCRC(
        hyperparameters=_make_fit_hyperparams(n_qubits),
        layer_pulses=_make_layers(input_dim=1),
        measurement_collection=_make_measurement(n_qubits),
        reservoirs=_make_reservoirs(),
        data=np.random.default_rng(0).standard_normal((1, 20)),
        callbacks=callbacks,
    )


class TestCallbackAdapter:
    def test_hooks_are_noops(self):
        cb = CallbackAdapter()
        assert cb.on_fit_start(None) is None
        assert cb.on_fit_end(None) is None
        assert cb.on_predict_start(None) is None
        assert cb.on_predict_end(None) is None
        assert cb.on_exception(None, RuntimeError("x")) is None

    def test_plain_adapter_does_not_break_fit(self):
        model = _model_with_callbacks([CallbackAdapter()])
        model.fit(outcome_dict=_make_fit_outcome_dict(model.hyperparameters.train_length, 2))
        assert model.W_out is not None

    def test_plain_adapter_lets_the_original_error_through(self, monkeypatch):
        import hqcrc.hqcrc as hqcrc_mod

        def crash(*args, **kwargs):
            raise _Crash("fit failed")

        monkeypatch.setattr(hqcrc_mod, "fit_loop", crash)
        model = _model_with_callbacks([CallbackAdapter()])
        with pytest.raises(_Crash):
            model.fit(outcome_dict=_make_fit_outcome_dict(model.hyperparameters.train_length, 2))

    def test_subclass_hooks_are_called(self):
        calls = []

        class Recorder(CallbackAdapter):
            def on_fit_start(self, model):
                calls.append("fit_start")

            def on_fit_end(self, model):
                calls.append("fit_end")

        model = _model_with_callbacks([Recorder()])
        model.fit(outcome_dict=_make_fit_outcome_dict(model.hyperparameters.train_length, 2))
        assert calls == ["fit_start", "fit_end"]
