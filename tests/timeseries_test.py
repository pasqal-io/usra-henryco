"""Unit tests for hqcrc.tasks.timeseries.fit_loop/predict_loop/average_predictions.

Uses synthetic shot-count outcomes with measurement_strategy='ev_samp' so
these tests stay pure-Python (no qutip circuit simulation needed). predict_loop
tests fake out `build_backend`/the circuit (the actual quantum-execution
boundary) so the reservoir/meas_key logic under test stays isolated from
Pulser/QuTiP.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from hqcrc.config.hyperparams import Hyperparameters
from hqcrc.measurement.protocol import MeasurementProtocol, MeasurementProtocolCollection
from hqcrc.reservoir.reservoir import Reservoir, ReservoirCollection
from hqcrc.tasks.timeseries import average_predictions, fit_loop, predict_loop


def _make_hp(**kw) -> Hyperparameters:
    defaults = {
        "n_qubits": 1,
        "measurement_strategy": "ev_samp",
        "train_length": 3,
        "prune_length": 0,
        "leak_rate": 0.3,
        "regularization": 1e-4,
    }
    defaults.update(kw)
    return Hyperparameters(**defaults)


def _make_outcome_dict(train_length: int) -> dict[str, dict[str, int]]:
    return {f"fit_{t}": {"0": 5, "1": 5} for t in range(train_length)}


class TestFitLoopMeasKey:
    """Tests for fit_loop's meas_key/reservoir_dim params (used for split groups)."""

    def test_default_meas_key_and_reservoir_dim_unchanged(self):
        """Baseline: omitting meas_key/reservoir_dim behaves as before (reservoir_dim
        derived from the measurement collection's own meas_size)."""
        hp = _make_hp()
        protocol = MeasurementProtocol(graph=[[0]], n_qubits=1)
        mc = MeasurementProtocolCollection(protocols=[protocol])

        reservoirs = ReservoirCollection()
        reservoirs.add(Reservoir(reservoir_type="res", W_style="rand", output_dim=1, input_dim=1))
        reservoirs.add(
            Reservoir(reservoir_type="input", W_style="rand", output_dim=1, input_dim=1),
        )
        reservoirs.add(Reservoir(reservoir_type="meas", W_style="rand", output_dim=1, input_dim=1))
        reservoirs.add(Reservoir(reservoir_type="r_out", output_dim=1, input_dim=1))
        reservoirs.add(Reservoir(reservoir_type="x_out", output_dim=1, input_dim=1))
        for r in reservoirs:
            if r.W_style is not None:
                r.create_W_matrices()

        outcome_dict = _make_outcome_dict(hp.train_length)
        data = np.random.randn(1, hp.train_length + 2)

        W_out, states, r, M_array = fit_loop(outcome_dict, data, hp, mc, reservoirs)

        assert M_array.shape[0] == 1
        assert r.shape[0] == 1
        assert states.shape[0] == 3  # 1 (bias) + 1 (r_out) + 1 (x_out)
        assert W_out.shape == (1, 3)

    def test_reservoir_dim_and_meas_key_override_group_size(self):
        """A group's own meas_size (1) can differ from the shared reservoir_dim (3);
        meas_key selects the group's own (non-square) measurement-projection reservoir."""
        hp = _make_hp()
        protocol = MeasurementProtocol(graph=[[0]], n_qubits=1)
        mc = MeasurementProtocolCollection(protocols=[protocol])  # this group's own meas_size = 1
        reservoir_dim = 3  # shared total recurrent dimension across all groups

        reservoirs = ReservoirCollection()
        reservoirs.add(
            Reservoir(
                reservoir_type="res",
                W_style="rand",
                output_dim=reservoir_dim,
                input_dim=reservoir_dim,
            ),
        )
        reservoirs.add(
            Reservoir(
                reservoir_type="input",
                W_style="rand",
                output_dim=reservoir_dim,
                input_dim=1,
            ),
        )
        reservoirs.add(
            Reservoir(
                reservoir_type="r_out",
                output_dim=reservoir_dim,
                input_dim=reservoir_dim,
            ),
        )
        reservoirs.add(Reservoir(reservoir_type="x_out", output_dim=1, input_dim=1))
        meas0 = Reservoir(
            reservoir_type="meas",
            W_style="rand",
            output_dim=reservoir_dim,
            input_dim=1,
        )
        for r in reservoirs:
            if r.W_style is not None:
                r.create_W_matrices()
        meas0.create_W_matrices()
        reservoirs.add(meas0, key="meas0")

        outcome_dict = _make_outcome_dict(hp.train_length)
        data = np.random.randn(1, hp.train_length + 2)

        W_out, states, r, M_array = fit_loop(
            outcome_dict,
            data,
            hp,
            mc,
            reservoirs,
            meas_key="meas0",
            reservoir_dim=reservoir_dim,
        )

        assert M_array.shape[0] == 1  # group's own raw measurement size
        assert r.shape[0] == reservoir_dim  # recurrent state matches the shared total
        assert states.shape[0] == 1 + reservoir_dim + 1  # bias + r_out + x_out
        assert W_out.shape == (1, 1 + reservoir_dim + 1)


class TestAveragePredictions:
    """Tests for average_predictions (combines per-split-group prediction arrays)."""

    def test_single_group_returns_that_group_unchanged(self):
        preds = np.array([[1.0, 2.0, 3.0]])
        result = average_predictions([preds])
        assert np.allclose(result, preds)

    def test_averages_equal_length_groups_elementwise(self):
        p0 = np.array([[1.0, 2.0, 3.0]])
        p1 = np.array([[3.0, 4.0, 5.0]])
        result = average_predictions([p0, p1])
        assert np.allclose(result, np.array([[2.0, 3.0, 4.0]]))

    def test_truncates_to_shortest_group_before_averaging(self):
        """Groups may extend to different lengths (independent VPT-based
        extension); the combined average only covers the common region."""
        p0 = np.array([[1.0, 2.0, 3.0, 4.0]])  # length 4
        p1 = np.array([[5.0, 7.0]])  # length 2 (shorter)
        result = average_predictions([p0, p1])
        assert result.shape == (1, 2)
        assert np.allclose(result, np.array([[3.0, 4.5]]))

    def test_averages_across_multiple_input_dims(self):
        p0 = np.array([[1.0, 2.0], [10.0, 20.0]])
        p1 = np.array([[3.0, 4.0], [30.0, 40.0]])
        result = average_predictions([p0, p1])
        assert np.allclose(result, np.array([[2.0, 3.0], [20.0, 30.0]]))


class TestPredictLoopMeasKey:
    """Tests for predict_loop's new meas_key param (used for split groups).

    Fakes build_backend so the "quantum part" (irrelevant to meas_key
    threading) is stubbed out; the real create_reservoir_vector/meas_key
    selection logic runs unmocked.
    """

    class _FakeSequence:
        def build(self, **kwargs):
            return self

        def measure(self, basis):
            pass

    class _FakeCircuit:
        sequence = None

        def __init__(self):
            self.sequence = TestPredictLoopMeasKey._FakeSequence()

        def create_memory_map(self, data):
            return {}

    class _FakeBackend:
        def __init__(self, outcome):
            self._outcome = outcome

        def run(self, sequence):
            return self._outcome

    def _make_hp(self, **kw):
        defaults = {
            "n_qubits": 1,
            "measurement_strategy": "ev_samp",
            "train_length": 0,
            "test_length": 2,
        }
        defaults.update(kw)
        return Hyperparameters(**defaults)

    def _make_reservoirs(self, reservoir_dim: int) -> ReservoirCollection:
        reservoirs = ReservoirCollection()
        reservoirs.add(
            Reservoir(
                reservoir_type="res",
                W_style="rand",
                output_dim=reservoir_dim,
                input_dim=reservoir_dim,
            ),
        )
        reservoirs.add(
            Reservoir(
                reservoir_type="input",
                W_style="rand",
                output_dim=reservoir_dim,
                input_dim=1,
            ),
        )
        reservoirs.add(
            Reservoir(reservoir_type="r_out", output_dim=reservoir_dim, input_dim=reservoir_dim),
        )
        reservoirs.add(Reservoir(reservoir_type="x_out", output_dim=1, input_dim=1))
        for r in reservoirs:
            if r.W_style is not None:
                r.create_W_matrices()
        for key in ("meas0", "meas1"):
            meas = Reservoir(
                reservoir_type="meas",
                W_style="rand",
                output_dim=reservoir_dim,
                input_dim=1,
            )
            meas.create_W_matrices()
            reservoirs.add(meas, key=key)
        return reservoirs

    def _run(self, monkeypatch, meas_key, reservoirs, reservoir_dim, outcome):
        monkeypatch.setattr(
            "hqcrc.tasks.timeseries.build_backend",
            lambda **kw: self._FakeBackend(outcome),
        )
        hp = self._make_hp()
        protocol = MeasurementProtocol(graph=[[0]], n_qubits=1)
        mc = MeasurementProtocolCollection(protocols=[protocol])
        data = np.random.default_rng(0).standard_normal((1, 4))
        r0 = np.zeros((reservoir_dim, 1))
        W_out = np.random.default_rng(1).standard_normal((1, 1 + reservoir_dim + 1))

        predictions, r_dict, M_dict, outcome_dict, test_length = predict_loop(
            r=r0,
            data=data,
            W_out=W_out,
            measurement_collection=mc,
            hyperparameters=hp,
            reservoirs=reservoirs,
            circuit=self._FakeCircuit(),
            meas_key=meas_key,
        )
        return predictions, r_dict, test_length

    def test_default_meas_key_is_meas(self, monkeypatch):
        """Omitting meas_key defaults to 'meas' (backward-compatible, split=='all')."""
        reservoir_dim = 2
        reservoirs = ReservoirCollection()
        reservoirs.add(
            Reservoir(
                reservoir_type="res",
                W_style="rand",
                output_dim=reservoir_dim,
                input_dim=reservoir_dim,
            ),
        )
        reservoirs.add(
            Reservoir(
                reservoir_type="input",
                W_style="rand",
                output_dim=reservoir_dim,
                input_dim=1,
            ),
        )
        reservoirs.add(
            Reservoir(reservoir_type="r_out", output_dim=reservoir_dim, input_dim=reservoir_dim),
        )
        reservoirs.add(Reservoir(reservoir_type="x_out", output_dim=1, input_dim=1))
        reservoirs.add(
            Reservoir(
                reservoir_type="meas",
                W_style="rand",
                output_dim=reservoir_dim,
                input_dim=1,
            ),
        )
        for r in reservoirs:
            if r.W_style is not None:
                r.create_W_matrices()

        monkeypatch.setattr(
            "hqcrc.tasks.timeseries.build_backend",
            lambda **kw: self._FakeBackend({"0": 5, "1": 5}),
        )
        hp = self._make_hp()
        protocol = MeasurementProtocol(graph=[[0]], n_qubits=1)
        mc = MeasurementProtocolCollection(protocols=[protocol])
        data = np.random.default_rng(0).standard_normal((1, 4))
        r0 = np.zeros((reservoir_dim, 1))
        W_out = np.random.default_rng(1).standard_normal((1, 1 + reservoir_dim + 1))

        predictions, r_dict, M_dict, outcome_dict, test_length = predict_loop(
            r=r0,
            data=data,
            W_out=W_out,
            measurement_collection=mc,
            hyperparameters=hp,
            reservoirs=reservoirs,
            circuit=self._FakeCircuit(),
        )
        assert predictions.shape[1] >= 1

    def test_meas_key_selects_group_specific_reservoir(self, monkeypatch):
        """Different meas_key values ('meas0' vs 'meas1') route the same raw
        measurement vector through different projection reservoirs, so the
        resulting reservoir state r differs even with identical inputs."""
        reservoir_dim = 2
        reservoirs = self._make_reservoirs(reservoir_dim)
        # Unbalanced counts -> nonzero M (a 50/50 split zeroes out exp_value_sampled,
        # which would mask meas_key's effect entirely).
        outcome = {"0": 8, "1": 2}

        _, r_dict0, _ = self._run(monkeypatch, "meas0", reservoirs, reservoir_dim, outcome)
        _, r_dict1, _ = self._run(monkeypatch, "meas1", reservoirs, reservoir_dim, outcome)

        r0 = r_dict0["predict_0"]
        r1 = r_dict1["predict_0"]
        assert not np.allclose(r0, r1)


class TestPredictLoopCloudBackend:
    """predict_loop on the cloud path must feed one step's counts at a time to the
    measurement/reservoir update, as the local backends do.

    Regression: the cloud branch accumulated every step into the dict handed to
    compute_measurement_vector, so at step t M_array was (meas, t+1) and the
    reservoir vector came out with a broken shape.
    """

    @pytest.fixture(autouse=True)
    def _isolated_cwd(self, tmp_path, monkeypatch):
        """Hyperparameters.path defaults to ".", where predict_loop writes its batch log."""
        monkeypatch.chdir(tmp_path)

    class _FakeCloudBackend:
        def __init__(self):
            self.closed = False

        def submit_batch(self, sequence, jobs, open_batch=False):
            return SimpleNamespace(id="batch-0")

        def add_jobs(self, batch, jobs):
            pass

        def collect_job(self, batch, job_index):
            return {"0": 8, "1": 2}

        def close_batch(self, batch):
            self.closed = True

    class _FakeCircuit:
        sequence = None

        def create_memory_map(self, data):
            return {}

    def _reservoirs(self, dim: int) -> ReservoirCollection:
        reservoirs = ReservoirCollection()
        reservoirs.add(
            Reservoir(reservoir_type="res", W_style="rand", output_dim=dim, input_dim=dim),
        )
        reservoirs.add(
            Reservoir(reservoir_type="input", W_style="rand", output_dim=dim, input_dim=1),
        )
        reservoirs.add(Reservoir(reservoir_type="r_out", output_dim=dim, input_dim=dim))
        reservoirs.add(Reservoir(reservoir_type="x_out", output_dim=1, input_dim=1))
        reservoirs.add(
            Reservoir(reservoir_type="meas", W_style="rand", output_dim=dim, input_dim=1),
        )
        for r in reservoirs:
            if r.W_style is not None:
                r.create_W_matrices()
        return reservoirs

    def _run(self, monkeypatch, test_length, vpt_threshold, data_len):
        backend = self._FakeCloudBackend()
        monkeypatch.setattr("hqcrc.tasks.timeseries.build_backend", lambda **kw: backend)
        dim = 2
        hp = Hyperparameters(
            n_qubits=1,
            measurement_strategy="ev_samp",
            backend="cloud",
            shots=10,
            train_length=6,
            test_length=test_length,
            vpt_threshold=vpt_threshold,
        )
        mc = MeasurementProtocolCollection(
            protocols=[MeasurementProtocol(graph=[[0]], n_qubits=1)],
        )
        data = np.random.default_rng(0).standard_normal((1, data_len))
        out = predict_loop(
            r=np.zeros((dim, 1)),
            data=data,
            W_out=np.random.default_rng(1).standard_normal((1, 1 + dim + 1)),
            measurement_collection=mc,
            hyperparameters=hp,
            reservoirs=self._reservoirs(dim),
            circuit=self._FakeCircuit(),
            sdk=object(),
        )
        return out, backend, dim

    def test_per_step_shapes_match_local_backends(self, monkeypatch):
        (predictions, r_dict, M_dict, outcome_dict, steps), backend, dim = self._run(
            monkeypatch,
            test_length=4,
            vpt_threshold=0.0,
            data_len=20,
        )
        assert steps == predictions.shape[1] == 4
        for t in range(4):
            assert M_dict[f"predict_{t}"].shape == (1, 1)
            assert r_dict[f"predict_{t}"].shape == (dim, 1)
        assert len(outcome_dict) == 4  # raw counts of every step are still returned
        assert backend.closed

    def test_extension_loop_shapes(self, monkeypatch):
        """A huge VPT threshold saturates the window, forcing the extension loop."""
        (predictions, r_dict, M_dict, _, steps), _, dim = self._run(
            monkeypatch,
            test_length=2,
            vpt_threshold=1e12,
            data_len=20,
        )
        assert steps > 2
        assert predictions.shape[1] == steps
        for key, M in M_dict.items():
            assert M.shape == (1, 1), key
            assert r_dict[key].shape == (dim, 1), key
