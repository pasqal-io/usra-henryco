"""Tests for register multiplexing via ``Hyperparameters.replicas``.

A register of ``replicas * n_qubits`` physical atoms holds ``replicas`` non-interacting
copies of the ``n_qubits`` reservoir, in replica-major order. Each physical shot is
folded into ``replicas`` logical shots before measurement features are computed;
raw physical outcomes are what gets stored.
"""

import warnings

import numpy as np
import pytest
from pulser import Register

from hqcrc.config.hyperparams import Hyperparameters
from hqcrc.execution.cloud import collapse_replicas
from hqcrc.measurement.protocol import MeasurementProtocol, MeasurementProtocolCollection
from hqcrc.reservoir.reservoir import Reservoir, ReservoirCollection
from hqcrc.tasks.timeseries import fit_loop, predict_loop


def _register(n_atoms: int, spacing: float = 6.0) -> Register:
    return Register({f"q{i}": (i * spacing, 0.0) for i in range(n_atoms)})


def _reservoirs() -> ReservoirCollection:
    reservoirs = ReservoirCollection()
    reservoirs.add(Reservoir(reservoir_type="res", W_style="rand", output_dim=1, input_dim=1))
    reservoirs.add(Reservoir(reservoir_type="input", W_style="rand", output_dim=1, input_dim=1))
    reservoirs.add(Reservoir(reservoir_type="meas", W_style="rand", output_dim=1, input_dim=1))
    reservoirs.add(Reservoir(reservoir_type="r_out", output_dim=1, input_dim=1))
    reservoirs.add(Reservoir(reservoir_type="x_out", output_dim=1, input_dim=1))
    for r in reservoirs:
        if r.W_style is not None:
            r.create_W_matrices()
    return reservoirs


def _collection() -> MeasurementProtocolCollection:
    return MeasurementProtocolCollection(
        protocols=[MeasurementProtocol(graph=[[0]], n_qubits=1)],
    )


class TestCollapseReplicas:
    def test_folds_each_physical_shot_into_replica_shots(self):
        """'0000' -> '00','00' and '0110' -> '01','10' for n_qubits=2, replicas=2."""
        out = collapse_replicas({"0000": 1, "0110": 1}, n_qubits=2, replicas=2)
        assert out == {"00": 2, "01": 1, "10": 1}

    def test_counts_are_weighted(self):
        out = collapse_replicas({"0110": 3}, n_qubits=2, replicas=2)
        assert out == {"01": 3, "10": 3}

    def test_total_shots_multiply_by_replicas(self):
        counts = {"010011": 4, "111000": 6}
        out = collapse_replicas(counts, n_qubits=2, replicas=3)
        assert sum(out.values()) == 3 * sum(counts.values())

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="replicas"):
            collapse_replicas({"011": 1}, n_qubits=2, replicas=2)


class TestHyperparametersReplicas:
    @pytest.mark.parametrize(
        "strategy",
        ["exp_value", "ev_noise", "rand", "dft_th", "dft_th_sign"],
    )
    def test_exact_strategy_with_replicas_raises(self, strategy):
        with pytest.raises(ValueError, match="replicas"):
            Hyperparameters(n_qubits=2, replicas=2, measurement_strategy=strategy)

    @pytest.mark.parametrize(
        "strategy",
        ["ev_samp", "dft", "dft2", "dft_sign", "dft_closed"],
    )
    def test_sampling_strategy_with_replicas_accepted(self, strategy):
        hp = Hyperparameters(n_qubits=2, replicas=2, measurement_strategy=strategy, shots=10)
        assert hp.replicas == 2

    def test_replicas_below_one_raises(self):
        with pytest.raises(ValueError, match="replicas"):
            Hyperparameters(n_qubits=2, replicas=0, measurement_strategy="dft")

    def test_register_size_mismatch_raises(self):
        with pytest.raises(ValueError, match="replicas"):
            Hyperparameters(
                n_qubits=2,
                replicas=2,
                measurement_strategy="dft",
                reg=_register(3),
            )

    def test_matching_register_does_not_warn(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            Hyperparameters(
                n_qubits=2,
                replicas=2,
                measurement_strategy="dft",
                reg=_register(4),
            )


class TestFitLoopReplicas:
    def test_physical_outcomes_match_their_logical_equivalent(self):
        """fit_loop on physical 2-replica counts equals fit_loop on the folded counts."""
        physical = {f"fit_{t}": {"01": 6, "00": 4} for t in range(3)}
        logical = {f"fit_{t}": {"0": 14, "1": 6} for t in range(3)}
        data = np.random.default_rng(0).standard_normal((1, 5))
        reservoirs = _reservoirs()
        kw = {
            "n_qubits": 1,
            "measurement_strategy": "ev_samp",
            "train_length": 3,
            "prune_length": 0,
        }

        W_phys, _, r_phys, M_phys = fit_loop(
            physical,
            data,
            Hyperparameters(replicas=2, **kw),
            _collection(),
            reservoirs,
        )
        W_log, _, r_log, M_log = fit_loop(
            logical,
            data,
            Hyperparameters(**kw),
            _collection(),
            reservoirs,
        )

        assert np.allclose(M_phys, M_log)
        assert np.allclose(r_phys, r_log)
        assert np.allclose(W_phys, W_log)

    def test_does_not_mutate_stored_outcomes(self):
        physical = {f"fit_{t}": {"01": 6, "00": 4} for t in range(3)}
        data = np.random.default_rng(0).standard_normal((1, 5))
        hp = Hyperparameters(
            n_qubits=1,
            replicas=2,
            measurement_strategy="ev_samp",
            train_length=3,
            prune_length=0,
        )
        fit_loop(physical, data, hp, _collection(), _reservoirs())
        assert physical["fit_0"] == {"01": 6, "00": 4}

    def test_wrong_bitstring_length_raises(self):
        """e.g. reloading a replicas=1 run with replicas=2 set by mistake."""
        outcomes = {f"fit_{t}": {"0": 6, "1": 4} for t in range(3)}
        hp = Hyperparameters(
            n_qubits=1,
            replicas=2,
            measurement_strategy="ev_samp",
            train_length=3,
            prune_length=0,
        )
        data = np.random.default_rng(0).standard_normal((1, 5))
        with pytest.raises(ValueError, match="replicas"):
            fit_loop(outcomes, data, hp, _collection(), _reservoirs())


class TestPredictLoopReplicas:
    class _FakeSequence:
        def build(self, **kwargs):
            return self

        def measure(self, basis):
            pass

    class _FakeCircuit:
        def __init__(self):
            self.sequence = TestPredictLoopReplicas._FakeSequence()

        def create_memory_map(self, data):
            return {}

    class _FakeBackend:
        def __init__(self, outcome):
            self._outcome = outcome

        def run(self, sequence):
            return dict(self._outcome)

    def _predict(self, monkeypatch, outcome, replicas):
        monkeypatch.setattr(
            "hqcrc.tasks.timeseries.build_backend",
            lambda **kw: self._FakeBackend(outcome),
        )
        hp = Hyperparameters(
            n_qubits=1,
            replicas=replicas,
            measurement_strategy="ev_samp",
            train_length=0,
            test_length=2,
        )
        return predict_loop(
            r=np.zeros((1, 1)),
            data=np.random.default_rng(0).standard_normal((1, 4)),
            W_out=np.random.default_rng(1).standard_normal((1, 3)),
            measurement_collection=_collection(),
            hyperparameters=hp,
            reservoirs=_reservoirs(),
            circuit=self._FakeCircuit(),
        )

    def test_features_use_logical_counts_and_outcomes_stay_physical(self, monkeypatch):
        np.random.seed(0)
        _, r_phys, M_phys, outcomes_phys, _ = self._predict(
            monkeypatch,
            {"01": 6, "00": 4},
            replicas=2,
        )
        np.random.seed(0)
        _, r_log, M_log, _, _ = self._predict(monkeypatch, {"0": 14, "1": 6}, replicas=1)

        assert np.allclose(M_phys["predict_0"], M_log["predict_0"])
        assert np.allclose(r_phys["predict_0"], r_log["predict_0"])
        # Stored outcomes are the raw physical counts.
        assert all(len(b) == 2 for o in outcomes_phys.values() for b in o)
