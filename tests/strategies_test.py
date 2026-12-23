"""Unit tests for hqcrc.measurement.strategies.

Focus on the vectorized ``dft`` path: the batched per-qubit spectrum must match
a naive per-rep reference given identical RNG state, extraction must reproduce
``dft_graphs`` semantics, and the chunked accumulation must be chunk-invariant.
"""

import numpy as np
import pytest
import qutip as qt
from numpy.fft import ifft

from hqcrc.config.hyperparams import Hyperparameters
from hqcrc.measurement.protocol import MeasurementProtocol, MeasurementProtocolCollection
from hqcrc.measurement.strategies import (
    _counts_to_int_matrix,
    _dft_spectrum,
    _extract_from_spectrum,
    _single_qubit_z_exact,
    _single_qubit_z_sampled,
    compute_measurement_outcome,
    compute_measurement_vector,
)
from hqcrc.utils.signals import dft_graphs


def _counts():
    """A small, deterministic count dict over 4 qubits."""
    return {"0000": 3, "1010": 5, "1111": 2, "0110": 4}


def _ref_spectrum(count_dict, order, reps):
    """Naive per-rep reference: permute rows, ifft, average |coeff|^order."""
    base = _counts_to_int_matrix(count_dict)
    n_shots, n_qubits = base.shape
    acc = np.zeros(n_qubits)
    for _ in range(reps):
        perm = np.random.permutation(n_shots)
        coeffs = ifft(base[perm], axis=0)
        acc += np.mean(np.abs(coeffs) ** order, axis=0)
    return acc / reps


class TestCountsToIntMatrix:
    def test_shape_and_expansion(self):
        mat = _counts_to_int_matrix(_counts())
        assert mat.shape == (3 + 5 + 2 + 4, 4)

    def test_rows_match_bitstrings(self):
        mat = _counts_to_int_matrix({"0000": 2, "1111": 1})
        assert np.array_equal(mat[:2], np.zeros((2, 4)))
        assert np.array_equal(mat[2], np.ones(4))


class TestDftSpectrum:
    def test_matches_naive_reference(self):
        """Batched spectrum equals the per-rep loop under identical RNG state."""
        counts, reps = _counts(), 50

        np.random.seed(0)
        spectrum = _dft_spectrum(counts, order=1, dft_reps=reps)

        np.random.seed(0)
        ref = _ref_spectrum(counts, order=1, reps=reps)

        assert np.allclose(spectrum, ref, atol=1e-12)

    def test_chunking_is_invariant(self, monkeypatch):
        """Result is independent of how reps are split into FFT chunks."""
        counts, reps = _counts(), 40

        np.random.seed(1)
        full = _dft_spectrum(counts, order=1, dft_reps=reps)

        # Force many small chunks (1 rep at a time).
        monkeypatch.setattr("hqcrc.measurement.strategies._DFT_FFT_CHUNK_ELEMS", 1)
        np.random.seed(1)
        chunked = _dft_spectrum(counts, order=1, dft_reps=reps)

        assert np.allclose(full, chunked, atol=1e-12)


class TestExtractFromSpectrum:
    def test_int_graph_selects_bins(self):
        spectrum = np.array([0.1, 0.2, 0.3, 0.4])
        out = _extract_from_spectrum(spectrum, [0, 2])
        assert np.array_equal(out, np.array([[0.1], [0.3]]))

    def test_grouped_graph_averages(self):
        spectrum = np.array([0.1, 0.2, 0.3, 0.4])
        out = _extract_from_spectrum(spectrum, [[0, 1], [2, 3]])
        assert np.allclose(out, np.array([[0.15], [0.35]]))

    def test_matches_dft_graphs_on_shared_samples(self):
        """extract(mean-over-reps spectrum) == mean-over-reps of dft_graphs."""
        counts, reps, graph = _counts(), 30, [[0, 1], [2, 3]]

        np.random.seed(2)
        spectrum = _dft_spectrum(counts, order=1, dft_reps=reps)
        via_spectrum = _extract_from_spectrum(spectrum, graph)

        np.random.seed(2)
        base = _counts_to_int_matrix(counts)
        n_shots = base.shape[0]
        acc = np.zeros((len(graph), 1))
        for _ in range(reps):
            perm = np.random.permutation(n_shots)
            acc += dft_graphs(base[perm], graph=graph)
        via_dft_graphs = acc / reps

        assert np.allclose(via_spectrum, via_dft_graphs, atol=1e-12)


class TestComputeMeasurementVectorDft:
    def test_shape_ordering_and_keys(self):
        counts = _counts()
        outcome_dict = {"t0": counts, "t1": counts}
        p0 = MeasurementProtocol(graph=[[0, 1], [2, 3]], n_qubits=4)
        p1 = MeasurementProtocol(graph=[[0], [1], [2]], n_qubits=4)
        collection = MeasurementProtocolCollection(protocols=[p0, p1])
        hp = Hyperparameters(n_qubits=4, measurement_strategy="dft", dft_reps=20)

        np.random.seed(3)
        result = compute_measurement_vector(outcome_dict, collection, hp)

        assert list(result.keys()) == ["t0", "t1"]
        # Stacked in ascending order-number order: p0 (2 rows) then p1 (3 rows).
        assert result["t0"].shape == (p0.size + p1.size, 1)

    def test_spectrum_shared_across_protocols(self):
        """Each protocol slices one shared spectrum, so results are consistent."""
        counts = _counts()
        p0 = MeasurementProtocol(graph=[[0, 1], [2, 3]], n_qubits=4)
        p1 = MeasurementProtocol(graph=[[0], [1], [2]], n_qubits=4)
        collection = MeasurementProtocolCollection(protocols=[p0, p1])
        hp = Hyperparameters(n_qubits=4, measurement_strategy="dft", dft_reps=20)

        np.random.seed(4)
        result = compute_measurement_vector({"t0": counts}, collection, hp)

        np.random.seed(4)
        spectrum = _dft_spectrum(counts, order=1, dft_reps=20)
        expected = np.vstack(
            [_extract_from_spectrum(spectrum, p.graph) for p in collection],
        )

        assert np.allclose(result["t0"], expected, atol=1e-12)


class TestTheoreticalAndSignedDFT:
    """The 'dft_th', 'dft_sign' and 'dft_th_sign' strategies."""

    @staticmethod
    def _state():
        """|0> on qubit 0, |+> on qubit 1 → exact <Z> = (+1, 0)."""
        plus = (qt.basis(2, 0) + qt.basis(2, 1)).unit()
        return qt.tensor(qt.basis(2, 0), plus)

    def test_exact_single_qubit_z(self):
        assert np.allclose(_single_qubit_z_exact(self._state(), 2), [1.0, 0.0])

    def test_dft_th_matches_closed_form(self):
        protocol = MeasurementProtocol(graph=[[0], [1]], n_qubits=2)
        out = compute_measurement_outcome(self._state(), protocol, "dft_th", dft_M=100)

        expected = (
            np.sqrt(np.pi / 100) * np.sqrt(1 - np.array([1.0, 0.0]) ** 2) / 4
            + (1 - np.array([1.0, 0.0])) / 200
        )
        assert np.allclose(out.ravel(), expected)

    def test_dft_th_group_is_mean_over_nodes(self):
        protocol = MeasurementProtocol(graph=[[0], [1], [0, 1]], n_qubits=2)
        out = compute_measurement_outcome(self._state(), protocol, "dft_th", dft_M=100).ravel()
        assert out[2] == pytest.approx((out[0] + out[1]) / 2)

    def test_dft_th_approximates_empirical_dft(self):
        """The closed form is the large-sample limit of the sampled 'dft' read-out."""
        protocol = MeasurementProtocol(graph=[[1]], n_qubits=2)
        theory = compute_measurement_outcome(self._state(), protocol, "dft_th", dft_M=200)

        np.random.seed(7)
        counts = {"00": 100, "01": 100}  # qubit 1 unbiased, 200 shots
        empirical = compute_measurement_outcome(counts, protocol, "dft", dft_reps=50)

        assert empirical[0, 0] == pytest.approx(theory[0, 0], rel=0.05)

    def test_dft_th_sign_flips_negative_z(self):
        """<Z_1> < 0 flips its component; <Z_0> > 0 leaves its own unchanged."""
        biased = (np.sqrt(0.2) * qt.basis(2, 0) + np.sqrt(0.8) * qt.basis(2, 1)).unit()
        state = qt.tensor(qt.basis(2, 0), biased)
        protocol = MeasurementProtocol(graph=[[0], [1]], n_qubits=2)

        plain = compute_measurement_outcome(state, protocol, "dft_th", dft_M=100).ravel()
        signed = compute_measurement_outcome(state, protocol, "dft_th_sign", dft_M=100).ravel()

        assert _single_qubit_z_exact(state, 2)[1] < 0
        assert signed[0] == pytest.approx(plain[0])
        assert signed[1] == pytest.approx(-plain[1])

    def test_sampled_z_from_counts(self):
        counts = {"00": 75, "11": 25}
        assert np.allclose(_single_qubit_z_sampled(counts, 2), [0.5, 0.5])

    def test_dft_sign_applies_sampled_signs(self):
        counts = {"00": 20, "11": 80}  # both qubits have sampled <Z> = -0.6
        protocol = MeasurementProtocol(graph=[[0], [1], [0, 1]], n_qubits=2)

        np.random.seed(11)
        signed = compute_measurement_outcome(counts, protocol, "dft_sign", dft_reps=20).ravel()
        np.random.seed(11)
        plain = compute_measurement_outcome(counts, protocol, "dft", dft_reps=20).ravel()

        assert np.allclose(signed, -plain)

    def test_collection_paths_match_single_protocol(self):
        """The shared-spectrum vector path equals the per-protocol path."""
        state = self._state()
        p0 = MeasurementProtocol(graph=[[0], [1]], n_qubits=2)
        p1 = MeasurementProtocol(graph=[[0, 1]], n_qubits=2)
        collection = MeasurementProtocolCollection(protocols=[p0, p1])
        hp = Hyperparameters(n_qubits=2, measurement_strategy="dft_th_sign", dft_M=100)

        result = compute_measurement_vector({"t0": state}, collection, hp)
        expected = np.vstack(
            [compute_measurement_outcome(state, p, "dft_th_sign", dft_M=100) for p in collection],
        )
        assert np.allclose(result["t0"], expected)

    def test_hyperparameter_sampling_flags(self):
        assert Hyperparameters(n_qubits=2, measurement_strategy="dft_sign").sampling is True
        for strategy in ("dft_th", "dft_th_sign"):
            hp = Hyperparameters(n_qubits=2, measurement_strategy=strategy, shots=500)
            assert hp.sampling is False
            assert hp.shots == 0

    def test_dft_closed_uses_sampled_z_and_shot_count(self):
        counts = {"00": 300, "01": 100}  # <Z_0> = 1, <Z_1> = 0.5, M = 400
        protocol = MeasurementProtocol(graph=[[0], [1]], n_qubits=2)

        out = compute_measurement_outcome(counts, protocol, "dft_closed").ravel()

        z = np.array([1.0, 0.5])
        expected = np.sqrt(np.pi / 400) * np.sqrt(1 - z**2) / 4 + (1 - z) / 800
        assert np.allclose(out, expected)

    def test_dft_closed_group_is_mean_over_nodes(self):
        counts = {"00": 300, "01": 100}
        protocol = MeasurementProtocol(graph=[[0], [1], [0, 1]], n_qubits=2)
        out = compute_measurement_outcome(counts, protocol, "dft_closed").ravel()
        assert out[2] == pytest.approx((out[0] + out[1]) / 2)

    def test_dft_closed_converges_to_dft_th(self):
        """With many shots the sampled read-out approaches the exact-state one."""
        protocol = MeasurementProtocol(graph=[[0], [1]], n_qubits=2)
        shots = 20_000
        counts = {"00": shots // 2, "01": shots // 2}  # matches self._state()

        sampled = compute_measurement_outcome(counts, protocol, "dft_closed").ravel()
        exact = compute_measurement_outcome(
            self._state(),
            protocol,
            "dft_th",
            dft_M=shots,
        ).ravel()

        # atol accommodates the qt.expect round-off in the exact <Z_0> = 1 arm.
        assert np.allclose(sampled, exact, atol=1e-9)

    def test_dft_closed_collection_path_matches_single_protocol(self):
        counts = {"00": 300, "01": 60, "11": 40}
        p0 = MeasurementProtocol(graph=[[0], [1]], n_qubits=2)
        p1 = MeasurementProtocol(graph=[[0, 1]], n_qubits=2)
        collection = MeasurementProtocolCollection(protocols=[p0, p1])
        hp = Hyperparameters(n_qubits=2, measurement_strategy="dft_closed", shots=400)

        result = compute_measurement_vector({"t0": counts}, collection, hp)
        expected = np.vstack(
            [compute_measurement_outcome(counts, p, "dft_closed") for p in collection],
        )
        assert np.allclose(result["t0"], expected)

    def test_dft_closed_requires_sampling(self):
        hp = Hyperparameters(n_qubits=2, measurement_strategy="dft_closed", shots=400)
        assert hp.sampling is True
        assert hp.shots == 400
