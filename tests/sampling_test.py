"""Unit tests for hqcrc.utils.sampling."""

import numpy as np
import pytest
import qutip as qt

from hqcrc.utils.sampling import (
    _normalize_counts,
    _to_bits_tuple,
    bitstrings_to_bitlists,
    count_bitstring_occurrences,
    flip_bits,
    generate_bitstrings,
    generate_samples_from_counts,
    index_to_bitstring,
    prerotation,
    sample_bitstrings,
    sample_psi,
)


@pytest.fixture
def divisions(monkeypatch):
    """Counts Qobj divisions, i.e. renormalisations inside sample_psi."""
    calls = {"n": 0}
    real_truediv = qt.Qobj.__truediv__

    def counting_truediv(self, other):
        calls["n"] += 1
        return real_truediv(self, other)

    monkeypatch.setattr(qt.Qobj, "__truediv__", counting_truediv)
    yield calls


class TestSamplePsi:
    def test_normalised_ket_is_not_renormalised(self, divisions):
        psi = qt.basis(4, 2)
        assert psi.norm() == 1.0
        np.random.seed(0)
        outcomes, bitstrings = sample_psi(psi, 5)
        assert divisions["n"] == 0
        assert len(bitstrings) == 5 and len(set(bitstrings)) == 1
        assert outcomes.shape == (5, 2)

    def test_unnormalised_ket_is_renormalised(self, divisions):
        psi = 3.0 * qt.basis(4, 1)
        np.random.seed(0)
        _, bitstrings = sample_psi(psi, 5)
        assert divisions["n"] == 1
        assert len(bitstrings) == 5 and len(set(bitstrings)) == 1

    def test_density_matrix_uses_its_diagonal(self):
        rho = qt.ket2dm(qt.basis(4, 3))
        np.random.seed(0)
        outcomes, bitstrings = sample_psi(rho, 4)
        assert outcomes.shape == (4, 2)
        assert list(bitstrings) == [generate_bitstrings([0, 0, 0, 1])[3]] * 4

    def test_outcomes_are_the_bits_of_the_bitstrings(self):
        psi = (qt.basis(8, 1) + qt.basis(8, 6)).unit()
        np.random.seed(1)
        outcomes, bitstrings = sample_psi(psi, 20)
        np.testing.assert_array_equal(outcomes, bitstrings_to_bitlists(bitstrings))
        assert set(bitstrings) <= {generate_bitstrings(range(8))[i] for i in (1, 6)}


class TestBitKeys:
    @pytest.mark.parametrize("key", ["0110", [0, 1, 1, 0], ("0", "1", "1", "0")])
    def test_to_bits_tuple(self, key):
        assert _to_bits_tuple(key) == (0, 1, 1, 0)

    def test_normalize_counts(self):
        probs, n = _normalize_counts({"01": 1, "10": 3})
        assert n == 2
        assert probs == {(0, 1): 0.25, (1, 0): 0.75}

    def test_normalize_counts_merges_equivalent_keys(self):
        probs, _ = _normalize_counts({"01": 1, (0, 1): 1, "11": 2})
        assert probs == {(0, 1): 0.5, (1, 1): 0.5}

    @pytest.mark.parametrize(
        ("counts", "message"),
        [
            ({}, "Empty dictionary"),
            ({"01": -1}, "must be nonnegative"),
            ({"01": 1, "1": 1}, "same length"),
            ({"01": 0, "10": 0}, "must be > 0"),
        ],
    )
    def test_normalize_counts_rejects(self, counts, message):
        with pytest.raises(ValueError, match=message):
            _normalize_counts(counts)


class TestBitstrings:
    @pytest.mark.xfail(
        strict=True,
        reason="flip_bits is a no-op: it maps '0' to '0' and '1' to '1' (README known issue). "
        "Fixing it would change the bitstring labels of every local sampling run.",
    )
    def test_flip_bits_flips(self):
        assert flip_bits("0011") == "1100"

    def test_index_to_bitstring_has_fixed_width(self):
        assert [len(index_to_bitstring(i, 5)) for i in (0, 7, 31)] == [5, 5, 5]

    @pytest.mark.parametrize(("n_probs", "width"), [(2, 1), (4, 2), (8, 3), (16, 4)])
    def test_generate_bitstrings_are_distinct_and_fixed_width(self, n_probs, width):
        bits = generate_bitstrings([0.0] * n_probs)
        assert len(bits) == n_probs == len(set(bits))
        assert {len(b) for b in bits} == {width}
        assert set("".join(bits)) == {"0", "1"}

    def test_sample_bitstrings_follows_a_deterministic_distribution(self):
        p = np.array([0.0, 0.0, 1.0, 0.0])
        np.random.seed(0)
        samples = sample_bitstrings(p, 6)
        assert samples.shape == (6,)
        assert set(samples) == {generate_bitstrings(p)[2]}

    def test_sample_bitstrings_frequencies(self):
        p = np.array([0.25, 0.75])
        np.random.seed(0)
        counts = count_bitstring_occurrences(list(sample_bitstrings(p, 4000)))
        labels = generate_bitstrings(p)
        assert counts[labels[1]] / 4000 == pytest.approx(0.75, abs=0.03)

    def test_count_bitstring_occurrences(self):
        assert count_bitstring_occurrences(["00", "10", "00"]) == {"00": 2, "10": 1}

    def test_bitstrings_to_bitlists(self):
        out = bitstrings_to_bitlists(np.array(["010", "111"]))
        np.testing.assert_array_equal(out, [[0, 1, 0], [1, 1, 1]])


class TestGenerateSamplesFromCounts:
    def test_rows_reproduce_the_counts(self):
        np.random.seed(0)
        samples = generate_samples_from_counts({"01": 3, "11": 1, "00": 2})
        assert samples.shape == (6, 2)
        rows = sorted(map(tuple, samples.tolist()))
        assert rows == [(0, 0)] * 2 + [(0, 1)] * 3 + [(1, 1)]

    def test_depends_on_the_global_seed(self):
        counts = {"0": 50, "1": 50}
        np.random.seed(5)
        a = generate_samples_from_counts(counts)
        np.random.seed(5)
        b = generate_samples_from_counts(counts)
        np.testing.assert_array_equal(a, b)


class TestPrerotation:
    def _probs(self, psi):
        return np.abs(psi.full().ravel()) ** 2

    def test_z_is_unchanged(self):
        psi = qt.rand_ket(4)
        assert prerotation(psi, "Z", 2) is psi

    def test_x_eigenstate_maps_to_a_computational_state(self):
        plus = (qt.basis(2, 0) + qt.basis(2, 1)).unit()
        out = prerotation(qt.tensor(plus, plus), "X", 2)
        np.testing.assert_allclose(self._probs(out), [1, 0, 0, 0], atol=1e-12)

    def test_y_eigenstate_maps_to_a_computational_state(self):
        plus_i = (qt.basis(2, 0) + 1j * qt.basis(2, 1)).unit()
        out = prerotation(qt.tensor(plus_i, plus_i, plus_i), "Y", 3)
        np.testing.assert_allclose(self._probs(out), np.eye(8)[0], atol=1e-12)

    def test_invalid_basis(self):
        with pytest.raises(ValueError, match="Invalid basis: W"):
            prerotation(qt.basis(2, 0), "W", 1)
