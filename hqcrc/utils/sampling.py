"""Sampling helpers: bitstring counts, shot sampling from QuTiP states, basis rotations."""

from collections import Counter
from collections.abc import Sequence
from typing import Union

import numpy as np
import qutip as qt
from qutip.qip.operations import rx, ry

Bit = Union[int, str]
KeyType = Union[str, Sequence[Bit]]


def _to_bits_tuple(key: KeyType) -> tuple[int, ...]:
    """Converts a bitstring key to a tuple of integer bits.

    Args:
        key: A bitstring as a str (e.g. '0101'), list, or tuple of bit values.

    Returns:
        Tuple of integers, each 0 or 1.
    """
    if isinstance(key, str):
        return tuple(int(c) for c in key)

    return tuple(int(c) for c in key)


def _normalize_counts(
    counts: dict[KeyType, float],
) -> tuple[dict[tuple[int, ...], float], int]:
    """Normalizes a count dictionary to probabilities.

    Args:
        counts: Dictionary mapping bitstring keys to nonnegative counts or probabilities.

    Returns:
        A tuple (probs, n) where probs maps bit tuples to normalized probabilities
        and n is the number of bits per bitstring.

    Raises:
        ValueError: If counts is empty, any value is negative, bitstrings have
            inconsistent lengths, or the total count is zero.
    """
    probs: dict[tuple[int, ...], float] = {}
    total = 0.0

    # Convert keys and accumulate total
    converted = {}
    lengths = set()
    for k, v in counts.items():
        if v < 0:
            raise ValueError("Counts/probabilities must be nonnegative.")
        bits = _to_bits_tuple(k)
        lengths.add(len(bits))
        converted[bits] = converted.get(bits, 0.0) + float(v)
        total += float(v)

    if not converted:
        raise ValueError("Empty dictionary of counts/probabilities.")

    if len(lengths) != 1:
        raise ValueError("All bitstrings must have the same length.")
    n = lengths.pop()

    if total == 0:
        raise ValueError("Sum of counts/probabilities must be > 0.")

    # If already probabilities (sum≈1), this still normalizes safely
    for bits, v in converted.items():
        probs[bits] = v / total

    return probs, n


def flip_bits(bitstring: str) -> str:
    """Return the bitstring unchanged, despite the name.

    The mapping is ``'0' -> '0'`` and anything else ``-> '1'``, so a string of
    ``'0'`` and ``'1'`` comes back as it was. It is kept as is because changing it
    would change the bitstring labels of every local sampling run.

    Args:
        bitstring: String of ``'0'`` and ``'1'``.

    Returns:
        The same bitstring.
    """
    return "".join("0" if bit == "0" else "1" for bit in bitstring)


def index_to_bitstring(index: int, num_bits: int) -> str:
    """Return the zero-padded binary representation of an index.

    The result is passed through :func:`flip_bits`, which leaves it unchanged, so
    the most significant bit comes first.

    Args:
        index: Basis-state index to convert.
        num_bits: Length of the bitstring.

    Returns:
        The bitstring of ``index``, ``num_bits`` characters long.
    """
    return flip_bits(format(index, f"0{num_bits}b"))


def generate_bitstrings(p) -> list[str]:
    """Return the bitstring labels of the indices ``0`` to ``len(p) - 1``.

    Args:
        p: Probability vector; only its length is used. The bit length is that
            of ``len(p) - 1``.

    Returns:
        One bitstring per entry of ``p``, as given by :func:`index_to_bitstring`.
    """
    num_bits = (len(p) - 1).bit_length()  # Compute the necessary bit length
    return [index_to_bitstring(i, num_bits) for i in range(len(p))]


def sample_bitstrings(p, N: int) -> np.ndarray:
    """Draw ``N`` basis states from a probability vector and return their bitstrings.

    Samples with ``np.random.choice``, so draws come from NumPy's global generator.

    Args:
        p: Probability vector over the ``2**n_qubits`` basis states; must sum to 1.
        N: Number of samples.

    Returns:
        Array of shape ``(N,)`` of bitstrings.
    """
    bitstrings = generate_bitstrings(p)

    # Sample indices according to probability distribution
    sampled_indices = np.random.choice(len(p), size=N, p=p)

    # Convert indices to corresponding bitstrings
    register = [bitstrings[i] for i in sampled_indices]

    return np.array(register)


def count_bitstring_occurrences(bitstring_list: list[str]) -> dict[str, int]:
    """Count how often each bitstring occurs.

    Args:
        bitstring_list: Bitstrings, e.g. ``['00', '01', '00']``.

    Returns:
        Mapping from bitstring to its number of occurrences.
    """
    return dict(Counter(bitstring_list))


def bitstrings_to_bitlists(bitstrings: np.ndarray) -> np.ndarray:
    """Convert bitstrings to a 2-D integer array.

    Args:
        bitstrings: 1-D array of bitstrings, e.g. ``['010', '101']``.

    Returns:
        Integer array of shape ``(n_samples, n_bits)`` with values 0 or 1.
    """
    return np.array([list(map(int, bit)) for bit in bitstrings])


def sample_psi(psi: qt.Qobj, n_samp: int) -> tuple[np.ndarray, np.ndarray | list[str]]:
    """Sample computational-basis measurement outcomes from a quantum state.

    A ket is renormalised if its norm is not 1; for a density matrix the
    probabilities are the real part of its diagonal. Draws come from NumPy's
    global generator.

    Args:
        psi: Quantum state, a ket or a density matrix.
        n_samp: Number of samples to draw.

    Returns:
        A pair ``(outcomes, bitstrings)``: an integer array of shape
        ``(n_samp, n_qubits)`` and the array of the ``n_samp`` sampled bitstrings.
    """
    if psi.type == "ket":
        if psi.norm() != 1.0:
            psi = psi / psi.norm()
        prob = (np.abs(psi.full()) ** 2).reshape(-1)
    else:
        prob = np.real(np.diag(psi.full()))
    bitstrings = sample_bitstrings(prob.reshape(-1), n_samp)
    outcomes = bitstrings_to_bitlists(bitstrings)
    return outcomes, bitstrings


def generate_samples_from_counts(bitstring_count_dict: dict[str, int]) -> np.ndarray:
    """Expand a count dictionary into a shuffled array of shots.

    Draws a new seed from NumPy's global generator and reseeds the global
    generator with it before shuffling, so it changes the global random state.

    Args:
        bitstring_count_dict: Mapping from bitstring to shot count.

    Returns:
        Integer array of shape ``(n_shots, n_bits)`` with values 0 or 1, one row
        per shot in random order.
    """
    seed = np.random.randint(0, 2**16)
    np.random.seed(seed)
    # Expand the bitstrings into a list with repetition
    samples = [
        bitstring for bitstring, count in bitstring_count_dict.items() for _ in range(count)
    ]

    # Shuffle the list
    np.random.shuffle(samples)

    # Convert list of bitstrings into numpy array of 0s and 1s
    return np.array([[int(bit) for bit in sample] for sample in samples])


def prerotation(
    psi: qt.Qobj,
    basis: str,
    NQ: int,
) -> qt.Qobj:
    """Rotate every qubit so that a Z measurement reads out the requested basis.

    The rotation is applied by left multiplication, ``rot * psi``, which is the
    correct transformation for a ket.

    Args:
        psi: Input quantum state.
        basis: Target measurement basis: ``'X'`` applies ``Ry(-pi/2)`` to each
            qubit, ``'Y'`` applies ``Rx(pi/2)`` to each qubit, ``'Z'`` returns
            ``psi`` unchanged.
        NQ: Number of qubits.

    Returns:
        The rotated state.

    Raises:
        ValueError: If ``basis`` is not ``'X'``, ``'Y'`` or ``'Z'``.
    """
    if basis == "X":
        rot = qt.tensor([ry(-np.pi / 2)] * NQ)
        return rot * psi
    if basis == "Y":
        rot = qt.tensor([rx(np.pi / 2)] * NQ)
        return rot * psi
    if basis == "Z":
        return psi

    raise ValueError(f"Invalid basis: {basis}. Currently supported bases: ['X', 'Y', 'Z']")
