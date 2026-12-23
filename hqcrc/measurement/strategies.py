"""Measurement strategies: turn backend outcomes into read-out feature vectors.

:func:`compute_measurement_vector` dispatches on ``Hyperparameters.measurement_strategy``
and :func:`compute_measurement_outcome` evaluates one protocol for one outcome.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Literal
from zlib import crc32

import numpy as np
import qutip as qt
import torch
from numpy.fft import ifft

from hqcrc.config.hyperparams import Hyperparameters
from hqcrc.measurement.protocol import Id, MeasurementProtocol, MeasurementProtocolCollection, Z

# Peak number of complex FFT elements processed per batched chunk in
# :func:`_dft_spectrum`. Bounds memory of the (chunk, n_shots, n_qubits) FFT to
# roughly 128 MB (16 bytes/element). Exposed for test overriding.
_DFT_FFT_CHUNK_ELEMS = 8_000_000

# Worker threads used to evaluate the per-outcome 'dft2' features in
# :func:`compute_measurement_vector`. Outcomes are independent and NumPy releases
# the GIL for FFT/matmul/abs, so threads scale nearly linearly. Results do not
# depend on this value (see :func:`_dft2_rng`). Exposed for test overriding.
_DFT2_MAX_WORKERS = min(8, os.cpu_count() or 1)


def _dft2_rng(seed: int, key: str) -> np.random.Generator:
    """Deterministic per-outcome random generator for the 'dft2' strategy.

    'dft2' is evaluated across threads, so drawing shot permutations from the
    global NumPy state would make results depend on thread scheduling. Each
    outcome instead gets its own generator seeded from the run seed and a hash of
    the outcome key, which makes results reproducible and independent of both the
    worker count and the order outcomes complete in. The key (``fit_7``,
    ``predict_3``, ...) rather than a positional index is used because the predict
    loop calls the collection one single-entry dict at a time, so positions repeat.

    Args:
        seed: Run seed from the hyperparameters.
        key: Outcome key within the outcome dict.

    Returns:
        A seeded ``np.random.Generator``.
    """
    return np.random.default_rng(np.random.SeedSequence([seed, crc32(key.encode())]))


def random_measurement_matrix(
    meas_dim: int,
    n_steps: int,
    seed: int,
    key: str,
) -> np.ndarray:
    """Measurement matrix for the 'rand' strategy — no quantum state involved.

    Every entry is drawn uniformly from [-1, +1], matching the range of the
    Pauli expectation values the other strategies produce. Used as the
    null-model baseline: the reservoir keeps its full classical dynamics but
    the quantum features are replaced by noise of the same shape.

    Draws come from a generator seeded by ``(seed, key)`` rather than the global
    NumPy state, so a given run step yields the same vector regardless of what
    else consumed randomness beforehand.

    Args:
        meas_dim: Row count — the measurement size implied by the protocol
            collection.
        n_steps: Column count (train_length for fit, 1 per prediction step).
        seed: Run seed from the hyperparameters.
        key: Step key ('fit', 'predict_3', ...) distinguishing the streams.

    Returns:
        Array of shape (meas_dim, n_steps) with entries in [-1, +1].
    """
    rng = np.random.default_rng(np.random.SeedSequence([seed, crc32(key.encode())]))
    return rng.uniform(-1.0, 1.0, size=(meas_dim, n_steps))


def _counts_to_int_matrix(count_dict: dict[str, int]) -> np.ndarray:
    """Expand a ``{bitstring: count}`` dict into an ``(n_shots, n_qubits)`` matrix.

    Each unique bitstring is parsed to integers exactly once and then repeated by
    its count, replacing the per-rep, per-shot Python string parsing that the old
    ``generate_samples_from_counts`` loop performed.

    Args:
        count_dict: Mapping from bitstring (e.g. ``'0101'``) to shot count.

    Returns:
        Float array of shape ``(sum of counts, len(bitstring))`` with 0/1 entries,
        row order grouped by bitstring (callers shuffle rows themselves).
    """
    keys = list(count_dict.keys())
    counts = np.fromiter((count_dict[k] for k in keys), dtype=np.int64, count=len(keys))
    unique_bits = np.array([[int(c) for c in k] for k in keys], dtype=float)
    return np.repeat(unique_bits, counts, axis=0)


def _dft_spectrum(
    count_dict: dict[str, int],
    order: int = 1,
    dft_reps: int = 100,
) -> np.ndarray:
    """Per-qubit DFT power spectrum averaged over random shot orderings.

    Vectorized replacement for the old per-rep ``generate_samples_from_counts`` +
    ``dft_graphs`` loop. The integer sample matrix is built once, each repetition
    is a cheap C-level row permutation, and the inverse FFT is batched over
    repetitions in memory-bounded chunks. The permutation call order matches a
    flat per-rep loop, so results are reproducible from the global NumPy seed and
    independent of the chunk size.

    The returned spectrum depends only on ``count_dict`` (not on any measurement
    protocol), so a single spectrum can feed every protocol for one outcome; node
    extraction happens downstream in :func:`_extract_from_spectrum`.

    Args:
        count_dict: Mapping from bitstring to shot count.
        order: Exponent applied to the absolute DFT coefficients before averaging.
        dft_reps: Number of random-ordering repetitions to average over.

    Returns:
        Vector of shape ``(n_qubits,)`` with the rep-averaged per-qubit spectrum.
    """
    base = _counts_to_int_matrix(count_dict)
    n_shots, n_qubits = base.shape

    chunk = max(1, min(dft_reps, _DFT_FFT_CHUNK_ELEMS // max(1, n_shots * n_qubits)))

    acc = np.zeros(n_qubits)
    done = 0
    while done < dft_reps:
        reps = min(chunk, dft_reps - done)
        perms = np.stack([np.random.permutation(n_shots) for _ in range(reps)])  # (reps, S)
        coeffs = ifft(base[perms], axis=1)  # (reps, S, Q)
        acc += np.sum(np.mean(np.abs(coeffs) ** order, axis=1), axis=0)  # (Q,)
        done += reps

    return acc / dft_reps


def _single_qubit_z_exact(
    outcome: qt.Qobj | torch.Tensor,
    n_qubits: int,
) -> np.ndarray:
    """Exact single-qubit <Z_i> for every qubit.

    The theoretical strategies ('dft_th', 'dft_th_sign') are defined per qubit,
    while a protocol's observables are built per graph edge (a Z-product over the
    edge). Single-site Z operators are therefore constructed here, independently
    of the protocol's graph and measurement basis.

    Args:
        outcome: Exact state from a local backend — a QuTiP ket/density matrix, or
            the ``[2]*n`` torch tensor returned by the state-vector backend.
        n_qubits: Number of qubits.

    Returns:
        Vector of shape ``(n_qubits,)`` with entries in [-1, +1].
    """
    if isinstance(outcome, qt.Qobj):
        ops = []
        for i in range(n_qubits):
            factors = [Id] * n_qubits
            factors[i] = Z
            ops.append(qt.tensor(factors))
        return np.array([float(np.real(qt.expect(op, outcome))) for op in ops])

    probs = np.abs(np.asarray(outcome.reshape(-1).cpu())) ** 2
    probs = probs.reshape([2] * n_qubits)
    return np.array(
        [
            float(
                probs.sum(axis=tuple(j for j in range(n_qubits) if j != i))
                @ np.array([1.0, -1.0]),
            )
            for i in range(n_qubits)
        ],
    )


def _single_qubit_z_sampled(count_dict: dict[str, int], n_qubits: int) -> np.ndarray:
    """Single-qubit <Z_i> estimated from a shot count dict.

    Mirrors :meth:`MeasurementProtocol.exp_value_sampled` for singleton edges: a
    bit of 1 contributes -1, a bit of 0 contributes +1.

    Args:
        count_dict: Mapping from bitstring to shot count.
        n_qubits: Number of qubits.

    Returns:
        Vector of shape ``(n_qubits,)`` with entries in [-1, +1].
    """
    total = sum(count_dict.values())
    acc = np.zeros(n_qubits)
    for bits, count in count_dict.items():
        raw = np.frombuffer(bits.encode(), dtype=np.uint8)
        acc += count * np.where(raw == ord("1"), -1.0, 1.0)
    return acc / total


def _dft_th_values(z: np.ndarray, M: int) -> np.ndarray:
    """Theoretical-limit DFT amplitude per qubit.

    Implements the large-sample expression for the expected DFT read-out

        O_i = sqrt(pi / M) * sqrt(1 - Z_i**2) / 4 + (1 - Z_i) / (2 * M)

    which is what the empirical 'dft' strategy converges to given exact <Z_i>.

    Args:
        z: Per-qubit <Z_i>, shape ``(n_qubits,)``.
        M: Number of shots the theoretical read-out assumes.

    Returns:
        Vector of shape ``(n_qubits,)``.
    """
    z = np.clip(z, -1.0, 1.0)
    return np.sqrt(np.pi / M) * np.sqrt(1.0 - z**2) / 4.0 + (1.0 - z) / (2.0 * M)


def _signs(z: np.ndarray) -> np.ndarray:
    """Sign of each expectation value, with 0 mapped to +1."""
    return np.where(z >= 0.0, 1.0, -1.0)


def _extract_weighted(values: np.ndarray, weights: np.ndarray | None, graph: list) -> np.ndarray:
    """Average per-qubit values over each graph group, optionally sign-weighted.

    For a group ``g`` the feature is ``(1/|g|) * sum_i w_i * values_i``, so a
    singleton group reduces to the plain per-qubit value and a pair to the
    half-sum in the strategy definitions.

    Args:
        values: Per-qubit values, shape ``(n_qubits,)``.
        weights: Per-qubit weights (the signs), or None for unweighted averaging.
        graph: List of node indices (int) or groups of indices.

    Returns:
        Column vector of shape ``(len(graph), 1)``.
    """
    weighted = values if weights is None else values * weights
    out = [
        weighted[g] if isinstance(g, (int, np.integer)) else np.mean(weighted[list(g)])
        for g in graph
    ]
    return np.array(out, dtype=float).reshape(-1, 1)


def _group_key(group) -> tuple:
    """Normalize a graph entry to a hashable tuple of column indices.

    Scalar entries become one-column groups, so ``ifft2`` on the resulting
    ``(n_shots, 1)`` block reduces to the plain 1D transform along shots.

    Args:
        group: A node index (int) or a group of indices (list/array).

    Returns:
        Tuple of int column indices.
    """
    if isinstance(group, (int, np.integer)):
        return (int(group),)
    return tuple(int(k) for k in group)


def _dft2_features(
    count_dict: dict[str, int],
    graph_groups: list,
    dft_reps: int = 100,
    rng: np.random.Generator | None = None,
) -> dict[tuple, float]:
    """Mean |2D DFT| per graph group, averaged over random shot orderings.

    Vectorized equivalent of looping :func:`hqcrc.utils.signals.dft_corr_graphs`
    over repetitions. The integer sample matrix is built once and each repetition
    is a C-level row permutation, as in :func:`_dft_spectrum`.

    The 2D transform is evaluated in separable form. Because the 2D DFT factorizes
    into independent 1D transforms along each axis, and selecting a group's columns
    commutes with the shot-axis transform,

        ifft2(O[:, g]) == ifft_g(ifft_shots(O)[:, g])

    so the expensive shot-axis FFT is computed once over all qubits and shared by
    every group, instead of being redone inside a strided ``ifft2`` for each group
    separately. What remains per group is a length-``|g|`` inverse DFT across the
    selected columns, applied as a small dense matmul. This makes the FFT cost
    identical to the component-wise ``dft`` strategy regardless of how many groups
    the graphs contain, and it is what keeps ``dft2`` tractable for large
    fully-connected graphs (see the note on cost scaling below).

    Group keys are deduplicated across protocols, so a group shared by several
    protocols is evaluated only once per outcome.

    Cost scales as ``dft_reps * n_shots * (n_qubits + sum of group sizes)``; the
    second term is the unavoidable part, since each group produces its own feature.

    The permutation call order matches a flat per-rep loop, so results are
    reproducible from ``rng`` and independent of the chunk size.

    Args:
        count_dict: Mapping from bitstring to shot count.
        graph_groups: All graph entries (ints or index groups) to compute features for.
        dft_reps: Number of random-ordering repetitions to average over.
        rng: Generator supplying the shot permutations. Defaults to the global NumPy
            state; :func:`compute_measurement_vector` passes a per-outcome generator
            from :func:`_dft2_rng` so threaded evaluation stays reproducible.

    Returns:
        Mapping from normalized group key to its rep-averaged feature value.
    """
    permutation = np.random.permutation if rng is None else rng.permutation

    base = _counts_to_int_matrix(count_dict)
    n_shots, n_qubits = base.shape

    keys = list(dict.fromkeys(_group_key(g) for g in graph_groups))
    buckets: dict[int, list[tuple]] = {}
    for key in keys:
        buckets.setdefault(len(key), []).append(key)

    # Peak live complex elements per chunk: the shared (reps, S, Q) spectrum plus the
    # largest single bucket's (reps, S, G, size) gather, processed one bucket at a time.
    peak_cols = n_qubits + max(len(bucket) * size for size, bucket in buckets.items())
    chunk = max(1, min(dft_reps, _DFT_FFT_CHUNK_ELEMS // max(1, n_shots * peak_cols)))

    # Inverse-DFT matrix for each distinct group size, applied across a group's columns.
    inverse_dft = {
        size: np.exp(2j * np.pi * np.outer(np.arange(size), np.arange(size)) / size) / size
        for size in buckets
    }

    acc = dict.fromkeys(keys, 0.0)
    done = 0
    while done < dft_reps:
        reps = min(chunk, dft_reps - done)
        perms = np.stack([permutation(n_shots) for _ in range(reps)])  # (reps, S)
        spectrum = ifft(base[perms], axis=1)  # (reps, S, Q) — shared by every group
        for size, bucket in buckets.items():
            cols = np.array(bucket)  # (G, size)
            block = spectrum[:, :, cols]  # (reps, S, G, size)
            coeffs = block @ inverse_dft[size].T  # (reps, S, G, size)
            sums = np.sum(np.mean(np.abs(coeffs), axis=(1, 3)), axis=0)  # (G,)
            for i, key in enumerate(bucket):
                acc[key] += sums[i]
        done += reps

    return {key: value / dft_reps for key, value in acc.items()}


def _extract_from_dft2(features: dict[tuple, float], graph: list) -> np.ndarray:
    """Slice precomputed group features down to one protocol's graph.

    Args:
        features: Output of :func:`_dft2_features`.
        graph: List of node indices (int) or groups of indices (list/array).

    Returns:
        Column vector of shape ``(len(graph), 1)``.
    """
    return np.array([features[_group_key(g)] for g in graph]).reshape(-1, 1)


def _extract_from_spectrum(spectrum: np.ndarray, graph: list) -> np.ndarray:
    """Slice a per-qubit spectrum down to a protocol's graph nodes/groups.

    Mirrors :func:`hqcrc.utils.signals.dft_graphs` extraction: scalar entries
    select a single frequency bin, iterable entries average over their bins.
    Because averaging commutes, extracting from the rep-averaged spectrum equals
    averaging the per-rep extractions, so this reproduces the old per-protocol
    result while computing the spectrum only once per outcome.

    Args:
        spectrum: Per-qubit spectrum of shape ``(n_qubits,)``.
        graph: List of node indices (int) or groups of indices (list/array).

    Returns:
        Column vector of shape ``(len(graph), 1)``.
    """
    if isinstance(graph[0], int):
        M_out = [spectrum[k] for k in graph]
    else:
        M_out = [np.mean(spectrum[g]) for g in graph]
    return np.array(M_out).reshape(-1, 1)


def compute_measurement_outcome(
    outcome: qt.Qobj | dict[str, int] | torch.Tensor,
    protocol: MeasurementProtocol,
    strategy: Literal[
        "exp_value",
        "ev_noise",
        "ev_samp",
        "dft",
        "dft2",
        "dft_th",
        "dft_sign",
        "dft_th_sign",
        "dft_closed",
    ],
    dft_reps: int = 100,
    ev_noise: float = 0.0,
    dft_M: int = 100,
) -> np.ndarray:
    """Compute one protocol's feature vector from one outcome with the given strategy.

    ``protocol.measurement`` is not applied here; :func:`compute_measurement_vector`
    does that. The ``'rand'`` strategy is not handled (it raises ``ValueError``);
    it is drawn by :func:`random_measurement_matrix` instead.

    Strategies (``<Z_i>`` is the single-qubit expectation value and ``O_i`` the
    closed form of ``_dft_th_values``; the ``dft*`` strategies other than
    ``'dft2'`` compute one value per qubit and average it over each edge's qubits):

    - ``'exp_value'``: exact expectation values, :meth:`MeasurementProtocol.exp_value`
      (feature map applied).
    - ``'ev_noise'``: ``'exp_value'`` plus Gaussian noise of standard deviation
      ``ev_noise`` (global NumPy generator), clipped to ``[-1, 1]``.
    - ``'ev_samp'``: parities estimated from shots,
      :meth:`MeasurementProtocol.exp_value_sampled`.
    - ``'dft'``: per-qubit mean ``|inverse DFT|`` over the shot sequence,
      averaged over ``dft_reps`` random shot orderings (global NumPy generator).
    - ``'dft2'``: mean ``|2-D inverse DFT|`` over shots and the edge's qubits,
      averaged over ``dft_reps`` random shot orderings (global NumPy generator).
    - ``'dft_th'``: ``O_i`` evaluated on the exact ``<Z_i>`` with ``M = dft_M``.
    - ``'dft_th_sign'``: ``'dft_th'`` with each ``O_i`` multiplied by the sign
      of ``<Z_i>`` (0 counts as positive).
    - ``'dft_sign'``: ``'dft'`` with each per-qubit value multiplied by the sign
      of the sampled ``<Z_i>``.
    - ``'dft_closed'``: ``O_i`` evaluated on the sampled ``<Z_i>`` with ``M``
      the total shot count.

    Args:
        outcome: Backend outcome. A count dict (bitstring to shot count) for
            ``'ev_samp'``, ``'dft'``, ``'dft2'``, ``'dft_sign'`` and
            ``'dft_closed'``; an exact state (``qt.Qobj``, or a torch tensor of
            shape ``(2,) * n_qubits``) for ``'exp_value'``, ``'ev_noise'``,
            ``'dft_th'`` and ``'dft_th_sign'``.
        protocol: Protocol giving the graph edges (and, for the exact
            expectation values, the observables).
        strategy: Read-out strategy, one of the values listed above.
        dft_reps: Number of random shot orderings for ``'dft'``, ``'dft2'`` and
            ``'dft_sign'``.
        ev_noise: Noise standard deviation for ``'ev_noise'``.
        dft_M: Shot count assumed by ``'dft_th'`` and ``'dft_th_sign'``.

    Returns:
        Column vector of shape ``(len(protocol.graph), 1)``.

    Raises:
        ValueError: If ``strategy`` is not one of the values listed above.
    """
    if strategy == "exp_value":
        return protocol.exp_value(outcome)

    if strategy == "ev_noise":
        M_temp = protocol.exp_value(outcome)
        noise = np.random.normal(loc=0.0, scale=ev_noise, size=M_temp.shape)
        return np.clip(M_temp + noise, -1, 1)

    if strategy == "ev_samp":
        return protocol.exp_value_sampled(count_dict=outcome)

    if strategy == "dft":
        spectrum = _dft_spectrum(outcome, order=1, dft_reps=dft_reps)
        return _extract_from_spectrum(spectrum, protocol.graph)

    if strategy == "dft2":
        features = _dft2_features(outcome, protocol.graph, dft_reps=dft_reps)
        return _extract_from_dft2(features, protocol.graph)

    if strategy in ("dft_th", "dft_th_sign"):
        z = _single_qubit_z_exact(outcome, protocol.n_qubits)
        values = _dft_th_values(z, dft_M)
        weights = _signs(z) if strategy == "dft_th_sign" else None
        return _extract_weighted(values, weights, protocol.graph)

    if strategy == "dft_closed":
        z = _single_qubit_z_sampled(outcome, protocol.n_qubits)
        values = _dft_th_values(z, sum(outcome.values()))
        return _extract_weighted(values, None, protocol.graph)

    if strategy == "dft_sign":
        spectrum = _dft_spectrum(outcome, order=1, dft_reps=dft_reps)
        signs = _signs(_single_qubit_z_sampled(outcome, protocol.n_qubits))
        return _extract_weighted(spectrum, signs, protocol.graph)

    raise ValueError(f"Unknown strategy: {strategy}")


def _project(
    measurement_collection: MeasurementProtocolCollection,
    vectors: list[np.ndarray],
) -> list[np.ndarray]:
    """Apply each protocol's optional `measurement` matrix to its feature vector.

    A protocol with ``measurement = None`` (the default) is a no-op; one carrying a
    matrix emits a linear mixture of its own observables instead of the raw
    ones (see :meth:`MeasurementProtocol.project`).
    """
    return [protocol.project(vector) for protocol, vector in zip(measurement_collection, vectors)]


def compute_measurement_vector(
    outcome_dict: dict[str, dict | qt.Qobj | torch.Tensor],
    measurement_collection: MeasurementProtocolCollection,
    hyperparameters: Hyperparameters,
) -> dict[str, np.ndarray]:
    """Compute a stacked measurement vector over all protocols in a collection.

    For each outcome, evaluates every protocol (in ascending order number) with
    ``hyperparameters.measurement_strategy`` as in
    :func:`compute_measurement_outcome`, applies each protocol's optional
    ``measurement`` matrix (:meth:`MeasurementProtocol.project`) and stacks the
    results vertically. For ``'dft'``, ``'dft_sign'``, ``'dft_closed'``,
    ``'dft_th'`` and ``'dft_th_sign'`` the per-qubit values are computed once
    per outcome and sliced per protocol, using the ``n_qubits`` of the first
    protocol. ``'dft2'`` is evaluated over a thread pool, each outcome with its
    own generator seeded from ``(seed, key)``.

    Args:
        outcome_dict: Mapping from outcome key (e.g. ``"fit_7"``,
            ``"predict_3"``) to the backend outcome: a count dict, or an exact
            state for the exact strategies.
        measurement_collection: Protocols to evaluate.
        hyperparameters: Supplies ``measurement_strategy``, ``dft_reps``,
            ``ev_noise``, ``dft_M`` and, for ``'dft2'``, ``seed``.

    Returns:
        Mapping from outcome key to a column vector of shape
        ``(sum of protocol sizes, 1)``.

    Raises:
        ValueError: If the strategy is ``'rand'`` or unknown (raised by
            :func:`compute_measurement_outcome`).
    """
    strategy = hyperparameters.measurement_strategy
    if strategy == "dft2":
        return _compute_measurement_vector_dft2(
            outcome_dict=outcome_dict,
            measurement_collection=measurement_collection,
            hyperparameters=hyperparameters,
        )

    measurement_vector_dict = {}
    for key, outcome in outcome_dict.items():
        if strategy == "dft_sign":
            # As for 'dft', the spectrum and the sampled signs depend only on
            # `outcome`, so both are computed once and sliced per protocol.
            n_qubits = next(iter(measurement_collection)).n_qubits
            spectrum = _dft_spectrum(outcome, order=1, dft_reps=hyperparameters.dft_reps)
            signs = _signs(_single_qubit_z_sampled(outcome, n_qubits))
            vectors = [
                _extract_weighted(spectrum, signs, protocol.graph)
                for protocol in measurement_collection
            ]
        elif strategy == "dft_closed":
            # The sampled <Z_i> and the shot count depend only on `outcome`, so the
            # closed form is evaluated once and sliced per protocol.
            n_qubits = next(iter(measurement_collection)).n_qubits
            values = _dft_th_values(
                _single_qubit_z_sampled(outcome, n_qubits),
                sum(outcome.values()),
            )
            vectors = [
                _extract_weighted(values, None, protocol.graph)
                for protocol in measurement_collection
            ]
        elif strategy in ("dft_th", "dft_th_sign"):
            n_qubits = next(iter(measurement_collection)).n_qubits
            z = _single_qubit_z_exact(outcome, n_qubits)
            values = _dft_th_values(z, hyperparameters.dft_M)
            weights = _signs(z) if strategy == "dft_th_sign" else None
            vectors = [
                _extract_weighted(values, weights, protocol.graph)
                for protocol in measurement_collection
            ]
        elif strategy == "dft":
            # Sampling and the inverse FFT depend only on `outcome`, not on the
            # protocol, so compute the shared per-qubit spectrum once and slice
            # it per protocol instead of resampling for every protocol.
            spectrum = _dft_spectrum(outcome, order=1, dft_reps=hyperparameters.dft_reps)
            vectors = [
                _extract_from_spectrum(spectrum, protocol.graph)
                for protocol in measurement_collection
            ]
        else:
            vectors = [
                compute_measurement_outcome(
                    outcome=outcome,
                    protocol=protocol,
                    strategy=strategy,
                    dft_reps=hyperparameters.dft_reps,
                    ev_noise=hyperparameters.ev_noise,
                    dft_M=hyperparameters.dft_M,
                )
                for protocol in measurement_collection
            ]
        measurement_vector_dict[key] = np.vstack(_project(measurement_collection, vectors))
    return measurement_vector_dict


def _compute_measurement_vector_dft2(
    outcome_dict: dict[str, dict],
    measurement_collection: MeasurementProtocolCollection,
    hyperparameters: Hyperparameters,
) -> dict:
    """Threaded 'dft2' path of :func:`compute_measurement_vector`.

    'dft2' costs roughly ``dft_reps * n_shots * (n_qubits + sum of group sizes)``
    per outcome, which for large fully-connected graphs dominates the whole fit
    loop. Outcomes are independent and the heavy NumPy kernels release the GIL, so
    they are evaluated across a thread pool. Each outcome draws its permutations
    from its own :func:`_dft2_rng` generator, so the result is identical no matter
    how many workers run or in what order they finish.

    Args:
        outcome_dict: Mapping from outcome key to bitstring count dict.
        measurement_collection: Ordered collection of MeasurementProtocol instances.
        hyperparameters: Supplies ``seed`` and ``dft_reps``.

    Returns:
        Mapping from outcome key to the stacked measurement column vector.
    """
    # The 2D transform mixes columns within a group, so features are keyed by group;
    # deduplicating keys across protocols means each distinct group is evaluated once.
    graph_groups = [g for protocol in measurement_collection for g in protocol.graph]

    def _one(item: tuple[str, dict]) -> tuple[str, np.ndarray]:
        key, outcome = item
        features = _dft2_features(
            outcome,
            graph_groups,
            dft_reps=hyperparameters.dft_reps,
            rng=_dft2_rng(hyperparameters.seed, key),
        )
        vectors = [
            _extract_from_dft2(features, protocol.graph) for protocol in measurement_collection
        ]
        return key, np.vstack(_project(measurement_collection, vectors))

    items = list(outcome_dict.items())
    workers = max(1, min(_DFT2_MAX_WORKERS, len(items)))
    if workers == 1:
        return dict(_one(item) for item in items)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(_one, items))
    return dict(results)
