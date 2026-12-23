"""Signal helpers: DFT read-out features, rolling mean, low-pass and Wiener filters."""

import numpy as np
from numpy.fft import ifft, ifft2
from scipy.ndimage import gaussian_filter1d


def dft_graphs(
    outcomes: np.ndarray,
    graph: list,
    order: int = 1,
) -> np.ndarray:
    """Return per-qubit DFT features of a shot sequence, selected by a graph.

    Applies an inverse FFT to each qubit's shot sequence (along the sample axis)
    and averages ``|coefficient| ** order`` over all frequency bins, giving one
    value per qubit. Each graph entry then selects one qubit's value or the mean
    over a group of qubits.

    Args:
        outcomes: Array of shape ``(n_samples, n_qubits)`` with 0/1 outcomes.
        graph: Qubit indices (``int``) or groups of qubit indices. If the first
            entry is an ``int``, every entry is used as an index; otherwise each
            entry is averaged over.
        order: Exponent applied to the absolute DFT coefficients before averaging.

    Returns:
        Column vector of shape ``(len(graph), 1)``.
    """
    dft_samples = ifft(
        outcomes,
        axis=0,
    )  # it worked with ifft (removing as the convention has 1/n to test)
    dft = np.mean(abs(dft_samples) ** order, axis=0)
    if isinstance(graph[0], int):
        M_out = [dft[k] for k in graph]
    else:
        M_out = [np.mean(dft[g]) for g in graph]
    return np.array(M_out).reshape(-1, 1)


def dft_corr_graphs(
    outcomes: np.ndarray,
    graph: list,
) -> np.ndarray:
    """Return the mean absolute 2D inverse DFT of each qubit group's outcomes.

    Args:
        outcomes: Array of shape ``(n_samples, n_qubits)`` with 0/1 outcomes.
        graph: Groups of qubit indices; each group selects the columns that go
            into one 2D transform (over samples and qubits).

    Returns:
        Column vector of shape ``(len(graph), 1)``.
    """
    M_out = []
    for g in graph:
        M_out.append(np.mean(abs(ifft2(outcomes[:, g]))))
    return np.array(M_out).reshape(-1, 1)


def rolling_mean(
    arr: np.ndarray,
    window_length: int,
    axis: int = 0,
) -> np.ndarray:
    """Return the rolling mean of an array along one axis.

    Uses ``np.convolve`` in ``'valid'`` mode, so only full windows are kept.

    Args:
        arr: Input array.
        window_length: Length of the rolling window.
        axis: Axis along which to average.

    Returns:
        Array whose length along ``axis`` is ``n - window_length + 1``, where
        ``n`` is the input length along that axis.
    """

    def _rolling_mean(arr_1d):
        return np.convolve(arr_1d, np.ones(window_length) / window_length, mode="valid")

    return np.apply_along_axis(_rolling_mean, axis, arr)


def lowpass_filter(
    x: np.ndarray,
    cutoff: float,
    dt: float,
    x0=None,
) -> np.ndarray:
    """Apply a first-order low-pass filter along time.

    Discretises ``dx_hat/dt = a * (x - x_hat)`` with ``a = cutoff = 1/tau`` as
    ``x_hat[n] = x_hat[n-1] + alpha * (x[n] - x_hat[n-1])``, where
    ``alpha = 1 - exp(-cutoff * dt)``.

    Args:
        x: Input signal, array-like of shape ``(T,)`` or ``(n_signals, T)``;
            converted to a float array.
        cutoff: Filter rate ``a = 1/tau``.
        dt: Sampling interval.
        x0: Initial filtered value (a scalar, or one value per signal for 2-D
            input). ``None`` uses the first sample.

    Returns:
        The filtered signal, same shape as ``x``.

    Raises:
        ValueError: If ``cutoff`` or ``dt`` is not positive.
    """
    x = np.asarray(x, dtype=float)

    if cutoff <= 0:
        raise ValueError("cutoff must be positive")
    if dt <= 0:
        raise ValueError("dt must be positive")

    alpha = 1.0 - np.exp(-cutoff * dt)

    if x.ndim == 1:
        x_hat = np.empty_like(x)
        x_hat[0] = x[0] if x0 is None else float(x0)

        for n in range(1, len(x)):
            x_hat[n] = x_hat[n - 1] + alpha * (x[n] - x_hat[n - 1])

        return x_hat

    x_hat = np.empty_like(x)
    x_hat[:, 0] = x[:, 0] if x0 is None else x0

    for n in range(1, x.shape[1]):
        x_hat[:, n] = x_hat[:, n - 1] + alpha * (x[:, n] - x_hat[:, n - 1])

    return x_hat


def wiener_filter_smooth(
    x: np.ndarray,
    dt: float,
    sigma: float,
    smooth_sigma: float = 2,
) -> np.ndarray:
    """Apply a Wiener filter built from a smoothed power spectral density estimate.

    The PSD is estimated from the real FFT along time, averaged over the signals
    (so one filter is shared by all rows), smoothed with a Gaussian filter, and
    reduced by the noise floor ``sigma ** 2``; the gain is
    ``S / (S + sigma ** 2)``.

    Args:
        x: Input array of shape ``(n_signals, T)``.
        dt: Sampling interval. Not used by the computation.
        sigma: Standard deviation of the additive noise; ``sigma ** 2`` is the
            noise PSD floor.
        smooth_sigma: Standard deviation, in frequency bins, of the Gaussian
            smoothing of the PSD estimate.

    Returns:
        Filtered signal, shape ``(n_signals, T)``.
    """
    _, T = x.shape

    X = np.fft.rfft(x, axis=1)

    Sxx = np.mean(np.abs(X) ** 2, axis=0) / T

    # smooth PSD estimate
    Sxx = gaussian_filter1d(Sxx, smooth_sigma)

    noise_psd = (sigma) ** 2

    Sss = np.maximum(Sxx - noise_psd, 0)

    H = Sss / (Sss + noise_psd + 1e-12)

    Y = X * H[None, :]

    return np.fft.irfft(Y, n=T, axis=1)
