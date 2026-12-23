"""Forecast metrics: valid prediction time and a divergence detector."""

import numpy as np


def vpt(
    data: np.ndarray,
    pred: np.ndarray,
    threshold: float = 0.3,
    dt: float = 0.01,
) -> float:
    """Return the valid prediction time (VPT) of a forecast.

    The error at step ``t`` is the root mean square over dimensions of
    ``(data - pred) / sigma``, where ``sigma`` is the per-dimension standard
    deviation of ``data`` over the forecast window. VPT is the index of the first
    step whose error exceeds ``threshold``, times ``dt``.

    Note:
        The "never exceeded" case is detected as ``argmax == 0`` and a last-step
        error strictly below ``threshold``. Two edge cases follow: an error above
        the threshold at step 0 that is back below it at the last step returns
        the full horizon, not 0; and an error that never exceeds the threshold
        but equals it at the last step returns 0, not the full horizon.

    Args:
        data: Ground truth, shape ``(n_dims, n_steps)``.
        pred: Forecast, same shape as ``data``.
        threshold: Error level that ends the valid window.
        dt: Time step of the series, in system time units.

    Returns:
        The valid prediction time in the units of ``dt``; ``n_steps * dt`` when
        the error stays below ``threshold``.
    """
    sigma = np.std(data, axis=1).reshape(-1, 1)
    a = np.sqrt(1 / data.shape[0] * np.sum(((data - pred) / sigma) ** 2, axis=0))
    vpt_val = np.argmax(a > threshold)
    if vpt_val == 0 and a[-1] < threshold:
        return a.shape[0] * dt
    return np.argmax(a > threshold) * dt


def detect_divergence(train_data, pred_data, kappa: float = 8.0) -> tuple[bool, int | None]:
    """Detect whether a forecast escapes the range of the training data.

    A step diverges when ``|pred_d(t) - mu_d| / sigma_d > kappa`` for any
    dimension ``d``, where ``mu_d`` and ``sigma_d`` are the mean and standard
    deviation of the training data. A zero ``sigma_d`` is replaced by machine
    epsilon.

    Args:
        train_data: Training trajectory, array-like of shape ``(n_dims, T)``;
            supplies ``mu`` and ``sigma``.
        pred_data: Forecast, array-like of shape ``(n_dims, P)``.
        kappa: Escape threshold, in training standard deviations.

    Returns:
        A pair ``(diverged, divergence_time)``: whether any step diverges, and the
        index of the first diverging step (``None`` if none does).
    """
    train_data = np.asarray(train_data, dtype=float)
    pred_data = np.asarray(pred_data, dtype=float)

    mu = train_data.mean(axis=1, keepdims=True)  # (n, 1)
    sigma = train_data.std(axis=1, keepdims=True)  # (n, 1)
    sigma = np.where(sigma > 0, sigma, np.finfo(float).eps)

    out = np.any(np.abs(pred_data - mu) / sigma > kappa, axis=0)  # (P,)

    diverged = bool(out.any())
    divergence_time = int(np.argmax(out)) if diverged else None
    return diverged, divergence_time
