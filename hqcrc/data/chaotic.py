"""Benchmark systems: Lorenz 63, Lorenz 96, double scroll, Mackey-Glass and NARMA."""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp


def lorenz(
    xyz: np.ndarray,
    *,
    s: float = 10.0,
    r: float = 28.0,
    b: float = 2.667,
) -> np.ndarray:
    """Return the time derivative of the Lorenz 63 system.

    The model is defined by three coupled ordinary differential equations::

        dx/dt = s * (y - x)
        dy/dt = r * x - y - x * z
        dz/dt = x * y - b * z

    Args:
        xyz: State ``[x, y, z]``, shape ``(3,)``.
        s: Prandtl number (sigma).
        r: Rayleigh number (rho); 28 gives chaotic behaviour.
        b: Geometric factor (beta).

    Returns:
        ``[dx/dt, dy/dt, dz/dt]``, shape ``(3,)``.

    References:
        https://dafi.readthedocs.io/en/latest/tutorial_lorenz.html
    """
    x, y, z = xyz
    x_dot = s * (y - x)
    y_dot = r * x - y - x * z
    z_dot = x * y - b * z
    return np.array([x_dot, y_dot, z_dot])


def lorenz96(
    x_array: np.ndarray,
    f: float,
) -> np.ndarray:
    """Return the time derivative of the Lorenz 96 system.

    The model is defined by::

        dx_i/dt = (x_{i+1} - x_{i-2}) * x_{i-1} - x_i + F

    for ``i = 0, ..., N-1``, with periodic boundary conditions
    (``x_{-1} = x_{N-1}``, ``x_{-2} = x_{N-2}``, ``x_N = x_0``).

    Args:
        x_array: State, shape ``(N,)``. The standard model needs ``N >= 4``;
            this is not checked.
        f: Forcing constant ``F``; ``F = 8`` is a common chaotic setting.

    Returns:
        ``dx_i/dt`` for every ``i``, shape ``(N,)``.

    References:
        https://en.wikipedia.org/wiki/Lorenz_96_model
    """
    dy = np.zeros(x_array.shape[0])
    for idx, x in enumerate(x_array):
        dy[idx] = (
            (x_array[(idx + 1) % x_array.shape[0]] - x_array[idx - 2]) * x_array[idx - 1] - x + f
        )
    return dy


# Default parameters for double scroll
DS_PARAMS = {"R1": 1.2, "R2": 3.44, "R4": 0.193, "beta": 11.6, "Ir": 2.25e-5}
DS_LAMBDA_MAX = 0.0915  # QR method, T = 1e5 (paper/tools/lyapunov_spectrum.py): 0.09150 ± 0.00036
DS_DT = 0.1


def _rhs(t, v, R1, R2, R4, beta, Ir):
    """Return the double-scroll derivative of ``(V1, V2, I_L)``; ``t`` is unused."""
    V1, V2, I_L = v
    dV = V1 - V2
    g = 2.0 * Ir * np.sinh(beta * dV)
    return [V1 / R1 - dV / R2 - g, dV / R2 + g - I_L, V2 - R4 * I_L]


def double_scroll(
    n_steps: int,
    *,
    dt: float = DS_DT,
    x0=(0.37926545, 0.058339, -0.08167691),
    transient: float = 500.0,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    **params,
) -> np.ndarray:
    """Return a sampled trajectory of the double-scroll circuit.

    The circuit is integrated with ``solve_ivp`` (DOP853) from ``x0`` for
    ``transient`` time units; the end state is then integrated again and sampled
    at ``t = 0, dt, ..., (n_steps - 1) * dt``.

    Args:
        n_steps: Number of returned samples.
        dt: Sampling interval, in system time units.
        x0: Initial state ``(V1, V2, I_L)`` of the transient integration.
        transient: Duration of the discarded transient, in system time units.
        rtol: Relative tolerance of the integrator.
        atol: Absolute tolerance of the integrator.
        **params: Circuit parameters overriding ``DS_PARAMS`` (keys ``R1``,
            ``R2``, ``R4``, ``beta``, ``Ir``).

    Returns:
        Array of shape ``(3, n_steps)``; the rows are ``V1``, ``V2`` and ``I_L``.
    """
    p = {**DS_PARAMS, **params}

    def f(t, v):
        return _rhs(t, v, **p)

    v0 = solve_ivp(
        f,
        (0.0, transient),
        x0,
        method="DOP853",
        rtol=rtol,
        atol=atol,
    ).y[:, -1]
    t = np.arange(n_steps) * dt
    sol = solve_ivp(
        f,
        (0.0, t[-1]),
        v0,
        t_eval=t,
        method="DOP853",
        rtol=rtol,
        atol=atol,
    )
    return sol.y


def normalize_l2(data: np.ndarray, s: float, t_train: int = 1530) -> np.ndarray:
    """Scale a series by its largest per-step l2 norm over the training window.

    Computes ``u_t = s * d_t / max_{t' < t_train} ||d_t'||_2`` with one global
    scalar. This guarantees ``||u_t||_2 <= s`` on the training window, hence
    ``|W u_t| <= 0.9 s`` for any matrix ``W`` with largest singular value 0.9. The
    max-abs convention used for Lorenz bounds each component, not the l2 norm,
    so it gives no such guarantee.

    Args:
        data: Series, shape ``(n_dims, T)``.
        s: Scaling parameter.
        t_train: Number of leading columns that define the scale.

    Returns:
        The scaled series, same shape as ``data``.
    """
    scale = np.max(np.linalg.norm(data[:, :t_train], axis=0))
    return s * data / scale


def mackey_glass(
    n_steps: int,
    *,
    beta: float = 0.2,
    gamma: float = 0.1,
    n: int = 10,
    tau: float = 17.0,
    dt: float = 1.0,
    x0: float = 1.2,
    n_substeps: int = 10,
    discard: int = 1000,
) -> np.ndarray:
    """Return a Mackey-Glass delay-differential time series.

    The equation is::

        dx/dt = beta * x(t - tau) / (1 + x(t - tau)^n) - gamma * x(t)

    It is integrated with fixed-step RK4 on an internal grid of step
    ``h = dt / n_substeps`` and sampled every ``dt``. The delay is rounded to a
    whole number of internal steps; the delayed value at the RK4 half step is
    linearly interpolated from the history buffer. Before ``t = 0`` the history
    is the constant ``x0``.

    Args:
        n_steps: Number of returned samples, spaced by ``dt``.
        beta: Production coefficient.
        gamma: Decay coefficient.
        n: Exponent of the nonlinearity. With ``tau = 17``, the defaults for
            ``beta``, ``gamma`` and ``n`` are the standard chaotic setting.
        tau: Delay, in time units.
        dt: Sampling interval.
        x0: Constant initial history value.
        n_substeps: RK4 steps per sampling interval.
        discard: Number of initial samples dropped as transient.

    Returns:
        Array of shape ``(1, n_steps)``.

    Raises:
        ValueError: If ``tau`` rounds to fewer than one internal step.

    References:
        Mackey & Glass, Science 197, 287 (1977).
    """
    h = dt / n_substeps
    delay_steps = int(round(tau / h))
    if delay_steps < 1:
        raise ValueError(f"tau={tau} is too small for step size h={h}")

    total_sub = (n_steps + discard) * n_substeps
    hist = np.empty(delay_steps + total_sub + 1)
    hist[: delay_steps + 1] = x0

    def rhs(x: float, x_tau: float) -> float:
        return beta * x_tau / (1.0 + x_tau**n) - gamma * x

    for k in range(total_sub):
        idx = delay_steps + k
        x = hist[idx]
        # Linear interpolation of the delayed state at the RK4 half step.
        x_tau0 = hist[k]
        x_tau1 = hist[k + 1]
        x_tau_half = 0.5 * (x_tau0 + x_tau1)
        k1 = rhs(x, x_tau0)
        k2 = rhs(x + 0.5 * h * k1, x_tau_half)
        k3 = rhs(x + 0.5 * h * k2, x_tau_half)
        k4 = rhs(x + h * k3, x_tau1)
        hist[idx + 1] = x + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    sampled = hist[delay_steps:][::n_substeps][: n_steps + discard]
    return sampled[discard:].reshape(1, -1)


def narma(
    n_steps: int,
    *,
    order: int = 10,
    alpha: float = 0.3,
    beta: float = 0.05,
    gamma: float = 1.5,
    delta: float = 0.1,
    u_low: float = 0.0,
    u_high: float = 0.5,
    seed: int | None = None,
    discard: int = 200,
) -> np.ndarray:
    """Return a NARMA-m input/output series.

    For order ``m`` the output obeys::

        y(t+1) = alpha * y(t)
                 + beta * y(t) * sum_{i=0}^{m-1} y(t-i)
                 + gamma * u(t-m+1) * u(t)
                 + delta

    driven by i.i.d. uniform input ``u(t) ~ U(u_low, u_high)``. The defaults are
    the standard NARMA-10 constants with ``u ~ U(0, 0.5)``.

    NARMA is input-driven, not an autonomous attractor: row 0 of the result is
    the input ``u`` and row 1 the target ``y``. Autoregressive forecasting of
    row 1 alone is not well posed; use both rows or slice them as needed.

    Args:
        n_steps: Number of returned time steps.
        order: NARMA order ``m``.
        alpha: Coefficient of ``y(t)``.
        beta: Coefficient of the ``y(t)`` times window-sum term.
        gamma: Coefficient of the input product term.
        delta: Constant term.
        u_low: Lower bound of the uniform input.
        u_high: Upper bound of the uniform input.
        seed: Seed of the input generator (``np.random.default_rng``; the global
            NumPy generator is not used).
        discard: Number of initial steps dropped as transient.

    Returns:
        Array of shape ``(2, n_steps)``: row 0 is ``u``, row 1 is ``y``.

    Raises:
        RuntimeError: If ``y`` becomes non-finite or exceeds ``1e6`` in absolute
            value.

    References:
        Atiya & Parlos, IEEE Trans. Neural Netw. 11, 697 (2000).
    """
    total = n_steps + discard
    rng = np.random.default_rng(seed)
    u = rng.uniform(u_low, u_high, size=total)
    y = np.zeros(total)

    for t in range(order - 1, total - 1):
        window = y[t - order + 1 : t + 1].sum()
        y[t + 1] = alpha * y[t] + beta * y[t] * window + gamma * u[t - order + 1] * u[t] + delta
        if not np.isfinite(y[t + 1]) or abs(y[t + 1]) > 1e6:
            raise RuntimeError(f"NARMA-{order} diverged at step {t + 1}")

    return np.vstack([u[discard:], y[discard:]])
