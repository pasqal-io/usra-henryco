"""Leaky echo-state reservoir update and construction of the readout states."""

from collections.abc import Callable

import numpy as np

from hqcrc.config.hyperparams import Hyperparameters
from hqcrc.reservoir.reservoir import Reservoir, ReservoirCollection


def apply_feature_map(
    x: np.ndarray,
    W: np.ndarray | None = None,
    feature_map: Callable | None = None,
    R: Reservoir | None = None,
) -> np.ndarray:
    """Apply a linear map followed by an optional element-wise feature function.

    Computes ``feature_map(W @ x)``. When ``R`` is given, its ``W`` and
    ``feature_map`` replace the standalone arguments (even if they are ``None``).
    The projection is skipped when there is no weight matrix, and the feature
    function is skipped when there is none.

    Args:
        x: Input array, shape ``(n, k)``; ``k`` is 1 for a single vector or the
            number of time steps for a batch of column vectors.
        W: Weight matrix, shape ``(m, n)``. Ignored when ``R`` is given.
        feature_map: Callable applied to the projected array. Ignored when ``R``
            is given.
        R: Reservoir whose ``W`` and ``feature_map`` attributes are used.

    Returns:
        Array of shape ``(m, k)``, or ``(n, k)`` when no weight matrix is used.
    """
    if R is not None:
        W = R.W
        feature_map = R.feature_map

    # Multiply x by W
    if W is not None:
        wx = np.dot(W, x)
    else:
        wx = x
    # Apply the feature function f to each element of wx
    if feature_map is not None:
        return feature_map(wx)

    return wx


def create_reservoir_vector(
    r: np.ndarray,
    data: np.ndarray,
    M_arr: np.ndarray,
    hyperparameters: Hyperparameters,
    reservoirs: ReservoirCollection,
    meas_key: str = "meas",
) -> np.ndarray:
    """Run the leaky echo-state update over a sequence of measurement vectors.

    For each step ``t`` (column ``M_t`` of ``M_arr`` and column ``x_t`` of
    ``data``), with leak rate ``a`` and ``f(R, v)`` denoting
    :func:`apply_feature_map` with reservoir ``R``:

    - memory term: ``p = (1 - a) * f(r_mem, r)``, or ``(1 - a) * r`` without ``r_mem``;
    - with ``res2``: ``u = f(input, x_t)``, then ``u += f(res2, u + p)``;
    - otherwise with ``res``: ``u = f(input, x_t) + f(res, p)``;
    - in both cases ``u += f(reservoirs[meas_key], M_t)`` when that key exists;
    - new state: ``r = p + a * f(r_temp, u)``, or ``p + a * u`` without ``r_temp``.

    Args:
        r: Initial reservoir state, shape ``(reservoir_dim, 1)``.
        data: Input data, shape ``(input_dim, T')`` with ``T' >= T``; column
            ``t`` is the input at step ``t``.
        M_arr: Measurement vectors, shape ``(meas_dim, T)``, one column per step.
            ``T`` is the number of training steps when fitting and 1 when
            predicting.
        hyperparameters: Run configuration; only ``leak_rate`` is read.
        reservoirs: Collection holding ``input`` and ``res`` or ``res2``, and
            optionally ``r_mem``, ``r_temp`` and the measurement reservoir.
        meas_key: Key of the reservoir that projects ``M_t`` into the update.
            ``"meas"`` by default; ``"meas0"``, ``"meas1"``, ... select a
            per-group measurement reservoir. When the key is absent
            (classical-only runs) the measurement term is dropped.

    Returns:
        Reservoir states, shape ``(reservoir_dim, T)``; column ``t`` is the state
        after step ``t``.

    Raises:
        ValueError: If the collection has neither ``res`` nor ``res2`` (raised
            at the first step, so not when ``T`` is 0).
    """
    r_arr = np.zeros((r.shape[0], M_arr.shape[1]))

    for idx, M in enumerate(M_arr.T):

        M = M.reshape(-1, 1)

        r_temp = r.copy()
        if reservoirs.__contains__("r_mem"):
            r_p = (1 - hyperparameters.leak_rate) * apply_feature_map(
                x=r_temp,
                R=reservoirs.r_mem,
            )
        else:
            r_p = (1 - hyperparameters.leak_rate) * r

        if reservoirs.__contains__("res2"):
            r_t = apply_feature_map(
                x=data[:, idx : idx + 1],
                R=reservoirs.input_,
            )
            r_t += apply_feature_map(
                x=r_t + r_p,
                R=reservoirs.res2,
            )
            if meas_key in reservoirs:
                r_t += apply_feature_map(
                    x=M,
                    R=reservoirs[meas_key],
                )
        elif reservoirs.__contains__("res"):
            r_t = apply_feature_map(
                x=data[:, idx : idx + 1],
                R=reservoirs.input_,
            )
            r_t += apply_feature_map(x=r_p, R=reservoirs.res)
            if meas_key in reservoirs:
                r_t += apply_feature_map(
                    x=M,
                    R=reservoirs[meas_key],
                )
        else:
            raise ValueError(
                "The reservoir update needs a recurrent reservoir: add a Reservoir with "
                "reservoir_type='res' or 'res2' to the ReservoirCollection.",
            )
        if reservoirs.__contains__("r_temp"):
            r = r_p + hyperparameters.leak_rate * apply_feature_map(
                x=r_t,
                R=reservoirs.r_temp,
            )
        else:
            r = r_p + hyperparameters.leak_rate * r_t

        r_arr[:, idx : idx + 1] = r

    return r_arr


def create_reservoir_states(
    r: np.ndarray,
    data: np.ndarray,
    reservoirs: ReservoirCollection,
) -> np.ndarray:
    """Build the readout states ``[1; f(r_out, r); f(x_out, data)]``.

    Stacks a row of ones (bias), the reservoir states projected by ``r_out`` and
    the input data projected by ``x_out``.

    Args:
        r: Reservoir states, shape ``(reservoir_dim, T)``.
        data: Input data, shape ``(input_dim, T)``.
        reservoirs: Collection holding the ``r_out`` and ``x_out`` reservoirs.

    Returns:
        State matrix, shape ``(1 + r_out_dim + x_out_dim, T)``. ``HQCRC`` makes
        ``r_out`` and ``x_out`` square, so this is ``(dim_states, T)`` with
        ``dim_states = 1 + meas_size + input_dim``.
    """
    bias = np.ones((1, r.shape[-1]))
    return np.vstack(
        (
            bias,
            apply_feature_map(
                x=r,
                R=reservoirs.r_out,
            ),
            apply_feature_map(
                x=data,
                R=reservoirs.x_out,
            ),
        ),
    )
