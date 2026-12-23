"""Closed-form ridge regression for the echo-state readout."""

import numpy as np


def ridge_regression(
    target: np.ndarray,
    states: np.ndarray,
    regularization: float,
) -> np.ndarray:
    """Compute the ridge regression output weights.

    Solves ``W = Y S^T (S S^T + λI)^{-1}`` in closed form (with an explicit
    matrix inverse), where ``S`` are the reservoir states and ``Y`` the targets.

    Args:
        target: Target matrix, shape ``(n_outputs, n_samples)``.
        states: Reservoir state matrix, shape ``(n_features, n_samples)``.
        regularization: Ridge penalty λ; larger values shrink the weights toward zero.

    Returns:
        Weight matrix, shape ``(n_outputs, n_features)``. With the project's
        ``states`` of shape ``(dim_states, T)`` this is ``W_out``, shape
        ``(input_dim, dim_states)``.
    """
    return (target @ states.T) @ np.linalg.inv(
        states @ states.T + regularization * np.eye(states.shape[0]),
    )
