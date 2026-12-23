"""Random phase vectors and weight matrices for the encoding and reservoir layers."""

from typing import Literal

import numpy as np
from scipy import sparse


def random_phases(
    style: Literal["rand", "ones", "pi", "pi_half", "pi_quarter", "2pi", "two_pi"],
    output_dim: int,
) -> np.ndarray:
    """Return a phase vector of the requested style.

    Args:
        style: Initialisation strategy. One of:
            ``'rand'`` – uniform random phases in [0, 2pi), drawn from NumPy's
            global generator;
            ``'ones'`` – all-ones vector;
            ``'pi'`` – all entries equal to pi;
            ``'pi_half'`` – all entries equal to pi/2;
            ``'pi_quarter'`` – all entries equal to pi/4;
            ``'2pi'`` / ``'two_pi'`` – all entries equal to 2*pi.
        output_dim: Length of the returned phase vector.

    Returns:
        1-D array of shape ``(output_dim,)`` containing the phases.

    Raises:
        ValueError: If ``style`` is not one of the recognised options.
    """
    if style == "rand":
        return 2 * np.pi * np.random.random(output_dim)
    if style == "ones":
        return np.ones(output_dim)
    if style == "pi":
        return np.pi * np.ones(output_dim)
    if style == "pi_half":
        return np.pi / 2 * np.ones(output_dim)
    if style == "pi_quarter":
        return np.pi / 4 * np.ones(output_dim)
    if style == "2pi" or style == "two_pi":
        return 2 * np.pi * np.ones(output_dim)

    raise ValueError("Unknown phase style")


def goe_matrix(
    n: int,
    scale: float = 1.0,
) -> np.ndarray:
    """Return a random symmetric matrix from the Gaussian Orthogonal Ensemble (GOE).

    Draws i.i.d. Gaussian entries from NumPy's global generator and symmetrises
    them as ``(A + A^T) / 2``.

    Args:
        n: Size of the square output matrix.
        scale: Standard deviation of the Gaussian entries before symmetrisation.

    Returns:
        Symmetric array of shape ``(n, n)`` drawn from the GOE.
    """
    A = np.random.normal(0, scale, (n, n))
    return (A + A.T) / 2


def uniform_minus(size: int | tuple[int]) -> np.ndarray:
    """Draw uniform random numbers in ``[-1, 1)``; the sampler for sparse matrices.

    Args:
        size: Shape of the returned array.

    Returns:
        Array of the given shape, drawn from NumPy's global generator.
    """
    return np.random.uniform(-1, 1, size)


def random_matrices(
    style: Literal["rand", "sparse", "rand2", "gauss", "id", "id2", "ones", "None"],
    output_dim: int,
    input_dim: int,
    spectral_radius: float | None = None,
    density: float = 0.001,
) -> np.ndarray | sparse.csr_matrix | None:
    """Return a weight matrix of the requested style.

    ``'rand'``, ``'sparse'`` and ``'gauss'`` are scaled so that their largest
    singular value is 1; the other styles are not normalised. ``spectral_radius``,
    when given, then multiplies the matrix. Random styles draw from NumPy's global
    generator.

    Args:
        style: Initialisation strategy. One of:
            ``'rand'`` – uniform random entries in [-1, 1);
            ``'sparse'`` – ``scipy.sparse`` CSR matrix with the given ``density``
            and uniform entries in [-1, 1);
            ``'rand2'`` – uniform random entries in [-1, 1), each row divided by
            its sum;
            ``'gauss'`` – GOE matrix (square) or i.i.d. standard Gaussian matrix
            (rectangular);
            ``'id'`` – the identity tiled vertically, first ``output_dim`` rows;
            ``'id2'`` – the identity tiled ``ceil(output_dim / input_dim)`` times,
            rows from ``output_dim`` on, so its shape is generally not
            ``(output_dim, input_dim)`` (it is empty when ``input_dim`` divides
            ``output_dim``);
            ``'ones'`` – all-ones matrix;
            ``None`` (the object, not the string) – returns ``None``.
        output_dim: Number of rows in the output matrix.
        input_dim: Number of columns in the output matrix.
        spectral_radius: Factor applied after normalisation; ``None`` applies
            none. Must be ``None`` when ``style`` is ``None``.
        density: Fraction of non-zero entries for the ``'sparse'`` style.

    Returns:
        Array of shape ``(output_dim, input_dim)`` (except for ``'id2'``), a CSR
        matrix for ``'sparse'``, or ``None`` when ``style`` is ``None``.

    Raises:
        ValueError: If ``style`` is not one of the recognised options, including
            the string ``'None'``.
    """
    if style == "rand":
        W = 2 * np.random.rand(output_dim, input_dim) - 1
        rho = max(np.linalg.svd(W)[1])
        W *= 1 / rho

    elif style == "sparse":
        W = sparse.random(
            output_dim,
            input_dim,
            density=density,
            format="csr",
            data_rvs=uniform_minus,
        )
        rho = max(np.linalg.svd(W.toarray())[1])
        W *= 1 / rho

    elif style == "rand2":
        W = 2 * np.random.rand(output_dim, input_dim) - 1
        s = np.sum(W, axis=1).reshape(-1, 1)
        W /= s

    elif style == "gauss" and input_dim == output_dim:
        W = goe_matrix(input_dim)
        rho = max(np.linalg.svd(W)[1])
        W *= 1 / rho

    elif style == "gauss" and input_dim != output_dim:
        W = np.random.normal(0, 1, (output_dim, input_dim))
        rho = max(np.linalg.svd(W)[1])
        W *= 1 / rho

    elif style == "id":
        repetitions = int(np.ceil(output_dim / input_dim))
        W = np.tile(np.eye(input_dim), (repetitions, 1))[:output_dim]

    elif style == "id2":
        repetitions = int(np.ceil(output_dim / input_dim))
        W = np.tile(np.eye(input_dim), (repetitions, 1))[output_dim:]

    elif style == "ones":
        W = np.ones((output_dim, input_dim))

    elif style is None:
        W = None

    else:
        raise ValueError(f"Invalid encoding style: {style}")

    if spectral_radius is not None:
        W *= spectral_radius

    return W
