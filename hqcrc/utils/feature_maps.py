"""Element-wise feature maps (activation functions) and their lookup by name."""

import numpy as np


def lin_f(x):
    """Linear identity function.

    Args:
        x: Input value or array.

    Returns:
        x unchanged.
    """
    return x


def sigmoid(x):
    """Logistic sigmoid function mapping reals to (0, 1).

    Args:
        x: Input value or array.

    Returns:
        1 / (1 + exp(-x)).
    """
    return 1 / (1 + np.exp(-x))


def arcsintan(x):
    """Composition of arcsin and tanh, mapping reals to (-pi/2, pi/2).

    Args:
        x: Input value or array.

    Returns:
        arcsin(tanh(x)).
    """
    return np.arcsin(np.tanh(x))


def sigmoid_pi(x):
    """Sigmoid scaled to (0, pi), suitable for use as a rotation angle.

    Args:
        x: Input value or array.

    Returns:
        pi / (1 + exp(-x)).
    """
    return np.pi / (1 + np.exp(-x))


def zero(x):
    """Constant zero function, preserving the shape of the input.

    Args:
        x: Input value or array.

    Returns:
        Array of zeros with the same shape as x.
    """
    return 0 * x


def expm(x):
    """Normalised negative exponential with normalisation constant exp(1) + exp(-1).

    Args:
        x: Input value or array.

    Returns:
        exp(-x) / (exp(1) + exp(-1)).
    """
    return np.exp(-x) / (np.exp(1) + np.exp(-1))


def log(x):
    """Shifted natural logarithm ``ln(x + 0.5)``, defined for x > -0.5.

    Args:
        x: Input value or array, must satisfy x > -0.5.

    Returns:
        log(x + 0.5).
    """
    return np.log(x + 0.5)


def log_2(x):
    """Scaled logarithm, normalised to equal 1 at x = -0.5.

    Args:
        x: Input value or array, must satisfy x > -2.

    Returns:
        log(1 + 0.5*x) / log(3/4).
    """
    return np.log(1 + 0.5 * x) / (np.log(3 / 4))


def sin_pi(x):
    """Sine with argument scaled by pi/4.

    Args:
        x: Input value or array.

    Returns:
        sin(pi * x / 4).
    """
    return np.sin(np.pi * x / 4)


def sinhinv(x):
    """Reciprocal of the hyperbolic sine (cosecant hyperbolic).

    Args:
        x: Input value or array, must be non-zero.

    Returns:
        1 / sinh(x).
    """
    return 1 / np.sinh(x)


def coshinv(x):
    """Reciprocal of the hyperbolic cosine (secant hyperbolic).

    Args:
        x: Input value or array.

    Returns:
        1 / cosh(x).
    """
    return 1 / np.cosh(x)


def gauss(x):
    """Unnormalised Gaussian (radial basis function).

    Args:
        x: Input value or array.

    Returns:
        exp(-x^2).
    """
    return np.exp(-(x**2))


def identity(x):
    """Identity function.

    Args:
        x: Input value or array.

    Returns:
        x unchanged.
    """
    return x


def logit(x):
    """Logit function, the inverse of the sigmoid.

    Args:
        x: Input value or array, must satisfy 0 < x < 1.

    Returns:
        log(x / (1 - x)).
    """
    return np.log(x / (1 - x))


def tanhlogit(x):
    """Tanh composed with the log-odds of (1+x)/(1-x).

    Args:
        x: Input value or array, must satisfy |x| != 1.

    Returns:
        tanh(log(|(1+x)/(1-x)|)).
    """
    return np.tanh(np.log(abs((1 + x) / (1 - x))))


def tanhlogit2(x):
    """Tanh composed with twice the log-odds of (1+x)/(1-x).

    Args:
        x: Input value or array, must satisfy |x| != 1.

    Returns:
        tanh(2 * log(|(1+x)/(1-x)|)).
    """
    return np.tanh(2 * np.log(abs((1 + x) / (1 - x))))


def power_stretch(x):
    """Square-root stretch mapping [0, 1] to [-1, 1].

    Args:
        x: Input value or array, must satisfy x >= 0.

    Returns:
        2 * sqrt(x) - 1.
    """
    return 2 * x**0.5 - 1


def lin_stretch(x):
    """Linear stretch mapping [0, 1] to [-1, 1].

    Args:
        x: Input value or array.

    Returns:
        2*x - 1.
    """
    return 2 * x - 1


def unit(x):
    """Constant one function, preserving the shape of the input.

    Args:
        x: Input value or array.

    Returns:
        Array of ones with the same shape as x.
    """
    return 0 * x + 1


def square(x):
    """Square function.

    Args:
        x: Input value or array.

    Returns:
        x^2.
    """
    return x**2


def cube(x):
    """Cube function.

    Args:
        x: Input value or array.

    Returns:
        x^3.
    """
    return x**3


def feature_map(function_name: str):
    """Return a feature-map callable by name.

    Args:
        function_name: Name of the feature map: ``'tanh'``, ``'sin'``, ``'cos'``,
            ``'exp'``, ``'arcsin'``, ``'arccos'`` (the NumPy functions), or one of
            ``'expm'``, ``'log'``, ``'lin'``, ``'sigmoid'``, ``'arcsintan'``,
            ``'sigmoid_pi'``, ``'sin_pi'``, ``'log_2'``, ``'zero'``,
            ``'identity'``/``'id'``, ``'sinhinv'``, ``'coshinv'``, ``'gauss'``,
            ``'logit'``, ``'tanhlogit'``, ``'tanhlogit2'``, ``'power_stretch'``,
            ``'lin_stretch'``, ``'unit'``, ``'square'``, ``'cube'`` (the
            functions of this module).

    Returns:
        A callable f(x) implementing the requested feature map.

    Raises:
        KeyError: If ``function_name`` is not found in the registry.
    """
    feature_map_dict = {
        "tanh": np.tanh,
        "sin": np.sin,
        "cos": np.cos,
        "exp": np.exp,
        "expm": expm,
        "log": log,
        "arcsin": np.arcsin,
        "arccos": np.arccos,
        "lin": lin_f,
        "sigmoid": sigmoid,
        "arcsintan": arcsintan,
        "sigmoid_pi": sigmoid_pi,
        "sin_pi": sin_pi,
        "log_2": log_2,
        "zero": zero,
        "identity": identity,
        "id": identity,
        "sinhinv": sinhinv,
        "coshinv": coshinv,
        "gauss": gauss,
        "logit": logit,
        "tanhlogit": tanhlogit,
        "tanhlogit2": tanhlogit2,
        "power_stretch": power_stretch,
        "lin_stretch": lin_stretch,
        "unit": unit,
        "square": square,
        "cube": cube,
    }
    return feature_map_dict[function_name]
