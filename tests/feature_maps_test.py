"""Unit tests for hqcrc.utils.feature_maps: every registered map at hand-computed points."""

import numpy as np
import pytest

from hqcrc.utils import feature_maps
from hqcrc.utils.feature_maps import feature_map

E = np.e

# (name, inputs, expected outputs), with values worked out by hand.
_CASES = [
    ("tanh", [0.0], [0.0]),
    ("sin", [np.pi / 2], [1.0]),
    ("cos", [np.pi], [-1.0]),
    ("exp", [1.0], [E]),
    ("expm", [0.0, 1.0], [1 / (E + 1 / E), (1 / E) / (E + 1 / E)]),
    ("log", [0.5, E - 0.5], [0.0, 1.0]),
    ("arcsin", [1.0], [np.pi / 2]),
    ("arccos", [1.0], [0.0]),
    ("lin", [-2.0, 3.5], [-2.0, 3.5]),
    ("sigmoid", [0.0, np.log(3.0)], [0.5, 0.75]),
    ("arcsintan", [0.0, 50.0], [0.0, np.pi / 2]),
    ("sigmoid_pi", [0.0], [np.pi / 2]),
    ("sin_pi", [2.0, 0.0], [1.0, 0.0]),
    ("log_2", [-0.5, 0.0], [1.0, 0.0]),
    ("zero", [-3.0, 7.0], [0.0, 0.0]),
    ("identity", [4.0], [4.0]),
    ("id", [4.0], [4.0]),
    ("sinhinv", [np.log(2.0)], [4 / 3]),  # sinh(ln 2) = 3/4
    ("coshinv", [0.0, np.log(2.0)], [1.0, 4 / 5]),  # cosh(ln 2) = 5/4
    ("gauss", [0.0, 1.0], [1.0, 1 / E]),
    ("logit", [0.5, 0.75], [0.0, np.log(3.0)]),
    ("tanhlogit", [0.0, 0.5], [0.0, np.tanh(np.log(3.0))]),
    ("tanhlogit2", [0.0, 0.5], [0.0, np.tanh(2 * np.log(3.0))]),
    ("power_stretch", [0.0, 0.25, 1.0], [-1.0, 0.0, 1.0]),
    ("lin_stretch", [0.0, 0.5, 1.0], [-1.0, 0.0, 1.0]),
    ("unit", [-3.0, 7.0], [1.0, 1.0]),
    ("square", [-3.0], [9.0]),
    ("cube", [-2.0], [-8.0]),
]


@pytest.mark.parametrize(("name", "x", "expected"), _CASES, ids=[c[0] for c in _CASES])
def test_registered_map_values(name, x, expected):
    np.testing.assert_allclose(feature_map(name)(np.array(x)), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("name", ["zero", "unit"])
def test_constant_maps_keep_the_input_shape(name):
    x = np.arange(6.0).reshape(2, 3)
    assert feature_map(name)(x).shape == (2, 3)


def test_logit_inverts_sigmoid():
    x = np.linspace(-3, 3, 7)
    np.testing.assert_allclose(feature_maps.logit(feature_maps.sigmoid(x)), x)


def test_unknown_name():
    with pytest.raises(KeyError):
        feature_map("relu")
