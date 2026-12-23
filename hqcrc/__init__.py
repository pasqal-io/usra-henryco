"""Hybrid quantum reservoir computing on neutral-atom quantum processors.

The main entry points are :class:`HQCRC`, the model, and :class:`Hyperparameters`, its
configuration. Deep imports such as ``from hqcrc.hqcrc import HQCRC`` keep working.
"""

from importlib.metadata import version

from hqcrc.config.hyperparams import Hyperparameters
from hqcrc.hqcrc import HQCRC

__version__ = version("hqcrc")

__all__ = ["HQCRC", "Hyperparameters", "__version__"]
