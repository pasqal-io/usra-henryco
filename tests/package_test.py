import hqcrc
from hqcrc.config.hyperparams import Hyperparameters
from hqcrc.hqcrc import HQCRC


def test_top_level_exports():
    assert hqcrc.HQCRC is HQCRC
    assert hqcrc.Hyperparameters is Hyperparameters
    assert {"HQCRC", "Hyperparameters"} <= set(hqcrc.__all__)


def test_version_is_non_empty_string():
    assert isinstance(hqcrc.__version__, str)
    assert hqcrc.__version__
