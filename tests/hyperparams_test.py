"""Tests for hqcrc.config.hyperparams."""

from hqcrc.config.hyperparams import Hyperparameters


class TestHyperparameters:
    def test_prepare_was_removed(self):
        """prepare() had no callers; the path validator already creates the folder."""
        assert not hasattr(Hyperparameters, "prepare")

    def test_path_validator_creates_the_folder(self, tmp_path):
        hp = Hyperparameters(n_qubits=2, path=tmp_path / "a" / "b")
        assert hp.path.is_dir()

    def test_unused_legacy_fields_still_load(self, tmp_path):
        """Kept because the checkpoint fingerprint hashes the hyperparameter dump."""
        legacy = {
            "checkpoint": None,
            "rolling": 0,
            "lpf": False,
            "lpf_cutoff": 50.0,
            "lpf_dt": 0.01,
            "wiener": False,
            "wiener_dft": 20.0,
        }
        hp = Hyperparameters(n_qubits=2, path=tmp_path, **legacy)
        dumped = hp.model_dump()
        assert {k: dumped[k] for k in legacy} == legacy
