"""Tests for scripts/utils.py."""

import shutil
import sys
import typing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pulser import Register

from hqcrc.data.chaotic import double_scroll, mackey_glass, narma
from hqcrc.flows.saving import save_run
from scripts import run_hqcrc
from scripts import utils as scripts_utils
from scripts.utils import (
    DEFAULT_SPECIAL_GRAPH,
    _parse_meas_style,
    _random_mixing_matrix,
    build_measurement_collection,
    build_reservoirs,
    generate_dataset,
    load_run_states,
    make_register,
)


class TestMakeRegister:
    def test_returns_register_and_coordinates(self):
        reg, coords = make_register(2, 3, seed=0)
        assert isinstance(reg, Register)
        assert len(reg.qubits) == 6
        assert set(coords) == {f"q{i}" for i in range(6)}

    def test_return_annotation_matches_the_tuple(self):
        hints = typing.get_type_hints(make_register)
        assert hints["return"] == tuple[Register, dict[str, tuple[float, float]]]


# ── generate_dataset ──────────────────────────────────────────────────────────


class TestGenerateDataset:
    _LORENZ_IC = [1.0, 1.0, 1.0]

    def test_lorenz(self):
        cfg = {
            "name": "lorenz",
            "params": {"s": 10.0, "r": 28.0, "b": 2.667},
            "initial_conditions": self._LORENZ_IC,
            "dt": 0.01,
            "total_steps": 30,
        }
        data = generate_dataset(cfg)
        assert data.shape == (3, 30)
        np.testing.assert_allclose(data[:, 0], self._LORENZ_IC)
        assert not np.allclose(data[:, 1], data[:, 0])

    def test_lorenz96(self):
        ic = [8.0, 8.0, 8.01, 8.0, 8.0]
        cfg = {"name": "lorenz96", "initial_conditions": ic, "dt": 0.01, "total_steps": 12}
        data = generate_dataset(cfg)
        assert data.shape == (5, 12)
        np.testing.assert_allclose(data[:, 0], ic)

    def test_lorenz96_forcing_parameter(self):
        # x_i = F for every i is a fixed point of Lorenz 96.
        cfg = {
            "name": "lorenz96",
            "params": {"f": 3.0},
            "initial_conditions": [3.0] * 4,
            "dt": 0.01,
            "total_steps": 10,
        }
        np.testing.assert_allclose(generate_dataset(cfg), 3.0)

    def test_mackey_glass_takes_dt_and_initial_condition(self):
        cfg = {
            "name": "mackey_glass",
            "dt": 0.5,
            "initial_conditions": [1.1],
            "params": {"discard": 10},
            "total_steps": 25,
        }
        expected = mackey_glass(25, dt=0.5, x0=1.1, discard=10)
        np.testing.assert_array_equal(generate_dataset(cfg), expected)

    def test_mackey_glass_params_win_over_top_level_keys(self):
        cfg = {
            "name": "mackey_glass",
            "dt": 0.5,
            "initial_conditions": [1.1],
            "params": {"dt": 2.0, "x0": 0.9, "discard": 5},
            "total_steps": 10,
        }
        expected = mackey_glass(10, dt=2.0, x0=0.9, discard=5)
        np.testing.assert_array_equal(generate_dataset(cfg), expected)

    def test_narma(self):
        cfg = {"name": "narma", "params": {"seed": 3, "order": 5}, "total_steps": 40}
        np.testing.assert_array_equal(generate_dataset(cfg), narma(40, seed=3, order=5))

    def test_doublescroll_takes_dt_and_initial_condition(self):
        cfg = {
            "name": "doublescroll",
            "dt": 0.5,
            "initial_conditions": [0.1, 0.0, 0.0],
            "params": {"transient": 1.0},
            "total_steps": 20,
        }
        expected = double_scroll(20, dt=0.5, x0=(0.1, 0.0, 0.0), transient=1.0)
        data = generate_dataset(cfg)
        assert data.shape == (3, 20)
        np.testing.assert_array_equal(data, expected)

    def test_unknown_name(self):
        with pytest.raises(ValueError, match="Unknown dataset name: 'henon'"):
            generate_dataset({"name": "henon", "total_steps": 10})

    def test_failed_integration_raises(self, monkeypatch):
        monkeypatch.setattr(
            scripts_utils,
            "solve_ivp",
            lambda *a, **k: SimpleNamespace(success=False, message="step size too small"),
        )
        cfg = {"name": "lorenz", "initial_conditions": self._LORENZ_IC, "dt": 0.01}
        with pytest.raises(RuntimeError, match="ODE integration failed: step size too small"):
            generate_dataset({**cfg, "total_steps": 5})


def test_make_register_rejects_a_large_perturbation():
    with pytest.raises(ValueError, match="perturbation=0.5 must be <"):
        make_register(2, 2, spacing=6.0, perturbation=0.5)


# ── measurement collection ────────────────────────────────────────────────────


class TestRandomMixingMatrix:
    def test_shape_and_largest_singular_value(self):
        A = _random_mixing_matrix(5, 3, seed=1, spectral_radius=2.5)
        assert A.shape == (5, 3)
        assert np.linalg.svd(A, compute_uv=False)[0] == pytest.approx(2.5)

    def test_depends_on_the_seed_only(self):
        np.random.seed(0)
        a = _random_mixing_matrix(4, 4, seed=7)
        np.random.seed(123)
        np.random.random(10)
        b = _random_mixing_matrix(4, 4, seed=7)
        np.testing.assert_array_equal(a, b)
        assert not np.allclose(a, _random_mixing_matrix(4, 4, seed=8))


class TestParseMeasStyle:
    @pytest.mark.parametrize(
        ("style", "tokens"),
        [
            ("1", [(1, "")]),
            ("12", [(1, ""), (2, "")]),
            ("12s", [(1, ""), (2, "s")]),
            ("1r", [(1, "r")]),
            ("1r2r", [(1, "r"), (2, "r")]),
            ("11", [(1, ""), (1, "")]),
            ("all", [(1, ""), (2, ""), (3, "")]),
        ],
    )
    def test_valid(self, style, tokens):
        assert _parse_meas_style(style) == tokens

    @pytest.mark.parametrize(
        ("style", "message"),
        [
            ("r1", "has no preceding degree"),
            ("2rs", "two modifiers on one degree"),
            ("1s", "'s' is only defined for degree 2"),
            ("14", "unexpected character '4'"),
            ("", "at least one degree digit"),
        ],
    )
    def test_invalid(self, style, message):
        with pytest.raises(ValueError, match=message):
            _parse_meas_style(style)


def _sizes(collection):
    return [p.size for p in collection.protocols.values()]


class TestBuildMeasurementCollection:
    def test_default_is_all_three_degrees(self):
        coll = build_measurement_collection({"n_qubits": 4})
        assert _sizes(coll) == [4, 6, 4]

    def test_single_degree(self):
        coll = build_measurement_collection({"n_qubits": 5, "meas_style": "1"})
        assert _sizes(coll) == [5]
        assert coll.protocols[0].graph == [[0], [1], [2], [3], [4]]

    def test_meas_qubits_restrict_every_degree(self):
        coll = build_measurement_collection({"n_qubits": 6, "meas_qubits": [0, 2, 5]})
        assert _sizes(coll) == [3, 3, 1]
        assert coll.protocols[0].graph == [[0], [2], [5]]

    def test_special_graph(self):
        coll = build_measurement_collection({"n_qubits": 8, "meas_style": "12s"})
        assert _sizes(coll) == [8, len(DEFAULT_SPECIAL_GRAPH)]
        custom = [[0, 1], [2, 3]]
        coll = build_measurement_collection(
            {"n_qubits": 4, "meas_style": "2s", "special_graph": custom},
        )
        assert _sizes(coll) == [2]

    def test_random_extension(self):
        cfg = {"n_qubits": 4, "meas_style": "1r", "rand_dim": 7, "rand_radius": 0.5, "seed": 11}
        coll = build_measurement_collection(cfg)
        assert len(coll.protocols) == 2
        base, mixed = coll.protocols[0], coll.protocols[1]
        assert base.measurement is None
        np.testing.assert_array_equal(
            mixed.measurement,
            _random_mixing_matrix(7, base.size, seed=11, spectral_radius=0.5),
        )

    def test_random_extension_seed_offset_by_token_index(self):
        coll = build_measurement_collection({"n_qubits": 3, "meas_style": "21r", "seed": 4})
        np.testing.assert_array_equal(
            coll.protocols[2].measurement,
            _random_mixing_matrix(84, 3, seed=5),
        )


# ── reservoirs ────────────────────────────────────────────────────────────────


class TestBuildReservoirs:
    def test_defaults(self):
        res = build_reservoirs({}).reservoirs
        assert list(res) == ["input", "res2", "meas", "r_out", "x_out"]
        assert res["input"].spectral_radius == 0.9
        assert res["input"].feature_map_style is None
        assert res["res2"].spectral_radius == 0.9
        assert res["meas"].spectral_radius == 15.0
        assert res["meas"].feature_map_style == "id" and res["meas"].feature_map is None
        for role in ("r_out", "x_out"):
            assert res[role].W_style is None
            assert res[role].feature_map_style == "tanh"

    def test_options(self):
        cfg = {
            "f_map": "sigmoid",
            "f_map_2": "lin",
            "meas_radius": 3.0,
            "sp_radius": 0.5,
            "input_radius": 0.2,
            "res": "res",
        }
        res = build_reservoirs(cfg).reservoirs
        assert res["input"].spectral_radius == 0.2
        assert res["res"].spectral_radius == 0.5
        assert res["meas"].spectral_radius == 3.0
        assert res["meas"].feature_map_style == "sigmoid"
        assert res["r_out"].feature_map_style == "lin"

    def test_non_classical_input_is_zeroed(self):
        res = build_reservoirs({"classical": False}).reservoirs
        assert res["input"].feature_map_style == "zero"

    def test_zero_meas_radius_zeroes_the_meas_feature_map(self):
        res = build_reservoirs({"meas_radius": 0, "f_map": "sigmoid"}).reservoirs
        assert res["meas"].spectral_radius == 0
        assert res["meas"].feature_map_style == "zero"


# ── load_run_states ───────────────────────────────────────────────────────────

_TINY_CONFIG = """
dataset:
  name: lorenz
  params: {s: 10.0, r: 28.0, b: 2.667}
  initial_conditions: [17.67715816276679, 12.931379185960404, 43.91404334248268]
  dt: 0.01
  total_steps: 40
normalization: abs
s: 0.5
hyperparameters:
  n_qubits: 2
  seed: 7
  backend: qutip
  measurement_strategy: exp_value
  train_length: 12
  prune_length: 2
  test_length: 4
  regularization: 1.0e-6
saving: {arrays: true, plots: false, outcome_fit: false, M_arr: false}
layer_pulses: {n_layers: 1}
measurement_collection: {meas_style: "1"}
reservoirs: {meas_radius: 1.0, res: res}
"""


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory):
    """Run scripts/run_hqcrc.py on a 2-qubit, 12-step config (about a second, QuTiP).

    Returns the run folder and the fitted HQCRC that save_run received.
    """
    root = tmp_path_factory.mktemp("tiny_run")
    (root / "config.yaml").write_text(_TINY_CONFIG)
    run_dir = root / "run"
    captured = {}

    def capturing_save_run(hqcrc, *args, **kwargs):
        captured["hqcrc"] = hqcrc
        return save_run(hqcrc, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(root)
        mp.setenv("MPLBACKEND", "Agg")
        mp.setattr(run_hqcrc, "load_dotenv", lambda *a, **k: False)
        mp.setattr(run_hqcrc, "save_run", capturing_save_run)
        mp.setattr(
            sys,
            "argv",
            ["run_hqcrc.py", "--config", str(root / "config.yaml"), "--output-dir", str(run_dir)],
        )
        run_hqcrc.main()
    return run_dir, captured["hqcrc"]


@pytest.fixture
def run_copy(tiny_run, tmp_path):
    """A private copy of the tiny run that a test may modify."""
    return Path(shutil.copytree(tiny_run[0], tmp_path / "run"))


class TestLoadRunStates:
    def test_rebuilds_the_training_states(self, tiny_run):
        run_dir, model = tiny_run
        out = load_run_states(run_dir)
        np.testing.assert_allclose(out["states"], model.states, rtol=1e-10, atol=1e-12)
        assert out["states"].shape == (1 + 3 + 2, 12)
        np.testing.assert_array_equal(out["states"][0], 1.0)
        np.testing.assert_array_equal(out["W_out"], model.W_out)
        np.testing.assert_array_equal(out["r_fit"], model.r_fit)
        np.testing.assert_allclose(out["data"], model.data, rtol=1e-10, atol=1e-12)
        np.testing.assert_array_equal(out["pred"], np.load(run_dir / "arrays" / "predictions.npy"))
        assert (out["train_length"], out["prune_length"]) == (12, 2)
        assert out["params"]["s"] == 0.5

    def test_changed_ground_truth_is_detected(self, run_copy):
        gt = np.load(run_copy / "arrays" / "test_ground_truth.npy")
        np.save(run_copy / "arrays" / "test_ground_truth.npy", gt + 1e-3)
        with pytest.raises(ValueError, match="does not match test_ground_truth.npy"):
            load_run_states(run_copy)
        load_run_states(run_copy, check=False)

    def test_changed_readout_is_detected(self, run_copy):
        W_out = np.load(run_copy / "arrays" / "W_out.npy")
        np.save(run_copy / "arrays" / "W_out.npy", 1.01 * W_out)
        with pytest.raises(ValueError, match="does not reproduce the saved training output"):
            load_run_states(run_copy)
        load_run_states(run_copy, check=False)

    def test_r_fit_length_must_match_train_length(self, run_copy):
        r_fit = np.load(run_copy / "arrays" / "r_fit.npy")
        np.save(run_copy / "arrays" / "r_fit.npy", r_fit[:, :-1])
        with pytest.raises(ValueError, match="r_fit has 11 steps, expected 12"):
            load_run_states(run_copy, check=False)

    def test_states_must_match_the_readout_width(self, run_copy):
        W_out = np.load(run_copy / "arrays" / "W_out.npy")
        np.save(run_copy / "arrays" / "W_out.npy", np.hstack([W_out, W_out[:, :1]]))
        with pytest.raises(ValueError, match="Rebuilt states have 6 rows, W_out expects 7"):
            load_run_states(run_copy, check=False)
