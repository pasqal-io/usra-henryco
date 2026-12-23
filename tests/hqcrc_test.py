"""Unit tests for hqcrc.hqcrc.

Covers _compute_dimensions, HQCRC field validators, post-init dimension wiring,
_is_classical_only, and the meas_size guard in run().
"""

import numpy as np
import pytest
from pulser import Register

from hqcrc.circuit.composer import CircuitComposer
from hqcrc.circuit.pulse import LayerPulse, LayerPulseCollection
from hqcrc.config.hyperparams import Hyperparameters
from hqcrc.config.noise import Noise
from hqcrc.hqcrc import HQCRC, _compute_dimensions
from hqcrc.measurement.protocol import MeasurementProtocol, MeasurementProtocolCollection
from hqcrc.reservoir.reservoir import Reservoir, ReservoirCollection

# ── fixture helpers ───────────────────────────────────────────────────────────


def _make_register(n_qubits: int, spacing: float = 6.0) -> Register:
    """Linear qubit register; 6 µm spacing satisfies DigitalAnalogDevice constraints."""
    return Register({f"q{i}": (i * spacing, 0.0) for i in range(n_qubits)})


def _make_hyperparams(n_qubits: int = 4, **kwargs) -> Hyperparameters:
    return Hyperparameters(
        n_qubits=n_qubits,
        reg=_make_register(n_qubits),
        measurement_strategy="dft",  # sets sampling=True → skips observable creation
        train_length=10,
        prune_length=2,
        test_length=5,
        **kwargs,
    )


def _make_layers(input_dim: int = 1) -> LayerPulseCollection:
    return LayerPulseCollection(
        layers=[
            LayerPulse(
                layer_id="L0",
                channel="G",
                duration=200,
                W_style="rand",
                spectral_radius=0.9,
                input_data="data",
                pulse_types="constant",
                delay=16,
                input_dim=input_dim,
            ),
        ],
    )


def _make_measurement(n_qubits: int = 4) -> MeasurementProtocolCollection:
    return MeasurementProtocolCollection(
        protocols=[
            MeasurementProtocol(graph=list(range(n_qubits)), n_qubits=n_qubits),
        ],
    )


def _make_reservoirs(meas_spectral_radius: float = 0.9) -> ReservoirCollection:
    return ReservoirCollection(
        reservoirs=[
            Reservoir(reservoir_type="res", W_style="rand", spectral_radius=0.9),
            Reservoir(
                reservoir_type="meas",
                W_style="rand",
                spectral_radius=meas_spectral_radius,
            ),
            Reservoir(reservoir_type="input", W_style="rand", spectral_radius=0.9),
            Reservoir(reservoir_type="r_out", spectral_radius=0.9),
            Reservoir(reservoir_type="x_out", spectral_radius=0.9),
        ],
    )


def _make_fit_hyperparams(n_qubits: int, **kwargs) -> Hyperparameters:
    """Like _make_hyperparams but with measurement_strategy='ev_samp' (sampling=True,
    same as 'dft', but exp_value_sampled is a simpler/faster deterministic strategy)."""
    defaults = {
        "n_qubits": n_qubits,
        "reg": _make_register(n_qubits),
        "measurement_strategy": "ev_samp",
        "train_length": 6,
        "prune_length": 1,
        "test_length": 3,
    }
    defaults.update(kwargs)
    return Hyperparameters(**defaults)


def _make_fit_outcome_dict(train_length: int, n_qubits: int) -> dict[str, dict[str, int]]:
    """Synthetic shot-count outcome for every fit_circuit_loop step, bypassing
    actual circuit execution (passed directly to HQCRC.fit(outcome_dict=...))."""
    bit0 = "0" * n_qubits
    bit1 = "1" * n_qubits
    return {f"fit_{t}": {bit0: 5, bit1: 5} for t in range(train_length)}


def _make_split_measurement(n_qubits: int = 4) -> MeasurementProtocolCollection:
    """Two protocols of unequal size, split into 2 groups (group sizes 3 and 1)."""
    p0 = MeasurementProtocol(graph=list(range(3)), n_qubits=n_qubits)  # size 3
    p1 = MeasurementProtocol(graph=list(range(1)), n_qubits=n_qubits)  # size 1
    return MeasurementProtocolCollection(protocols=[p0, p1], split=[[0], [1]])


_N_QUBITS = 4  # number of qubits used in module-scoped fixtures


@pytest.fixture(scope="module")
def hqcrc() -> HQCRC:
    """Minimal HQCRC (1-D data, 4 qubits, sampling=True); built once per module."""
    return HQCRC(
        hyperparameters=_make_hyperparams(_N_QUBITS),
        layer_pulses=_make_layers(input_dim=1),
        measurement_collection=_make_measurement(_N_QUBITS),
        reservoirs=_make_reservoirs(meas_spectral_radius=0.9),
        data=np.random.default_rng(42).standard_normal((1, 20)),
    )


@pytest.fixture(scope="module")
def hqcrc_classical() -> HQCRC:
    """HQCRC where the meas reservoir has spectral_radius=0 (classical-only path)."""
    return HQCRC(
        hyperparameters=_make_hyperparams(_N_QUBITS),
        layer_pulses=_make_layers(input_dim=1),
        measurement_collection=_make_measurement(_N_QUBITS),
        reservoirs=_make_reservoirs(meas_spectral_radius=0.0),
        data=np.random.default_rng(99).standard_normal((1, 20)),
    )


@pytest.fixture(scope="module")
def hqcrc_split() -> HQCRC:
    """HQCRC whose measurement_collection is split into 2 unequally-sized groups."""
    return HQCRC(
        hyperparameters=_make_hyperparams(_N_QUBITS),
        layer_pulses=_make_layers(input_dim=1),
        measurement_collection=_make_split_measurement(_N_QUBITS),
        reservoirs=_make_reservoirs(meas_spectral_radius=0.9),
        data=np.random.default_rng(7).standard_normal((1, 20)),
    )


@pytest.fixture(scope="module")
def hqcrc_zero_meas() -> HQCRC:
    """HQCRC with an empty measurement collection → meas_size == 0."""
    return HQCRC(
        hyperparameters=_make_hyperparams(_N_QUBITS),
        layer_pulses=_make_layers(input_dim=1),
        measurement_collection=MeasurementProtocolCollection(),
        # W_style=None avoids create_W_matrices on zero-dimensional output
        reservoirs=ReservoirCollection(
            reservoirs=[Reservoir(reservoir_type="meas", spectral_radius=0.9)],
        ),
        data=np.zeros((1, 20)),
    )


# ── _compute_dimensions ───────────────────────────────────────────────────────


class TestComputeDimensions:
    """Tests for the _compute_dimensions helper (pure function)."""

    def test_input_dim_from_data_rows(self):
        """input_dim equals the number of rows (dimensions) in the data array."""
        data = np.zeros((3, 100))
        meas = _make_measurement(2)
        input_dim, _, _, _, _ = _compute_dimensions(data, meas)
        assert input_dim == 3

    def test_meas_size_from_single_protocol(self):
        """meas_size equals the size (edge count) of the single protocol."""
        data = np.zeros((1, 50))
        protocol = MeasurementProtocol(graph=list(range(4)), n_qubits=4)
        meas = MeasurementProtocolCollection(protocols=[protocol])
        _, meas_size, _, _, _ = _compute_dimensions(data, meas)
        # graph=[0,1,2,3] is wrapped to [[0],[1],[2],[3]], size=4
        assert meas_size == 4

    def test_meas_size_sums_across_multiple_protocols(self):
        """meas_size is the sum of sizes across all measurement protocols."""
        data = np.zeros((1, 50))
        p1 = MeasurementProtocol(graph=list(range(3)), n_qubits=4)  # size 3
        p2 = MeasurementProtocol(graph=list(range(2)), n_qubits=4)  # size 2
        meas = MeasurementProtocolCollection(protocols=[p1, p2])
        _, meas_size, _, _, _ = _compute_dimensions(data, meas)
        assert meas_size == 5

    def test_dim_states_formula(self):
        """dim_states == 1 + input_dim + meas_size."""
        data = np.zeros((2, 50))
        meas = _make_measurement(4)
        input_dim, meas_size, dim_states, _, _ = _compute_dimensions(data, meas)
        assert dim_states == 1 + input_dim + meas_size

    def test_bases_collects_unique_measurement_bases(self):
        """bases is a set of the distinct measurement_basis values across protocols."""
        data = np.zeros((1, 50))
        pZ = MeasurementProtocol(graph=[[0]], n_qubits=2, measurement_basis="Z")
        pX = MeasurementProtocol(graph=[[1]], n_qubits=2, measurement_basis="X")
        meas = MeasurementProtocolCollection(protocols=[pZ, pX])
        _, _, _, bases, _ = _compute_dimensions(data, meas)
        assert bases == {"Z", "X"}

    def test_bases_deduplicates_repeated_basis(self):
        """Two protocols with the same basis produce a single-element bases set."""
        data = np.zeros((1, 50))
        p1 = MeasurementProtocol(graph=[[0]], n_qubits=2, measurement_basis="Z")
        p2 = MeasurementProtocol(graph=[[1]], n_qubits=2, measurement_basis="Z")
        meas = MeasurementProtocolCollection(protocols=[p1, p2])
        _, _, _, bases, _ = _compute_dimensions(data, meas)
        assert bases == {"Z"}

    def test_empty_measurement_collection_gives_zero_meas_size(self):
        """An empty collection produces meas_size=0 and dim_states=1+input_dim."""
        data = np.zeros((2, 50))
        meas = MeasurementProtocolCollection()
        input_dim, meas_size, dim_states, bases, _ = _compute_dimensions(data, meas)
        assert meas_size == 0
        assert dim_states == 1 + input_dim
        assert bases == set()

    def test_meas_sizes_is_none_when_split_all(self):
        """meas_sizes is None when the measurement collection is not split."""
        data = np.zeros((1, 50))
        meas = _make_measurement(4)
        *_, meas_sizes = _compute_dimensions(data, meas)
        assert meas_sizes is None

    def test_meas_sizes_lists_per_group_sizes(self):
        """meas_sizes has one entry per group, matching each group's own meas_size."""
        data = np.zeros((1, 50))
        p0 = MeasurementProtocol(graph=list(range(3)), n_qubits=4)  # size 3
        p1 = MeasurementProtocol(graph=list(range(2)), n_qubits=4)  # size 2
        p2 = MeasurementProtocol(graph=list(range(1)), n_qubits=4)  # size 1
        meas = MeasurementProtocolCollection(
            protocols=[p0, p1, p2],
            split=[[0, 1], [2]],
        )
        *_, meas_sizes = _compute_dimensions(data, meas)
        assert meas_sizes == [5, 1]

    def test_meas_size_total_unaffected_by_split(self):
        """meas_size (total) is unchanged whether or not the collection is split."""
        data = np.zeros((1, 50))
        p0 = MeasurementProtocol(graph=list(range(3)), n_qubits=4)
        p1 = MeasurementProtocol(graph=list(range(2)), n_qubits=4)
        meas_all = MeasurementProtocolCollection(protocols=[p0, p1])
        meas_split = MeasurementProtocolCollection(
            protocols=[p0, p1],
            split=[[0], [1]],
        )
        _, meas_size_all, _, _, _ = _compute_dimensions(data, meas_all)
        _, meas_size_split, _, _, _ = _compute_dimensions(data, meas_split)
        assert meas_size_all == meas_size_split == 5


# ── HQCRC field validators ────────────────────────────────────────────────────


class TestHQCRCValidators:
    """Tests for HQCRC field-level validators; ValidationError raised before model_post_init."""

    def _base_kwargs(self):
        return {
            "hyperparameters": _make_hyperparams(),
            "layer_pulses": _make_layers(),
            "measurement_collection": _make_measurement(),
            "reservoirs": _make_reservoirs(),
        }

    def test_data_list_raises_type_error(self):
        """data must be an ndarray; passing a plain list raises TypeError (Pydantic re-raises it)."""
        with pytest.raises(TypeError):
            HQCRC(**self._base_kwargs(), data=[1.0, 2.0, 3.0])

    def test_data_string_raises_type_error(self):
        """data must be an ndarray; passing a string raises TypeError."""
        with pytest.raises(TypeError):
            HQCRC(**self._base_kwargs(), data="not_an_array")

    def test_noise_wrong_type_raises_type_error(self):
        """noise must be a Noise instance, dict, or None; an int raises TypeError."""
        with pytest.raises(TypeError):
            HQCRC(**self._base_kwargs(), data=np.zeros((1, 20)), noise=42)

    def test_noise_none_is_accepted(self):
        """noise=None (default) does not trigger ValidationError."""
        model = HQCRC(**self._base_kwargs(), data=np.zeros((1, 20)), noise=None)
        assert model.noise is None

    def test_noise_instance_is_accepted(self):
        """A Noise instance is accepted and stored as-is."""
        model = HQCRC(**self._base_kwargs(), data=np.zeros((1, 20)), noise=Noise())
        assert isinstance(model.noise, Noise)

    def test_hyperparameters_wrong_type_raises_type_error(self):
        """Passing an int as hyperparameters raises TypeError."""
        kwargs = self._base_kwargs()
        kwargs["hyperparameters"] = 99
        with pytest.raises(TypeError):
            HQCRC(**kwargs, data=np.zeros((1, 20)))


# ── HQCRC model_post_init ─────────────────────────────────────────────────────


class TestHQCRCInit:
    """Tests for fields set by model_post_init (dimensions and circuit wiring)."""

    def test_input_dim_derived_from_data_rows(self, hqcrc):
        """input_dim equals the number of rows in the supplied data array."""
        assert hqcrc.input_dim == 1  # data shape (1, 20)

    def test_meas_size_from_measurement_collection(self, hqcrc):
        """meas_size is the total number of graph edges across all protocols."""
        # Single protocol with graph [[0],[1],[2],[3]] → 4 edges
        assert hqcrc.meas_size == _N_QUBITS

    def test_dim_states_formula(self, hqcrc):
        """dim_states == 1 + input_dim + meas_size."""
        assert hqcrc.dim_states == 1 + hqcrc.input_dim + hqcrc.meas_size

    def test_bases_contains_default_z_basis(self, hqcrc):
        """The Z basis (default) is present in the collected bases set."""
        assert "Z" in hqcrc.bases

    def test_circuit_is_circuit_composer_instance(self, hqcrc):
        """model_post_init builds a CircuitComposer and stores it as self.circuit."""
        assert isinstance(hqcrc.circuit, CircuitComposer)

    def test_fit_state_none_before_fit(self, hqcrc):
        """W_out, states, r_fit, and M_arr_fit are all None until fit() is called."""
        assert hqcrc.W_out is None
        assert hqcrc.states is None
        assert hqcrc.r_fit is None
        assert hqcrc.M_arr_fit is None

    def test_predictions_none_before_predict(self, hqcrc):
        """predictions is None until predict() is called."""
        assert hqcrc.predictions is None

    def test_seed_propagates_to_layer_pulse(self, hqcrc):
        """Each LayerPulse receives the seed from Hyperparameters."""
        for layer in hqcrc.layer_pulses:
            assert layer.seed == hqcrc.hyperparameters.seed

    def test_reservoir_output_dim_set_to_meas_size(self, hqcrc):
        """Reservoirs not of type x_out have output_dim == meas_size."""
        for reservoir in hqcrc.reservoirs:
            if reservoir.reservoir_type != "x_out":
                assert reservoir.output_dim == hqcrc.meas_size

    def test_x_out_reservoir_output_dim_set_to_input_dim(self, hqcrc):
        """x_out reservoir has output_dim == input_dim."""
        x_out = hqcrc.reservoirs["x_out"]
        assert x_out.output_dim == hqcrc.input_dim


# ── HQCRC._is_classical_only ──────────────────────────────────────────────────


class TestHQCRCIsClassicalOnly:
    """Tests for HQCRC._is_classical_only."""

    def test_positive_spectral_radius_not_classical_only(self, hqcrc):
        """meas reservoir with spectral_radius > 0 → not classical-only."""
        assert not hqcrc._is_classical_only()

    def test_zero_spectral_radius_is_classical_only(self, hqcrc_classical):
        """meas reservoir with spectral_radius == 0 → classical-only path."""
        assert hqcrc_classical._is_classical_only()

    def _build_split(self, meas_spectral_radius: float, seed: int = 3) -> HQCRC:
        return HQCRC(
            hyperparameters=_make_hyperparams(_N_QUBITS),
            layer_pulses=_make_layers(input_dim=1),
            measurement_collection=_make_split_measurement(_N_QUBITS),
            reservoirs=_make_reservoirs(meas_spectral_radius=meas_spectral_radius),
            data=np.random.default_rng(seed).standard_normal((1, 20)),
        )

    def test_positive_spectral_radius_not_classical_only_when_split(self):
        """split != 'all': the 'meas' key no longer exists (replaced by
        meas0/meas1 clones) -- must not raise, and a nonzero radius on every
        clone means not classical-only."""
        model = self._build_split(meas_spectral_radius=0.9)
        assert not model._is_classical_only()

    def test_all_groups_zero_spectral_radius_is_classical_only_when_split(self):
        """Every clone zeroed out (all groups) -> classical-only."""
        model = self._build_split(meas_spectral_radius=0.0)
        assert model._is_classical_only()

    def test_partial_zero_spectral_radius_not_classical_only_when_split(self):
        """Only one group's clone zeroed out -> still needs the quantum
        circuit for the other group, so not classical-only."""
        model = self._build_split(meas_spectral_radius=0.9)
        model.reservoirs["meas0"].spectral_radius = 0.0
        assert not model._is_classical_only()


# ── HQCRC.run meas_size guard ─────────────────────────────────────────────────


class TestHQCRCRunMeasSizeGuard:
    """Tests for the meas_size == 0 guard at the top of HQCRC.run()."""

    def test_run_raises_runtime_error_when_meas_size_zero(self, hqcrc_zero_meas):
        """run() raises RuntimeError immediately when meas_size is 0."""
        assert hqcrc_zero_meas.meas_size == 0
        with pytest.raises(RuntimeError, match="meas_size is 0"):
            hqcrc_zero_meas.run()


# ── HQCRC split-group reservoir wiring ────────────────────────────────────────


class TestHQCRCSplitReservoirs:
    """Tests for model_post_init's meas0/meas1 cloning when split != 'all'."""

    def test_meas_sizes_none_when_not_split(self, hqcrc):
        """meas_sizes stays None for a non-split measurement_collection."""
        assert hqcrc.meas_sizes is None

    def test_meas_sizes_populated_when_split(self, hqcrc_split):
        """meas_sizes lists each group's own meas_size, in group order."""
        assert hqcrc_split.meas_sizes == [3, 1]

    def test_meas_key_removed_when_split(self, hqcrc_split):
        """The single 'meas' template key no longer exists once cloned."""
        assert "meas" not in hqcrc_split.reservoirs

    def test_meas_clones_present_under_group_keys(self, hqcrc_split):
        """meas0/meas1 exist, one per group."""
        assert "meas0" in hqcrc_split.reservoirs
        assert "meas1" in hqcrc_split.reservoirs

    def test_meas_clone_input_dim_matches_group_size(self, hqcrc_split):
        """Each clone's input_dim equals that group's own meas_size."""
        assert hqcrc_split.reservoirs["meas0"].input_dim == 3
        assert hqcrc_split.reservoirs["meas1"].input_dim == 1

    def test_meas_clone_output_dim_equals_total_meas_size(self, hqcrc_split):
        """Every clone's output_dim equals the shared total meas_size."""
        assert hqcrc_split.reservoirs["meas0"].output_dim == hqcrc_split.meas_size
        assert hqcrc_split.reservoirs["meas1"].output_dim == hqcrc_split.meas_size

    def test_meas_clones_have_built_w_matrices_of_correct_shape(self, hqcrc_split):
        """Each clone's W has shape (total meas_size, that group's meas_size)."""
        assert hqcrc_split.reservoirs["meas0"].W.shape == (hqcrc_split.meas_size, 3)
        assert hqcrc_split.reservoirs["meas1"].W.shape == (hqcrc_split.meas_size, 1)

    def test_meas_none_w_style_mismatched_group_sizes_raises(self):
        """A passthrough (W_style=None) 'meas' reservoir can't serve unequally
        sized groups; construction should raise a clear ValueError."""
        with pytest.raises(ValueError):
            HQCRC(
                hyperparameters=_make_hyperparams(_N_QUBITS),
                layer_pulses=_make_layers(input_dim=1),
                measurement_collection=_make_split_measurement(_N_QUBITS),
                reservoirs=ReservoirCollection(
                    reservoirs=[
                        Reservoir(reservoir_type="res", W_style="rand", spectral_radius=0.9),
                        Reservoir(reservoir_type="meas", spectral_radius=0.9),
                        Reservoir(reservoir_type="input", W_style="rand", spectral_radius=0.9),
                        Reservoir(reservoir_type="r_out", spectral_radius=0.9),
                        Reservoir(reservoir_type="x_out", spectral_radius=0.9),
                    ],
                ),
                data=np.random.default_rng(11).standard_normal((1, 20)),
            )


# ── HQCRC.fit (merged fit/fit_parallel) ───────────────────────────────────────


class TestHQCRCFit:
    """Tests for the merged HQCRC.fit(), covering both split=='all' and split groups.

    Uses outcome_dict= to bypass fit_circuit_loop (no real quantum execution).
    """

    def _build(self, measurement_collection, reservoirs, seed=1) -> HQCRC:
        hp = _make_fit_hyperparams(_N_QUBITS)
        return HQCRC(
            hyperparameters=hp,
            layer_pulses=_make_layers(input_dim=1),
            measurement_collection=measurement_collection,
            reservoirs=reservoirs,
            data=np.random.default_rng(seed).standard_normal((1, 20)),
        )

    def test_fit_parallel_no_longer_exists(self):
        """fit_parallel was merged into fit() and removed."""
        assert not hasattr(HQCRC, "fit_parallel")

    def test_fit_populates_legacy_scalars_when_split_all(self):
        """split=='all': W_out/states/r_fit/M_arr_fit populated as before."""
        model = self._build(_make_measurement(_N_QUBITS), _make_reservoirs())
        outcome_dict = _make_fit_outcome_dict(model.hyperparameters.train_length, _N_QUBITS)
        model.fit(outcome_dict=outcome_dict)
        assert model.W_out is not None
        assert model.states is not None
        assert model.r_fit is not None
        assert model.M_arr_fit is not None

    def test_fit_groups_length_one_when_split_all(self):
        """split=='all': *_groups lists have exactly one entry, mirrored by the scalars."""
        model = self._build(_make_measurement(_N_QUBITS), _make_reservoirs())
        outcome_dict = _make_fit_outcome_dict(model.hyperparameters.train_length, _N_QUBITS)
        model.fit(outcome_dict=outcome_dict)
        assert len(model.W_out_groups) == 1
        assert len(model.states_groups) == 1
        assert len(model.r_fit_groups) == 1
        assert len(model.M_arr_fit_groups) == 1
        assert np.allclose(model.W_out_groups[0], model.W_out)
        assert np.allclose(model.states_groups[0], model.states)
        assert np.allclose(model.r_fit_groups[0], model.r_fit)
        assert np.allclose(model.M_arr_fit_groups[0], model.M_arr_fit)

    def test_fit_populates_groups_when_split(self):
        """split != 'all': *_groups has one entry per group."""
        model = self._build(_make_split_measurement(_N_QUBITS), _make_reservoirs())
        outcome_dict = _make_fit_outcome_dict(model.hyperparameters.train_length, _N_QUBITS)
        model.fit(outcome_dict=outcome_dict)
        assert len(model.W_out_groups) == 2
        assert len(model.states_groups) == 2
        assert len(model.r_fit_groups) == 2
        assert len(model.M_arr_fit_groups) == 2

    def test_fit_group_raw_measurement_sizes_differ(self):
        """Each group's M_array row count matches that group's own (unequal) meas_size."""
        model = self._build(_make_split_measurement(_N_QUBITS), _make_reservoirs())
        outcome_dict = _make_fit_outcome_dict(model.hyperparameters.train_length, _N_QUBITS)
        model.fit(outcome_dict=outcome_dict)
        assert model.M_arr_fit_groups[0].shape[0] == 3
        assert model.M_arr_fit_groups[1].shape[0] == 1

    def test_fit_group_states_share_common_dimension(self):
        """Despite differing raw M_array sizes, both groups' states share the same
        dimension, since both project into the shared total-meas_size recurrent state."""
        model = self._build(_make_split_measurement(_N_QUBITS), _make_reservoirs())
        outcome_dict = _make_fit_outcome_dict(model.hyperparameters.train_length, _N_QUBITS)
        model.fit(outcome_dict=outcome_dict)
        assert model.states_groups[0].shape[0] == model.states_groups[1].shape[0]
        assert model.r_fit_groups[0].shape[0] == model.r_fit_groups[1].shape[0] == model.meas_size

    def test_fit_legacy_scalars_mirror_group_zero_when_split(self):
        """split != 'all': legacy scalar attrs mirror group 0's result."""
        model = self._build(_make_split_measurement(_N_QUBITS), _make_reservoirs())
        outcome_dict = _make_fit_outcome_dict(model.hyperparameters.train_length, _N_QUBITS)
        model.fit(outcome_dict=outcome_dict)
        assert np.allclose(model.W_out, model.W_out_groups[0])
        assert np.allclose(model.states, model.states_groups[0])
        assert np.allclose(model.r_fit, model.r_fit_groups[0])
        assert np.allclose(model.M_arr_fit, model.M_arr_fit_groups[0])


# ── HQCRC.predict (multi-group) ───────────────────────────────────────────────


class TestHQCRCPredict:
    """Tests for HQCRC.predict()'s per-split-group orchestration.

    predict_loop itself drives real quantum-circuit execution (no outcome_dict
    bypass exists for it, unlike fit_circuit_loop), so these tests fake it out
    at the module boundary (hqcrc.hqcrc.predict_loop) -- the same seam
    fit()'s outcome_dict= already exploits for fit_circuit_loop. What's under
    test is HQCRC.predict()'s own orchestration: per-group meas_key/W_out/r
    selection, the test_length reset-per-group invariant, and averaging.
    """

    def _build(self, measurement_collection, reservoirs, seed=1) -> HQCRC:
        hp = _make_fit_hyperparams(_N_QUBITS)
        model = HQCRC(
            hyperparameters=hp,
            layer_pulses=_make_layers(input_dim=1),
            measurement_collection=measurement_collection,
            reservoirs=reservoirs,
            data=np.random.default_rng(seed).standard_normal((1, 20)),
        )
        outcome_dict = _make_fit_outcome_dict(hp.train_length, _N_QUBITS)
        model.fit(outcome_dict=outcome_dict)
        return model

    def _patch_predict_loop(self, monkeypatch, lengths: list[int]) -> list[dict]:
        """Replaces predict_loop with a fake that records call args and
        returns a deterministic, distinctly-valued prediction array per call
        (group i is filled with the constant i+1), so group-vs-average
        arithmetic is easy to assert on."""
        calls: list[dict] = []

        def fake_predict_loop(
            *,
            r,
            data,
            W_out,
            measurement_collection,
            hyperparameters,
            reservoirs,
            circuit,
            noise=None,
            sdk=None,
            meas_key="meas",
            checkpoint=None,
            stage="predict",
        ):
            idx = len(calls)
            calls.append(
                {
                    "meas_key": meas_key,
                    "test_length_at_call": hyperparameters.test_length,
                    "W_out": W_out,
                },
            )
            length = lengths[idx]
            preds = np.full((data.shape[0], length), fill_value=float(idx + 1))
            r_dict = {"predict_0": r}
            M_dict = {"predict_0": np.zeros((1, 1))}
            outcome_dict = {"predict_0": {"stub": idx}}
            return preds, r_dict, M_dict, outcome_dict, length

        monkeypatch.setattr("hqcrc.hqcrc.predict_loop", fake_predict_loop)
        return calls

    def test_predictions_is_list_of_length_one_when_split_all(self, monkeypatch):
        model = self._build(_make_measurement(_N_QUBITS), _make_reservoirs())
        self._patch_predict_loop(monkeypatch, lengths=[3])
        model.predict()
        assert isinstance(model.predictions, list)
        assert len(model.predictions) == 1
        assert model.predictions[0].shape == (model.input_dim, 3)

    def test_predictions_avg_mirrors_single_group_when_split_all(self, monkeypatch):
        model = self._build(_make_measurement(_N_QUBITS), _make_reservoirs())
        self._patch_predict_loop(monkeypatch, lengths=[3])
        model.predict()
        assert np.allclose(model.predictions_avg, model.predictions[0])

    def test_meas_key_is_plain_meas_when_split_all(self, monkeypatch):
        model = self._build(_make_measurement(_N_QUBITS), _make_reservoirs())
        calls = self._patch_predict_loop(monkeypatch, lengths=[3])
        model.predict()
        assert calls[0]["meas_key"] == "meas"

    def test_predictions_is_list_of_length_two_when_split(self, monkeypatch):
        model = self._build(_make_split_measurement(_N_QUBITS), _make_reservoirs())
        self._patch_predict_loop(monkeypatch, lengths=[4, 2])
        model.predict()
        assert len(model.predictions) == 2
        assert model.predictions[0].shape[1] == 4
        assert model.predictions[1].shape[1] == 2

    def test_meas_key_is_group_specific_when_split(self, monkeypatch):
        model = self._build(_make_split_measurement(_N_QUBITS), _make_reservoirs())
        calls = self._patch_predict_loop(monkeypatch, lengths=[4, 2])
        model.predict()
        assert [c["meas_key"] for c in calls] == ["meas0", "meas1"]

    def test_predict_uses_group_specific_w_out(self, monkeypatch):
        model = self._build(_make_split_measurement(_N_QUBITS), _make_reservoirs())
        calls = self._patch_predict_loop(monkeypatch, lengths=[1, 1])
        model.predict()
        assert calls[0]["W_out"] is model.W_out_groups[0]
        assert calls[1]["W_out"] is model.W_out_groups[1]

    def test_predictions_avg_truncates_to_shortest_group(self, monkeypatch):
        """Group 0 is filled with 1.0 (length 4), group 1 with 2.0 (length 2);
        the average must be truncated to length 2 and equal 1.5 throughout."""
        model = self._build(_make_split_measurement(_N_QUBITS), _make_reservoirs())
        self._patch_predict_loop(monkeypatch, lengths=[4, 2])
        model.predict()
        assert model.predictions_avg.shape[1] == 2
        assert np.allclose(model.predictions_avg, 1.5)

    def test_predict_return_value_is_avg_and_outcome_list(self, monkeypatch):
        model = self._build(_make_split_measurement(_N_QUBITS), _make_reservoirs())
        self._patch_predict_loop(monkeypatch, lengths=[4, 2])
        avg, outcome_dicts = model.predict()
        assert np.allclose(avg, model.predictions_avg)
        assert isinstance(outcome_dicts, list)
        assert len(outcome_dicts) == 2

    def test_r_pred_dict_m_pred_dict_outcome_pred_are_lists(self, monkeypatch):
        model = self._build(_make_split_measurement(_N_QUBITS), _make_reservoirs())
        self._patch_predict_loop(monkeypatch, lengths=[1, 1])
        model.predict()
        assert isinstance(model.r_pred_dict, list) and len(model.r_pred_dict) == 2
        assert isinstance(model.M_pred_dict, list) and len(model.M_pred_dict) == 2
        assert isinstance(model.outcome_pred, list) and len(model.outcome_pred) == 2

    def test_test_lengths_records_each_groups_final_length(self, monkeypatch):
        model = self._build(_make_split_measurement(_N_QUBITS), _make_reservoirs())
        self._patch_predict_loop(monkeypatch, lengths=[4, 2])
        model.predict()
        assert model.test_lengths == [4, 2]

    def test_test_length_reset_before_each_group_call(self, monkeypatch):
        """A group must not inherit a previous group's extended test_length as
        its own starting window -- each group starts from the same baseline
        and extends independently."""
        model = self._build(_make_split_measurement(_N_QUBITS), _make_reservoirs())
        original_test_length = model.hyperparameters.test_length
        calls = self._patch_predict_loop(
            monkeypatch,
            lengths=[original_test_length + 5, original_test_length + 9],
        )
        model.predict()
        assert calls[0]["test_length_at_call"] == original_test_length
        assert calls[1]["test_length_at_call"] == original_test_length

    def test_test_length_restored_to_original_after_predict(self, monkeypatch):
        model = self._build(_make_split_measurement(_N_QUBITS), _make_reservoirs())
        original_test_length = model.hyperparameters.test_length
        self._patch_predict_loop(
            monkeypatch,
            lengths=[original_test_length + 5, original_test_length + 9],
        )
        model.predict()
        assert model.hyperparameters.test_length == original_test_length


# ── HQCRC classical-only path (_run_no_circ) ──────────────────────────────────


def _make_reservoirs_no_meas() -> ReservoirCollection:
    return ReservoirCollection(
        reservoirs=[
            Reservoir(reservoir_type="res", W_style="rand", spectral_radius=0.9),
            Reservoir(reservoir_type="input", W_style="rand", spectral_radius=0.9),
            Reservoir(reservoir_type="r_out", spectral_radius=0.9),
            Reservoir(reservoir_type="x_out", spectral_radius=0.9),
        ],
    )


class TestHQCRCClassicalOnly:
    """Tests for the no-circuit path: HQCRC._run_no_circ and its wiring."""

    def _build(self, reservoirs, **kwargs) -> HQCRC:
        return HQCRC(
            hyperparameters=_make_hyperparams(_N_QUBITS),
            layer_pulses=_make_layers(input_dim=1),
            measurement_collection=_make_measurement(_N_QUBITS),
            reservoirs=reservoirs,
            data=np.random.default_rng(0).standard_normal((1, 40)),
            **kwargs,
        )

    def test_zero_radius_skips_circuit_construction(self):
        model = self._build(_make_reservoirs(meas_spectral_radius=0.0))
        assert model.classical_only
        assert model.circuit is None

    def test_missing_meas_reservoir_is_classical_only(self):
        model = self._build(_make_reservoirs_no_meas(), meas_size_no_circ=7)
        assert model.classical_only
        assert model._is_classical_only()

    def test_missing_meas_reservoir_sizes_state_from_meas_size_no_circ(self):
        model = self._build(_make_reservoirs_no_meas(), meas_size_no_circ=7)
        assert model.meas_size == 7
        assert model.dim_states == 1 + model.input_dim + 7

    def test_missing_meas_reservoir_without_explicit_size_raises(self):
        with pytest.raises(ValueError, match="meas_size_no_circ"):
            self._build(_make_reservoirs_no_meas())

    def test_run_produces_predictions_without_circuit(self):
        model = self._build(_make_reservoirs_no_meas(), meas_size_no_circ=7)
        predictions, outcomes = model.run()
        assert predictions.shape[0] == model.input_dim
        assert predictions.shape[1] >= model.hyperparameters.test_length
        assert outcomes == [{}]
        assert model.outcome_fit == {}

    def test_fit_measurement_matrix_is_all_zeros(self):
        model = self._build(_make_reservoirs_no_meas(), meas_size_no_circ=7)
        model.fit()
        assert model.M_arr_fit.shape == (7, model.hyperparameters.train_length)
        assert np.all(model.M_arr_fit == 0)

    def test_zero_radius_meas_reservoir_sizes_matrix_from_reservoir(self):
        model = self._build(_make_reservoirs(meas_spectral_radius=0.0))
        model.fit()
        assert model.M_arr_fit.shape == (
            model.reservoirs["meas"].input_dim,
            model.hyperparameters.train_length,
        )


# ── 'rand' measurement strategy (random features, no circuit) ─────────────────


class TestHQCRCRandStrategy:
    """Tests for measurement_strategy='rand': uniform [-1, 1] features, no circuit."""

    def _build(self, reservoirs=None, **kwargs) -> HQCRC:
        return HQCRC(
            hyperparameters=Hyperparameters(
                n_qubits=_N_QUBITS,
                reg=_make_register(_N_QUBITS),
                measurement_strategy="rand",
                train_length=10,
                prune_length=2,
                test_length=5,
            ),
            layer_pulses=_make_layers(input_dim=1),
            measurement_collection=_make_measurement(_N_QUBITS),
            reservoirs=reservoirs if reservoirs is not None else _make_reservoirs(),
            data=np.random.default_rng(0).standard_normal((1, 40)),
            **kwargs,
        )

    def test_rand_is_classical_only_despite_nonzero_meas_radius(self):
        model = self._build()
        assert model.reservoirs["meas"].spectral_radius == 0.9
        assert model.classical_only
        assert model._is_classical_only()
        assert model.circuit is None

    def test_rand_sizes_features_from_measurement_collection(self):
        """meas_size stays protocol-derived; meas_size_no_circ is not required."""
        model = self._build(reservoirs=_make_reservoirs_no_meas())
        assert model.meas_size == _compute_dimensions(model.data, model.measurement_collection)[1]
        model.fit()
        assert model.M_arr_fit.shape == (model.meas_size, model.hyperparameters.train_length)

    def test_rand_features_are_in_unit_range_and_nonzero(self):
        model = self._build()
        model.fit()
        assert np.all(np.abs(model.M_arr_fit) <= 1.0)
        assert np.any(model.M_arr_fit != 0)

    def test_rand_features_are_reproducible_across_instances(self):
        a, b = self._build(), self._build()
        a.fit()
        b.fit()
        assert np.array_equal(a.M_arr_fit, b.M_arr_fit)

    def test_rand_fit_and_predict_streams_differ(self):
        model = self._build()
        model.run()
        first_predict = model.M_pred_dict[0]["predict_0"]
        assert not np.array_equal(first_predict.ravel(), model.M_arr_fit[:, 0])

    def test_rand_run_produces_predictions(self):
        model = self._build()
        predictions, outcomes = model.run()
        assert predictions.shape[0] == model.input_dim
        assert predictions.shape[1] >= model.hyperparameters.test_length
        assert outcomes == [{}]

    def test_rand_forces_no_sampling(self):
        model = self._build()
        assert not model.hyperparameters.sampling
        assert model.hyperparameters.shots == 0


# ── run(): timing is logged, not printed ──────────────────────────────────────


class TestRunLogsTrainingTime:
    def test_circuit_path(self, monkeypatch, caplog, capsys):
        model = HQCRC(
            hyperparameters=_make_fit_hyperparams(_N_QUBITS),
            layer_pulses=_make_layers(input_dim=1),
            measurement_collection=_make_measurement(_N_QUBITS),
            reservoirs=_make_reservoirs(),
            data=np.random.default_rng(0).standard_normal((1, 20)),
        )
        monkeypatch.setattr(HQCRC, "fit", lambda self: None)
        monkeypatch.setattr(HQCRC, "predict", lambda self: ("pred", []))
        caplog.set_level("INFO", logger="hqcrc.hqcrc")
        assert model.run() == ("pred", [])
        assert "Training completed in" in caplog.text
        assert capsys.readouterr().out == ""

    def test_classical_only_path(self, caplog, capsys):
        model = TestHQCRCRandStrategy()._build()
        caplog.set_level("INFO", logger="hqcrc.hqcrc")
        model.run()
        assert "Training completed in" in caplog.text
        assert "Training completed" not in capsys.readouterr().out
