"""Unit tests for hqcrc.circuit.

Covers Parameters, LayerPulse, LayerPulseCollection (pulse.py) and
CircuitComposer (composer.py).
"""

import numpy as np
import pytest
from pulser import Register
from pulser.devices import AnalogDevice
from pulser.waveforms import ConstantWaveform, InterpolatedWaveform, RampWaveform

from hqcrc.circuit.composer import CircuitComposer
from hqcrc.circuit.pulse import LayerPulse, LayerPulseCollection

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _reg(n: int = 4, spacing: float = 6.0) -> Register:
    return Register({f"q{i}": (i * spacing, 0.0) for i in range(n)})


def _global_layer(layer_id="L0", input_dim=2, pulse_types="constant", **kw) -> LayerPulse:
    return LayerPulse(
        layer_id=layer_id,
        channel="G",
        duration=200,
        W_style="rand",
        spectral_radius=0.9,
        input_data="data",
        pulse_types=pulse_types,
        delay=16,
        input_dim=input_dim,
        **kw,
    )


def _composer(layers: list[LayerPulse] | None = None, n_qubits: int = 4) -> CircuitComposer:
    if layers is None:
        layers = [_global_layer()]
    return CircuitComposer(
        layer_pulses=LayerPulseCollection(layers=layers),
        reg=_reg(n_qubits),
        device=AnalogDevice,
        layer_type="G",
        max_amplitude=10.0,
    )


# ---------------------------------------------------------------------------
# LayerPulse — init and field validators
# ---------------------------------------------------------------------------


class TestLayerPulseInit:
    """Tests for LayerPulse construction, field validators, and matrix creation."""

    def test_global_channel_sets_n_qubits_one(self):
        """Verifies a global channel always has n_qubits=1."""
        layer = _global_layer()
        assert layer.n_qubits == 1

    def test_local_channel_n_qubits_from_graph(self):
        """Verifies n_qubits equals the number of qubit groups in the graph."""
        layer = LayerPulse(
            layer_id=0,
            channel="L",
            duration=200,
            pulse_types="constant",
            W_style="rand",
            spectral_radius=0.9,
            input_data="data",
            input_dim=2,
            graph=[[0], [1], [2]],
        )
        assert layer.n_qubits == 3

    def test_global_channel_with_graph_ignores_graph(self):
        """Verifies that a global channel discards any supplied graph."""
        layer = LayerPulse(
            layer_id=0,
            channel="G",
            duration=200,
            pulse_types="constant",
            W_style="rand",
            spectral_radius=0.9,
            input_data="data",
            input_dim=2,
            graph=[[0], [1]],
        )
        assert layer.graph is None
        assert layer.n_qubits == 1

    def test_input_data_str_converted_to_dict(self):
        """Verifies that a string input_data is expanded to {'r':v,'d':v,'p':v}."""
        layer = LayerPulse(
            layer_id="L0",
            channel="G",
            duration=200,
            W_style="rand",
            spectral_radius=0.9,
            input_data="rand",
            pulse_types="constant",
            delay=16,
            input_dim=2,
        )
        assert layer.input_data == {"r": "rand", "d": "rand", "p": "rand"}

    def test_input_data_list_converted_to_dict(self):
        """Verifies that a list input_data is mapped to r/d/p keys."""
        layer = LayerPulse(
            layer_id=0,
            channel="G",
            duration=200,
            pulse_types="constant",
            W_style="rand",
            spectral_radius=0.9,
            input_data=["data", "rand", "data"],
            input_dim=2,
        )
        assert layer.input_data == {"r": "data", "d": "rand", "p": "data"}

    def test_w_style_str_converted_to_dict(self):
        """Verifies that a string W_style is expanded to {'r':v,'d':v,'p':v}."""
        layer = LayerPulse(
            layer_id="L0",
            channel="G",
            duration=200,
            W_style="gauss",
            spectral_radius=0.9,
            input_data="data",
            pulse_types="constant",
            delay=16,
            input_dim=2,
        )
        assert layer.W_style == {"r": "gauss", "d": "gauss", "p": "gauss"}

    def test_spectral_radius_float_converted_to_dict(self):
        """Verifies that a float spectral_radius is expanded to {'r':v,'d':v,'p':v}."""
        layer = LayerPulse(
            layer_id="L0",
            channel="G",
            duration=200,
            W_style="rand",
            spectral_radius=0.8,
            input_data="data",
            pulse_types="constant",
            delay=16,
            input_dim=2,
        )
        assert layer.spectral_radius == {"r": 0.8, "d": 0.8, "p": 0.8}

    def test_spectral_radius_list_converted_to_dict(self):
        """Verifies that a list spectral_radius is mapped to r/d/p keys."""
        layer = LayerPulse(
            layer_id=0,
            channel="G",
            duration=200,
            pulse_types="constant",
            W_style="rand",
            input_data="data",
            input_dim=2,
            spectral_radius=[0.9, 0.8, 0.7],
        )
        assert layer.spectral_radius == {"r": 0.9, "d": 0.8, "p": 0.7}

    def test_input_dim_int_converted_to_dict(self):
        """Verifies that an integer input_dim is expanded to {'r':v,'d':v,'p':v}."""
        layer = _global_layer(input_dim=3)
        assert layer.input_dim == {"r": 3, "d": 3, "p": 3}

    def test_pulse_types_str_converted_to_dict(self):
        """Verifies that a string pulse_types is expanded to {'r':v,'d':v}."""
        layer = _global_layer(pulse_types="constant")
        assert layer.pulse_types == {"r": "constant", "d": "constant"}

    def test_pulse_types_list_converted_to_dict(self):
        """Verifies that a list pulse_types is mapped to r/d keys."""
        layer = LayerPulse(
            layer_id=0,
            channel="G",
            duration=200,
            W_style="rand",
            spectral_radius=0.9,
            input_data="data",
            pulse_types=["constant", "ramp"],
            input_dim=2,
        )
        assert layer.pulse_types == {"r": "constant", "d": "ramp"}

    def test_feature_map_style_str_sets_callables(self):
        """Verifies feature_map_style='tanh' wires np.tanh for all param types."""
        layer = _global_layer(feature_map_style="tanh")
        assert callable(layer.feature_map["r"])
        assert np.isclose(layer.feature_map["r"](0.5), np.tanh(0.5))

    def test_feature_map_style_none_leaves_none(self):
        """Verifies that omitting feature_map_style sets all entries to None."""
        layer = _global_layer()
        assert layer.feature_map == {"r": None, "d": None, "p": None}

    def test_feature_map_style_list_maps_r_d_p(self):
        """Verifies that a list feature_map_style is mapped to r/d/p keys."""
        layer = LayerPulse(
            layer_id=0,
            channel="G",
            duration=200,
            pulse_types="constant",
            W_style="rand",
            spectral_radius=0.9,
            input_data="data",
            feature_map_style=["tanh", "sin", "cos"],
            input_dim=2,
        )
        assert np.isclose(layer.feature_map["r"](0.5), np.tanh(0.5))
        assert np.isclose(layer.feature_map["d"](0.5), np.sin(0.5))
        assert np.isclose(layer.feature_map["p"](0.5), np.cos(0.5))

    def test_w_rabi_shape_global_constant(self):
        """Verifies W_rabi shape is (1, input_dim) for global constant waveform."""
        layer = _global_layer(input_dim=3)
        assert layer.W_rabi.shape == (1, 3)

    def test_w_det_shape_global_constant(self):
        """Verifies W_det shape is (1, input_dim) for global constant waveform."""
        layer = _global_layer(input_dim=3)
        assert layer.W_det.shape == (1, 3)

    def test_w_rabi_shape_local_constant(self):
        """Verifies W_rabi shape is (n_qubits, input_dim) for local constant waveform."""
        layer = LayerPulse(
            layer_id=0,
            channel="L",
            duration=200,
            pulse_types="constant",
            W_style="rand",
            spectral_radius=0.9,
            input_data="data",
            input_dim=2,
            graph=[[0], [1], [2]],
        )
        assert layer.W_rabi.shape == (3, 2)

    def test_w_rabi_shape_global_ramp(self):
        """Verifies W_rabi shape is (2, input_dim) for global ramp waveform (2 params)."""
        layer = _global_layer(input_dim=3, pulse_types="ramp")
        assert layer.W_rabi.shape == (2, 3)

    def test_w_phase_is_array(self):
        """Verifies W_phase is populated as a numpy array when input_dim is provided."""
        layer = _global_layer(input_dim=2)
        assert isinstance(layer.W_phase, np.ndarray)

    def test_no_input_dim_leaves_w_none(self):
        """Verifies that omitting input_dim leaves all W matrices as None."""
        layer = LayerPulse(layer_id=0, channel="G", duration=200, pulse_types="constant")
        assert layer.W_rabi is None
        assert layer.W_det is None
        assert layer.W_phase is None


# ---------------------------------------------------------------------------
# LayerPulse — define_parameters
# ---------------------------------------------------------------------------


class TestLayerPulseDefineParameters:
    """Tests for LayerPulse.define_parameters parameter count and naming."""

    def test_global_constant_rabi_dict_key(self):
        """Verifies the Rabi dict has a single '{id}_rG' key for global constant."""
        layer = _global_layer(layer_id="enc")
        assert "enc_rG" in layer.parameters.rabi_dict

    def test_global_constant_rabi_param_size_one(self):
        """Verifies a global constant Rabi parameter has size 1."""
        layer = _global_layer(layer_id="enc")
        assert layer.parameters.rabi_dict["enc_rG"] == 1

    def test_global_ramp_rabi_param_size_two(self):
        """Verifies a global ramp Rabi parameter has size 2."""
        layer = _global_layer(layer_id="v", pulse_types="ramp")
        assert layer.parameters.rabi_dict["v_rG"] == 2

    def test_global_constant_total_params(self):
        """Verifies total_params == 2 (1 rabi + 1 detuning) for global constant."""
        layer = _global_layer()
        assert layer.parameters.total_params == 2

    def test_global_ramp_total_params(self):
        """Verifies total_params == 4 (2 rabi + 2 detuning) for global ramp."""
        layer = _global_layer(pulse_types="ramp")
        assert layer.parameters.total_params == 4

    def test_local_constant_per_qubit_keys(self):
        """Verifies each qubit gets its own Rabi key for a local constant layer."""
        graph = [[0], [1], [2]]
        layer = LayerPulse(
            layer_id=1,
            channel="L",
            duration=200,
            pulse_types="constant",
            W_style="rand",
            spectral_radius=0.9,
            input_data="data",
            input_dim=2,
            graph=graph,
        )
        assert "1_r[0]" in layer.parameters.rabi_dict
        assert "1_r[1]" in layer.parameters.rabi_dict
        assert "1_r[2]" in layer.parameters.rabi_dict

    def test_phase_dict_has_phi_key(self):
        """Verifies the phase dict contains a key with 'phi' for global channel."""
        layer = _global_layer(layer_id="enc")
        assert any("phi" in k for k in layer.parameters.phase_dict)

    def test_param_dict_includes_all_types(self):
        """Verifies param_dict contains keys for rabi, detuning, and phase."""
        layer = _global_layer(layer_id="enc")
        keys = list(layer.parameters.param_dict.keys())
        assert any("rG" in k for k in keys)
        assert any("dG" in k for k in keys)
        assert any("phi" in k for k in keys)

    def test_rabi_params_equals_rabi_dict_total(self):
        """Verifies rabi_params equals the sum of sizes in rabi_dict."""
        layer = _global_layer(pulse_types="ramp")
        assert layer.parameters.rabi_params == sum(layer.parameters.rabi_dict.values())


# ---------------------------------------------------------------------------
# LayerPulseCollection
# ---------------------------------------------------------------------------


class TestLayerPulseCollection:
    """Tests for LayerPulseCollection container behaviour."""

    def test_empty_collection_has_zero_length(self):
        """Verifies an empty collection has length 0."""
        assert len(LayerPulseCollection()) == 0

    def test_init_with_list_adds_layers(self):
        """Verifies layers passed to __init__ are added in order."""
        lpc = LayerPulseCollection(layers=[_global_layer("L0"), _global_layer("L1")])
        assert len(lpc) == 2

    def test_add_increases_length(self):
        """Verifies add() increments the length by one."""
        lpc = LayerPulseCollection()
        lpc.add(_global_layer("L0"))
        assert len(lpc) == 1

    def test_add_duplicate_id_raises(self):
        """Verifies adding a layer with a duplicate layer_id raises ValueError."""
        lpc = LayerPulseCollection(layers=[_global_layer("L0")])
        with pytest.raises(ValueError, match="Duplicate"):
            lpc.add(_global_layer("L0"))

    def test_getitem_by_position(self):
        """Verifies integer indexing returns the layer at that position."""
        l0 = _global_layer("L0")
        l1 = _global_layer("L1")
        lpc = LayerPulseCollection(layers=[l0, l1])
        assert lpc[0] is l0
        assert lpc[1] is l1

    def test_getitem_by_layer_id(self):
        """Verifies string indexing returns the layer with that layer_id."""
        l0 = _global_layer("enc")
        lpc = LayerPulseCollection(layers=[l0])
        assert lpc["enc"] is l0

    def test_contains_true_for_added_layer(self):
        """Verifies __contains__ returns True for a layer that was added."""
        lpc = LayerPulseCollection(layers=[_global_layer("enc")])
        assert "enc" in lpc

    def test_contains_false_for_missing_layer(self):
        """Verifies __contains__ returns False for a layer that was not added."""
        lpc = LayerPulseCollection()
        assert "enc" not in lpc

    def test_iter_yields_all_layers_in_order(self):
        """Verifies iteration yields every layer in insertion order."""
        layers = [_global_layer(f"L{i}") for i in range(3)]
        lpc = LayerPulseCollection(layers=layers)
        assert [layer.layer_id for layer in lpc] == ["L0", "L1", "L2"]

    def test_get_by_layer_id(self):
        """Verifies get() returns the correct layer for a given layer_id."""
        l0 = _global_layer("enc")
        lpc = LayerPulseCollection(layers=[l0])
        assert lpc.get("enc") is l0


# ---------------------------------------------------------------------------
# CircuitComposer — init
# ---------------------------------------------------------------------------


class TestCircuitComposerInit:
    """Tests for CircuitComposer construction."""

    def test_sequence_is_not_none(self):
        """Verifies a Pulser Sequence is built during init."""
        cc = _composer()
        assert cc.sequence is not None

    def test_memory_map_populated_for_single_layer(self):
        """Verifies memory_map contains keys for the single layer's parameters."""
        cc = _composer(layers=[_global_layer("enc")])
        assert "enc_rG" in cc.memory_map
        assert "enc_dG" in cc.memory_map
        assert "enc_phiG" in cc.memory_map

    def test_memory_map_populated_for_two_layers(self):
        """Verifies memory_map contains keys for both layers."""
        layers = [_global_layer("L0"), _global_layer("L1")]
        cc = _composer(layers=layers)
        assert "L0_rG" in cc.memory_map and "L1_rG" in cc.memory_map

    def test_device_string_fresnel_resolved(self):
        """Verifies device string 'fresnel' is resolved to a Device object."""
        from pulser.devices._device_datacls import Device, VirtualDevice

        layer = _global_layer()
        cc = CircuitComposer(
            layer_pulses=LayerPulseCollection(layers=[layer]),
            reg=_reg(4),
            device="fresnel",
            layer_type="G",
            max_amplitude=10.0,
        )
        assert isinstance(cc.device, (Device, VirtualDevice))


# ---------------------------------------------------------------------------
# CircuitComposer — cap_to_range
# ---------------------------------------------------------------------------


class TestCapToRange:
    """Tests for CircuitComposer.cap_to_range."""

    def _cc(self):
        return _composer()

    def test_value_above_one_is_capped(self):
        """Verifies values > 1 are clamped to 1 for non-phi keys."""
        cc = self._cc()
        assert cc.cap_to_range({"L0_rG": 2.5})["L0_rG"] == 1

    def test_value_below_minus_one_is_capped(self):
        """Verifies values < -1 are clamped to -1 for non-phi keys."""
        cc = self._cc()
        assert cc.cap_to_range({"L0_dG": -5.0})["L0_dG"] == -1

    def test_value_in_range_passes_through(self):
        """Verifies values within [-1, 1] are unchanged for non-phi keys."""
        cc = self._cc()
        assert cc.cap_to_range({"L0_rG": 0.7})["L0_rG"] == 0.7

    def test_phi_key_not_capped(self):
        """Verifies keys ending in 'phi<X>' pass through without clamping."""
        cc = self._cc()
        result = cc.cap_to_range({"L0_phiG": 3.14})
        assert result["L0_phiG"] == 3.14

    def test_multiple_keys_processed_independently(self):
        """Verifies each key is clamped independently."""
        cc = self._cc()
        result = cc.cap_to_range({"L0_rG": 2.0, "L0_dG": -2.0, "L0_phiG": 6.28})
        assert result["L0_rG"] == 1
        assert result["L0_dG"] == -1
        assert result["L0_phiG"] == 6.28


# ---------------------------------------------------------------------------
# CircuitComposer — redistribute_params
# ---------------------------------------------------------------------------


class TestRedistributeParams:
    """Tests for CircuitComposer.redistribute_params."""

    def _cc(self):
        return _composer()

    def test_size_one_entries_become_scalars(self):
        """Verifies that param entries of size 1 are extracted as Python scalars."""
        cc = self._cc()
        result = cc.redistribute_params(np.array([0.5, -0.3]), {"a": 1, "b": 1})
        assert not isinstance(result["a"], np.ndarray)
        assert not isinstance(result["b"], np.ndarray)

    def test_values_sliced_in_order(self):
        """Verifies the flat vector is sliced sequentially into named sub-arrays."""
        cc = self._cc()
        v = np.array([0.1, 0.2, 0.3])
        result = cc.redistribute_params(v, {"a": 1, "b": 1, "c": 1})
        assert np.isclose(result["a"], 0.1)
        assert np.isclose(result["b"], 0.2)
        assert np.isclose(result["c"], 0.3)

    def test_positive_flag_applies_abs_plus_offset(self):
        """Verifies positive=True produces |x| + offset (minimal QPU amplitude)."""
        cc = self._cc()
        offset = 0.5654866776461628
        v = np.array([0.0])
        result = cc.redistribute_params(v, {"a": 1}, positive=True)
        assert np.isclose(result["a"], offset)

    def test_values_capped_after_redistribution(self):
        """Verifies that the final dict respects cap_to_range for non-phi keys."""
        cc = self._cc()
        v = np.array([5.0])
        result = cc.redistribute_params(v, {"L0_rG": 1})
        assert result["L0_rG"] == 1

    def test_non_phi_key_above_one_capped(self):
        """Verifies a value > 1 is capped for a non-phi key after redistribution."""
        cc = self._cc()
        result = cc.redistribute_params(np.array([2.0]), {"L0_dG": 1})
        assert result["L0_dG"] == 1


# ---------------------------------------------------------------------------
# CircuitComposer — create_waveform
# ---------------------------------------------------------------------------


class TestCreateWaveform:
    """Tests for CircuitComposer.create_waveform."""

    def _cc(self):
        return _composer()

    def test_constant_returns_constant_waveform(self):
        """Verifies pulse_type='constant' returns a ConstantWaveform."""
        cc = self._cc()
        wf = cc.create_waveform(200, 0.5, "constant", "G", "r")
        assert isinstance(wf, ConstantWaveform)

    def test_ramp_returns_ramp_waveform(self):
        """Verifies pulse_type='ramp' returns a RampWaveform."""
        cc = self._cc()
        wf = cc.create_waveform(200, [0.2, 0.8], "ramp", "G", "r")
        assert isinstance(wf, RampWaveform)

    def test_blackman_returns_interpolated_waveform(self):
        """Verifies pulse_type='blackman' returns an InterpolatedWaveform."""
        cc = self._cc()
        wf = cc.create_waveform(200, 0.5, "blackman", "G", "r")
        assert isinstance(wf, InterpolatedWaveform)

    def test_invalid_pulse_type_raises(self):
        """Verifies an unknown pulse_type raises ValueError."""
        cc = self._cc()
        with pytest.raises(ValueError, match="Invalid pulse type"):
            cc.create_waveform(200, 0.5, "triangle", "G", "r")

    def test_constant_waveform_has_correct_duration(self):
        """Verifies a constant waveform has the requested duration."""
        cc = _composer()
        wf = cc.create_waveform(200, 1.0, "constant", "G", "r")
        assert wf.duration == 200

    def test_ramp_waveform_has_correct_duration(self):
        """Verifies the ramp waveform duration matches the requested duration."""
        cc = self._cc()
        wf = cc.create_waveform(300, [0.1, 0.9], "ramp", "G", "r")
        assert wf.duration == 300


# ---------------------------------------------------------------------------
# CircuitComposer — create_memory_map
# ---------------------------------------------------------------------------


class TestCreateMemoryMap:
    """Tests for CircuitComposer.create_memory_map."""

    def test_keys_match_layer_parameter_names(self):
        """Verifies create_memory_map returns keys for every layer parameter."""
        layer = _global_layer("enc", input_dim=2)
        cc = _composer(layers=[layer])
        data = np.array([[0.5], [0.3]])
        mem = cc.create_memory_map(data)
        assert set(mem.keys()) == {"enc_rG", "enc_dG", "enc_phiG"}

    def test_non_phi_values_in_range(self):
        """Verifies non-phi parameter values are clamped to [-1, 1]."""
        layer = _global_layer("enc", input_dim=2)
        cc = _composer(layers=[layer])
        data = np.array([[0.5], [0.3]])
        mem = cc.create_memory_map(data)
        for k, v in mem.items():
            if "phi" not in k[-5:]:
                assert -1 <= v <= 1, f"{k}={v} out of range"

    def test_two_layers_produce_all_keys(self):
        """Verifies a two-layer composer produces keys from both layers."""
        layers = [_global_layer("L0", input_dim=2), _global_layer("L1", input_dim=2)]
        cc = _composer(layers=layers)
        data = np.array([[0.5], [0.3]])
        mem = cc.create_memory_map(data)
        for key in ["L0_rG", "L0_dG", "L0_phiG", "L1_rG", "L1_dG", "L1_phiG"]:
            assert key in mem

    def test_different_data_produces_different_memory_map(self):
        """Verifies that distinct input data yields distinct parameter values."""
        layer = _global_layer("enc", input_dim=2)
        cc = _composer(layers=[layer])
        data_a = np.zeros((2, 1))
        data_b = np.ones((2, 1))
        mem_a = cc.create_memory_map(data_a)
        mem_b = cc.create_memory_map(data_b)
        assert any(mem_a[k] != mem_b[k] for k in mem_a if "phi" not in k[-5:])
