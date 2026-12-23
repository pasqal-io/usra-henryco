"""Quickstart: forecast the Mackey-Glass series with a 4-qubit HQCRC emulated in QuTiP.

Run it from the repository root::

    poetry run python examples/quickstart.py

It needs no Pasqal Cloud account, takes about half a minute on a laptop, writes
nothing outside a temporary directory (deleted on exit), and prints the valid
prediction time of the forecast.
"""

import tempfile

import numpy as np
from pulser import Register

from hqcrc import HQCRC, Hyperparameters
from hqcrc.circuit.pulse import LayerPulse, LayerPulseCollection
from hqcrc.data.chaotic import mackey_glass
from hqcrc.measurement.protocol import MeasurementProtocol, MeasurementProtocolCollection
from hqcrc.reservoir.reservoir import Reservoir, ReservoirCollection
from hqcrc.utils.metrics import vpt

N_QUBITS = 4
TRAIN_LENGTH = 200
PRUNE_LENGTH = 50
TEST_LENGTH = 100
DT = 1.0  # sampling interval of the Mackey-Glass series

# Time series of shape (n_dims, T), scaled so that max |u| = 1 on the training window.
series = mackey_glass(TRAIN_LENGTH + TEST_LENGTH + 1, dt=DT).reshape(1, -1)
data = series / np.max(np.abs(series[:, :TRAIN_LENGTH]))

# Atoms on a line, 6 µm apart.
register = Register({f"q{i}": (6.0 * i, 0.0) for i in range(N_QUBITS)})

with tempfile.TemporaryDirectory() as tmp:
    model = HQCRC(
        hyperparameters=Hyperparameters(
            n_qubits=N_QUBITS,
            reg=register,
            backend="qutip",
            measurement_strategy="exp_value",
            train_length=TRAIN_LENGTH,
            prune_length=PRUNE_LENGTH,
            test_length=TEST_LENGTH,
            leak_rate=0.6,
            dt=DT,
            seed=1569,
            path=tmp,
        ),
        # One global pulse layer: the input sets its amplitude, detuning and phase.
        layer_pulses=LayerPulseCollection(
            layers=[
                LayerPulse(
                    layer_id="L0",
                    channel="G",
                    duration=1000,
                    W_style="rand",
                    spectral_radius=0.9,
                    pulse_types="constant",
                    delay=16,
                    input_dim=data.shape[0],
                ),
            ],
        ),
        # Read out every single-qubit <Z_i>.
        measurement_collection=MeasurementProtocolCollection(
            protocols=[MeasurementProtocol(graph=list(range(N_QUBITS)), n_qubits=N_QUBITS)],
        ),
        # Classical echo-state reservoir around the quantum read-out.
        reservoirs=ReservoirCollection(
            reservoirs=[
                Reservoir(reservoir_type="input", W_style="rand", spectral_radius=0.9),
                Reservoir(reservoir_type="res", W_style="rand", spectral_radius=0.9),
                Reservoir(reservoir_type="meas", W_style="rand", spectral_radius=0.9),
                Reservoir(reservoir_type="r_out", spectral_radius=0.9),
                Reservoir(reservoir_type="x_out", spectral_radius=0.9),
            ],
        ),
        data=data,
    )

    predictions, _ = model.run()  # fit(), then an autoregressive predict()

# The forecast covers the steps after train_length.
n_pred = predictions.shape[1]
truth = data[:, TRAIN_LENGTH + 1 : TRAIN_LENGTH + 1 + n_pred]
valid_time = vpt(truth, predictions, threshold=0.3, dt=DT)
print(f"Forecast of {n_pred} steps; valid prediction time = {valid_time:g} time units")
