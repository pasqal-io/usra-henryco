# HENRYCO: quantum reservoir computing on Rydberg atoms

[![arXiv: 2612.39327](https://img.shields.io/badge/arXiv-2612.39327-b31b1b.svg)](https://arxiv.org/abs/2612.39327)

HENRYCO (**H**ybrid **E**cho-state **N**etwork on a **RY**dberg quantum **CO**mputer) is a PASQAL and USRA collaboration. Its Python package, `hqcrc`, forecasts time series with a hybrid quantum reservoir computer. A neutral-atom quantum processor, emulated locally or reached through Pasqal Cloud, acts as a nonlinear feature map. A classical echo-state reservoir and a ridge-regression read-out turn those features into a forecast.

The package is research code at version 0.1.0. Interfaces and configuration formats may still change.

## Contents

- [How it works](#how-it-works)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [Command-line use](#command-line-use)
- [Configuration](#configuration)
- [Pasqal Cloud and QPU runs](#pasqal-cloud-and-qpu-runs)
- [Outputs](#outputs)
- [Things to know](#things-to-know)
- [Known issues](#known-issues)
- [Development](#development)
- [Authors and license](#authors-and-license)
- [Citation](#citation)

## How it works

A model is trained on the first `train_length` steps of a series `data` of shape `(n_dims, T)` and then forecasts the following steps on its own. Each time step goes through five stages:

1. **Encode.** The input `x_t` is projected by fixed random matrices onto the amplitude, detuning and phase of one or more pulse layers. Together they form a parametrized [Pulser](https://github.com/pasqal-io/Pulser) pulse sequence on a register of Rydberg atoms.
2. **Execute.** The sequence runs on one of three backends: QuTiP (local), emu-sv (local state vector), or Pasqal Cloud (the EMU_MPS emulator or the Fresnel QPU).
3. **Read out and update the reservoir.** The final state, or the measured bitstrings, becomes a measurement vector `M_t` (for example the expectation values ⟨Z_i⟩ and ⟨Z_i Z_j⟩). `M_t` and `x_t` drive a leaky echo-state reservoir: with leak rate α, the new state `r` mixes `(1 - α)` times the old state with `α` times the driven term.
4. **Train.** The features `[1; r_out(r); x_out(x)]` of the training window, minus `prune_length` warm-up steps, are fitted to the next-step targets by ridge regression. This gives the read-out matrix `W_out`.
5. **Forecast and score.** In prediction, each output `W_out @ features` becomes the next input (autoregression). The forecast is scored by its valid prediction time (VPT): the time until the normalized error first exceeds a threshold (0.3 by default).

## Installation

`hqcrc` needs Python 3.11 or 3.12. Continuous integration tests Python 3.11 only. The dependencies include PyTorch, QuTiP and the Pulser emulators, which together download several gigabytes.

Get the source:

```bash
git clone https://github.com/pasqal-io/usra-henryco.git
cd usra-henryco
```

### With Poetry (recommended)

```bash
poetry install
```

This installs `hqcrc`, its runtime dependencies and the development tools (pytest, pre-commit, pandas and others) into a Poetry environment. Prefix commands with `poetry run`.

### With pip

From the repository root, in a virtual environment:

```bash
pip install -e .                # the library
pip install -e ".[analysis]"    # also pandas, needed by scripts/aggregate.py
```

The command-line tools in `scripts/` are not part of the installed package. Run them from the repository folder.

## Quickstart

This example trains a 4-qubit model on the Mackey-Glass series, emulated locally with QuTiP, and prints the valid prediction time. It is also available as a script: `poetry run python examples/quickstart.py`, which takes about half a minute on a laptop.

```python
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
```

The main objects:

| Call | What it does |
|---|---|
| `HQCRC(...)` | Builds the model: draws the random matrices and compiles the pulse sequence. |
| `model.fit()` | Runs the circuit for every training step and fits `W_out`. Returns `None`; the results are stored on the model (`W_out`, `states`, `r_fit`, `M_arr_fit`, `outcome_fit`). |
| `model.predict()` | Autoregressive forecast after `fit()`. Returns `(predictions, outcomes)`; `predictions` has shape `(n_dims, n_steps)`. |
| `model.run()` | `fit()` then `predict()`; also records `fitting_time` and `prediction_time`. |

`model.fit(outcome_dict=...)` reuses saved circuit outcomes instead of running the circuit again.

More examples are in [examples/](examples/).

## Command-line use

The scripts in `scripts/` build a model from a YAML or JSON configuration file, run it and save the results. Run them from the repository root. [scripts/README.md](scripts/README.md) documents every flag and configuration key.

### A single run

```bash
# Build the model without fitting, to check the configuration.
poetry run python scripts/run_hqcrc.py --config scripts/configs/base_lorenz.yaml --dry-run

# A small local run: inline JSON overrides are deep-merged into the config.
poetry run python scripts/run_hqcrc.py \
    --config scripts/configs/base_lorenz.yaml \
    --override '{"hyperparameters": {"n_qubits": 4, "train_length": 50, "test_length": 20, "prune_length": 5}}' \
    --output-dir /tmp/hqcrc_quick
```

The second command takes a few seconds and prints a line such as `vpt=0.0600  mse=0.000055  fitting_time=2.99s`. Without `--output-dir`, results go to the config's `output_dir`, or to `results/<dataset name>/` relative to the working directory.

Base configurations, all with 8 qubits and one pulse layer:

| File | Dataset |
|---|---|
| [base_lorenz.yaml](scripts/configs/base_lorenz.yaml) | Lorenz-63 |
| [base_doublescroll.yaml](scripts/configs/base_doublescroll.yaml) | Double-scroll circuit |
| [base_mackey_glass.yaml](scripts/configs/base_mackey_glass.yaml) | Mackey-Glass delay equation |
| [base_narma.yaml](scripts/configs/base_narma.yaml) | NARMA-10 |
| [base_lorenz_qpu.yaml](scripts/configs/base_lorenz_qpu.yaml) | Lorenz-63 on the Fresnel QPU (billed; see [Pasqal Cloud and QPU runs](#pasqal-cloud-and-qpu-runs)) |

### A parameter sweep

A sweep spec names a base configuration and the values to sweep. [example_sweep_4Q.yaml](scripts/configs/example_sweep_4Q.yaml) compares four read-out styles on a 4-qubit Lorenz-63 model (4 jobs, about two minutes each on a laptop):

```bash
# 1. Expand the spec into one JSON config per job (add --dry-run to only count the jobs).
poetry run python scripts/gen_sweep.py \
    --spec scripts/configs/example_sweep_4Q.yaml \
    --output scripts/generated/example_4Q_lorenz/

# 2. Run the jobs, here one after another.
for f in scripts/generated/example_4Q_lorenz/job_*.json; do
    poetry run python scripts/run_hqcrc.py --config "$f"
done

# 3. Collect the results into summary.csv and plots (needs pandas).
poetry run python scripts/aggregate.py --sweep-dir results/examples/example_4Q_lorenz/
```

Each job writes to `<output_root>/<sweep_name>/ic_XX/combo_XXXX/seed_<seed>/`, here under `results/examples/example_4Q_lorenz/`. `aggregate.py` prints the best parameter combinations by mean VPT.

## Configuration

### Hyperparameters

`Hyperparameters` holds the run-level settings. In a script config they go in the `hyperparameters:` block. The most used fields:

| Field | Default | Meaning |
|---|---|---|
| `n_qubits` | required | Atoms in one register copy |
| `seed` | `1569` | Seed of NumPy's global random generator; fixes the random matrices |
| `backend` | `"qutip"` | `"qutip"` (local QuTiP), `"sv"` (local emu-sv) or `"cloud"` (Pasqal Cloud). This field alone selects where the sequence runs. |
| `measurement_strategy` | `"exp_value"` | How states or counts become the measurement vector; see [Measurement strategies](#measurement-strategies) |
| `shots` | `0` | Measurement shots per circuit. Must be set above 0 for the sampling strategies and for `backend="cloud"`. |
| `device` | `DigitalAnalogDevice` | A Pulser device, or `"fresnel"` / `"fresnel_can"` to fetch the real device from Pasqal Cloud (needs credentials) |
| `reg` | `None` | The Pulser `Register`. The scripts build it from a named layout. |
| `emulator` | `True` | With `backend="cloud"`: `True` runs the EMU_MPS emulator, `False` the QPU |
| `qpu` | `False` | Declares a hardware run; must not be combined with `emulator=True` |
| `train_length` | `1000` | Training steps |
| `prune_length` | `100` | Warm-up steps left out of the regression |
| `test_length` | `1000` | Forecast steps |
| `leak_rate` | `0.7` | Reservoir leak rate α |
| `regularization` | `1e-8` | Ridge coefficient λ |
| `replicas` | `1` | Non-interacting copies of the register measured together; needs a sampling strategy |
| `batch_size` | `1000` | Cloud training jobs per batch (1 to 1000) |
| `poll_interval` | `5` | Seconds between cloud job-status polls |
| `bond_dim` | `128` | Maximum bond dimension of the EMU_MPS emulator |
| `ev_noise` | `0.0` | Noise width of the `ev_noise` strategy |
| `dft_reps`, `dft_M` | `1000`, `100` | Settings of the DFT read-outs |
| `dt` | `0.01` | Time step of the data; converts VPT from steps to time |
| `vpt_threshold` | `0.3` | Error threshold that ends the valid prediction time |
| `path` | `"."` | Output folder; created if missing |

The base configs override several of these. For example, `base_lorenz.yaml` sets `n_qubits: 8`, `train_length: 1530`, `prune_length: 150`, `test_length: 600` and `leak_rate: 0.6`.

Noise for the local emulators is set with `hqcrc.config.noise.Noise`, a wrapper around Pulser's `NoiseModel`. Pass it as `HQCRC(noise=...)`, or as a top-level `noise:` block in a script config.

### Measurement strategies

`measurement_strategy` decides only how the read-out is computed. Where the sequence runs is decided by `backend`.

| Strategy | Input | Read-out |
|---|---|---|
| `exp_value` | exact state | Exact expectation values of the measured observables |
| `ev_noise` | exact state | `exp_value` plus Gaussian noise of width `ev_noise`, clipped to [-1, 1] |
| `ev_samp` | counts | Expectation values estimated from the sampled bitstrings |
| `dft` | counts | Per-qubit mean magnitude of the inverse DFT over the shot sequence, averaged over `dft_reps` random shot orders |
| `dft2` | counts | Two-dimensional variant of `dft`, over shots and the qubits of each measured group |
| `dft_sign` | counts | `dft` multiplied by the sign of the sampled ⟨Z_i⟩ |
| `dft_closed` | counts | Closed-form DFT values from the sampled ⟨Z_i⟩, with the total shot count |
| `dft_th` | exact state | Closed-form DFT values from the exact ⟨Z_i⟩, assuming `dft_M` shots |
| `dft_th_sign` | exact state | `dft_th` multiplied by the sign of ⟨Z_i⟩ |
| `rand` | none | No circuit: a classical run with a random measurement matrix |

- The five count-based strategies (`ev_samp`, `dft`, `dft2`, `dft_sign`, `dft_closed`) do not set `shots`: always set `shots` above 0 yourself.
- The other five force `shots` to 0. They cannot run on `backend="cloud"`, which only returns counts.

### Backends

| `backend` | Runs on | Returns |
|---|---|---|
| `"qutip"` (default) | QuTiP through `pulser-simulation`, locally | The final state, or a count dictionary when `shots > 0` |
| `"sv"` | emu-sv state-vector emulator, locally | The final state, or a count dictionary when `shots > 0` |
| `"cloud"` | Pasqal Cloud: EMU_MPS (`emulator=True`) or the QPU (`emulator=False`) | Count dictionaries. Needs `device` set to `"fresnel"` or `"fresnel_can"` and `shots > 0`. |

## Pasqal Cloud and QPU runs

Local runs need no account. Cloud runs and the `"fresnel"`/`"fresnel_can"` devices need Pasqal Cloud credentials.

**Credentials.** Copy `.env.example` to `.env` and fill in `PROJECT_ID`, `USERNAME` and `PASSWORD`, or export these variables in your shell. Never commit `.env`; it is listed in `.gitignore`.

- `.env` is read only when a cloud device is requested, never at import.
- python-dotenv looks for `.env` in the folder of the calling module and its parents, or in the working directory in a notebook. From a source checkout, the repository-root `.env` is therefore found. With a regular, non-editable `pip install`, export the variables instead.
- Variables already set in the environment win over `.env` (see [Known issues](#known-issues)).

**Costs.** Jobs submitted to the QPU are billed. While the forecast stays valid, prediction keeps going past `test_length`, for up to `train_length` steps or until the data ends. Each extra step is another cloud job. To stop at `test_length`, set `dataset.total_steps` to `train_length + test_length + 1`, as [base_lorenz_qpu.yaml](scripts/configs/base_lorenz_qpu.yaml) does.

**A QPU run with the scripts:**

```bash
# 1. Plan: logs in, fetches the device, builds every training sequence locally,
#    and prints the number of jobs and shots. Submits nothing.
poetry run python scripts/run_hqcrc.py --config scripts/configs/base_lorenz_qpu.yaml --dry-run

# 2. Submit. A config with qpu: true submits nothing without --confirm-qpu.
poetry run python scripts/run_hqcrc.py --config scripts/configs/base_lorenz_qpu.yaml --confirm-qpu
```

The script requires `qpu: true` for any cloud run with `emulator: false`. With `qpu: false` and `emulator: true`, the same config runs on the EMU_MPS emulator.

**Batches.** Training jobs are submitted up front, in batches of `batch_size` (at most 1000). Prediction submits one job per step. Every submitted batch is recorded in `cloud_batches.json` in the run folder.

**Checkpoint and resume.** With `HQCRC(checkpoint_dir=...)`, every finished step is saved as soon as it is available.

- If a run dies, build the model again with the same configuration and `checkpoint_dir` and call `run()`. Finished steps load from disk, jobs already submitted are re-attached rather than resubmitted, and the run continues from the first missing step.
- A checkpoint written with a different configuration is refused.
- `run_hqcrc.py` checkpoints cloud runs to `<output dir>/checkpoint` by default, so re-running the same command resumes.
- `scripts/inspect_cloud_run.py` diagnoses an interrupted cloud run and can download finished training results into its checkpoint.

## Outputs

`scripts/run_hqcrc.py` writes each run to its output folder:

```text
<run_dir>/
  params.json               resolved config, plus normalization, normalization_constant and s
  metrics.json              vpt, vpt_steps, dt, vpt_threshold, mse, fitting_time, prediction_time
  arrays/
    W_out.npy  predictions.npy  test_ground_truth.npy  r_fit.npy
    outcome_fit.pkl         raw circuit outcomes; off in the base configs (saving.outcome_fit)
    M_arr_fit.npy           measurement vectors; on in the base configs (saving.M_arr)
  plots/timeseries.png      target, training fit and forecast
  checkpoint/               cloud runs only
  cloud_batches.json        cloud runs only
```

`vpt` is in time units of the data (steps × `dt`). `scripts/aggregate.py` writes `summary.csv` into the sweep folder and its plots into `summary_plots/`.

## Things to know

- **Building a model reseeds NumPy's global random generator.** `HQCRC` and its components call `np.random.seed(seed)` while they are built. This resets the global random state of your whole process, and the random matrices depend on the order in which objects are built. Draw any random numbers of your own after building the model, or use a separate `np.random.default_rng`.
- **Pickle files.** Checkpoint steps (`*.pkl`) and `outcome_fit.pkl` are Python pickles. Loading a pickle can run arbitrary code: load only files you created.
- **`Hyperparameters(path=...)` creates the folder** it is given.
- **`predict()` needs `fit()` first.** `run()` calls both.

## Known issues

These are known and not fixed yet. Fixing them would change numerical results, so they are kept for now.

- **The bit flip in local sampling is a no-op.** `flip_bits` in `hqcrc/utils/sampling.py` returns its input unchanged, although its docstring says it flips every bit to match the Pulser convention. Local shot sampling therefore uses the unflipped binary order.
- **Default dataset length in the scripts.** When `dataset.total_steps` is not set, `run_hqcrc.py` and `gen_sweep.py` use `2 * train_length + 10`. If `test_length > train_length`, the ground truth is shorter than the forecast: the script logs a warning ("test_gt shorter than test_length") and truncates the predictions. Set `dataset.total_steps` explicitly in that case.
- **Sampling strategies leave `shots` at 0.** `ev_samp`, `dft`, `dft2`, `dft_sign` and `dft_closed` switch on sampling but do not set `shots`. Only `backend="cloud"` rejects `shots=0`. On `qutip` and `sv` the run is not rejected, and the backend returns a state instead of counts. Always set `shots > 0` with these strategies.
- **Local phases of qubit 10 and above are clipped.** The circuit composer treats a parameter as a phase only when the characters before the last one of its name are `phi`. Local phase names for qubit index 10 and above (`…_phi10`, …) fail this test, so their values are clipped to [-1, 1] like amplitudes.
- **A shell `USERNAME` wins over `.env`.** `.env` does not override variables that are already set. `USERNAME` is set by default on some systems, and then shadows the Pasqal Cloud login in `.env`. `run_hqcrc.py` warns when `USERNAME` contains no `@`.

## Development

```bash
poetry install
poetry run pytest ./tests                 # the test suite
poetry run pre-commit run --all-files     # formatting and lint checks
poetry run python examples/quickstart.py  # the quickstart, also run in CI
```

One test fetches the Fresnel device specification from Pasqal Cloud and needs network access; the others run offline. Pre-commit runs black, isort, flake8 (with docstring checks) and a few smaller fixers. See [CONTRIBUTING.md](CONTRIBUTING.md) for conventions and how to open a pull request.

## Authors and license

**Authors.** Filip Wudarski, Lorenzo Moro, Antonio Andrea Gentile, Davide Venturelli and Shaheen Acheche. Copyright 2026 Pasqal and Universities Space Research Association.

**Code contributors.**

<a href="https://github.com/filutek"><img src="https://github.com/filutek.png?size=96" width="48" alt="Filip Wudarski" title="Filip Wudarski"></a>
<a href="https://github.com/lmoroml"><img src="https://github.com/lmoroml.png?size=96" width="48" alt="Lorenzo Moro" title="Lorenzo Moro"></a>
<a href="https://github.com/aagentile"><img src="https://github.com/aagentile.png?size=96" width="48" alt="Antonio Andrea Gentile" title="Antonio Andrea Gentile"></a>
<a href="https://github.com/ShaheenPasqal"><img src="https://github.com/ShaheenPasqal.png?size=96" width="48" alt="Shaheen Acheche" title="Shaheen Acheche"></a>

**Acknowledgments.** The authors thank the Pasqal Hardware and Pulser teams for their support in the execution of the experiment. Antonio Sannia and Roberta Zambrini acknowledge funding from the Spanish State Research Agency through the COQUSY project PID2022-140506NB-C21 and -C22, and the María de Maeztu project CEX2021-001164-M, and CoQuaDis project PCI2024-153446, funded by MICIU/AEI/10.13039/501100011033 and by ERDF, EU. Roberta Zambrini also acknowledges the project PID2025-172059NB-C21 funded by MICIU/AEI/10.13039/501100011033.

**License.** Released under the [Apache License 2.0](LICENSE). Copyright 2026 Pasqal and Universities Space Research Association. The dependencies have their own licenses; in particular, `emu-sv` and `emu-mps` are distributed under the Pasqal Open-Source Software License.

**Contact.** For conduct or security matters, see [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) and [SECURITY.md](SECURITY.md).

## Citation

If you use this software, please cite the accompanying paper, [arXiv:2612.39327](https://arxiv.org/abs/2612.39327):

```bibtex
@misc{wudarski2026measurement,
  title         = {Measurement-efficient hybrid quantum-classical reservoir computing on a Rydberg processor},
  author        = {Filip Wudarski and Lorenzo Moro and Evan Philip and Shaheen Acheche and Antonio Sannia and Roberta Zambrini and Antonio A. Gentile and Davide Venturelli},
  year          = {2026},
  eprint        = {2612.39327},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
  url           = {https://arxiv.org/abs/2612.39327},
}
```

To cite the software itself, see [CITATION.cff](CITATION.cff).
