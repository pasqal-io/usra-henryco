# Scripts

Command-line tools to run single HQCRC experiments, generate and aggregate parameter sweeps, and inspect cloud runs. Run every command from the repository root; relative paths in configs (`output_dir`, `output_root`) are resolved against the working directory.

| File | Purpose |
|---|---|
| `run_hqcrc.py` | Run one experiment from a config file: build, fit, predict, save |
| `gen_sweep.py` | Expand a sweep spec into one JSON config per job, plus `manifest.json` |
| `aggregate.py` | Collect the results of a finished sweep into `summary.csv` and plots |
| `inspect_cloud_run.py` | Diagnose an interrupted Pasqal Cloud run; optionally download its finished training results |
| `cloud_resilience_check.py` | Manual check of cloud polling retries and fit-outcome recovery, run from a notebook |
| `utils.py` | Builders used by the scripts (datasets, layers, measurements, reservoirs); not run directly |
| `configs/` | Base configs and an example sweep spec |

## 1. Setup

```bash
poetry install
```

This installs everything the scripts need, including PyYAML for the configs and pandas for `aggregate.py`. With pip, install the `analysis` extra for pandas: `pip install -e ".[analysis]"`.

Pasqal Cloud runs also need credentials: copy `.env.example` to `.env` at the repository root and fill in `PROJECT_ID`, `USERNAME` and `PASSWORD` (see section 6).

## 2. Config files

A run config is a YAML (`.yaml`/`.yml`) or JSON file with five required sections: `dataset`, `hyperparameters`, `layer_pulses`, `measurement_collection` and `reservoirs`. `configs/base_lorenz.yaml` is a good template. Annotated, with the default of every optional key:

```yaml
dataset:
  name: lorenz                # lorenz | lorenz96 | doublescroll | mackey_glass | narma
  params: {s: 10.0, r: 28.0, b: 2.667}   # keyword arguments of the generator
  initial_conditions: [17.67715816276679, 12.931379185960404, 43.91404334248268]
  dt: 0.01
  # total_steps: 2 * train_length + 10 when omitted

# normalization: fro         # fro | abs | l2; default l2 for doublescroll, fro otherwise
# s: 1.0                     # scale in [0, 1] applied after normalization

hyperparameters:             # any Hyperparameters field, plus layout, centers, min_distance
  n_qubits: 8
  seed: 1569
  backend: "qutip"           # qutip | sv | cloud
  measurement_strategy: "exp_value"
  train_length: 1530
  prune_length: 150
  test_length: 600
  leak_rate: 0.6
  regularization: 1.0e-8
  # layout: grid4x5          # grid4x5 | replicas6x8
  # centers: null            # replicate the register at these centers (sets replicas)
  # min_distance: null       # minimum distance between atoms, checked if set
  # path, reg and save are set by run_hqcrc.py; do not set them here

layer_pulses:
  n_layers: 1                # required
  # f_map: "id"
  # sp_radius: 0.9
  # W_style: "rand"
  # input_dim: <number of data dimensions>

measurement_collection: {}
  # meas_style: "all"        # see below
  # meas_qubits: null        # restrict the observables to these qubit indices
  # special_graph, rand_dim (84), rand_radius (1.0): used by the 's' and 'r' styles
  # n_qubits and seed are copied from hyperparameters

reservoirs:
  meas_radius: 15            # default 15.0
  res: "res"                 # default "res2"
  # f_map: "id"
  # f_map_2: "tanh"
  # sp_radius: 0.9
  # input_radius: <sp_radius>
  # classical: true

# saving: {arrays: true, plots: true, outcome_fit: true, M_arr: false}
# noise: {...}               # fields of hqcrc.config.noise.Noise; absent = noiseless
# output_dir: results/<dataset name>
# checkpoint_dir: <output_dir>/checkpoint for cloud runs, none otherwise; null disables it
```

Notes:

- **Always set `hyperparameters.train_length`.** When it is missing, the script assumes 1530 steps to size the dataset and the normalization window, while `Hyperparameters` defaults to 1000.
- **`dataset`.** `params` is passed as keyword arguments to the generator in `hqcrc.data.chaotic`; `lorenz96` reads only `f` (default 8.0). `initial_conditions` and `dt` are required for `lorenz` and `lorenz96`. For `mackey_glass`, `initial_conditions[0]` sets the constant history `x0`; `narma` ignores both.
- **`total_steps`.** Without it the series has `2 * train_length + 10` steps. Set it explicitly when `test_length > train_length`, or to stop a cloud forecast at `test_length` (`train_length + test_length + 1`; see section 6).
- **`normalization`.** The constant `N` is computed on the training window: `fro` is the Frobenius norm, `abs` the largest absolute value, and `l2` the largest per-step Euclidean norm. The whole series becomes `s * data / N`.
- **`layer_pulses`.** Every layer uses the global channel, two constant pulses, a duration of 1000 ns and a delay of 16 ns.
- **`meas_style`** is a string of degrees, each optionally followed by a modifier: `1` single-qubit ⟨Z_i⟩, `2` all pairs ⟨Z_i Z_j⟩, `3` all triples, `12` the first two stacked, `12s` single-qubit plus a fixed pairing graph (`special_graph`; the default pairs qubits 0 to 7, so set it for fewer than 8 qubits), `1r` single-qubit plus a random linear mixture of it (`rand_dim` rows, largest singular value `rand_radius`). `all` is the same as `123`.
- **`reservoirs`.** `meas_radius: 0` switches off the measurement term: the run is then classical-only and executes no circuit. With `classical: false` the input reservoir's feature map is zero.
- **Backend and read-out are independent.** Any `measurement_strategy` that suits the backend can be used: the five sampling strategies (`ev_samp`, `dft`, `dft2`, `dft_sign`, `dft_closed`) run locally too when `shots > 0`, and `backend: cloud` accepts only those five. See the strategy table in the [main README](../README.md#measurement-strategies).

## 3. `run_hqcrc.py`: one experiment

```bash
# Build the model only (no fit or predict). Creates no output folder.
poetry run python scripts/run_hqcrc.py --config scripts/configs/base_lorenz.yaml --dry-run

# A small local run, shrunk with an inline override.
poetry run python scripts/run_hqcrc.py \
    --config scripts/configs/base_lorenz.yaml \
    --override '{"hyperparameters": {"n_qubits": 4, "train_length": 50, "test_length": 20, "prune_length": 5}}' \
    --output-dir /tmp/hqcrc_quick
```

| Flag | Effect |
|---|---|
| `--config PATH` | Run config (YAML or JSON). Required. A sweep spec is rejected: expand it with `gen_sweep.py` first. |
| `--override JSON` | Inline JSON, deep-merged into the config |
| `--output-dir DIR` | Output folder; overrides the config's `output_dir` (default `results/<dataset name>`) |
| `--dry-run` | Build the model, skip fit and predict. For cloud runs it also logs in, checks every training sequence locally and prints the job plan. |
| `--no-plots` | Do not write `plots/timeseries.png` |
| `--no-arrays` | Do not write `arrays/` (this also drops `outcome_fit.pkl` and `M_arr_fit.npy`) |
| `--no-outcome` | Do not write `arrays/outcome_fit.pkl` |
| `--save-M-arr` | Also write `arrays/M_arr_fit.npy` |
| `--norm {fro,abs,l2}` | Data normalization; overrides the config's `normalization` |
| `--s SCALE` | Scale in [0, 1] applied after normalization; overrides the config's `s` (default 1.0) |
| `--confirm-qpu` | Submit to the QPU. Without it, a `qpu: true` run prints its job plan and stops. |
| `--checkpoint-dir DIR` | Checkpoint folder; overrides the config's `checkpoint_dir` |
| `--verify-jobs` | With `--dry-run`: read the recorded training jobs from Pasqal Cloud and check that each carries the pulse parameters this config gives its step |
| `--verbose` | Debug logging |

**What to save.** The optional `saving:` block sets the defaults, so a sweep can set them for every job. The flags can only turn outputs off, except `--save-M-arr`, which turns one on. `aggregate.py` needs only `metrics.json` and `params.json` (and `arrays/predictions.npy` for `--plot-best-k`). `outcome_fit.pkl` is needed only to replay `fit()` without the circuit: `HQCRC.fit(outcome_dict=hqcrc.flows.loading.load_outcome_dict(run_dir))`.

The script prints `vpt=…  mse=…  fitting_time=…` at the end.

## 4. Sweeps: `gen_sweep.py` and `aggregate.py`

A sweep spec names a base config and lists the values to sweep. `configs/example_sweep_4Q.yaml` compares four `meas_style` values on a 4-qubit Lorenz-63 model:

```yaml
sweep_name: "example_4Q_lorenz"
base_config: "base_lorenz.yaml"        # relative to the spec file
output_root: "results/examples"        # relative to the working directory
initial_conditions:
  - [17.67715816276679, 12.931379185960404, 43.91404334248268]
seeds: [1569]
grid:
  hyperparameters.n_qubits:       [4]
  hyperparameters.leak_rate:      [0.4]
  hyperparameters.regularization: [1.0e-8]
  hyperparameters.train_length:   [1530]
  hyperparameters.test_length:    [300]
  layer_pulses.n_layers:          [1]
  s:                              [1.0]
  measurement_collection.meas_style: ["1", "12", "123", "1r"]
```

| Spec key | Meaning |
|---|---|
| `sweep_name` | Name of the sweep; a folder under `output_root` |
| `base_config` | Base run config, relative to the spec file |
| `output_root` | Root folder of the results |
| `initial_conditions` | Optional list of initial conditions, one `ic_XX` folder each; default: the base config's |
| `seeds` | List of seeds (default `[1569]`) |
| `grid` | Dotted keys whose value lists are combined as a cartesian product |
| `paired` | List of groups of dotted keys whose value lists are stepped through together (zipped) |
| `random_search` | Accepted but ignored (not implemented) |
| any other key | Deep-merged into every job, for example a `saving:` block |

The number of jobs is `n_initial_conditions × n_grid_combinations × n_seeds`; the example has 1 × 4 × 1 = 4.

```bash
# 1. Generate the job configs (add --dry-run to print the totals without writing).
poetry run python scripts/gen_sweep.py \
    --spec scripts/configs/example_sweep_4Q.yaml \
    --output scripts/generated/example_4Q_lorenz/

# 2. Run the jobs, here one after another.
for f in scripts/generated/example_4Q_lorenz/job_*.json; do
    poetry run python scripts/run_hqcrc.py --config "$f"
done

# 3. Aggregate.
poetry run python scripts/aggregate.py --sweep-dir results/examples/example_4Q_lorenz/
```

`gen_sweep.py` flags:

| Flag | Effect |
|---|---|
| `--spec PATH` | Sweep spec (YAML). Required. |
| `--output DIR` | Folder for `job_XXXX.json` and `manifest.json`. Required. Job files and the manifest left there by an earlier run are deleted first, with a warning. |
| `--dry-run` | Print the totals; write and delete nothing |
| `--verbose` | Debug logging |

Each job's `output_dir` is `<output_root>/<sweep_name>/ic_XX/combo_XXXX/seed_<seed>/`. Jobs are numbered in the order initial condition, then grid combination, then seed. `manifest.json` lists every job with its index, folder and swept values.

`aggregate.py` flags:

| Flag | Effect |
|---|---|
| `--sweep-dir DIR` | The sweep's results folder, `<output_root>/<sweep_name>`. Required. |
| `--output-plots DIR` | Folder for the plots (default `<sweep-dir>/summary_plots/`) |
| `--min-jobs N` | Exit with status 1 if fewer than `N` completed runs are found (default 1) |
| `--plot-best-k K` | Also plot the forecasts of the `K` runs with the highest VPT |
| `--verbose` | Debug logging |

A run counts as completed when it has a readable `metrics.json`. `aggregate.py` writes into the sweep folder:

- `summary.csv`: one row per run, with its metrics and every scalar of its `params.json`;
- `summary_plots/vpt_vs_<axis>.png`: mean ± standard deviation of VPT against each swept axis;
- `summary_plots/vpt_heatmap.png`: mean VPT over the first two swept axes (only with two or more axes);
- `summary_plots/vpt_seed_variance.png`: standard deviation of VPT over seeds per combination (only when a combination has more than one run);
- `summary_plots/fitting_time_hist.png`: histogram of the fitting times;
- `summary_plots/best_pred_combo<combo>_seed<seed>.png`: with `--plot-best-k`.

The swept axes are `s` and the `hyperparameters.*`, `layer_pulses.*`, `measurement_collection.*` and `reservoirs.*` columns that take more than one value, except the seed. It also prints the ten best combinations by VPT averaged over seeds and initial conditions.

## 5. Output of a run

```text
<output_dir>/
  params.json             resolved config, plus normalization, normalization_constant and s
  metrics.json            vpt, vpt_steps, dt, vpt_threshold, mse, fitting_time, prediction_time
  arrays/
    W_out.npy             read-out matrix, shape (n_dims, dim_states)
    predictions.npy       forecast, shape (n_dims, n_forecast_steps)
    test_ground_truth.npy ground truth of the forecast window, same shape
    r_fit.npy             reservoir states over the training window
    outcome_fit.pkl       raw circuit outcomes (saving.outcome_fit, default true)
    M_arr_fit.npy         measurement vectors (saving.M_arr or --save-M-arr)
  plots/timeseries.png    target, training fit and forecast per dimension
  checkpoint/             cloud runs (see section 6)
  cloud_batches.json      cloud runs: every submitted batch
```

The base configs turn `outcome_fit` off and `M_arr` on. `vpt` is in time units of the data (`vpt_steps × dt`). `dt` is taken from `dataset.dt` unless `hyperparameters.dt` is set.

## 6. Pasqal Cloud and QPU runs

Template: `configs/base_lorenz_qpu.yaml`. **Jobs on the QPU are billed.** The cloud keys go in `hyperparameters:`:

| Key | QPU value | Notes |
|---|---|---|
| `backend` | `"cloud"` | `qutip` and `sv` run locally |
| `qpu` | `true` | Required whenever `emulator` is false. A cloud run with `qpu: false` and `emulator: true` uses the EMU_MPS emulator. |
| `emulator` | `false` | Defaults to false when `qpu: true` |
| `device` | `"fresnel_can"` or `"fresnel"` | FRESNEL_CAN1 or FRESNEL. Required for every cloud run; the login happens when its specifications are fetched. |
| `measurement_strategy` | `ev_samp`, `dft`, `dft2`, `dft_sign` or `dft_closed` | The exact strategies force `shots=0`, which the cloud rejects |
| `shots` | e.g. `100` | Shots per job; must be set explicitly |
| `batch_size` | 1 to 1000 | Training jobs per batch |
| `poll_interval` | seconds | Time between job-status polls |
| `bond_dim` | e.g. `128` | EMU_MPS only |

```bash
# 1. Credentials: .env at the repository root (PROJECT_ID, USERNAME, PASSWORD).
#    Do not set USERNAME in the shell: a shell variable wins over .env.
cp -n .env.example .env   # -n: never overwrite an existing .env

# 2. Plan and preflight: logs in, fetches the device, builds every training sequence
#    locally and prints the number of jobs and shots. Submits nothing.
poetry run python scripts/run_hqcrc.py --config scripts/configs/base_lorenz_qpu.yaml --dry-run

# 3. Submit. Without --confirm-qpu, a qpu: true run stops after printing the plan.
poetry run python scripts/run_hqcrc.py --config scripts/configs/base_lorenz_qpu.yaml \
    --confirm-qpu 2>&1 | tee qpu_run.log

# 4. If the run dies, re-run step 3 unchanged: finished steps load from the checkpoint
#    and jobs already submitted are re-attached, not resubmitted.
```

- **Checkpoint.** Cloud runs checkpoint to `<output_dir>/checkpoint` unless the config's `checkpoint_dir` or `--checkpoint-dir` says otherwise; `checkpoint_dir: null` turns it off.
- **Changing the config.** Any change to a model setting, including `shots` or `batch_size`, changes the checkpoint fingerprint, and the resume is refused. Use a new `output_dir`. A `--dry-run` on an existing checkpoint reports whether a resume would be accepted.
- **Forecast length.** While the forecast stays valid, prediction continues past `test_length`, up to `train_length` steps or the end of the data, and every step is a job. `dataset.total_steps = train_length + test_length + 1` stops it at `test_length`; the QPU template does this.
- **Batch log.** Every submitted batch is recorded in `<output_dir>/cloud_batches.json`.

### Inspecting an interrupted run

`inspect_cloud_run.py` never submits, cancels or retries a job. Without `--online` it reads only local files; with `--fetch` it writes into the run folder.

| Flag | Effect |
|---|---|
| `--run-dir DIR` | The run's `output_dir`. Required. |
| `--checkpoint-dir DIR` | Default `<run-dir>/checkpoint` |
| `--train-length N` | Expected number of training steps (default: highest submitted training step + 1) |
| `--online` | Query the status of every pending job (read-only; logs in with `.env`) |
| `--fetch` | With `--online`: save the results of finished training jobs into the checkpoint. Results with another shot count or width go to `<run-dir>/fetch_rejected.json`. |
| `--accept-shots T [T ...]` | With `--fetch`: keep these training steps although their shot count differs (the width must match); recorded in `<run-dir>/fetch_accepted.json` |
| `--show-step T` | With `--online`: print everything the cloud holds about the job of step `T` (repeatable) |
| `--stage STAGE` | Stage for `--show-step`: `fit` (default), `predict_g0`, … |

```bash
poetry run python scripts/inspect_cloud_run.py --run-dir results/qpu/<run>
poetry run python scripts/inspect_cloud_run.py --run-dir results/qpu/<run> --online --fetch
```

### Testing cloud resilience

`cloud_resilience_check.py` is not a command-line tool. Load it in a notebook next to a model built with `backend="cloud"`, then run the model with injected polling failures and check that the training outcomes can be recovered from the batch log. It submits nothing itself; `model.run()` submits as usual. Its module docstring shows the usage.
