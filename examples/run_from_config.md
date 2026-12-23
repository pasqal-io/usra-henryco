# A small run from a config file

`scripts/run_hqcrc.py` builds a model from a YAML or JSON config, runs it and saves the results. This example runs the Lorenz-63 base config, shrunk with `--override` so it finishes in a few seconds on the local QuTiP backend, and writes into a temporary folder. Run the commands from the repository root.

```bash
OUT=$(mktemp -d)

poetry run python scripts/run_hqcrc.py \
    --config scripts/configs/base_lorenz.yaml \
    --override '{"hyperparameters": {"n_qubits": 4, "train_length": 50, "test_length": 20, "prune_length": 5}}' \
    --output-dir "$OUT/lorenz_4q"
```

- `--override` takes inline JSON and deep-merges it into the config: here a 4-qubit register, 50 training steps (5 of them warm-up) and 20 forecast steps, instead of the base config's 8 qubits, 1530 and 600.
- `--output-dir` replaces the default output folder, `results/lorenz/`.

The script logs its progress and ends with a line like:

```text
vpt=0.0600  mse=0.000055  fitting_time=2.99s
```

`vpt` is the valid prediction time in time units of the data (`dt = 0.01` for this config, so 0.06 is 6 steps). The output folder now holds:

```bash
find "$OUT/lorenz_4q" -type f | sort
```

```text
.../lorenz_4q/arrays/M_arr_fit.npy
.../lorenz_4q/arrays/W_out.npy
.../lorenz_4q/arrays/predictions.npy
.../lorenz_4q/arrays/r_fit.npy
.../lorenz_4q/arrays/test_ground_truth.npy
.../lorenz_4q/metrics.json
.../lorenz_4q/params.json
.../lorenz_4q/plots/timeseries.png
```

`params.json` is the resolved config, including the overrides. `plots/timeseries.png` shows the target, the training fit and the forecast. Delete the folder when you are done:

```bash
rm -rf "$OUT"
```

See [scripts/README.md](../scripts/README.md) for every flag and config key, and for parameter sweeps.
