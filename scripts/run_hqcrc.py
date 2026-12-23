#!/usr/bin/env python
r"""Run one HQCRC experiment from a YAML or JSON config: build, fit, predict and save.

Used for single sweep jobs (cluster job arrays) and interactive testing. Results are
written by :func:`hqcrc.flows.saving.save_run`.

Usage, from the repository root::

    # Job config produced by gen_sweep.py:
    poetry run python scripts/run_hqcrc.py --config scripts/generated/lorenz/job_0000.json

    # Base config plus inline overrides (for quick testing):
    poetry run python scripts/run_hqcrc.py \
        --config scripts/configs/base_lorenz.yaml \
        --override '{"hyperparameters": {"n_qubits": 4, "train_length": 50,
                                         "test_length": 20, "prune_length": 5}}'

    # Dry run (builds the model only, no fit or predict):
    poetry run python scripts/run_hqcrc.py --config ... --dry-run

    # Pasqal QPU (backend: cloud, qpu: true; see scripts/configs/base_lorenz_qpu.yaml).
    # Without --confirm-qpu the run stops after printing the job plan, submitting nothing:
    poetry run python scripts/run_hqcrc.py --config scripts/configs/base_lorenz_qpu.yaml \
        --confirm-qpu
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

# Make the repo root importable when invoked directly.
_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

from hqcrc.circuit.layouts import get_layout  # noqa: E402
from hqcrc.config.hyperparams import Hyperparameters  # noqa: E402
from hqcrc.data.chaotic import normalize_l2  # noqa: E402
from hqcrc.execution.cloud import BATCH_LOG_NAME  # noqa: E402
from hqcrc.flows.checkpoint import RunCheckpoint  # noqa: E402
from hqcrc.flows.saving import save_run  # noqa: E402
from hqcrc.hqcrc import HQCRC  # noqa: E402
from scripts.inspect_cloud_run import fetch_jobs, read_stage  # noqa: E402
from scripts.utils import (  # noqa: E402
    build_layer_collection,
    build_measurement_collection,
    build_reservoirs,
    generate_dataset,
)

log = logging.getLogger(__name__)

# ── YAML / JSON loader (supports both extensions) ──────────────────────────────


def _load_config(path: str | Path) -> dict:
    """Load a ``.yaml``/``.yml`` config with PyYAML, or any other file as JSON."""
    path = Path(path)
    if path.suffix in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as e:
            raise ImportError(
                "PyYAML is required to load .yaml configs: pip install pyyaml",
            ) from e
        return yaml.safe_load(path.read_text())
    return json.loads(path.read_text())


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base (override wins on conflicts)."""
    result = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


_REQUIRED_SECTIONS = (
    "dataset",
    "hyperparameters",
    "layer_pulses",
    "measurement_collection",
    "reservoirs",
)


def check_run_config(cfg: dict) -> None:
    """Reject sweep specs, incomplete configs and an empty training window.

    Args:
        cfg: The run config. Missing ``train_length``/``prune_length`` fall back to the
            ``Hyperparameters`` defaults.

    Raises:
        ValueError: `cfg` is a sweep spec (has `base_config` or `grid`), lacks a
            required section, or has `prune_length >= train_length`, which leaves the
            ridge regression no samples (it then runs, silently fitting nothing).
    """
    if "base_config" in cfg or "grid" in cfg:
        raise ValueError(
            "This is a sweep spec (it has `base_config`/`grid`), not a run config. Expand "
            "it with `scripts/gen_sweep.py --spec <spec> --output <dir>` and pass one of "
            "the generated job_XXXX.json files to --config.",
        )
    missing = [name for name in _REQUIRED_SECTIONS if name not in cfg]
    if missing:
        raise ValueError(f"Run config lacks the section(s) {missing}.")
    hp_cfg = cfg["hyperparameters"]
    train = hp_cfg.get("train_length", Hyperparameters.model_fields["train_length"].default)
    prune = hp_cfg.get("prune_length", Hyperparameters.model_fields["prune_length"].default)
    if prune >= train:
        raise ValueError(
            f"prune_length={prune} >= train_length={train}: no training samples remain "
            "after the warm-up. Set hyperparameters.prune_length below train_length.",
        )


# ── Cloud / QPU ───────────────────────────────────────────────────────────────

# Device names accepted by hqcrc.execution.cloud.create_device, and their cloud IDs.
_CLOUD_DEVICES = {"fresnel": "FRESNEL", "fresnel_can": "FRESNEL_CAN1"}
_CREDENTIAL_VARS = ("PROJECT_ID", "USERNAME", "PASSWORD")


def resolve_cloud_settings(hp_cfg: dict) -> None:
    """Validate the cloud keys of the `hyperparameters` block and fill in `emulator`.

    The cloud backend routes on `emulator` alone: `emulator: false` submits to the QPU
    whatever `qpu` says. So `qpu: true` defaults `emulator` to false, and a cloud run
    with `emulator: false` must also set `qpu: true`, which keeps QPU use explicit.

    For cloud runs, `.env` is loaded (variables already set in the environment win) and
    the credentials `PROJECT_ID`, `USERNAME` and `PASSWORD` must be set. A `USERNAME`
    without an `@` triggers a warning, since a shell variable may be shadowing `.env`.

    Args:
        hp_cfg: The `hyperparameters` block of the run config. Modified in place:
            `emulator` is set to false when `qpu` is true and `emulator` is absent.

    Raises:
        ValueError: `qpu: true` without `backend: cloud`; `emulator: false` without
            `qpu: true`; a cloud run without a `fresnel`/`fresnel_can` device; or
            missing Pasqal Cloud credentials.
    """
    backend = hp_cfg.get("backend", "qutip")
    qpu = bool(hp_cfg.get("qpu", False))
    if backend != "cloud":
        if qpu:
            raise ValueError(
                f"qpu: true needs backend: cloud, but backend is '{backend}', which runs "
                "locally. Set backend: cloud to run on the QPU.",
            )
        return

    if qpu:
        hp_cfg.setdefault("emulator", False)
    elif not hp_cfg.get("emulator", True):
        raise ValueError(
            "backend: cloud with emulator: false submits to the QPU. Set qpu: true to run "
            "on hardware, or emulator: true to run on the EMU_MPS cloud emulator.",
        )

    device = hp_cfg.get("device")
    if not isinstance(device, str) or device.casefold() not in _CLOUD_DEVICES:
        raise ValueError(
            f"backend: cloud needs device: one of {sorted(_CLOUD_DEVICES)} (the Pasqal "
            f"Cloud login happens when that device's specs are fetched), got {device!r}.",
        )

    # hqcrc no longer loads .env at import time. Variables already set in the
    # environment win over .env.
    load_dotenv()
    missing = [name for name in _CREDENTIAL_VARS if not os.getenv(name)]
    if missing:
        raise ValueError(
            f"backend: cloud needs Pasqal Cloud credentials, but {missing} are not set. "
            "Copy .env.example to .env at the repo root and fill it in.",
        )
    if "@" not in os.environ["USERNAME"]:
        warnings.warn(
            "USERNAME has no '@', so it may not be your Pasqal Cloud login: a USERNAME "
            "variable already set in the shell wins over the one in .env. Run "
            "`unset USERNAME` (or export the login) before running.",
            stacklevel=2,
        )


def resolve_checkpoint_dir(
    cfg: dict,
    cli_value: str | None,
    run_dir: Path,
    backend: str,
) -> Path | None:
    """Return the checkpoint directory: CLI flag, then config, then a cloud default.

    Cloud runs default to ``run_dir / "checkpoint"``, so re-running the same command
    resumes instead of resubmitting every job. `checkpoint_dir: null` in the config
    turns checkpointing off; local runs have none unless one is given.

    Args:
        cfg: The run config; its top-level `checkpoint_dir` key is read.
        cli_value: Value of `--checkpoint-dir`, or ``None``.
        run_dir: The run's output directory.
        backend: The `backend` hyperparameter.

    Returns:
        The checkpoint directory, or ``None`` for no checkpointing.
    """
    if cli_value:
        return Path(cli_value)
    if "checkpoint_dir" in cfg:
        return Path(cfg["checkpoint_dir"]) if cfg["checkpoint_dir"] else None
    return run_dir / "checkpoint" if backend == "cloud" else None


def cloud_job_plan(hp: Hyperparameters, n_groups: int, n_data_steps: int) -> dict:
    """Count the cloud jobs and shots a fresh run submits (a resumed run submits fewer).

    Fit submits one job per training step. Prediction submits one job per step and
    group; while the forecast stays valid over the whole window (VPT saturates), it
    keeps going, up to `train_length` steps and the end of the data
    (`tasks/timeseries.py:predict_loop`).

    Args:
        hp: The run's hyperparameters (``device`` must be a cloud device name when
            ``emulator`` is false).
        n_groups: Number of measurement split groups.
        n_data_steps: Number of time steps in the data.

    Returns:
        Dict with ``target``, ``shots_per_job``, ``fit_jobs``, ``fit_batches``,
        ``predict_jobs_min``, ``predict_jobs_max`` and ``total_shots_max``.
    """
    pred_max = max(hp.test_length, min(hp.train_length, n_data_steps - hp.train_length - 1))
    target = "EMU_MPS emulator" if hp.emulator else f"QPU {_CLOUD_DEVICES[hp.device]}"
    return {
        "target": target,
        "shots_per_job": hp.shots,
        "fit_jobs": hp.train_length,
        "fit_batches": math.ceil(hp.train_length / hp.batch_size),
        "predict_jobs_min": hp.test_length * n_groups,
        "predict_jobs_max": pred_max * n_groups,
        "total_shots_max": (hp.train_length + pred_max * n_groups) * hp.shots,
    }


def preflight_cloud(hqcrc: HQCRC) -> None:
    """Check locally what the fit would submit, without contacting the cloud.

    Serialises the sequence as it is sent, then builds it for every training step,
    which checks each step's pulse parameters against the device's channel limits.
    Prediction inputs depend on the forecast, so they cannot be checked in advance.

    Args:
        hqcrc: A model with a circuit (not classical-only).
    """
    circuit = hqcrc.circuit
    circuit.sequence.to_abstract_repr()
    for t in range(hqcrc.hyperparameters.train_length):
        circuit.sequence.build(**circuit.create_memory_map(data=hqcrc.data[:, t : t + 1]))


def compare_variables(submitted: dict | None, expected: dict) -> list[str]:
    """Return how a job's submitted variables differ from the expected memory map.

    Args:
        submitted: The job's ``variables`` as returned by the cloud, or ``None``.
        expected: The memory map of the step, from ``create_memory_map``.

    Returns:
        One message per difference: missing variables, a different set of names, or
        each variable whose values differ (``rtol=1e-9``, ``atol=1e-12``). Empty when
        they match.
    """
    if submitted is None:
        return ["the cloud returned no variables"]
    if set(submitted) != set(expected):
        return [f"variables {sorted(submitted)}, expected {sorted(expected)}"]
    return [
        f"{name} differs"
        for name in sorted(expected)
        if not np.allclose(
            np.ravel(np.asarray(submitted[name], dtype=float)),
            np.ravel(np.asarray(expected[name], dtype=float)),
            rtol=1e-9,
            atol=1e-12,
        )
    ]


def verify_job_variables(hqcrc: HQCRC, checkpoint_dir: Path) -> None:
    """Check each recorded training job against the memory map of its step.

    A match means the job was driven by this config's input at that step, so its
    outcome belongs to that step. Reads the jobs from Pasqal Cloud; submits nothing.

    Args:
        hqcrc: The model built from the config, with its circuit and cloud SDK.
        checkpoint_dir: Checkpoint directory whose ``fit`` stage records the jobs.

    Raises:
        ValueError: If there are no recorded jobs, or any job's variables differ.
    """
    _, refs, _ = read_stage(checkpoint_dir, "fit")
    if not refs:
        raise ValueError(f"--verify-jobs: no recorded training jobs in {checkpoint_dir}/fit.")
    jobs = fetch_jobs(hqcrc.circuit.sdk, sorted({batch_id for batch_id, _ in refs.values()}))
    problems = []
    for t, (batch_id, index) in sorted(refs.items()):
        expected = hqcrc.circuit.create_memory_map(data=hqcrc.data[:, t : t + 1])
        submitted = getattr(jobs[batch_id][index], "variables", None)
        differences = compare_variables(submitted, expected)
        if differences:
            problems.append(f"step {t}: {', '.join(differences)}")
    if problems:
        raise ValueError(
            f"{len(problems)} recorded training job(s) do not match this config: "
            + "; ".join(problems[:10]),
        )
    log.info(
        "Verified: all %d recorded training jobs carry this config's pulse parameters "
        "for their step.",
        len(refs),
    )


# ── CLI ───────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    """Parse the command-line arguments."""
    p = argparse.ArgumentParser(
        description="Run a single HQCRC experiment (fit + predict) and save results.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--config", required=True, help="Path to job config (JSON or YAML).")
    p.add_argument(
        "--override",
        default=None,
        metavar="JSON",
        help="Inline JSON dict deep-merged on top of config (for quick testing).",
    )
    p.add_argument("--output-dir", default=None, help="Override output directory.")
    p.add_argument("--dry-run", action="store_true", help="Build HQCRC but skip fit/predict.")
    p.add_argument("--no-plots", action="store_true", help="Skip timeseries plot.")
    p.add_argument("--no-arrays", action="store_true", help="Skip .npy array saving.")
    p.add_argument(
        "--no-outcome",
        action="store_true",
        help="Skip outcome_fit.pkl (raw circuit output; can be very large).",
    )
    p.add_argument(
        "--save-M-arr",
        action="store_true",
        help="Also save M_arr_fit.npy (can be large for long train_length).",
    )
    p.add_argument(
        "--confirm-qpu",
        action="store_true",
        help="Submit to the QPU. Without it, a run with qpu: true stops after printing "
        "its job plan and submits nothing.",
    )
    p.add_argument(
        "--checkpoint-dir",
        default=None,
        help="Checkpoint directory; overrides the config's `checkpoint_dir`. Cloud runs "
        "default to <output_dir>/checkpoint. Re-run the same command to resume.",
    )
    p.add_argument(
        "--verify-jobs",
        action="store_true",
        help="With --dry-run: read the recorded training jobs from Pasqal Cloud and check "
        "that each was submitted with the pulse parameters this config gives its step.",
    )
    p.add_argument("--verbose", action="store_true", help="Set log level to DEBUG.")
    p.add_argument(
        "--norm",
        default=None,
        choices=["fro", "abs", "l2"],
        help="Data normalization: 'fro' = Frobenius norm, 'abs' = max absolute value, "
        "'l2' = max per-time-step L2 norm (normalize_l2). "
        "Computed on training window; full series is divided by the result. "
        "Overrides the config's `normalization` field; if neither is set, defaults to "
        "'l2' for doublescroll and 'fro' otherwise.",
    )
    p.add_argument(
        "--s",
        dest="scale",
        type=float,
        default=None,
        help="Normalization scaling factor s in [0, 1]: data is multiplied by s after "
        "being divided by the normalization constant. Overrides the config's `s` field; "
        "defaults to 1.0 if neither is set.",
    )
    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    """Run the command line: load the config, build the model, fit, predict and save.

    The data are normalized on the training window (``--norm``/``normalization``,
    default ``l2`` for doublescroll and ``fro`` otherwise) and scaled by ``s``. With
    ``--dry-run`` the model is built (and, on the cloud, the training sequences are
    checked locally) but nothing is fitted. A QPU run without ``--confirm-qpu`` exits
    after printing its job plan.

    Raises:
        ValueError: If the config is invalid, ``s`` is outside ``[0, 1]``, a checkpoint
            would be refused, or ``--verify-jobs`` is misused or fails.
    """
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    # ── Config ────────────────────────────────────────────────────────────────
    cfg = _load_config(args.config)
    if args.override:
        cfg = _deep_merge(cfg, json.loads(args.override))

    check_run_config(cfg)
    hp_cfg = cfg["hyperparameters"]
    resolve_cloud_settings(hp_cfg)

    # ── What to save ──────────────────────────────────────────────────────────
    # Defaults come from the config's optional `saving:` block (so sweeps can
    # set them per-job); the CLI flags below can only turn things off/on further.
    save_cfg = cfg.get("saving") or {}
    save_arrays = bool(save_cfg.get("arrays", True))
    save_plots = bool(save_cfg.get("plots", True))
    save_M_arr = bool(save_cfg.get("M_arr", False))
    save_outcome_fit = bool(save_cfg.get("outcome_fit", True))
    if args.no_arrays:
        save_arrays = False
    if args.no_plots:
        save_plots = False
    if args.no_outcome:
        save_outcome_fit = False
    if args.save_M_arr:
        save_M_arr = True

    run_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path(cfg.get("output_dir", f"results/{cfg.get('dataset', {}).get('name', 'run')}"))
    )

    # ── Dataset ───────────────────────────────────────────────────────────────
    dataset_cfg = dict(cfg["dataset"])
    if not dataset_cfg.get("total_steps"):
        # Auto-compute if not set (direct base-config invocation)
        dataset_cfg["total_steps"] = hp_cfg.get("train_length", 1530) * 2 + 10

    # Record the resolved dataset config (incl. the auto-computed total_steps)
    # so params.json describes exactly what was integrated.
    cfg["dataset"] = dataset_cfg
    data = generate_dataset(dataset_cfg)
    log.info("Dataset: name=%s shape=%s", dataset_cfg["name"], data.shape)

    train_length = hp_cfg.get("train_length", 1530)
    default_norm = "l2" if dataset_cfg["name"] == "doublescroll" else "fro"
    norm = args.norm or cfg.get("normalization", default_norm)
    s = float(args.scale if args.scale is not None else cfg.get("s", 1.0))
    if not 0.0 <= s <= 1.0:
        raise ValueError(f"Normalization scaling factor s must lie in [0, 1], got {s}.")
    if norm == "l2":
        N = np.max(np.linalg.norm(data[:, :train_length], axis=0))
        data = normalize_l2(data, s, t_train=train_length)
    else:
        if norm == "fro":
            N = np.linalg.norm(data[:, :train_length])
        else:
            N = np.max(np.abs(data[:, :train_length]))
        data = s * data / N
    log.info("Normalization: style=%s N=%.6f s=%.4f", norm, N, s)

    # ── HQCRC construction ────────────────────────────────────────────────────
    n_qubits = hp_cfg["n_qubits"]
    # The dataset's integration step is the physical time unit for VPT and for
    # the plot's x-axis. Propagate it into Hyperparameters.dt unless the
    # hyperparameters block sets it explicitly.
    if "dt" not in hp_cfg and "dt" in dataset_cfg:
        hp_cfg["dt"] = float(dataset_cfg["dt"])
    # grid_rows = hp_cfg.get("grid_rows", 1)
    # grid_cols = hp_cfg.get("grid_cols", n_qubits)
    # reg, _ = make_register(grid_rows, grid_cols, seed=hp_cfg.get("seed"))
    # Optional `centers` replicates the n_qubits cluster at each center; replicas
    # defaults to len(centers). Without centers, the layout is taken as already
    # replicated: its first replicas * n_qubits atoms form the register.
    centers = hp_cfg.get("centers")
    if centers is not None:
        hp_cfg.setdefault("replicas", len(centers))
    reg = get_layout(
        hp_cfg.get("layout", "grid4x5"),
        n_qubits if centers is not None else n_qubits * hp_cfg.get("replicas", 1),
        centers=centers,
        min_distance=hp_cfg.get("min_distance"),
    )
    # Exclude fields managed by the script (path, reg, save, register construction)
    _HP_MANAGED = {"path", "reg", "save", "layout", "centers", "min_distance"}
    # The Hyperparameters.path validator creates the folder it is given. A dry run
    # must not create run_dir, so it builds against a temporary folder instead
    # (the checkpoint fingerprint excludes path).
    dry_run_dir = (
        tempfile.TemporaryDirectory(prefix="hqcrc_dry_run_")
        if args.dry_run and not run_dir.exists()
        else None
    )
    hp = Hyperparameters(
        reg=reg,
        path=dry_run_dir.name if dry_run_dir is not None else str(run_dir),
        save=False,
        **{k: v for k, v in hp_cfg.items() if k not in _HP_MANAGED},
    )

    # Data dimensionality drives the pulse projection matrices unless overridden.
    layer_pulses = build_layer_collection({"input_dim": data.shape[0], **cfg["layer_pulses"]})
    measurement_collection = build_measurement_collection(
        {"seed": hp.seed, **cfg["measurement_collection"], "n_qubits": n_qubits},
    )
    reservoirs = build_reservoirs(cfg["reservoirs"])

    # Optional `noise:` block — a dict of pulser NoiseModel parameters, coerced
    # to hqcrc.config.noise.Noise by HQCRC's validator. Absent/empty → noiseless.
    noise_cfg = cfg.get("noise") or None

    # The cloud backend submits to the QPU whenever emulator is false.
    on_qpu = hp.backend == "cloud" and not hp.emulator
    will_run = not args.dry_run and (args.confirm_qpu or not on_qpu)
    checkpoint_dir = resolve_checkpoint_dir(cfg, args.checkpoint_dir, run_dir, hp.backend)
    cfg["checkpoint_dir"] = str(checkpoint_dir) if checkpoint_dir else None

    if args.verify_jobs and will_run:
        raise ValueError("--verify-jobs only reads: use it with --dry-run.")
    existing = checkpoint_dir is not None and (checkpoint_dir / RunCheckpoint.MANIFEST).exists()

    # Without submitting, the checkpoint is left unwritten: its manifest would refuse a
    # later real run of an edited config. An existing one is still checked: HQCRC
    # compares its fingerprint against a temporary copy of the manifest.
    probe = tempfile.TemporaryDirectory() if existing and not will_run else None
    if probe is not None:
        shutil.copy(checkpoint_dir / RunCheckpoint.MANIFEST, probe.name)
    hqcrc_checkpoint_dir = checkpoint_dir if will_run else (probe.name if probe else None)
    try:
        with warnings.catch_warnings():
            if not will_run:
                warnings.filterwarnings(
                    "ignore",
                    message="backend='cloud' without checkpoint_dir",
                )
            hqcrc = HQCRC(
                hyperparameters=hp,
                layer_pulses=layer_pulses,
                measurement_collection=measurement_collection,
                reservoirs=reservoirs,
                data=data,
                noise=noise_cfg,
                checkpoint_dir=hqcrc_checkpoint_dir,
            )
    except ValueError as exc:
        if probe is not None and "different configuration" in str(exc):
            raise ValueError(
                f"Resuming {checkpoint_dir} would be refused: this config or data differs "
                "from the run that wrote it.",
            ) from exc
        raise
    finally:
        if probe is not None:
            probe.cleanup()
    if probe is not None:
        hqcrc.checkpoint = None
        log.info(
            "Checkpoint %s matches this config and data: resuming it will be accepted.",
            checkpoint_dir,
        )
    if noise_cfg:
        log.info(
            "Noise: types=%s n_trajectories=%s",
            hqcrc.noise.noise_types,
            hqcrc.noise.n_trajectories,
        )
    log.info(
        "HQCRC ready: n_qubits=%d replicas=%d register_atoms=%d meas_size=%d dim_states=%d",
        n_qubits,
        hp.replicas,
        len(hp.reg.qubits),
        hqcrc.meas_size,
        hqcrc.dim_states,
    )

    if hp.backend == "cloud" and not hqcrc.classical_only:
        split = hqcrc.measurement_collection.split
        n_groups = 1 if split == "all" else len(hqcrc.measurement_collection.groups)
        plan = cloud_job_plan(hp, n_groups, data.shape[1])
        log.info(
            "Cloud job plan: target=%s shots/job=%d | fit: %d jobs in %d batch(es) | "
            "predict: %d jobs, up to %d if VPT saturates | at most %d shots in total.",
            plan["target"],
            plan["shots_per_job"],
            plan["fit_jobs"],
            plan["fit_batches"],
            plan["predict_jobs_min"],
            plan["predict_jobs_max"],
            plan["total_shots_max"],
        )
        log.info(
            "Checkpoint: %s | batch log: %s",
            checkpoint_dir or "none (cannot resume)",
            run_dir / BATCH_LOG_NAME,
        )
        if existing:
            for stage in sorted(d.name for d in checkpoint_dir.iterdir() if d.is_dir()):
                log.info(
                    "Checkpoint stage %s: %d saved steps, %d recorded jobs.",
                    stage,
                    len(list((checkpoint_dir / stage).glob("step_*.pkl"))),
                    len(list((checkpoint_dir / stage).glob("job_*.json"))),
                )
        if not will_run:
            preflight_cloud(hqcrc)
            log.info("Preflight OK: all %d training sequences build.", hp.train_length)
        if args.verify_jobs:
            if not existing:
                raise ValueError(f"--verify-jobs: no checkpoint at {checkpoint_dir}.")
            verify_job_variables(hqcrc, checkpoint_dir)

    if args.dry_run:
        if dry_run_dir is not None:
            dry_run_dir.cleanup()
        log.info("Dry-run complete — skipping fit/predict.")
        return
    if not will_run:
        sys.exit("qpu: true — nothing submitted. Re-run with --confirm-qpu to submit.")

    # ── Fit + Predict ─────────────────────────────────────────────────────────
    predictions, _ = hqcrc.run()

    # ── Ground truth and plot data ────────────────────────────────────────────
    train_len = hp.train_length
    # predict() resets hyperparameters.test_length back to its pre-call value
    # once all split groups finish (so one group's VPT-extended window can't
    # leak into the next group's starting point) -- so hp.test_length no
    # longer reflects VPT-based extension. predictions.shape[1] is the actual,
    # already-correct (and already cross-group-truncated) predicted length.
    test_len = predictions.shape[1]

    # predictions correspond to time steps [train_len+1 .. train_len+test_len]
    test_gt = data[:, train_len + 1 : train_len + 1 + test_len]
    # plot_data covers the full [0 .. train_len+test_len) window
    plot_data = data[:, : train_len + test_len]

    if test_gt.shape[1] < test_len:
        log.warning(
            "test_gt shorter than test_length (%d < %d) — dataset may need more steps.",
            test_gt.shape[1],
            test_len,
        )
        predictions = predictions[:, : test_gt.shape[1]]

    # ── Save ─────────────────────────────────────────────────────────────────
    metrics = save_run(
        hqcrc=hqcrc,
        predictions=predictions,
        test_ground_truth=test_gt,
        plot_data=plot_data,
        run_dir=run_dir,
        params={**cfg, "normalization": norm, "normalization_constant": float(N), "s": s},
        save_arrays=save_arrays,
        save_plots=save_plots,
        save_M_arr=save_M_arr,
        save_outcome_fit=save_outcome_fit,
    )

    print(
        f"vpt={metrics['vpt']:.4f}  "
        f"mse={metrics['mse']:.6f}  "
        f"fitting_time={metrics.get('fitting_time') or 0:.2f}s",
    )


if __name__ == "__main__":
    main()
