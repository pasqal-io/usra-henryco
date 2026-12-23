#!/usr/bin/env python
r"""Expand a sweep spec YAML into per-job JSON configs and a ``manifest.json``.

Usage, from the repository root::

    # Write every job config and the manifest:
    poetry run python scripts/gen_sweep.py \
        --spec scripts/configs/example_sweep_4Q.yaml \
        --output scripts/generated/example/

    # Dry run: print the manifest totals without writing any files:
    poetry run python scripts/gen_sweep.py \
        --spec scripts/configs/example_sweep_4Q.yaml \
        --output scripts/generated/example/ \
        --dry-run

Output structure::

    scripts/generated/example/
        manifest.json          # full job index (job_id → ic/combo/seed/path)
        job_0000.json          # merged config for job (array index) 0
        job_0001.json
        ...

The generated ``job_*.json`` files are passed directly to ``run_hqcrc.py --config``.
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


# ── YAML loader ───────────────────────────────────────────────────────────────


def _load_yaml(path: Path) -> dict:
    """Load a YAML file with PyYAML's ``safe_load``."""
    try:
        import yaml
    except ImportError as e:
        raise ImportError("PyYAML required: pip install pyyaml") from e
    return yaml.safe_load(path.read_text())


# ── Merge helpers ─────────────────────────────────────────────────────────────


def _set_dotted(d: dict, path: str, value: Any) -> None:
    """Set a value in a nested dict using a dotted key path.

    Example: _set_dotted(d, "hyperparameters.n_qubits", 8)
    """
    keys = path.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def _deep_merge(base: dict, overrides: dict) -> dict:
    """Recursively merge overrides into a deep copy of base."""
    result = copy.deepcopy(base)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


# ── Grid expansion ────────────────────────────────────────────────────────────


def expand_grid(grid: dict, paired: list[dict] | None = None) -> list[dict]:
    """Expand grid axes (cartesian) and paired axes (zipped) into parameter dicts.

    Each key in ``grid`` is an independent axis: its values are combined with every
    other axis (cartesian product). Each entry of ``paired`` is a group of keys whose
    value lists are stepped through together (``zip``), so a group of N-long lists
    contributes N combinations, not N**k.

    Example: ``paired = [{"hp.train_length": [1430, 1480], "hp.prune_length": [250, 200]}]``
    yields ``(1430, 250)`` and ``(1480, 200)`` only.

    Args:
        grid: Mapping from dotted key to its list of values; may be empty or ``None``.
        paired: Groups of dotted keys whose value lists are zipped.

    Returns:
        One dict ``{dotted key: value}`` per combination; ``[{}]`` when there are no
        axes.

    Raises:
        ValueError: If the lists in a paired group have different lengths.
    """
    axes: list[list[dict]] = [[{key: v} for v in values] for key, values in (grid or {}).items()]

    for group_idx, group in enumerate(paired or []):
        lengths = {k: len(v) for k, v in group.items()}
        if len(set(lengths.values())) != 1:
            raise ValueError(
                f"paired group {group_idx} has mismatched list lengths: {lengths}",
            )
        keys = list(group.keys())
        axes.append([dict(zip(keys, vals)) for vals in zip(*group.values())])

    if not axes:
        return [{}]

    combos: list[dict] = []
    for parts in itertools.product(*axes):
        merged: dict = {}
        for part in parts:
            merged.update(part)
        combos.append(merged)
    return combos


# ── Core sweep generation ─────────────────────────────────────────────────────


def _remove_previous_output(output_dir: Path) -> None:
    """Delete job_*.json and manifest.json left in output_dir by an earlier run."""
    stale_jobs = sorted(p for p in output_dir.glob("job_*.json") if p.is_file())
    manifest_path = output_dir / "manifest.json"
    had_manifest = manifest_path.is_file()
    if not stale_jobs and not had_manifest:
        return
    for path in stale_jobs:
        path.unlink()
    if had_manifest:
        manifest_path.unlink()
    log.warning(
        "Removed %d existing job_*.json file(s)%s from %s before writing the new sweep.",
        len(stale_jobs),
        " and manifest.json" if had_manifest else "",
        output_dir,
    )


def generate_sweep(
    spec: dict,
    base_cfg: dict,
    output_dir: Path,
    dry_run: bool = False,
) -> dict:
    """Expand a sweep spec into per-job JSON configs and return the manifest.

    Job indexing order: for ic in ICs: for combo in grid: for seed in seeds. Spec keys
    that are not sweep controls (``sweep_name``, ``base_config``, ``output_root``,
    ``initial_conditions``, ``seeds``, ``grid``, ``paired``, ``random_search``) are
    deep-merged into the base config first. Each job then gets its initial condition
    (when the spec sweeps them), its grid values, its seed,
    ``dataset.total_steps = 2 * train_length + 10`` when unset, and the output
    directory ``<output_root>/<sweep_name>/ic_XX/combo_XXXX/seed_<seed>``.

    Unless ``dry_run`` is set, existing ``job_*.json`` files and ``manifest.json`` in
    ``output_dir`` are removed first (with a warning), so regenerating a smaller sweep
    into the same folder leaves no stale jobs behind.

    Args:
        spec: Parsed sweep spec. ``seeds`` defaults to ``[1569]``.
        base_cfg: Parsed base config (template for all jobs).
        output_dir: Existing directory to write the ``job_*.json`` files to.
        dry_run: If True, skip writing (and removing) files.

    Returns:
        The manifest dict (also written to ``output_dir/manifest.json`` unless
        ``dry_run``).

    Raises:
        ValueError: If a paired group has lists of different lengths.
    """
    if not dry_run:
        _remove_previous_output(output_dir)

    sweep_name = spec["sweep_name"]
    output_root = Path(spec["output_root"]) / sweep_name
    # Initial conditions: only sweep them if the spec asks for it. Otherwise
    # fall through to whatever the base config declares -- a hard-coded default
    # here would silently override the dataset's intended (on-attractor) IC.
    ics: list[list[float]] | list[None] = spec.get("initial_conditions") or [None]
    seeds: list[int] = spec.get("seeds", [1569])

    # ── Apply static top-level overrides (e.g. `measurement_collection:`) ────
    # Any spec key that isn't sweep-control machinery is deep-merged into the
    # base config once, so it's reflected in every generated job_*.json.
    control_keys = {
        "sweep_name",
        "base_config",
        "output_root",
        "initial_conditions",
        "seeds",
        "grid",
        "paired",
        "random_search",
    }
    static_overrides = {k: v for k, v in spec.items() if k not in control_keys}
    base_cfg = _deep_merge(base_cfg, static_overrides)

    grid: dict = spec.get("grid", {})
    paired: list[dict] = spec.get("paired", []) or []
    combos = expand_grid(grid, paired)
    param_keys = list(grid.keys()) + [k for group in paired for k in group]

    jobs: list[dict] = []
    job_id = 0

    for ic_idx, ic in enumerate(ics):
        for combo_idx, combo in enumerate(combos):
            for seed in seeds:
                job_cfg = copy.deepcopy(base_cfg)

                # ── Apply initial conditions ──────────────────────────────────
                # ic is None when the spec does not sweep ICs -- leave the base
                # config's own initial_conditions untouched in that case.
                if ic is not None:
                    job_cfg.setdefault("dataset", {})["initial_conditions"] = ic

                # ── Apply grid overrides (dotted-path keys) ───────────────────
                for dotted_key, value in combo.items():
                    _set_dotted(job_cfg, dotted_key, value)

                # ── Apply seed ────────────────────────────────────────────────
                _set_dotted(job_cfg, "hyperparameters.seed", seed)

                # ── Compute total_steps if missing ────────────────────────────
                if not job_cfg.get("dataset", {}).get("total_steps"):
                    hp = job_cfg.get("hyperparameters", {})
                    job_cfg["dataset"]["total_steps"] = hp.get("train_length", 1530) * 2 + 10

                # ── Set per-job output directory ──────────────────────────────
                run_dir = (
                    output_root / f"ic_{ic_idx:02d}" / f"combo_{combo_idx:04d}" / f"seed_{seed}"
                )
                job_cfg["output_dir"] = str(run_dir)

                config_path = output_dir / f"job_{job_id:04d}.json"

                if not dry_run:
                    config_path.write_text(json.dumps(job_cfg, indent=2, default=str))

                jobs.append(
                    {
                        "job_id": job_id,
                        "ic_idx": ic_idx,
                        "combo_idx": combo_idx,
                        "seed": seed,
                        "config_path": str(config_path),
                        "output_dir": str(run_dir),
                        "params": {k: combo.get(k) for k in param_keys},
                    },
                )

                job_id += 1

    manifest = {
        "sweep_name": sweep_name,
        "n_jobs": job_id,
        "n_ics": len(ics),
        "n_combos": len(combos),
        "n_seeds": len(seeds),
        "parameters": param_keys,
        "created_at": datetime.now().isoformat(),
        "jobs": jobs,
    }

    if not dry_run:
        manifest_path = output_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, default=str))
        log.info(
            "Generated %d jobs → %s | manifest: %s",
            job_id,
            output_dir,
            manifest_path,
        )

    return manifest


# ── CLI ───────────────────────────────────────────────────────────────────────


def main() -> None:
    """Run the command line: expand ``--spec`` into ``--output`` and print a summary.

    The spec's ``base_config`` path is resolved relative to the spec's folder.
    """
    p = argparse.ArgumentParser(
        description="Generate per-job JSON configs from a sweep spec YAML.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--spec", required=True, help="Path to sweep spec YAML.")
    p.add_argument("--output", required=True, help="Output directory for job_*.json files.")
    p.add_argument("--dry-run", action="store_true", help="Print manifest totals without writing.")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    spec_path = Path(args.spec)
    spec = _load_yaml(spec_path)

    base_cfg_path = spec_path.parent / spec["base_config"]
    base_cfg = _load_yaml(base_cfg_path)

    output_dir = Path(args.output)
    if not args.dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

    manifest = generate_sweep(spec, base_cfg, output_dir, dry_run=args.dry_run)

    summary = {k: v for k, v in manifest.items() if k != "jobs"}
    print(json.dumps(summary, indent=2))

    if args.dry_run:
        print(f"\n[dry-run] Would create {manifest['n_jobs']} job config files.")
    else:
        print(f"\nWrote {manifest['n_jobs']} configs to {output_dir}/")


if __name__ == "__main__":
    main()
