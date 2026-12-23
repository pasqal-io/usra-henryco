"""Read saved runs and sweeps back from disk."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np


def load_run(run_dir: Path) -> dict:
    """Load params, metrics, arrays, and outcome_fit from a saved run directory.

    Args:
        run_dir: Directory written by ``hqcrc.flows.saving.save_run``.

    Returns:
        A dict with these keys. The first three are present only if the
        corresponding file or directory exists; ``"outcome_fit"`` is always
        present.

        - ``"params"``: full config dict from params.json.
        - ``"metrics"``: metrics dict from metrics.json.
        - ``"arrays"``: mapping from stem to ndarray for every .npy file under arrays/.
        - ``"outcome_fit"``: the raw quantum-circuit output dict (from
          outcome_fit.pkl), ready to pass to ``HQCRC.fit(outcome_dict=...)``;
          ``None`` if not saved.
    """
    run_dir = Path(run_dir)
    result: dict = {}

    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        result["metrics"] = json.loads(metrics_path.read_text())

    params_path = run_dir / "params.json"
    if params_path.exists():
        result["params"] = json.loads(params_path.read_text())

    arr_dir = run_dir / "arrays"
    if arr_dir.exists():
        result["arrays"] = {p.stem: np.load(p) for p in sorted(arr_dir.glob("*.npy"))}

    result["outcome_fit"] = load_outcome_dict(run_dir)

    return result


def load_outcome_dict(run_dir: Path) -> dict[str, Any] | None:
    """Load the saved outcome_fit.pkl from a run directory.

    The outcome dict maps step keys (e.g. ``"fit_0"``, ``"fit_1"``, …) to
    quantum circuit results (QuTiP Qobj or bitstring-count dicts).  It can be
    passed directly to ``HQCRC.fit(outcome_dict=...)`` to skip re-running the
    circuit.

    Args:
        run_dir: Root directory of the saved run (must contain ``arrays/outcome_fit.pkl``).

    Returns:
        The outcome dict, or ``None`` if the file does not exist.
    """
    pkl_path = Path(run_dir) / "arrays" / "outcome_fit.pkl"
    if not pkl_path.exists():
        return None
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


def collect_runs(sweep_dir: Path) -> list[dict]:
    """Walk ic_*/combo_*/seed_* subdirs and return a flat list of run records.

    Each record is a flat dict containing ic_idx, combo_idx, seed, run_dir,
    every entry of metrics.json, and every scalar of params.json, flattened to
    dotted keys and prefixed with ``"p."`` (e.g. ``"p.dataset.s"``). Skips run
    directories where metrics.json does not exist or cannot be parsed; an
    unreadable params.json contributes no ``"p."`` keys.

    Args:
        sweep_dir: Root directory of the sweep (containing the manifest.json
            and ic_XX/ subdirectories).

    Returns:
        List of dicts, one per completed run. Pass to pandas.DataFrame() for
        tabular analysis (pandas is not required here).
    """
    rows = []

    for metrics_path in sorted(sweep_dir.glob("ic_*/combo_*/seed_*/metrics.json")):
        run_dir = metrics_path.parent
        parts = list(run_dir.parts)

        ic_part = next((p for p in parts if p.startswith("ic_")), None)
        combo_part = next((p for p in parts if p.startswith("combo_")), None)
        seed_part = next((p for p in parts if p.startswith("seed_")), None)

        try:
            metrics = json.loads(metrics_path.read_text())
        except Exception:
            continue

        params: dict = {}
        params_path = run_dir / "params.json"
        if params_path.exists():
            try:
                raw = json.loads(params_path.read_text())
                params = _flatten(raw)
            except Exception:
                pass

        row = {
            "ic_idx": int(ic_part.split("_")[1]) if ic_part else None,
            "combo_idx": int(combo_part.split("_")[1]) if combo_part else None,
            "seed": int(seed_part.split("_")[1]) if seed_part else None,
            "run_dir": str(run_dir),
            **metrics,
            **{f"p.{k}": v for k, v in params.items()},
        }
        rows.append(row)

    return rows


def _flatten(d: dict, prefix: str = "") -> dict:
    """Recursively flatten a nested dict into dotted-key pairs (scalars only)."""
    flat: dict = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            flat.update(_flatten(v, key))
        elif isinstance(v, (int, float, str, bool)) or v is None:
            flat[key] = v
    return flat


def collect_arrays(
    sweep_dir: Path,
    name: str = "M_arr_fit",
    ic: int | None = None,
    data_set: str = "lorenz",
) -> dict[int, dict[int, dict[str, Any]]]:
    """Load one named .npy array and params.json from every run of a sweep, nested by combo then seed.

    Walks ``ic_*/combo_*/seed_*/arrays/<name>.npy`` and the sibling
    ``ic_*/combo_*/seed_*/params.json``, returning
    ``{combo_idx: {seed: {"M": array, "params": params_dict}}}``. The array
    is stored under ``"M"`` whatever ``name`` is. Runs missing the array file
    are skipped; runs missing params.json get ``"params": {}``.

    Args:
        sweep_dir: Sweep directory relative to ``../results/<data_set>``, which is
            itself resolved against the current working directory (e.g.
            ``8Q_..._ev``).
        name: Array stem to load (without ``.npy``).
        ic: If given, restrict to that initial-condition index; otherwise all
            ic_* directories are merged (later ICs overwrite earlier ones on
            identical combo/seed pairs).
        data_set: Name of the results sub-directory, e.g. ``"lorenz"``.

    Returns:
        Nested dict ``{combo_idx: {seed: {"M": ndarray, "params": dict}}}``,
        combos and seeds sorted.
    """
    result_dir = Path(f"../results/{data_set}")
    sweep_dir = result_dir / Path(sweep_dir)
    ic_glob = "ic_*" if ic is None else f"ic_{ic:02d}"
    out: dict[int, dict[int, dict[str, Any]]] = {}
    pattern = f"{ic_glob}/combo_*/seed_*/arrays/{name}.npy"
    for path in sorted(sweep_dir.glob(pattern)):
        seed_dir = path.parent.parent
        combo_idx = int(seed_dir.parent.name.split("_")[1])
        seed = int(seed_dir.name.split("_")[1])

        params: dict = {}
        params_path = seed_dir / "params.json"
        if params_path.exists():
            params = json.loads(params_path.read_text())

        out.setdefault(combo_idx, {})[seed] = {"M": np.load(path), "params": params}

    return {c: dict(sorted(out[c].items())) for c in sorted(out)}


def aggregate_arrays(
    nested: dict[int, dict[int, dict[str, Any]]],
    by: str = "all",
    flatten: bool = True,
) -> dict[Any, np.ndarray] | np.ndarray:
    """Pool arrays from :func:`collect_arrays` for histogramming.

    Args:
        nested: ``{combo_idx: {seed: {"M": array, "params": dict}}}`` as
            returned by ``collect_arrays``.
        by: ``"combo"`` → one entry per combo (pooled over seeds);
            ``"seed"`` → one entry per seed (pooled over combos);
            ``"s"`` → one entry per ``params["s"]`` value;
            ``"n_layers"`` → one entry per ``params["layer_pulses"]["n_layers"]`` value;
            ``"all"`` (default) → a single pooled array.
        flatten: If True (default) each group is returned as a flat 1-D array of
            values, ready for ``plt.hist``.  If False, the group's arrays are
            stacked along a new leading axis instead (requires equal shapes).

    Returns:
        For ``by="all"``: a single ndarray.  Otherwise a dict keyed by
        combo index, seed, ``s``, or ``n_layers``, with the same value type.
    """

    def _pool(arrays: list[np.ndarray]) -> np.ndarray:
        if flatten:
            return np.concatenate([a.ravel() for a in arrays])
        return np.stack(arrays)

    def _group_by(key_fn) -> dict[Any, np.ndarray]:
        groups: dict[Any, list[np.ndarray]] = {}
        for seeds in nested.values():
            for entry in seeds.values():
                groups.setdefault(key_fn(entry), []).append(entry["M"])
        return {k: _pool(groups[k]) for k in sorted(groups)}

    if by == "all":
        return _pool([entry["M"] for seeds in nested.values() for entry in seeds.values()])

    if by == "combo":
        return {c: _pool([entry["M"] for entry in seeds.values()]) for c, seeds in nested.items()}

    if by == "seed":
        by_seed: dict[int, list[np.ndarray]] = {}
        for seeds in nested.values():
            for seed, entry in seeds.items():
                by_seed.setdefault(seed, []).append(entry["M"])
        return {s: _pool(by_seed[s]) for s in sorted(by_seed)}

    if by == "s":
        return _group_by(lambda entry: entry["params"]["s"])

    if by == "n_layers":
        return _group_by(lambda entry: entry["params"]["layer_pulses"]["n_layers"])

    raise ValueError(f"by must be one of 'combo', 'seed', 's', 'n_layers', 'all'; got {by!r}")
