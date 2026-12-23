#!/usr/bin/env python
r"""Aggregate a finished sweep: collect the run metrics, write summary.csv and plots.

Usage, from the repository root::

    poetry run python scripts/aggregate.py \
        --sweep-dir /scratch/results/lorenz_sweep/lorenz_leak_reg_nqubits

    # Also plot the top-3 prediction time series:
    poetry run python scripts/aggregate.py \
        --sweep-dir /scratch/results/... \
        --plot-best-k 3

Requires pandas, which is not a runtime dependency of ``hqcrc``: install the
``analysis`` extra. Matplotlib is a runtime dependency.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

from hqcrc.flows.loading import collect_runs  # noqa: E402

log = logging.getLogger(__name__)


# ── Pandas import (optional but required for most features) ───────────────────


def _require_pandas():
    """Import and return pandas, with a clear error when it is missing."""
    try:
        import pandas as pd

        return pd
    except ImportError as e:
        raise ImportError(
            "pandas is required for aggregation: pip install pandas",
        ) from e


# ── CLI ───────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    """Parse the command-line arguments."""
    p = argparse.ArgumentParser(
        description="Aggregate HQCRC sweep results into summary.csv and plots.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--sweep-dir",
        required=True,
        help="Root sweep directory (contains ic_*/ subdirs and manifest.json).",
    )
    p.add_argument(
        "--output-plots",
        default=None,
        help="Directory for summary plots (default: sweep-dir/summary_plots/).",
    )
    p.add_argument(
        "--min-jobs",
        type=int,
        default=1,
        help="Minimum number of completed runs required before aggregating.",
    )
    p.add_argument(
        "--plot-best-k",
        type=int,
        default=0,
        metavar="K",
        help="Also load and plot prediction arrays for top-K runs by VPT.",
    )
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    """Run the command line: aggregate ``--sweep-dir`` and write the summary and plots.

    Collects every completed run with :func:`hqcrc.flows.loading.collect_runs`, strips
    the ``p.`` prefix from the parameter columns, writes ``summary.csv`` into the sweep
    folder, prints the ten best parameter combinations by mean VPT and writes the
    plots to ``--output-plots`` (default ``<sweep-dir>/summary_plots``). Exits with
    status 1 when fewer than ``--min-jobs`` runs are found.
    """
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    pd = _require_pandas()

    sweep_dir = Path(args.sweep_dir)
    plots_dir = Path(args.output_plots) if args.output_plots else sweep_dir / "summary_plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # ── Collect runs ──────────────────────────────────────────────────────────
    rows = collect_runs(sweep_dir)
    if len(rows) < args.min_jobs:
        log.error(
            "Only %d completed runs found (--min-jobs=%d). Aborting.",
            len(rows),
            args.min_jobs,
        )
        sys.exit(1)

    df = pd.DataFrame(rows)
    log.info("Collected %d runs.", len(df))

    # ── Normalise column names: strip 'p.' prefix from param keys ─────────────
    df.columns = [c[2:] if c.startswith("p.") else c for c in df.columns]

    # ── Summary CSV ───────────────────────────────────────────────────────────
    csv_path = sweep_dir / "summary.csv"
    df.to_csv(csv_path, index=False)
    log.info("Wrote %s", csv_path)

    # ── Top-10 combos by mean VPT ─────────────────────────────────────────────
    sweep_cols = _sweep_param_cols(df)
    if "vpt" in df.columns and sweep_cols:
        mean_vpt = df.groupby(sweep_cols, dropna=False)["vpt"].mean().sort_values(ascending=False)
        print("\nTop-10 parameter combos by mean VPT (averaged over seeds & ICs):")
        print(mean_vpt.head(10).to_string())
        print()

    # ── Plots ─────────────────────────────────────────────────────────────────
    if "vpt" in df.columns:
        _plot_vpt_per_axis(df, sweep_cols, plots_dir)
        _plot_vpt_heatmap(df, sweep_cols, plots_dir)
        _plot_seed_variance(df, sweep_cols, plots_dir)

    if "fitting_time" in df.columns:
        _plot_fitting_time_hist(df, plots_dir)

    if args.plot_best_k > 0 and "run_dir" in df.columns and "vpt" in df.columns:
        _plot_best_k_predictions(df, args.plot_best_k, plots_dir)

    print(f"Summary plots saved to {plots_dir}")


# ── Plot helpers ──────────────────────────────────────────────────────────────


# Config columns that can be sweep axes: the normalisation scale `s` and the
# dotted paths under these sections of params.json.
_AXIS_COLUMNS = ("s",)
_AXIS_PREFIXES = ("hyperparameters.", "layer_pulses.", "measurement_collection.", "reservoirs.")
# Every job sets its own seed; grouping by it would make each "mean over seeds" a
# single run.
_NOT_AXES = ("hyperparameters.seed",)


def _sweep_param_cols(df) -> list[str]:
    """Return the swept parameter columns: config columns that vary across runs.

    Candidates are ``s`` and every ``hyperparameters.*``, ``layer_pulses.*``,
    ``measurement_collection.*`` and ``reservoirs.*`` column, except the seed.
    Of those, only columns with more than one distinct value are returned, so
    grouping by them averages over seeds and ICs.
    """
    candidates = [
        c
        for c in df.columns
        if (c in _AXIS_COLUMNS or c.startswith(_AXIS_PREFIXES)) and c not in _NOT_AXES
    ]
    return [c for c in candidates if df[c].nunique(dropna=False) > 1]


def _plot_vpt_per_axis(df, sweep_cols: list[str], plots_dir: Path) -> None:
    """Plot mean ± std VPT against each swept column (``vpt_vs_<col>.png``)."""
    for col in sweep_cols:
        if col not in df.columns:
            continue
        try:
            grouped = df.groupby(col)["vpt"]
            means = grouped.mean()
            stds = grouped.std().fillna(0)
        except Exception:
            continue

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.errorbar(
            range(len(means)),
            means.values,
            yerr=stds.values,
            marker="o",
            capsize=5,
            linewidth=1.5,
        )
        ax.set_xticks(range(len(means)))
        ax.set_xticklabels([f"{v}" for v in means.index], rotation=30)
        ax.set_xlabel(col)
        ax.set_ylabel("VPT (mean ± std over seeds & ICs)")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        safe = col.replace(".", "_")
        fig.savefig(plots_dir / f"vpt_vs_{safe}.png", dpi=100)
        plt.close(fig)
        log.debug("Plot: vpt_vs_%s.png", safe)


def _plot_vpt_heatmap(df, sweep_cols: list[str], plots_dir: Path) -> None:
    """Plot the mean VPT over the first two swept columns (``vpt_heatmap.png``)."""
    if len(sweep_cols) < 2 or "vpt" not in df.columns:
        return
    x_col, y_col = sweep_cols[0], sweep_cols[1]
    try:
        pivot = df.groupby([x_col, y_col])["vpt"].mean().unstack(y_col)
    except Exception:
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(pivot.values, aspect="auto", origin="lower")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{v:.2g}" for v in pivot.columns], rotation=45)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{v:.2g}" for v in pivot.index])
    ax.set_xlabel(y_col)
    ax.set_ylabel(x_col)
    ax.set_title("Mean VPT heatmap (averaged over seeds & ICs)")
    fig.colorbar(im, ax=ax, label="VPT")
    fig.tight_layout()
    fig.savefig(plots_dir / "vpt_heatmap.png", dpi=100)
    plt.close(fig)
    log.debug("Plot: vpt_heatmap.png")


def _plot_seed_variance(df, sweep_cols: list[str], plots_dir: Path) -> None:
    """Plot the VPT standard deviation of each parameter combination."""
    if "seed" not in df.columns or "vpt" not in df.columns or not sweep_cols:
        return
    try:
        std_by_combo = df.groupby(sweep_cols, dropna=False)["vpt"].std().dropna()
    except Exception:
        return
    if len(std_by_combo) == 0:
        return

    fig, ax = plt.subplots(figsize=(max(6, len(std_by_combo) // 2), 4))
    ax.bar(range(len(std_by_combo)), std_by_combo.values, color="steelblue", edgecolor="black")
    ax.set_xlabel("Parameter combo index")
    ax.set_ylabel("VPT std over seeds")
    ax.set_title("Seed sensitivity per parameter combo")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "vpt_seed_variance.png", dpi=100)
    plt.close(fig)
    log.debug("Plot: vpt_seed_variance.png")


def _plot_fitting_time_hist(df, plots_dir: Path) -> None:
    """Plot a histogram of the fitting times (``fitting_time_hist.png``)."""
    times = df["fitting_time"].dropna()
    if len(times) == 0:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(times, bins=20, edgecolor="black", color="steelblue")
    ax.set_xlabel("Fitting time (s)")
    ax.set_ylabel("Count")
    ax.set_title("Fitting time distribution")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "fitting_time_hist.png", dpi=100)
    plt.close(fig)
    log.debug("Plot: fitting_time_hist.png")


def _plot_best_k_predictions(df, k: int, plots_dir: Path) -> None:
    """Plot the saved predictions of the ``k`` runs with the highest VPT."""
    top = df.nlargest(k, "vpt")
    for _, row in top.iterrows():
        run_dir = Path(row["run_dir"])
        pred_path = run_dir / "arrays" / "predictions.npy"
        if not pred_path.exists():
            log.warning("predictions.npy not found in %s — skipping.", run_dir)
            continue

        predictions = np.load(pred_path)
        n_dims = predictions.shape[0]
        fig, axes = plt.subplots(n_dims, 1, figsize=(14, 4 * n_dims), squeeze=False)
        for i in range(n_dims):
            axes[i, 0].plot(predictions[i], "r-", lw=1.5, label="Prediction")
            axes[i, 0].set_ylabel(f"dim {i}")
            axes[i, 0].grid(True, alpha=0.3)
        axes[-1, 0].set_xlabel("Test step")
        title = f"VPT={row['vpt']:.4f}"
        if "combo_idx" in row:
            title += f" | combo={int(row['combo_idx']):04d}"
        if "seed" in row:
            title += f" | seed={int(row['seed'])}"
        axes[0, 0].set_title(title)
        axes[0, 0].legend(loc="upper right", frameon=False)
        fig.tight_layout()

        fname = (
            f"best_pred_combo{int(row.get('combo_idx', 0)):04d}_seed{int(row.get('seed', 0))}.png"
        )
        fig.savefig(plots_dir / fname, dpi=100)
        plt.close(fig)
        log.debug("Plot: %s", fname)


if __name__ == "__main__":
    main()
