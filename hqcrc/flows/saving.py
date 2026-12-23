"""Write one finished HQCRC run to disk: parameters, metrics, arrays and a plot."""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib
import numpy as np

from hqcrc.utils.metrics import vpt as compute_vpt

if TYPE_CHECKING:
    from hqcrc.hqcrc import HQCRC

log = logging.getLogger(__name__)


def save_run(
    hqcrc: HQCRC,
    predictions: np.ndarray,
    test_ground_truth: np.ndarray,
    plot_data: np.ndarray,
    run_dir: Path,
    params: dict,
    save_arrays: bool = True,
    save_plots: bool = True,
    save_M_arr: bool = False,
    save_outcome_fit: bool = True,
) -> dict:
    """Save one completed HQCRC run and return the metrics dict.

    Writes to ``run_dir/``: ``params.json`` and ``metrics.json``; with
    ``save_arrays``, ``arrays/{W_out,predictions,test_ground_truth,r_fit}.npy``
    and, if requested, ``arrays/outcome_fit.pkl`` and ``arrays/M_arr_fit.npy``;
    with ``save_plots``, ``plots/timeseries.png``.

    Args:
        hqcrc: Fitted HQCRC instance (after .run() or .fit() + .predict()).
        predictions: Autoregressive predictions, shape (n_dims, test_length).
        test_ground_truth: Ground truth for the test window, same shape as predictions.
            Used to compute VPT and MSE.
        plot_data: Full signal for plotting, shape (n_dims, train_length + test_length).
            Used only for the timeseries plot.
        run_dir: Directory to write outputs to (created if absent).
        params: Full config dict for this run (JSON-serialisable).
        save_arrays: Write W_out, predictions, test_ground_truth and r_fit as
            .npy files.
        save_plots: Render and save timeseries.png.
        save_M_arr: Also save M_arr_fit.npy (large; off by default). Only with
            ``save_arrays``, and only if ``hqcrc.M_arr_fit`` is set.
        save_outcome_fit: Also pickle the raw circuit output to outcome_fit.pkl
            (large; needed only to replay fit() via ``outcome_dict=``). Only
            with ``save_arrays``, and only if ``hqcrc.outcome_fit`` is set.

    Returns:
        The metrics written to metrics.json: ``vpt`` (system time units),
        ``vpt_steps`` (``vpt / dt`` rounded, or None if ``dt`` is 0), ``dt``,
        ``vpt_threshold``, ``mse``, ``fitting_time`` and ``prediction_time``.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    hp = hqcrc.hyperparameters
    # hp.dt is the dataset's physical time step (propagated from the dataset
    # config by the runner). lpf_dt is a low-pass-filter parameter and must not
    # be used here -- doing so silently rescaled every VPT by dt / lpf_dt.
    dt = hp.dt

    vpt_val = compute_vpt(
        test_ground_truth,
        predictions,
        threshold=hp.vpt_threshold,
        dt=dt,
    )
    mse_val = float(np.mean((test_ground_truth - predictions) ** 2))

    metrics = {
        "vpt": float(vpt_val),
        "vpt_steps": int(round(float(vpt_val) / dt)) if dt else None,
        "dt": dt,
        "vpt_threshold": hp.vpt_threshold,
        "mse": mse_val,
        "fitting_time": hqcrc.fitting_time,
        "prediction_time": hqcrc.prediction_time,
    }

    (run_dir / "params.json").write_text(json.dumps(params, indent=2, default=str))
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    if save_arrays:
        arr_dir = run_dir / "arrays"
        arr_dir.mkdir(exist_ok=True)
        np.save(arr_dir / "W_out.npy", hqcrc.W_out)
        np.save(arr_dir / "predictions.npy", predictions)
        # The chaotic benchmarks are integrated at solve_ivp's default
        # tolerances, so the trajectory is not bit-reproducible across scipy
        # builds -- persist the ground truth the metrics were computed against
        # rather than expecting it to be regenerable.
        np.save(arr_dir / "test_ground_truth.npy", test_ground_truth)
        np.save(arr_dir / "r_fit.npy", hqcrc.r_fit)
        if save_outcome_fit and hqcrc.outcome_fit is not None:
            with open(arr_dir / "outcome_fit.pkl", "wb") as f:
                pickle.dump(hqcrc.outcome_fit, f)
        if save_M_arr and hqcrc.M_arr_fit is not None:
            np.save(arr_dir / "M_arr_fit.npy", hqcrc.M_arr_fit)

    if save_plots:
        plots_dir = run_dir / "plots"
        plots_dir.mkdir(exist_ok=True)
        train_output = hqcrc.W_out @ hqcrc.states[:, hp.prune_length :]
        # predictions.shape[1] (not hp.test_length) is the actual predicted
        # length -- predict() no longer leaves a VPT-extended length on
        # hp.test_length (see HQCRC.predict()), so using hp.test_length here
        # would silently clip the plotted prediction to the pre-extension window.
        _save_timeseries_plot(
            train_output=train_output,
            predictions=predictions,
            plot_data=plot_data,
            train_length=hp.train_length,
            test_length=predictions.shape[1],
            prune_length=hp.prune_length,
            dt=dt,
            save_path=plots_dir / "timeseries.png",
        )

    log.info("Saved run → %s | vpt=%.4f mse=%.6f", run_dir, vpt_val, mse_val)
    return metrics


def _save_timeseries_plot(
    train_output: np.ndarray,
    predictions: np.ndarray,
    plot_data: np.ndarray,
    train_length: int,
    test_length: int,
    prune_length: int,
    dt: float,
    save_path: Path,
) -> None:
    """Plot target, training fit and forecast per dimension and save the figure."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_dims = predictions.shape[0]
    fig, axes = plt.subplots(n_dims, 1, figsize=(14, 4 * n_dims), squeeze=False)
    times = np.arange(train_length + test_length + 1) * dt

    for i in range(n_dims):
        ax = axes[i, 0]
        n_plot = min(train_length + test_length, plot_data.shape[1])
        ax.plot(times[:n_plot], plot_data[i, :n_plot], "k:", lw=1.5, label="Target")

        n_train_out = train_output.shape[1]
        t_train = times[prune_length + 1 : prune_length + 1 + n_train_out]
        ax.plot(t_train, train_output[i, : len(t_train)], "b-", lw=1.5, label="Training")

        # predictions correspond to steps [train_length + 1 .. ] -- the same
        # window the VPT/MSE are computed on.
        t_pred = times[train_length + 1 : train_length + 1 + test_length]
        n_pred = min(test_length, predictions.shape[1])
        ax.plot(t_pred[:n_pred], predictions[i, :n_pred], "r-", lw=1.5, label="Prediction")
        ax.set_ylabel(f"dim {i}")
        ax.grid(True, alpha=0.3)

    axes[-1, 0].set_xlabel("Time")
    axes[0, 0].legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    log.debug("Timeseries plot saved → %s", save_path)
