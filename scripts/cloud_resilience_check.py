"""Manual check of cloud polling retry, batch splitting and fit-outcome recovery.

Run it yourself, around an HQCRC you have already built with ``backend="cloud"``
(``emulator=True`` for EMU_MPS, or ``emulator=False, qpu=True`` for Fresnel). Nothing
here submits jobs: ``hqcrc.run()`` submits them as usual, ``inject_poll_failures`` only
fails some of the SDK's batch-status requests, and ``verify_recovery`` only reads.

In a Jupyter notebook one folder below the repository root (e.g. ``notebooks/``)::

    %run ../scripts/cloud_resilience_check.py

    with inject_poll_failures(failures_per_batch=3):
        pred = hqcrc.run()
    verify_recovery(hqcrc)

``inject_poll_failures`` makes the first ``failures_per_batch`` status requests of each
batch fail with the gateway 503 seen on Fresnel ("upstream connect error ..."), raised
where the real one is (inside ``pasqal_cloud``'s HTTP client), so it reaches hqcrc as the
same masked ``JSONDecodeError``. The run should log one warning per injected failure
and finish. Keep ``failures_per_batch`` below MAX_CONSECUTIVE_POLL_ERRORS (10); each
failure adds its backoff (2 s, 4 s, 8 s, ...) to the run time.
"""

from __future__ import annotations

import contextlib
import logging
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import requests
from pasqal_cloud.client import Client

from hqcrc.execution.cloud import (
    BATCH_LOG_NAME,
    MAX_CONSECUTIVE_POLL_ERRORS,
    load_batch_log,
    recover_fit_outcomes,
)

log = logging.getLogger(__name__)

_ENVOY_503 = (
    "upstream connect error or disconnect/reset before headers. "
    "reset reason: connection termination"
)


@contextlib.contextmanager
def inject_poll_failures(failures_per_batch: int = 3) -> Iterator[Counter]:
    """Fail the first `failures_per_batch` status requests of every batch with a 503.

    Patches ``pasqal_cloud.client.Client.get_batch`` for the duration of the ``with``
    block and restores it afterwards.

    Args:
        failures_per_batch: Number of failures injected per batch ID.

    Yields:
        A Counter of injected failures per batch ID.

    Raises:
        ValueError: If ``failures_per_batch`` is not in
            ``[1, MAX_CONSECUTIVE_POLL_ERRORS - 1]``.
    """
    if not 0 < failures_per_batch < MAX_CONSECUTIVE_POLL_ERRORS:
        raise ValueError(
            f"failures_per_batch must lie in [1, {MAX_CONSECUTIVE_POLL_ERRORS - 1}], "
            f"got {failures_per_batch}.",
        )
    injected: Counter = Counter()
    real_get_batch = Client.get_batch

    def flaky_get_batch(self, batch_id: str, *args, **kwargs):
        if injected[batch_id] < failures_per_batch:
            injected[batch_id] += 1
            resp = requests.Response()
            resp.status_code = 503
            resp._content = _ENVOY_503.encode()
            resp.headers["Content-Type"] = "text/plain"
            raise requests.HTTPError("503 Server Error: Service Unavailable", response=resp)
        return real_get_batch(self, batch_id, *args, **kwargs)

    Client.get_batch = flaky_get_batch
    try:
        yield injected
    finally:
        Client.get_batch = real_get_batch
        log.info("Injected 503s per batch: %s", dict(injected))


def verify_recovery(hqcrc, batch_log: str | Path | None = None) -> dict[str, dict[str, int]]:
    """Check the batch log and that recover_fit_outcomes reproduces ``hqcrc.outcome_fit``.

    Call right after ``hqcrc.fit()``/``run()``: the latest fit run in the log is used.
    Its batch sizes must be ``batch_size`` each, the last one holding the remainder.
    Only reads from the cloud.

    Args:
        hqcrc: An ``HQCRC`` built with ``backend="cloud"`` that has been fitted.
        batch_log: The batch log file, or a folder holding it. Default:
            ``<hyperparameters.path>/cloud_batches.json``.

    Returns:
        The recovered fit outcomes, keyed ``"fit_{t}"``.

    Raises:
        FileNotFoundError: If the batch log does not exist.
        ValueError: If ``hqcrc.outcome_fit`` is ``None``.
        AssertionError: If the batch sizes or the recovered outcomes differ.
    """
    hp = hqcrc.hyperparameters
    file = Path(batch_log) if batch_log is not None else Path(hp.path) / BATCH_LOG_NAME
    if file.is_dir():
        file = file / BATCH_LOG_NAME
    if not file.exists():
        raise FileNotFoundError(f"No batch log at {file}.")
    if hqcrc.outcome_fit is None:
        raise ValueError("hqcrc.outcome_fit is None: run hqcrc.fit() or hqcrc.run() first.")

    entries = load_batch_log(file)
    fit_entries = {b: e for b, e in entries.items() if e["stage"] == "fit"}
    latest = max(e["run"] for e in fit_entries.values())
    sizes = [len(e["steps"]) for e in fit_entries.values() if e["run"] == latest]
    n, b = hp.train_length, hp.batch_size
    expected = [b] * (n // b) + ([n % b] if n % b else [])
    print(f"Batch log: {file}")
    print(f"Fit run {latest}: batch sizes {sizes} (expected {expected} for batch_size={b})")
    for batch_id, e in entries.items():
        if e["stage"] != "fit":
            print(f"  {e['stage']} batch {batch_id}: {len(e['steps'])} jobs")
    if sizes != expected:
        raise AssertionError(f"Fit batch sizes {sizes} differ from {expected}.")

    outcomes = recover_fit_outcomes(hqcrc.circuit.sdk, n, batch_log=file)
    if outcomes != hqcrc.outcome_fit:
        diff = [k for k in outcomes if outcomes[k] != hqcrc.outcome_fit.get(k)]
        raise AssertionError(f"Recovered outcomes differ from outcome_fit at {diff}.")
    print(f"Recovered {len(outcomes)} fit outcomes; identical to hqcrc.outcome_fit.")
    return outcomes
