#!/usr/bin/env python
r"""Diagnose an interrupted cloud run and download its finished training results.

Never submits, cancels or retries a job: the cloud is only read. The only writes are
into the run folder, and only with ``--fetch``.

Usage, from the repository root::

    # Offline: what the checkpoint and the batch log hold, and whether they agree.
    poetry run python scripts/inspect_cloud_run.py --run-dir results/qpu/<run>

    # Also the status (and errors) of every pending job. Logs in with .env; read-only.
    poetry run python scripts/inspect_cloud_run.py --run-dir results/qpu/<run> --online

    # Also save the results of DONE training jobs into the checkpoint, so that resuming
    # (re-running run_hqcrc.py unchanged) loads them instead of re-attaching to the jobs.
    # Results with another shot count or width are set aside in fetch_rejected.json.
    poetry run python scripts/inspect_cloud_run.py --run-dir results/qpu/<run> --online --fetch

    # Everything the cloud holds about the job of one step (training, or --stage predict_g0).
    poetry run python scripts/inspect_cloud_run.py --run-dir results/qpu/<run> --online \
        --show-step 630
    poetry run python scripts/inspect_cloud_run.py --run-dir results/qpu/<run> --online \
        --stage predict_g0 --show-step 14
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv

# Make the repo root importable when invoked directly.
_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

from hqcrc.execution.cloud import (  # noqa: E402
    BATCH_LOG_NAME,
    FAILED_JOB_STATUSES,
    call_with_retry,
    load_batch_log,
)
from hqcrc.flows.checkpoint import RunCheckpoint  # noqa: E402

FIT = "fit"
# Lines printed per list of problems or failed jobs.
MAX_LINES = 10


# ── Reading the run directory (no writes) ─────────────────────────────────────


def read_stage(
    root: Path,
    stage: str,
) -> tuple[dict[int, Any], dict[int, tuple[str, int]], list[Path]]:
    """Return ``(steps, refs, unreadable)`` of one checkpoint stage, without writing.

    Args:
        root: Checkpoint directory.
        stage: Stage sub-directory, e.g. ``"fit"`` or ``"predict_g0"``.

    Returns:
        ``steps``: ``{t: payload}`` of the ``step_*.pkl`` files; ``refs``:
        ``{t: (batch_id, job index)}`` of the ``job_*.json`` files, one per submitted
        job; ``unreadable``: the step files that do not unpickle.
    """
    steps, unreadable = {}, []
    for path in sorted((root / stage).glob("step_*.pkl")):
        try:
            steps[int(path.stem.split("_")[1])] = pickle.loads(path.read_bytes())
        except Exception:
            unreadable.append(path)
    refs = {}
    for path in sorted((root / stage).glob("job_*.json")):
        ref = json.loads(path.read_text())
        refs[int(path.stem.split("_")[1])] = (ref["batch_id"], int(ref["index"]))
    return steps, refs, unreadable


def count_shape(counts: Any) -> tuple[int, int] | None:
    """Return (bits per bitstring, total counts) of a count dict, or None if malformed.

    Malformed means: not a dict, empty, bitstrings of different lengths, or a count
    that is not an integer.
    """
    if not isinstance(counts, dict) or not counts:
        return None
    lengths = {len(bits) for bits in counts}
    if len(lengths) != 1 or not all(isinstance(n, (int, np.integer)) for n in counts.values()):
        return None
    return lengths.pop(), int(sum(counts.values()))


def check_outcomes(steps: dict[int, dict]) -> tuple[tuple[int, int] | None, list[str]]:
    """Return the common (bits, shots) of the saved count dicts and the steps that differ.

    Args:
        steps: ``{t: payload}`` as returned by :func:`read_stage`; each payload's
            ``"outcome"`` is checked with :func:`count_shape`.

    Returns:
        The most common ``(bits, shots)`` (``None`` if no outcome is a valid count dict)
        and one message per step whose outcome differs from it.
    """
    shapes = {t: count_shape(payload.get("outcome")) for t, payload in steps.items()}
    common = Counter(s for s in shapes.values() if s is not None).most_common(1)
    expected = common[0][0] if common else None
    problems = [
        f"step {t}: outcome {'is not a count dict' if s is None else f'has (bits, shots) {s}'}"
        for t, s in sorted(shapes.items())
        if s != expected
    ]
    return expected, problems


def common_rng_state(steps: dict[int, dict]):
    """Return the rng_state shared by all saved steps, or None if they differ or lack one.

    A cloud fit draws no random numbers between steps, so every step stores the same state.

    Args:
        steps: ``{t: payload}`` as returned by :func:`read_stage`.

    Returns:
        The common NumPy generator state (as from ``np.random.get_state()``), or
        ``None``.
    """
    states = [payload.get("rng_state") for payload in steps.values()]
    if not states or any(s is None for s in states):
        return None
    first = states[0]
    for s in states[1:]:
        if (
            s[0] != first[0]
            or not np.array_equal(s[1], first[1])
            or tuple(s[2:])
            != tuple(
                first[2:],
            )
        ):
            return None
    return first


def check_batch_log(refs: dict[int, tuple[str, int]], entries: dict[str, dict]) -> list[str]:
    """Cross-check each job reference against the independent batch log.

    Args:
        refs: ``{t: (batch_id, job index)}`` of one stage.
        entries: The batch log, as returned by ``load_batch_log``.

    Returns:
        One message per step whose batch is not in the log, or whose job index is
        logged for another step.
    """
    problems = []
    for t, (batch_id, index) in sorted(refs.items()):
        entry = entries.get(batch_id)
        if entry is None:
            problems.append(f"step {t}: batch {batch_id} is not in {BATCH_LOG_NAME}")
            continue
        logged = entry["steps"][index] if index < len(entry["steps"]) else None
        if logged != t:
            problems.append(f"step {t}: job {index} of batch {batch_id} is logged as {logged}")
    return problems


# ── Cloud (read-only) ─────────────────────────────────────────────────────────


def make_sdk():
    """Log in to Pasqal Cloud with the credentials from the environment or .env.

    Variables already set in the environment win over .env.

    Returns:
        A ``pasqal_cloud.SDK`` logged in with ``USERNAME``, ``PROJECT_ID`` and
        ``PASSWORD``.
    """
    from pasqal_cloud import SDK

    load_dotenv()
    return SDK(
        username=os.getenv("USERNAME"),
        project_id=os.getenv("PROJECT_ID"),
        password=os.getenv("PASSWORD"),
    )


def fetch_jobs(sdk, batch_ids) -> dict[str, list]:
    """Return ``{batch_id: ordered jobs}``, printing each batch's status.

    Both requests per batch go through ``call_with_retry``.

    Args:
        sdk: A logged-in ``pasqal_cloud.SDK``.
        batch_ids: The batch IDs to fetch.

    Returns:
        The jobs of each batch, in submission order.
    """
    jobs = {}
    for batch_id in batch_ids:
        batch = call_with_retry(lambda b=batch_id: sdk.get_batch(b), f"Fetching batch {batch_id}")
        jobs[batch_id] = call_with_retry(
            lambda b=batch: b.ordered_jobs,
            f"Fetching jobs of batch {batch_id}",
        )
        print(
            f"  batch {batch_id}: status={getattr(batch, 'status', '?')} "
            f"jobs={len(jobs[batch_id])} per status={getattr(batch, 'jobs_count_per_status', '?')}"
            f" | open={getattr(batch, 'open', '?')} "
            f"start={getattr(batch, 'start_datetime', '?')} "
            f"end={getattr(batch, 'end_datetime', '?')}",
        )
    return jobs


def classify_pending(
    pending: list[int],
    refs: dict[int, tuple[str, int]],
    jobs: dict[str, list],
) -> dict[str, dict[int, object]]:
    """Split pending steps into DONE, waiting and failed jobs.

    Args:
        pending: Steps that were submitted but have no saved result.
        refs: ``{t: (batch_id, job index)}`` of the stage.
        jobs: ``{batch_id: ordered jobs}`` from :func:`fetch_jobs`.

    Returns:
        ``{"done": {t: job}, "waiting": {t: job}, "failed": {t: job}}``; failed means
        a status in ``FAILED_JOB_STATUSES``.
    """
    groups = {"done": {}, "waiting": {}, "failed": {}}
    for t in pending:
        batch_id, index = refs[t]
        job = jobs[batch_id][index]
        if job.status == "DONE":
            groups["done"][t] = job
        elif job.status in FAILED_JOB_STATUSES:
            groups["failed"][t] = job
        else:
            groups["waiting"][t] = job
    return groups


def fetch_done(
    root: Path,
    done: dict[int, object],
    steps: dict[int, dict],
    expected: tuple[int, int] | None,
    refs: dict[int, tuple[str, int]],
    accept_shots: frozenset[int] = frozenset(),
) -> tuple[int, list[dict], list[dict]]:
    """Save DONE jobs' results as fit steps, as fit_circuit_loop would.

    A result whose (bits, shots) differs from the saved steps' is not saved; it is
    returned instead, with its job's identity and requested `runs`. For the steps in
    `accept_shots`, a result whose bits match but whose shot count differs is saved
    as delivered, with all its shots, and returned among the accepted ones. Each saved
    payload holds the counts and, when the saved steps share one, their ``rng_state``.

    Args:
        root: Checkpoint directory.
        done: ``{t: job}`` of the DONE training jobs.
        steps: The fit steps already saved, ``{t: payload}``.
        expected: The ``(bits, shots)`` shared by the saved steps, or ``None``.
        refs: ``{t: (batch_id, job index)}`` of the fit stage.
        accept_shots: Steps whose result is saved even if only the shot count differs.

    Returns:
        (number of steps saved, rejected results, accepted results).

    Raises:
        ValueError: If the saved steps disagree on rng_state (nothing is saved).
    """
    rng_state = common_rng_state(steps)
    if steps and rng_state is None:
        raise ValueError(
            "The saved fit steps do not share one rng_state, so fetched steps cannot be "
            "written as the fit loop would write them. Nothing was saved.",
        )
    checkpoint = RunCheckpoint(root)
    saved, rejected, accepted = 0, [], []
    for t, job in sorted(done.items()):
        counts = call_with_retry(lambda j=job: j.result, f"Fetching result of step {t}")
        shape = count_shape(counts)
        if shape is None or (expected is not None and shape != expected):
            batch_id, index = refs[t]
            record = {
                "step": t,
                "batch_id": batch_id,
                "index": index,
                "job_id": getattr(job, "id", None),
                "requested_runs": getattr(job, "runs", None),
                "bits_shots": list(shape) if shape else None,
                "counts": counts,
            }
            if t in accept_shots and shape is not None and shape[0] == expected[0]:
                accepted.append(record)
            else:
                rejected.append(record)
                continue
        payload = {"outcome": counts}
        if rng_state is not None:
            payload["rng_state"] = rng_state
        checkpoint.save_step(FIT, t, payload)
        saved += 1
    return saved, rejected, accepted


def show_job(
    stage: str,
    t: int,
    refs: dict[int, tuple[str, int]],
    jobs: dict[str, list],
) -> None:
    """Print everything the cloud holds about the job of step `t` (read-only).

    Args:
        stage: The checkpoint stage, used in the heading.
        t: The step.
        refs: ``{t: (batch_id, job index)}`` of the stage.
        jobs: ``{batch_id: ordered jobs}`` from :func:`fetch_jobs`.
    """
    batch_id, index = refs[t]
    job = jobs[batch_id][index]
    print(f"\n[{stage}] step {t}: job {getattr(job, 'id', '?')} = job {index} of batch {batch_id}")
    for field in ("status", "runs", "start_timestamp", "end_timestamp", "errors"):
        print(f"  {field}: {getattr(job, field, None)}")
    variables = getattr(job, "variables", None) or {}
    shapes = {k: np.shape(v) for k, v in variables.items()}
    print(f"  variables: {shapes}")
    if job.status == "DONE":
        counts = call_with_retry(lambda: job.result, f"Fetching result of step {t}")
        print(f"  counts (sum {sum(counts.values())}): {counts}")
        full = call_with_retry(lambda: job.full_result, f"Fetching full result of step {t}")
        for key, value in (full or {}).items():
            size = f"len {len(value)}" if hasattr(value, "__len__") else repr(value)
            print(f"  full_result[{key!r}]: {type(value).__name__}, {size}")


# ── Report ────────────────────────────────────────────────────────────────────


def _ranges(ts) -> str:
    """Compress sorted ints to '0-156, 200, 300-301'."""
    ts = sorted(ts)
    if not ts:
        return "none"
    out, start, prev = [], ts[0], ts[0]
    for t in ts[1:] + [None]:
        if t is not None and t == prev + 1:
            prev = t
            continue
        out.append(f"{start}" if start == prev else f"{start}-{prev}")
        if t is not None:
            start = prev = t
    return ", ".join(out)


def _print_list(title: str, lines: list[str]) -> None:
    """Print a count and at most ``MAX_LINES`` of ``lines``."""
    print(f"  {title}: {len(lines)}")
    for line in lines[:MAX_LINES]:
        print(f"    {line}")
    if len(lines) > MAX_LINES:
        print(f"    ... {len(lines) - MAX_LINES} more")


def parse_args() -> argparse.Namespace:
    """Parse the command-line arguments."""
    p = argparse.ArgumentParser(
        description="Diagnose an interrupted cloud run (read-only) and download finished "
        "training results into its checkpoint.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--run-dir", required=True, help="The run's output_dir.")
    p.add_argument(
        "--checkpoint-dir",
        default=None,
        help="Default: <run-dir>/checkpoint.",
    )
    p.add_argument(
        "--train-length",
        type=int,
        default=None,
        help="Expected training steps. Default: highest submitted fit step + 1.",
    )
    p.add_argument("--online", action="store_true", help="Query job statuses (read-only).")
    p.add_argument(
        "--fetch",
        action="store_true",
        help="With --online: save the results of DONE training jobs into the checkpoint. "
        f"Results whose shot count or width differs go to <run-dir>/{REJECTED_NAME}.",
    )
    p.add_argument(
        "--accept-shots",
        type=int,
        nargs="+",
        default=[],
        metavar="T",
        help="With --fetch: save these fit steps as delivered even though their shot "
        f"count differs (the bitstring width must still match); recorded in "
        f"<run-dir>/{ACCEPTED_NAME}.",
    )
    p.add_argument(
        "--show-step",
        type=int,
        action="append",
        default=[],
        metavar="T",
        help="With --online: print the job of step T of --stage in full (repeatable).",
    )
    p.add_argument(
        "--stage",
        default=FIT,
        help="Checkpoint stage of --show-step: 'fit' (default) or 'predict_g0', ...",
    )
    return p.parse_args()


# Results that --fetch did not save because they differ from the saved steps.
REJECTED_NAME = "fetch_rejected.json"
# Results that --fetch saved as delivered although their shot count differs.
ACCEPTED_NAME = "fetch_accepted.json"


def main() -> None:
    """Run the command line: report on every checkpoint stage, and fetch with ``--fetch``.

    Exits with a message when the options are inconsistent or the checkpoint has no
    manifest.
    """
    args = parse_args()
    if (args.fetch or args.show_step) and not args.online:
        sys.exit("--fetch and --show-step need --online.")
    if args.accept_shots and not args.fetch:
        sys.exit("--accept-shots needs --fetch.")
    run_dir = Path(args.run_dir)
    root = Path(args.checkpoint_dir) if args.checkpoint_dir else run_dir / "checkpoint"
    if not (root / RunCheckpoint.MANIFEST).exists():
        sys.exit(f"No checkpoint at {root} ({RunCheckpoint.MANIFEST} missing).")

    log_file = run_dir / BATCH_LOG_NAME
    entries = load_batch_log(log_file) if log_file.exists() else {}
    manifest = json.loads((root / RunCheckpoint.MANIFEST).read_text())
    print(f"Checkpoint {root} (created {manifest.get('created')})")
    print(f"Batch log  {log_file}: {len(entries) if entries else 'missing'} batch(es)")
    for batch_id, entry in entries.items():
        print(
            f"  {batch_id}: stage={entry['stage']} run={entry['run']} "
            f"jobs={len(entry['steps'])} steps {_ranges(entry['steps'])}",
        )
    results = sorted(p.stem for p in root.glob("*.pkl"))
    print(f"Stage results saved: {', '.join(results) or 'none'}")

    stages = sorted(d.name for d in root.iterdir() if d.is_dir())
    referenced = set()
    for stage in stages:
        steps, refs, unreadable = read_stage(root, stage)
        referenced |= {b for b, _ in refs.values()}
        pending = sorted(set(refs) - set(steps))
        print(f"\n[{stage}] saved steps: {_ranges(steps)} | submitted jobs: {len(refs)}")
        print(f"  submitted, no result saved: {len(pending)} ({_ranges(pending)})")
        if stage == FIT:
            n = args.train_length or (max(refs) + 1 if refs else len(steps))
            never = sorted(set(range(n)) - set(steps) - set(refs))
            print(f"  train_length {n}; never submitted: {len(never)} ({_ranges(never)})")
        if unreadable:
            _print_list("unreadable step files", [str(p) for p in unreadable])
        expected, problems = check_outcomes(steps)
        if expected is not None:
            print(f"  saved outcomes: {expected[0]} bits x {expected[1]} shots")
        if stage == FIT and (run_dir / ACCEPTED_NAME).exists():
            accepted_steps = {r["step"] for r in json.loads((run_dir / ACCEPTED_NAME).read_text())}
            problems = [
                p + (" [accepted]" if int(p.split(":")[0].split()[1]) in accepted_steps else "")
                for p in problems
            ]
        if stage == FIT:
            rng = "shared by all steps" if common_rng_state(steps) is not None else "differs"
            print(f"  rng_state: {rng}")
        _print_list("outcome problems", problems)
        if entries:
            _print_list("job refs disagreeing with the batch log", check_batch_log(refs, entries))

        shown = [t for t in args.show_step if stage == args.stage and t in refs]
        if args.online and (pending or shown):
            print("  cloud:")
            jobs = fetch_jobs(make_sdk(), sorted({refs[t][0] for t in pending + shown}))
            runs = Counter(getattr(j, "runs", None) for batch in jobs.values() for j in batch)
            print(f"  requested runs per job: {dict(runs)}")
            for t in shown:
                show_job(stage, t, refs, jobs)
            groups = classify_pending(pending, refs, jobs)
            print(
                f"  pending steps: DONE {len(groups['done'])} ({_ranges(groups['done'])}) | "
                f"queued/running {len(groups['waiting'])} | "
                f"failed {len(groups['failed'])} ({_ranges(groups['failed'])})",
            )
            _print_list(
                "failed jobs",
                [
                    f"step {t}: {job.status} errors={getattr(job, 'errors', None)}"
                    for t, job in sorted(groups["failed"].items())
                ],
            )
            if args.fetch and stage == FIT and groups["done"]:
                saved, rejected, accepted = fetch_done(
                    root,
                    groups["done"],
                    steps,
                    expected,
                    refs,
                    frozenset(args.accept_shots),
                )
                print(f"  fetched and saved {saved} DONE step(s) into {root / FIT}")
                (run_dir / REJECTED_NAME).write_text(json.dumps(rejected, indent=2))
                if accepted:
                    accepted_file = run_dir / ACCEPTED_NAME
                    known = json.loads(accepted_file.read_text()) if accepted_file.exists() else []
                    merged = {r["step"]: r for r in known + accepted}
                    records = [merged[t] for t in sorted(merged)]
                    accepted_file.write_text(json.dumps(records, indent=2))
                _print_list(
                    f"saved as delivered (--accept-shots); recorded in {ACCEPTED_NAME}",
                    [f"step {r['step']}: (bits, shots) {r['bits_shots']}" for r in accepted],
                )
                _print_list(
                    f"NOT saved, (bits, shots) differ from {expected}; see {REJECTED_NAME}",
                    [
                        f"step {r['step']}: (bits, shots) {r['bits_shots']}, "
                        f"requested runs {r['requested_runs']}, job {r['job_id']}"
                        for r in rejected
                    ],
                )

    unreferenced = sorted(set(entries) - referenced)
    if unreferenced:
        print(
            f"\nBatches in the log that no job ref points to (earlier attempts; their "
            f"jobs were billed but are not used): {', '.join(unreferenced)}",
        )


if __name__ == "__main__":
    main()
