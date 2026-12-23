"""Crash-safe, resumable persistence of intermediate run results, and run callbacks.

A ``RunCheckpoint`` owns one directory per run::

    <root>/
      manifest.json               config fingerprint (guards against resuming a different run)
      fit/step_000000.pkl         {"outcome", "rng_state"}                 one per training step
      fit/job_000000.json         {"batch_id", "index"}                    cloud only
      fit_g0.pkl                  {"W_out", "states", "r", "M_arr", "rng_state"}  per split group
      predict_g0/step_000000.pkl  {"outcome", "M", "r", "y", "rng_state"}  one per prediction step
      predict_g0/job_000000.json  {"batch_id", "index"}                    cloud only

Every file is written atomically (temp file + fsync + os.replace), so a crash
can only ever lose the step that was in flight — never corrupt a finished one.
Cloud job references are written right after submission, before the job is
waited on, so a resumed run re-attaches to the submitted job instead of paying
for it twice.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from pydantic import BaseModel

if TYPE_CHECKING:
    from hqcrc.hqcrc import HQCRC

log = logging.getLogger(__name__)


class CallbackAdapter(BaseModel):
    """Base class for ``HQCRC`` callbacks; every hook is a no-op.

    ``HQCRC.fit`` and ``HQCRC.predict`` call these hooks on every entry of
    ``HQCRC.callbacks``. Subclass this and override the hooks you need.
    """

    def on_fit_start(self, model: HQCRC) -> None:
        """Called at the start of ``HQCRC.fit``, before any work is done."""

    def on_fit_end(self, model: HQCRC) -> None:
        """Called after ``HQCRC.fit`` has finished successfully."""

    def on_predict_start(self, model: HQCRC) -> None:
        """Called at the start of ``HQCRC.predict``, before any work is done."""

    def on_predict_end(self, model: HQCRC) -> None:
        """Called after ``HQCRC.predict`` has finished successfully."""

    def on_exception(self, model: HQCRC, exc: Exception) -> None:
        """Called when ``fit`` or ``predict`` raises; the exception is re-raised afterwards."""


def _atomic_write(path: Path, data: bytes) -> None:
    """Write `data` to `path` so readers see either the old file or the full new one."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")


def _hash_update(h, obj: Any) -> None:
    """Feed a process-independent byte form of ``obj`` into the hash object ``h``."""
    if isinstance(obj, np.ndarray):
        h.update(f"ndarray{obj.dtype}{obj.shape}".encode())
        h.update(np.ascontiguousarray(obj).tobytes())
    elif isinstance(obj, BaseModel):
        _hash_update(h, obj.model_dump())
    elif isinstance(obj, dict):
        for k in sorted(obj, key=str):
            h.update(str(k).encode())
            _hash_update(h, obj[k])
    elif isinstance(obj, (list, tuple)):
        h.update(f"seq{len(obj)}".encode())
        for item in obj:
            _hash_update(h, item)
    elif isinstance(obj, (set, frozenset)):
        _hash_update(h, sorted(obj, key=repr))
    else:
        # Strip memory addresses so default object reprs hash identically
        # across processes.
        h.update(_ADDRESS.sub("", repr(obj)).encode())


def config_fingerprint(*parts: Any) -> str:
    """Return a stable SHA-256 over configs and arrays, used to detect resuming a different run.

    Arrays are hashed by dtype, shape and bytes, Pydantic models through
    ``model_dump()``, dicts in sorted key order, and any other object through
    its ``repr`` with memory addresses removed.

    Args:
        *parts: Objects to hash, in order.

    Returns:
        The hexadecimal digest.
    """
    h = hashlib.sha256()
    for part in parts:
        _hash_update(h, part)
    return h.hexdigest()


class RunCheckpoint:
    """Directory-backed store for per-step results of one HQCRC run.

    The directory layout is described in the module docstring.

    Args:
        root: Checkpoint directory. Created if absent; reused (resumed) if
            it already holds a manifest.
        fingerprint: Identity of the run configuration (see
            ``config_fingerprint``). When the directory already holds a
            manifest with a different fingerprint, a ValueError is raised
            instead of silently mixing results of two different runs.

    Attributes:
        root: The checkpoint directory, as a ``Path``.
        resumed: True if the directory already held a manifest.

    Raises:
        ValueError: If the stored and the given fingerprints are both set and
            differ.
    """

    MANIFEST = "manifest.json"

    def __init__(self, root: str | Path, fingerprint: str | None = None) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        manifest_path = self.root / self.MANIFEST
        if manifest_path.exists():
            stored = json.loads(manifest_path.read_text()).get("fingerprint")
            if fingerprint is not None and stored is not None and stored != fingerprint:
                raise ValueError(
                    f"Checkpoint at {self.root} was written by a run with a different "
                    "configuration or data; refusing to resume. Use a new checkpoint_dir "
                    "(or delete this one) to start fresh.",
                )
            self.resumed = True
            log.info("Resuming from checkpoint %s", self.root)
        else:
            manifest = {"fingerprint": fingerprint, "created": datetime.now().isoformat()}
            _atomic_write(manifest_path, json.dumps(manifest, indent=2).encode())
            self.resumed = False

    def _stage_dir(self, stage: str) -> Path:
        d = self.root / stage
        d.mkdir(exist_ok=True)
        return d

    # ── per-step results ──────────────────────────────────────────────────────

    def save_step(self, stage: str, t: int, payload: dict) -> None:
        """Persist the results of step ``t`` of ``stage`` (e.g. 'fit', 'predict_g0').

        Args:
            stage: Stage sub-directory; created if absent.
            t: Step index.
            payload: Results to pickle.
        """
        _atomic_write(self._stage_dir(stage) / f"step_{t:06d}.pkl", pickle.dumps(payload))

    def load_steps(self, stage: str) -> dict[int, dict]:
        """Return every saved step of ``stage`` as ``{t: payload}``.

        Unreadable files are skipped with a warning, so their steps are recomputed.

        Args:
            stage: Stage sub-directory.

        Returns:
            The saved payloads keyed by step index; empty if the stage has none.
        """
        steps = {}
        for path in sorted((self.root / stage).glob("step_*.pkl")):
            try:
                steps[int(path.stem.split("_")[1])] = pickle.loads(path.read_bytes())
            except Exception:
                log.warning("Ignoring unreadable checkpoint %s; step will be recomputed", path)
        return steps

    # ── cloud job references ──────────────────────────────────────────────────

    def record_job(self, stage: str, t: int, batch_id: str, index: int) -> None:
        """Remember which cloud job computes step ``t``, so a resume can re-attach to it.

        Args:
            stage: Stage sub-directory; created if absent.
            t: Step index.
            batch_id: ID of the cloud batch holding the job.
            index: Position of the job in the batch.
        """
        ref = {"batch_id": str(batch_id), "index": int(index)}
        _atomic_write(self._stage_dir(stage) / f"job_{t:06d}.json", json.dumps(ref).encode())

    def load_job(self, stage: str, t: int) -> tuple[str, int] | None:
        """Return the cloud job recorded for step ``t`` of ``stage``.

        Args:
            stage: Stage sub-directory.
            t: Step index.

        Returns:
            ``(batch_id, index)``, or None if no job was recorded.
        """
        path = self.root / stage / f"job_{t:06d}.json"
        if not path.exists():
            return None
        ref = json.loads(path.read_text())
        return ref["batch_id"], ref["index"]

    # ── whole-stage results ───────────────────────────────────────────────────

    def save_result(self, name: str, payload: dict) -> None:
        """Persist a whole-stage result as ``<root>/<name>.pkl`` (e.g. ``fit_g0``).

        Args:
            name: File stem.
            payload: Results to pickle.
        """
        _atomic_write(self.root / f"{name}.pkl", pickle.dumps(payload))

    def load_result(self, name: str) -> dict | None:
        """Return the whole-stage result saved under ``name``.

        Args:
            name: File stem.

        Returns:
            The unpickled payload, or None if it was never saved.
        """
        path = self.root / f"{name}.pkl"
        if not path.exists():
            return None
        return pickle.loads(path.read_bytes())
