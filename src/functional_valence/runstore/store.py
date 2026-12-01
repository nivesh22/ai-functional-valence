"""Local run store: manifest + JSONL events + immutable checksummed artifacts.

Layout::

    runs_dir/<run_id>/
        manifest.json     # atomic rewrites only
        events.jsonl      # append-only, one validated Event per line
        artifacts/        # <key>.npz / <key>.parquet, write-once, sha256 in manifest
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import re
import secrets
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from functional_valence import SCHEMA_VERSION
from functional_valence.config import RunConfig
from functional_valence.runstore.atomic import (
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_with,
    sha256_file,
)
from functional_valence.runstore.schema import (
    ArtifactRecord,
    CheckResult,
    Event,
    Manifest,
    RunStatus,
    utc_now_iso,
)

if TYPE_CHECKING:
    import pandas as pd

MANIFEST_NAME = "manifest.json"
EVENTS_NAME = "events.jsonl"
ARTIFACTS_DIR = "artifacts"
_SAFE_KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class RunStoreError(RuntimeError):
    """Raised for run-store integrity or contract violations."""


class SchemaVersionError(RunStoreError):
    """Manifest was written with an incompatible schema major version."""


class ChecksumMismatchError(RunStoreError):
    """Artifact bytes do not match the sha256 recorded in the manifest."""


def _major(version: str) -> str:
    return version.split(".", 1)[0]


def _check_key(key: str) -> str:
    if not _SAFE_KEY.match(key) or ".." in key:
        raise ValueError(
            f"artifact key {key!r} is not filesystem-safe (use [A-Za-z0-9._-], no '..')"
        )
    return key


def default_run_id(name: str) -> str:
    """``{name}-{UTC yyyymmddTHHMMSS}-{6 hex}``."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    return f"{name}-{stamp}-{secrets.token_hex(3)}"


class RunStore:
    """Handle on one run directory. Create with :meth:`create`, reopen with :meth:`open`."""

    def __init__(self, run_dir: Path, manifest: Manifest) -> None:
        self.run_dir = Path(run_dir)
        self.manifest = manifest

    # ----------------------------------------------------------------- construction
    @classmethod
    def create(
        cls,
        runs_dir: str | Path,
        config: RunConfig,
        run_id: str | None = None,
        seeds: dict[str, Any] | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> RunStore:
        """Create a new run directory. Fails if it already exists."""
        run_id = run_id or default_run_id(config.name)
        _check_key(run_id)
        run_dir = Path(runs_dir) / run_id
        run_dir.parent.mkdir(parents=True, exist_ok=True)
        run_dir.mkdir(exist_ok=False)
        (run_dir / ARTIFACTS_DIR).mkdir()
        (run_dir / EVENTS_NAME).touch()
        manifest = Manifest(
            run_id=run_id,
            name=config.name,
            status=RunStatus.created,
            synthetic=config.synthetic,
            config=config.model_dump(mode="json"),
            config_hash=config.config_hash(),
            seeds=dict(seeds or {}),
            provenance=dict(provenance or {}),
        )
        store = cls(run_dir, manifest)
        store._write_manifest(touch=False)
        return store

    @classmethod
    def open(cls, run_dir: str | Path) -> RunStore:
        """Load and validate an existing run's manifest."""
        run_dir = Path(run_dir)
        path = run_dir / MANIFEST_NAME
        if not path.is_file():
            raise FileNotFoundError(f"no {MANIFEST_NAME} in {run_dir}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        found = str(raw.get("schema_version", "<missing>"))
        if _major(found) != _major(SCHEMA_VERSION):
            raise SchemaVersionError(
                f"run {run_dir} has schema_version={found}, incompatible with this code's "
                f"SCHEMA_VERSION={SCHEMA_VERSION} (major version mismatch)"
            )
        return cls(run_dir, Manifest.model_validate(raw))

    # ----------------------------------------------------------------- properties
    @property
    def run_id(self) -> str:
        return self.manifest.run_id

    @property
    def status(self) -> RunStatus:
        return self.manifest.status

    @property
    def manifest_path(self) -> Path:
        return self.run_dir / MANIFEST_NAME

    @property
    def events_path(self) -> Path:
        return self.run_dir / EVENTS_NAME

    @property
    def artifacts_dir(self) -> Path:
        return self.run_dir / ARTIFACTS_DIR

    # ----------------------------------------------------------------- manifest
    def _write_manifest(self, touch: bool = True) -> None:
        if touch:
            self.manifest.updated_at = utc_now_iso()
        atomic_write_json(self.manifest_path, self.manifest.model_dump(mode="json"))

    def set_status(self, status: RunStatus | str, error: str | None = None) -> None:
        """Update run status (and error message) and persist the manifest."""
        self.manifest.status = RunStatus(status)
        self.manifest.error = error
        self._write_manifest()

    @contextlib.contextmanager
    def running(self) -> Iterator[RunStore]:
        """Mark running; done on normal exit; failed (with error string) on exception."""
        self.set_status(RunStatus.running)
        try:
            yield self
        except BaseException as exc:
            self.set_status(RunStatus.failed, error=f"{type(exc).__name__}: {exc}")
            raise
        self.set_status(RunStatus.done)

    def record_metric(self, name: str, value: Any) -> None:
        """Record a JSON-serializable metric (non-finite floats rejected)."""
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"metric {name!r} is non-finite: {value}")
        json.dumps(value, allow_nan=False)
        self.manifest.metrics[name] = value
        self._write_manifest()

    def record_check(self, name: str, passed: bool, detail: str | dict[str, Any] = "") -> None:
        """Record a named pass/fail check."""
        self.manifest.checks[name] = CheckResult(passed=bool(passed), detail=detail)
        self._write_manifest()

    # ----------------------------------------------------------------- events
    def log_event(self, **fields: Any) -> Event:
        """Validate and append one event line (flushed and fsynced)."""
        fields.setdefault("run_id", self.run_id)
        if fields["run_id"] != self.run_id:
            raise ValueError(f"event run_id {fields['run_id']!r} != store run_id {self.run_id!r}")
        fields.setdefault("schema_version", SCHEMA_VERSION)
        event = Event.model_validate(fields)
        line = json.dumps(event.model_dump(mode="json"), sort_keys=True, allow_nan=False)
        with self.events_path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
        return event

    def iter_events(self) -> Iterator[Event]:
        """Yield validated events in write order."""
        if not self.events_path.exists():
            return
        with self.events_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield Event.model_validate_json(line)

    # ----------------------------------------------------------------- artifacts
    def _new_artifact_path(self, key: str, suffix: str) -> tuple[Path, str]:
        _check_key(key)
        if key in self.manifest.artifacts:
            raise FileExistsError(f"artifact {key!r} already exists; artifacts are immutable")
        rel = f"{ARTIFACTS_DIR}/{key}{suffix}"
        path = self.run_dir / rel
        if path.exists():
            raise FileExistsError(f"artifact file {path} already exists; refusing to overwrite")
        return path, rel

    def _register(self, key: str, record: ArtifactRecord) -> ArtifactRecord:
        self.manifest.artifacts[key] = record
        self._write_manifest()
        return record

    def artifact_path(self, key: str) -> Path:
        """Absolute path of a recorded artifact."""
        if key not in self.manifest.artifacts:
            raise KeyError(f"unknown artifact {key!r}")
        return self.run_dir / self.manifest.artifacts[key].path

    def verify_artifact(self, key: str) -> Path:
        """Check the artifact's sha256 against the manifest; return its path."""
        path = self.artifact_path(key)
        expected = self.manifest.artifacts[key].sha256
        actual = sha256_file(path)
        if actual != expected:
            raise ChecksumMismatchError(
                f"artifact {key!r} sha256 mismatch: manifest={expected} file={actual}"
            )
        return path

    def save_arrays(self, key: str, **arrays: np.ndarray) -> ArtifactRecord:
        """Save arrays as compressed ``artifacts/{key}.npz`` (write-once, finite floats only)."""
        if not arrays:
            raise ValueError("save_arrays requires at least one array")
        clean: dict[str, np.ndarray] = {}
        for name, arr in arrays.items():
            a = np.asarray(arr)
            if a.dtype == object:
                raise ValueError(f"array {name!r} has object dtype; not allowed")
            if np.issubdtype(a.dtype, np.inexact) and not np.all(np.isfinite(a)):
                raise ValueError(f"array {name!r} contains non-finite values (NaN/inf)")
            clean[name] = a
        path, rel = self._new_artifact_path(key, ".npz")
        atomic_write_with(path, lambda f: np.savez_compressed(f, **clean))
        record = ArtifactRecord(
            path=rel,
            sha256=sha256_file(path),
            kind="npz",
            shapes={n: list(a.shape) for n, a in clean.items()},
            dtypes={n: str(a.dtype) for n, a in clean.items()},
        )
        return self._register(key, record)

    def load_arrays(self, key: str) -> dict[str, np.ndarray]:
        """Verify checksum, then load all arrays of an npz artifact into memory."""
        path = self.verify_artifact(key)
        with np.load(path, allow_pickle=False) as data:
            return {name: data[name] for name in data.files}

    def save_parquet(self, key: str, df: pd.DataFrame) -> ArtifactRecord:
        """Save a DataFrame as ``artifacts/{key}.parquet`` (write-once)."""
        path, rel = self._new_artifact_path(key, ".parquet")
        buf = io.BytesIO()
        df.to_parquet(buf, engine="pyarrow", index=False)
        atomic_write_bytes(path, buf.getvalue())
        record = ArtifactRecord(
            path=rel,
            sha256=sha256_file(path),
            kind="parquet",
            shapes={"frame": [int(df.shape[0]), int(df.shape[1])]},
            dtypes={str(c): str(t) for c, t in df.dtypes.items()},
        )
        return self._register(key, record)

    def load_parquet(self, key: str) -> pd.DataFrame:
        """Verify checksum, then load a parquet artifact."""
        import pandas as pd

        return pd.read_parquet(self.verify_artifact(key), engine="pyarrow")

    # ----------------------------------------------------------------- resume
    def mark_trajectory_complete(self, trajectory_id: str) -> None:
        """Record a trajectory as complete (idempotent)."""
        if not trajectory_id:
            raise ValueError("trajectory_id must be non-empty")
        if trajectory_id in self.manifest.completed_trajectories:
            return
        self.manifest.completed_trajectories.append(trajectory_id)
        self._write_manifest()

    def is_trajectory_complete(self, trajectory_id: str) -> bool:
        return trajectory_id in self.manifest.completed_trajectories
