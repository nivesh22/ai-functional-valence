from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from functional_valence import SCHEMA_VERSION
from functional_valence.config import RunConfig
from functional_valence.runstore import (
    ArtifactRecord,
    ChecksumMismatchError,
    Event,
    Manifest,
    RunStatus,
    RunStore,
    SchemaVersionError,
)
from functional_valence.runstore.atomic import (
    TMP_PREFIX,
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_text,
    atomic_write_with,
    sha256_file,
)

ARCH_EVENT_FIELDS = {
    "run_id",
    "trajectory_id",
    "seed_block",
    "split",
    "condition",
    "step",
    "phase",
    "prompt_hash",
    "token_index",
    "layer",
    "action",
    "reward",
    "done",
    "terminal_score",
    "direction_id",
    "projection",
    "intervention_id",
    "tool_choice",
    "parse_status",
    "elapsed_ms",
    "error",
}


@pytest.fixture
def cfg() -> RunConfig:
    return RunConfig(name="unit", synthetic=True, model={"adapter": "mock", "device": "cpu"})


@pytest.fixture
def store(tmp_path: Path, cfg: RunConfig) -> RunStore:
    return RunStore.create(tmp_path / "runs", cfg, seeds={"root": 0}, provenance={"x": 1})


def _no_tmp_files(root: Path) -> bool:
    return not any(p.name.startswith(TMP_PREFIX) for p in root.rglob("*"))


# ----------------------------------------------------------------------------- schema
def test_event_schema_fields_match_architecture() -> None:
    assert set(Event.model_fields) == ARCH_EVENT_FIELDS | {"schema_version", "ts"}
    with pytest.raises(ValidationError):
        Event(run_id="r", phase="p", unknown=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        Event(run_id="r")  # type: ignore[call-arg]


# ----------------------------------------------------------------------------- create/open
def test_create_layout_and_manifest(store: RunStore, cfg: RunConfig) -> None:
    assert re.fullmatch(r"unit-\d{8}T\d{6}-[0-9a-f]{6}", store.run_id)
    assert (store.run_dir / "events.jsonl").is_file()
    assert (store.run_dir / "artifacts").is_dir()
    m = json.loads(store.manifest_path.read_text(encoding="utf-8"))
    assert m["status"] == "created"
    assert m["synthetic"] is True
    assert m["schema_version"] == SCHEMA_VERSION
    assert m["config_hash"] == cfg.config_hash()
    assert m["seeds"] == {"root": 0}
    assert m["provenance"] == {"x": 1}
    assert list(m) == sorted(m)


def test_create_fails_if_exists(tmp_path: Path, cfg: RunConfig) -> None:
    RunStore.create(tmp_path, cfg, run_id="fixed")
    with pytest.raises(FileExistsError):
        RunStore.create(tmp_path, cfg, run_id="fixed")


def test_create_rejects_unsafe_run_id(tmp_path: Path, cfg: RunConfig) -> None:
    with pytest.raises(ValueError):
        RunStore.create(tmp_path, cfg, run_id="../escape")


def test_open_roundtrip(store: RunStore) -> None:
    reopened = RunStore.open(store.run_dir)
    assert isinstance(reopened.manifest, Manifest)
    assert reopened.manifest == store.manifest


def test_open_rejects_major_schema_mismatch(store: RunStore) -> None:
    raw = json.loads(store.manifest_path.read_text(encoding="utf-8"))
    raw["schema_version"] = "99.0.0"
    store.manifest_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(SchemaVersionError, match="major"):
        RunStore.open(store.run_dir)


def test_open_accepts_minor_schema_difference(store: RunStore) -> None:
    raw = json.loads(store.manifest_path.read_text(encoding="utf-8"))
    major = SCHEMA_VERSION.split(".")[0]
    raw["schema_version"] = f"{major}.99.0"
    store.manifest_path.write_text(json.dumps(raw), encoding="utf-8")
    assert RunStore.open(store.run_dir).manifest.schema_version == f"{major}.99.0"


def test_open_missing_manifest(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        RunStore.open(tmp_path)


# ----------------------------------------------------------------------------- events
def test_log_and_iter_events(store: RunStore) -> None:
    store.log_event(phase="smoke", step=0, layer=3, projection=0.5)
    store.log_event(phase="smoke", step=1, trajectory_id="t1", done=True, reward=1.0)
    events = list(store.iter_events())
    assert [e.step for e in events] == [0, 1]
    assert all(e.run_id == store.run_id and e.schema_version == SCHEMA_VERSION for e in events)
    assert events[0].ts and events[1].done is True
    lines = store.events_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    json.loads(lines[0])


def test_log_event_validation(store: RunStore) -> None:
    with pytest.raises(ValidationError):
        store.log_event(phase="x", not_a_field=1)
    with pytest.raises(ValidationError):
        store.log_event(step=1)  # phase missing
    with pytest.raises(ValueError):
        store.log_event(phase="x", run_id="other-run")
    assert list(store.iter_events()) == []


# ----------------------------------------------------------------------------- arrays
def test_save_load_arrays(store: RunStore) -> None:
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    b = np.array([1, 2, 3], dtype=np.int64)
    rec = store.save_arrays("acts_L0", a=a, b=b)
    assert isinstance(rec, ArtifactRecord)
    assert rec.path == "artifacts/acts_L0.npz"
    assert rec.shapes == {"a": [3, 4], "b": [3]}
    assert rec.dtypes == {"a": "float32", "b": "int64"}
    assert rec.sha256 == sha256_file(store.run_dir / rec.path)
    out = RunStore.open(store.run_dir).load_arrays("acts_L0")
    np.testing.assert_array_equal(out["a"], a)
    np.testing.assert_array_equal(out["b"], b)
    assert _no_tmp_files(store.run_dir)


def test_checksum_tamper_detected(store: RunStore) -> None:
    store.save_arrays("x", v=np.ones(4))
    path = store.artifact_path("x")
    data = bytearray(path.read_bytes())
    data[-1] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(ChecksumMismatchError):
        store.load_arrays("x")


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_rejected(store: RunStore, bad: float) -> None:
    with pytest.raises(ValueError, match="non-finite"):
        store.save_arrays("bad", v=np.array([1.0, bad]))
    assert "bad" not in store.manifest.artifacts
    assert not (store.artifacts_dir / "bad.npz").exists()


def test_overwrite_refused(store: RunStore) -> None:
    store.save_arrays("k", v=np.zeros(2))
    before = sha256_file(store.artifact_path("k"))
    with pytest.raises(FileExistsError):
        store.save_arrays("k", v=np.ones(2))
    assert sha256_file(store.artifact_path("k")) == before


@pytest.mark.parametrize("key", ["../x", "a/b", "a b", "", ".hidden", "a..b", "x\\y"])
def test_unsafe_key_rejected(store: RunStore, key: str) -> None:
    with pytest.raises(ValueError):
        store.save_arrays(key, v=np.zeros(1))


# ----------------------------------------------------------------------------- parquet
def test_parquet_roundtrip(store: RunStore) -> None:
    df = pd.DataFrame({"step": [0, 1, 2], "reward": [0.0, 0.5, 1.0], "cond": ["a", "b", "a"]})
    rec = store.save_parquet("metrics", df)
    assert rec.kind == "parquet"
    assert rec.shapes == {"frame": [3, 3]}
    pd.testing.assert_frame_equal(store.load_parquet("metrics"), df)
    with pytest.raises(FileExistsError):
        store.save_parquet("metrics", df)
    assert _no_tmp_files(store.run_dir)


# ----------------------------------------------------------------------------- metrics/checks
def test_metrics_and_checks(store: RunStore) -> None:
    store.record_metric("elapsed_s", 1.5)
    store.record_metric("counts", {"a": 1})
    store.record_check("finite", True, "all finite")
    store.record_check("shape", False, {"expected": [1, 2], "got": [2, 1]})
    with pytest.raises(ValueError):
        store.record_metric("nan", float("nan"))
    m = RunStore.open(store.run_dir).manifest
    assert m.metrics == {"elapsed_s": 1.5, "counts": {"a": 1}}
    assert m.checks["finite"].passed is True
    assert m.checks["shape"].detail == {"expected": [1, 2], "got": [2, 1]}


# ----------------------------------------------------------------------------- status
def test_status_lifecycle_success(store: RunStore) -> None:
    created_at = store.manifest.created_at
    with store.running() as s:
        assert RunStore.open(s.run_dir).status == RunStatus.running
    m = RunStore.open(store.run_dir).manifest
    assert m.status == RunStatus.done
    assert m.error is None
    assert m.created_at == created_at
    assert m.updated_at >= created_at


def test_status_lifecycle_failure(store: RunStore) -> None:
    with pytest.raises(RuntimeError, match="kaboom"), store.running():
        raise RuntimeError("kaboom")
    m = RunStore.open(store.run_dir).manifest
    assert m.status == RunStatus.failed
    assert m.error == "RuntimeError: kaboom"


def test_set_status_string(store: RunStore) -> None:
    store.set_status("failed", error="x")
    assert RunStore.open(store.run_dir).manifest.error == "x"
    with pytest.raises(ValueError):
        store.set_status("bogus")


# ----------------------------------------------------------------------------- resume
def test_resume_trajectory_ids(store: RunStore) -> None:
    assert not store.is_trajectory_complete("t-0")
    store.mark_trajectory_complete("t-0")
    store.mark_trajectory_complete("t-0")
    store.mark_trajectory_complete("t-1")
    reopened = RunStore.open(store.run_dir)
    assert reopened.manifest.completed_trajectories == ["t-0", "t-1"]
    assert reopened.is_trajectory_complete("t-1")
    assert not reopened.is_trajectory_complete("t-2")
    with pytest.raises(ValueError):
        store.mark_trajectory_complete("")


# ----------------------------------------------------------------------------- atomic
def test_atomic_writes(tmp_path: Path) -> None:
    atomic_write_bytes(tmp_path / "a.bin", b"\x00\x01")
    atomic_write_text(tmp_path / "sub" / "b.txt", "hello")
    atomic_write_json(tmp_path / "c.json", {"b": 1, "a": [1, 2]})
    assert (tmp_path / "a.bin").read_bytes() == b"\x00\x01"
    assert (tmp_path / "sub" / "b.txt").read_text(encoding="utf-8") == "hello"
    text = (tmp_path / "c.json").read_text(encoding="utf-8")
    assert text.index('"a"') < text.index('"b"')
    assert json.loads(text) == {"a": [1, 2], "b": 1}
    atomic_write_text(tmp_path / "a.bin", "replaced")
    assert (tmp_path / "a.bin").read_text(encoding="utf-8") == "replaced"
    assert _no_tmp_files(tmp_path)


def test_atomic_write_failure_cleans_up_and_preserves_original(tmp_path: Path) -> None:
    target = tmp_path / "keep.txt"
    atomic_write_text(target, "original")

    def failing(f: object) -> None:
        f.write(b"partial")  # type: ignore[attr-defined]
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        atomic_write_with(target, failing)
    assert target.read_text(encoding="utf-8") == "original"
    assert _no_tmp_files(tmp_path)
    with pytest.raises(ValueError):
        atomic_write_json(tmp_path / "nan.json", {"x": float("nan")})
    assert not (tmp_path / "nan.json").exists()
    assert _no_tmp_files(tmp_path)
