"""Versioned on-disk schemas for run events and manifests."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from functional_valence import SCHEMA_VERSION


def utc_now_iso() -> str:
    """Current UTC time as ISO-8601."""
    return datetime.now(UTC).isoformat()


class RunStatus(StrEnum):
    created = "created"
    running = "running"
    done = "done"
    failed = "failed"


class Event(BaseModel):
    """One JSONL event line. Fields follow the ARCHITECTURE.md minimum event schema."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    ts: str = Field(default_factory=utc_now_iso)
    run_id: str
    trajectory_id: str | None = None
    seed_block: int | None = None
    split: str | None = None
    condition: str | None = None
    step: int | None = None
    phase: str
    prompt_hash: str | None = None
    token_index: int | None = None
    layer: int | None = None
    action: str | None = None
    reward: float | None = None
    done: bool | None = None
    terminal_score: float | None = None
    direction_id: str | None = None
    projection: float | None = None
    intervention_id: str | None = None
    tool_choice: str | None = None
    parse_status: str | None = None
    elapsed_ms: float | None = None
    error: str | None = None


class ArtifactRecord(BaseModel):
    """A stored artifact. ``path`` is relative to the run directory."""

    model_config = ConfigDict(extra="forbid")

    path: str
    sha256: str
    kind: str
    shapes: dict[str, list[int]] | None = None
    dtypes: dict[str, str] | None = None
    created_at: str = Field(default_factory=utc_now_iso)


class CheckResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool
    detail: str | dict[str, Any] = ""


class Manifest(BaseModel):
    """Run manifest: the single source of truth for a run's status and artifacts."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    run_id: str
    name: str
    status: RunStatus = RunStatus.created
    synthetic: bool
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    config: dict[str, Any]
    config_hash: str
    seeds: dict[str, Any] = Field(default_factory=dict)
    provenance: dict[str, Any] = Field(default_factory=dict)
    artifacts: dict[str, ArtifactRecord] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    checks: dict[str, CheckResult] = Field(default_factory=dict)
    completed_trajectories: list[str] = Field(default_factory=list)
    error: str | None = None
