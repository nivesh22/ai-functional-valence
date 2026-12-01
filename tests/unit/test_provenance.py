from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from functional_valence import SCHEMA_VERSION, __version__
from functional_valence import provenance as prov_mod
from functional_valence.config import RunConfig
from functional_valence.provenance import collect_provenance, git_info

REQUIRED = {
    "package_version",
    "schema_version",
    "python_version",
    "platform",
    "torch_version",
    "transformers_version",
    "numpy_version",
    "cuda_available",
    "torch_cuda_version",
    "cudnn_version",
    "gpu_name",
    "gpu_total_memory_bytes",
    "nvidia_driver_version",
    "git",
    "config_hash",
    "model_metadata",
    "timestamp_utc",
}


def test_collect_provenance_required_keys_and_json() -> None:
    cfg = RunConfig(name="t", synthetic=True, model={"adapter": "mock"})
    p = collect_provenance(cfg, model_metadata={"name": "mock", "layers": 2})
    assert set(p) >= REQUIRED
    assert p["package_version"] == __version__
    assert p["schema_version"] == SCHEMA_VERSION
    assert p["config_hash"] == cfg.config_hash()
    assert p["model_metadata"] == {"name": "mock", "layers": 2}
    assert set(p["git"]) == {"commit", "dirty"}
    json.dumps(p)


def test_collect_provenance_without_config() -> None:
    p = collect_provenance()
    assert p["config_hash"] is None
    assert p["model_metadata"] == {}
    json.dumps(p)


def test_missing_tools_do_not_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("tool not installed")

    monkeypatch.setattr(subprocess, "run", boom)
    assert prov_mod.nvidia_driver_version() is None
    assert git_info(Path(".")) == {"commit": None, "dirty": None}
    p = collect_provenance()
    assert p["nvidia_driver_version"] is None
    assert p["git"] == {"commit": None, "dirty": None}


def test_timeout_does_not_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    def slow(*args: object, **kwargs: object) -> None:
        raise subprocess.TimeoutExpired(cmd="x", timeout=1)

    monkeypatch.setattr(subprocess, "run", slow)
    assert prov_mod.nvidia_driver_version() is None


def test_git_info_non_repo(tmp_path: Path) -> None:
    info = git_info(tmp_path)
    # tmp_path is typically outside any repo; either way the shape is fixed and no raise.
    assert set(info) == {"commit", "dirty"}
