"""Software/hardware provenance collection. Never raises because an optional tool is missing."""

from __future__ import annotations

import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from functional_valence import SCHEMA_VERSION, __version__
from functional_valence.config import RunConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
_TIMEOUT_S = 10.0


def _run(cmd: list[str], cwd: Path | None = None) -> str | None:
    try:
        out = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip()


def _pkg_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None
    except Exception:  # noqa: BLE001 - provenance must not raise
        return None


def git_info(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Return ``{"commit": str|None, "dirty": bool|None}`` for ``repo_root``."""
    commit = _run(["git", "rev-parse", "HEAD"], cwd=repo_root)
    if commit is None:
        return {"commit": None, "dirty": None}
    status = _run(["git", "status", "--porcelain"], cwd=repo_root)
    return {"commit": commit, "dirty": None if status is None else bool(status)}


def nvidia_driver_version() -> str | None:
    """Driver version via ``nvidia-smi``; None if unavailable."""
    out = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    if not out:
        return None
    return out.splitlines()[0].strip() or None


def _torch_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "torch_version": None,
        "cuda_available": False,
        "torch_cuda_version": None,
        "cudnn_version": None,
        "gpu_name": None,
        "gpu_total_memory_bytes": None,
    }
    try:
        import torch
    except Exception:  # noqa: BLE001
        return info
    try:
        info["torch_version"] = torch.__version__
        info["torch_cuda_version"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cudnn_version"] = (
            torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
        )
        if info["cuda_available"]:
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["gpu_total_memory_bytes"] = int(props.total_memory)
    except Exception:  # noqa: BLE001
        pass
    return info


def collect_provenance(
    config: RunConfig | None = None, model_metadata: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Collect a JSON-serializable provenance record for a run."""
    prov: dict[str, Any] = {
        "package_version": __version__,
        "schema_version": SCHEMA_VERSION,
        "python_version": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy_version": _pkg_version("numpy"),
        "transformers_version": _pkg_version("transformers"),
        "pandas_version": _pkg_version("pandas"),
    }
    prov.update(_torch_info())
    prov["nvidia_driver_version"] = nvidia_driver_version() if prov["cuda_available"] else None
    prov["git"] = git_info(REPO_ROOT)
    try:
        prov["config_hash"] = config.config_hash() if config is not None else None
    except Exception:  # noqa: BLE001
        prov["config_hash"] = None
    prov["model_metadata"] = dict(model_metadata) if model_metadata else {}
    prov["timestamp_utc"] = datetime.now(UTC).isoformat()
    return prov
