"""Reproducible seeding.

Sub-seeds for environment, sampling and assignment are derived from a single root seed with
:func:`derive_seed`. :func:`seed_everything` seeds the global RNGs and records which determinism
flags were actually applied. GPU kernels may still be nondeterministic: we record the settings,
we do not promise bitwise equality.
"""

from __future__ import annotations

import hashlib
import os
import random
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

MAX_SEED = 2**31 - 1
GPU_NONDETERMINISM_NOTE = (
    "Determinism flags are recorded, not guaranteed: some CUDA/cuDNN kernels remain "
    "nondeterministic, so bitwise equality across runs or hardware is not promised."
)


def derive_seed(root_seed: int, *names: str | int) -> int:
    """Deterministically derive a sub-seed in ``[0, 2**31 - 1]`` from a root seed and names."""
    parts = [f"{type(root_seed).__name__}:{int(root_seed)}"]
    parts += [f"{type(n).__name__}:{n}" for n in names]
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (MAX_SEED + 1)


def seed_everything(seed: int, deterministic: bool = True) -> dict[str, Any]:
    """Seed ``random``, numpy and torch (and CUDA if present); return a manifest of what was set."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    manifest: dict[str, Any] = {
        "seed": int(seed),
        "deterministic_requested": deterministic,
        "python_random": True,
        "numpy": True,
        "torch": False,
        "torch_version": None,
        "cuda_available": False,
        "cuda_seeded": False,
        "cudnn_deterministic": None,
        "cudnn_benchmark": None,
        "deterministic_algorithms": None,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "notes": GPU_NONDETERMINISM_NOTE,
    }
    if deterministic and "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        manifest["cublas_workspace_config"] = ":4096:8"
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is expected but optional
        return manifest

    torch.manual_seed(seed)
    manifest["torch"] = True
    manifest["torch_version"] = torch.__version__
    cuda = torch.cuda.is_available()
    manifest["cuda_available"] = cuda
    if cuda:
        torch.cuda.manual_seed_all(seed)
        manifest["cuda_seeded"] = True
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    manifest["cudnn_deterministic"] = bool(torch.backends.cudnn.deterministic)
    manifest["cudnn_benchmark"] = bool(torch.backends.cudnn.benchmark)
    manifest["deterministic_algorithms"] = bool(torch.are_deterministic_algorithms_enabled())
    return manifest


class SeedManifest(BaseModel):
    """Root seed, derived sub-seeds and determinism settings for a run."""

    model_config = ConfigDict(extra="forbid")

    root_seed: int
    sub_seeds: dict[str, int] = Field(default_factory=dict)
    deterministic: dict[str, Any] = Field(default_factory=dict)
    notes: str = GPU_NONDETERMINISM_NOTE


def build_seed_manifest(
    root_seed: int, names: list[str], deterministic: dict[str, Any] | None = None
) -> SeedManifest:
    """Derive one sub-seed per name; optionally attach a :func:`seed_everything` manifest."""
    return SeedManifest(
        root_seed=root_seed,
        sub_seeds={n: derive_seed(root_seed, n) for n in names},
        deterministic=deterministic or {},
    )
