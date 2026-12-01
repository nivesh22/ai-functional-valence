"""Model adapters: shared contract, torch-free mock, tiny random-init Qwen3 and the HF adapter.

``HFAdapter``, ``build_adapter`` and the memory helpers import torch (and the capture hooks,
which import :mod:`functional_valence.models.base`), so they are loaded lazily to keep
``import functional_valence.models`` torch-free and free of import cycles.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from functional_valence.models.base import (
    Capture,
    ForwardResult,
    GenerationResult,
    Message,
    ModelAdapter,
    Timings,
    resolve_layer,
)
from functional_valence.models.mock import MockAdapter
from functional_valence.models.tiny import ByteTokenizer, build_tiny_qwen3

if TYPE_CHECKING:
    from functional_valence.models.factory import build_adapter
    from functional_valence.models.hf import HFAdapter
    from functional_valence.models.memory import gpu_memory_snapshot, measure, reset_peak

_LAZY = {
    "HFAdapter": "functional_valence.models.hf",
    "build_adapter": "functional_valence.models.factory",
    "gpu_memory_snapshot": "functional_valence.models.memory",
    "measure": "functional_valence.models.memory",
    "reset_peak": "functional_valence.models.memory",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        import importlib

        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ByteTokenizer",
    "Capture",
    "ForwardResult",
    "GenerationResult",
    "HFAdapter",
    "Message",
    "MockAdapter",
    "ModelAdapter",
    "Timings",
    "build_adapter",
    "build_tiny_qwen3",
    "gpu_memory_snapshot",
    "measure",
    "reset_peak",
    "resolve_layer",
]
