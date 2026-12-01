"""GPU memory snapshots and a timing/peak-memory measurement context manager.

On CPU-only machines every memory figure is ``0.0`` and device fields are ``None``; timings are
still measured. All memory values are MiB (2**20 bytes).
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch

_MIB = float(1 << 20)


def _cuda() -> bool:
    return bool(torch.cuda.is_available())


def synchronize() -> None:
    """``torch.cuda.synchronize()`` if CUDA is available, else no-op."""
    if _cuda():
        torch.cuda.synchronize()


def gpu_memory_snapshot() -> dict[str, Any]:
    """Current/peak allocated and reserved memory (MiB), total memory and device name."""
    if not _cuda():
        return {
            "cuda": False,
            "device_name": None,
            "total_mib": None,
            "allocated_mib": 0.0,
            "reserved_mib": 0.0,
            "max_allocated_mib": 0.0,
            "max_reserved_mib": 0.0,
        }
    props = torch.cuda.get_device_properties(0)
    return {
        "cuda": True,
        "device_name": props.name,
        "total_mib": round(props.total_memory / _MIB, 1),
        "allocated_mib": round(torch.cuda.memory_allocated() / _MIB, 1),
        "reserved_mib": round(torch.cuda.memory_reserved() / _MIB, 1),
        "max_allocated_mib": round(torch.cuda.max_memory_allocated() / _MIB, 1),
        "max_reserved_mib": round(torch.cuda.max_memory_reserved() / _MIB, 1),
    }


def reset_peak() -> None:
    """Reset CUDA peak-memory counters (no-op on CPU)."""
    if _cuda():
        torch.cuda.reset_peak_memory_stats()


@dataclass
class Measurement:
    """Filled in when the :func:`measure` block exits (also on exceptions)."""

    label: str
    elapsed_ms: float = 0.0
    peak_allocated_mib: float = 0.0
    peak_reserved_mib: float = 0.0
    snapshot: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "peak_allocated_mib": self.peak_allocated_mib,
            "peak_reserved_mib": self.peak_reserved_mib,
        }


@contextmanager
def measure(label: str = "") -> Iterator[Measurement]:
    """Reset peak counters, time the block (CUDA-synchronized) and record peak memory.

    Resetting peak counters means nested or interleaved measurements see only their own block.
    """
    m = Measurement(label=label)
    synchronize()
    reset_peak()
    start = time.perf_counter()
    try:
        yield m
    finally:
        synchronize()
        m.elapsed_ms = (time.perf_counter() - start) * 1000.0
        snap = gpu_memory_snapshot()
        m.snapshot = snap
        m.peak_allocated_mib = float(snap["max_allocated_mib"])
        m.peak_reserved_mib = float(snap["max_reserved_mib"])
