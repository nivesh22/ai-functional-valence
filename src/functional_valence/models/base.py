"""ModelAdapter contract shared by the real HF adapter, the tiny random-init adapter and the mock.

Adapters hold no hidden mutable cross-run state: each call is a pure function of its
arguments plus the (frozen) model weights. Generation and teacher-forced replay are
separate APIs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from functional_valence.config import CaptureSpec, GenerationConfig

Message = dict[str, str]  # {"role": "system"|"user"|"assistant", "content": str}


@dataclass(frozen=True)
class Capture:
    """One captured residual vector (or batch of vectors) for a single CaptureSpec."""

    spec: CaptureSpec
    resolved_layer: int  # non-negative layer index after resolving negatives
    vectors: np.ndarray  # float32, shape [batch, hidden]
    token_positions: tuple[int, ...]  # absolute positions in the (padded) input, per batch row


@dataclass(frozen=True)
class Timings:
    total_ms: float
    prefill_ms: float | None = None
    decode_ms: float | None = None
    new_tokens: int = 0

    @property
    def tokens_per_second(self) -> float | None:
        if self.decode_ms is None or self.decode_ms <= 0 or self.new_tokens == 0:
            return None
        return self.new_tokens / (self.decode_ms / 1000.0)


@dataclass(frozen=True)
class GenerationResult:
    text: str
    prompt_token_ids: tuple[int, ...]
    new_token_ids: tuple[int, ...]
    captures: tuple[Capture, ...] = ()  # captured on the prompt (prefill) forward pass
    timings: Timings = field(default_factory=lambda: Timings(total_ms=0.0))


@dataclass(frozen=True)
class ForwardResult:
    """Teacher-forced forward pass over fixed token IDs (no sampling)."""

    token_ids: tuple[int, ...]
    captures: tuple[Capture, ...]
    timings: Timings


@runtime_checkable
class ModelAdapter(Protocol):
    @property
    def num_layers(self) -> int: ...

    @property
    def hidden_size(self) -> int: ...

    def metadata(self) -> dict[str, object]:
        """Model name, revision, dtype, device, tokenizer name, adapter kind, synthetic flag."""
        ...

    def encode_messages(self, messages: list[Message]) -> list[int]:
        """Apply the chat template (with generation prompt) and tokenize. Enforces context limit."""
        ...

    def generate(
        self,
        messages: list[Message],
        generation_config: GenerationConfig,
        capture_specs: tuple[CaptureSpec, ...] = (),
        intervention_spec: object | None = None,  # Milestone 4; must be None for now
    ) -> GenerationResult: ...

    def forward_capture(
        self, token_ids: list[int], capture_specs: tuple[CaptureSpec, ...]
    ) -> ForwardResult: ...


def resolve_layer(layer: int, num_layers: int) -> int:
    """Resolve a possibly-negative layer index; raise on out-of-range."""
    resolved = layer + num_layers if layer < 0 else layer
    if not 0 <= resolved < num_layers:
        raise IndexError(f"layer {layer} out of range for model with {num_layers} layers")
    return resolved
