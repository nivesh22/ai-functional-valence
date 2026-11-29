"""Torch-free deterministic MockAdapter for pipeline tests. All outputs are synthetic."""

from __future__ import annotations

import hashlib
import time

import numpy as np

from functional_valence.config import CaptureSpec, GenerationConfig
from functional_valence.models.base import (
    Capture,
    ForwardResult,
    GenerationResult,
    Message,
    Timings,
    resolve_layer,
)
from functional_valence.models.tiny import ByteTokenizer

_PRINTABLE = list(range(0x20, 0x7F))  # printable ASCII bytes


def _digest(*parts: object) -> bytes:
    h = hashlib.sha256()
    for part in parts:
        h.update(repr(part).encode("utf-8"))
        h.update(b"\x00")
    return h.digest()


class MockAdapter:
    """Implements :class:`~functional_valence.models.base.ModelAdapter` without any model.

    Generated tokens and captured vectors are pure functions of (seed, prompt ids, spec).
    """

    def __init__(
        self,
        num_layers: int = 4,
        hidden_size: int = 16,
        seed: int = 0,
        max_context_tokens: int = 2048,
    ) -> None:
        if num_layers <= 0 or hidden_size <= 0 or max_context_tokens <= 0:
            raise ValueError("num_layers, hidden_size and max_context_tokens must be positive")
        self._num_layers = num_layers
        self._hidden_size = hidden_size
        self._seed = seed
        self._max_context_tokens = max_context_tokens
        self.tokenizer = ByteTokenizer()

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def hidden_size(self) -> int:
        return self._hidden_size

    def metadata(self) -> dict[str, object]:
        return {
            "adapter": "mock",
            "synthetic": True,
            "model_name": "mock",
            "revision": None,
            "dtype": "float32",
            "device": "cpu",
            "tokenizer": self.tokenizer.name_or_path,
            "num_layers": self._num_layers,
            "hidden_size": self._hidden_size,
            "seed": self._seed,
            "max_context_tokens": self._max_context_tokens,
        }

    def _check_context(self, n_tokens: int, what: str) -> None:
        if n_tokens > self._max_context_tokens:
            raise ValueError(
                f"{what} length {n_tokens} exceeds max_context_tokens={self._max_context_tokens}"
            )

    def encode_messages(self, messages: list[Message]) -> list[int]:
        ids = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        self._check_context(len(ids), "prompt")
        return ids

    def _capture(self, token_ids: list[int], spec: CaptureSpec) -> Capture:
        layer = resolve_layer(spec.layer, self._num_layers)
        n = len(token_ids)
        if n == 0:
            raise IndexError("cannot capture from an empty sequence")
        if spec.token == "last":
            pos = n - 1
        else:
            assert spec.token_index is not None
            pos = spec.token_index + n if spec.token_index < 0 else spec.token_index
            if not 0 <= pos < n:
                raise IndexError(f"token_index {spec.token_index} out of range for {n} tokens")
        seed_bytes = _digest("capture", self._seed, layer, spec.boundary, tuple(token_ids), pos)
        rng = np.random.default_rng(int.from_bytes(seed_bytes[:16], "little"))
        vec = rng.standard_normal((1, self._hidden_size)).astype(np.float32)
        return Capture(spec=spec, resolved_layer=layer, vectors=vec, token_positions=(pos,))

    def generate(
        self,
        messages: list[Message],
        generation_config: GenerationConfig,
        capture_specs: tuple[CaptureSpec, ...] = (),
        intervention_spec: object | None = None,
    ) -> GenerationResult:
        if intervention_spec is not None:
            raise NotImplementedError("interventions are not implemented (Milestone 4)")
        start = time.perf_counter()
        prompt = self.encode_messages(messages)
        n_new = generation_config.max_new_tokens
        self._check_context(len(prompt) + n_new, "prompt + max_new_tokens")
        captures = tuple(self._capture(prompt, s) for s in capture_specs)
        prefill_end = time.perf_counter()
        stream = b""
        counter = 0
        while len(stream) < n_new:
            stream += _digest(
                "generate", self._seed, generation_config.seed, tuple(prompt), counter
            )
            counter += 1
        new_ids = tuple(_PRINTABLE[b % len(_PRINTABLE)] for b in stream[:n_new])
        end = time.perf_counter()
        return GenerationResult(
            text=self.tokenizer.decode(new_ids),
            prompt_token_ids=tuple(prompt),
            new_token_ids=new_ids,
            captures=captures,
            timings=Timings(
                total_ms=(end - start) * 1000.0,
                prefill_ms=(prefill_end - start) * 1000.0,
                decode_ms=(end - prefill_end) * 1000.0,
                new_tokens=len(new_ids),
            ),
        )

    def forward_capture(
        self, token_ids: list[int], capture_specs: tuple[CaptureSpec, ...]
    ) -> ForwardResult:
        start = time.perf_counter()
        self._check_context(len(token_ids), "token_ids")
        captures = tuple(self._capture(list(token_ids), s) for s in capture_specs)
        total = (time.perf_counter() - start) * 1000.0
        return ForwardResult(
            token_ids=tuple(token_ids), captures=captures, timings=Timings(total_ms=total)
        )
