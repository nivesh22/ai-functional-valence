"""Read-only residual-stream capture hooks for decoder-only transformers.

Boundary semantics (see :class:`~functional_valence.config.CaptureSpec`):

- ``"pre"``  at layer ``i``: the residual stream entering decoder block ``i``.
  Equals HF ``output_hidden_states`` entry ``hidden_states[i]``.
- ``"post"`` at layer ``i``: the residual stream leaving decoder block ``i``.
  Equals ``hidden_states[i + 1]`` for every layer except the last: in transformers 4.57
  (``check_model_inputs(tie_last_hidden_states=True)``) ``hidden_states[-1]`` is replaced by
  ``last_hidden_state``, i.e. the output *after* the final RMSNorm. Our ``"post"`` capture of
  the last layer is always the raw pre-norm residual.

Hooks never modify tensors (they return None), capture only the first forward call per spec
(the prompt/prefill pass during ``generate``), and are removed in ``finally``.
"""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch

from functional_valence.activations.tokens import select_positions
from functional_valence.config import CaptureSpec
from functional_valence.models.base import Capture, resolve_layer


class NonFiniteActivationError(RuntimeError):
    """A captured activation contained NaN or Inf."""


class CaptureError(RuntimeError):
    """A capture hook did not fire or failed during the forward pass."""


def get_decoder_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    """Return the decoder block list (``model.model.layers`` for Qwen3/Llama-style models)."""
    inner = getattr(model, "model", None)
    layers = getattr(inner, "layers", None) if inner is not None else None
    if isinstance(layers, torch.nn.ModuleList) and len(layers) > 0:
        return layers
    found = {
        "model_type": type(model).__name__,
        "has .model": inner is not None,
        ".model type": type(inner).__name__ if inner is not None else None,
        ".model.layers type": type(layers).__name__ if layers is not None else None,
        "top-level children": [name for name, _ in model.named_children()],
    }
    raise TypeError(
        "Unsupported architecture: expected a non-empty torch.nn.ModuleList at "
        f"model.model.layers (Qwen3/Llama-style). Found: {found}"
    )


def _hidden_size(model: torch.nn.Module) -> int | None:
    config = getattr(model, "config", None)
    size = getattr(config, "hidden_size", None)
    return int(size) if size is not None else None


class CaptureSession:
    """Collects one :class:`Capture` per spec from the first forward call of each hooked layer."""

    def __init__(
        self,
        specs: Sequence[CaptureSpec],
        resolved_layers: Sequence[int],
        attention_mask: torch.Tensor | None,
        hidden_size: int | None,
    ) -> None:
        self.specs = tuple(specs)
        self.resolved_layers = tuple(resolved_layers)
        self.attention_mask = attention_mask
        self.hidden_size = hidden_size
        self.call_counts = [0] * len(self.specs)
        self._captures: list[Capture | None] = [None] * len(self.specs)
        self._error: BaseException | None = None

    def _record(self, slot: int, tensor: Any) -> None:
        self.call_counts[slot] += 1
        if self.call_counts[slot] > 1:
            return  # decode steps during generate(); only the prefill pass is captured
        spec = self.specs[slot]
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(
                f"layer {self.resolved_layers[slot]} {spec.boundary}: expected a Tensor, "
                f"got {type(tensor).__name__}"
            )
        if tensor.dim() != 3:
            raise ValueError(
                f"layer {self.resolved_layers[slot]} {spec.boundary}: expected 3-D "
                f"[batch, seq, hidden], got shape {tuple(tensor.shape)}"
            )
        batch, seq, hidden = tensor.shape
        if self.hidden_size is not None and hidden != self.hidden_size:
            raise ValueError(
                f"layer {self.resolved_layers[slot]} {spec.boundary}: hidden dim {hidden} != "
                f"model hidden_size {self.hidden_size}"
            )
        mask = self.attention_mask
        if mask is not None and tuple(mask.shape) != (batch, seq):
            raise ValueError(
                f"attention_mask shape {tuple(mask.shape)} does not match activation "
                f"[batch, seq] = {(batch, seq)}"
            )
        if mask is None and batch != 1:
            raise ValueError("attention_mask is required for batched capture (batch > 1)")
        positions = select_positions(mask, spec, seq_len=seq)
        with torch.no_grad():
            rows = torch.arange(batch, device=tensor.device)
            selected = tensor.detach()[rows, positions.to(tensor.device)]
            vectors = selected.to("cpu", torch.float32).numpy().copy()
        if not np.isfinite(vectors).all():
            raise NonFiniteActivationError(
                f"non-finite activation at layer {self.resolved_layers[slot]} "
                f"boundary={spec.boundary} positions={positions.tolist()}"
            )
        self._captures[slot] = Capture(
            spec=spec,
            resolved_layer=self.resolved_layers[slot],
            vectors=vectors,
            token_positions=tuple(int(p) for p in positions.tolist()),
        )

    def _safe_record(self, slot: int, tensor: Any) -> None:
        try:
            self._record(slot, tensor)
        except BaseException as exc:  # re-raised from the hook; also kept for results()
            if self._error is None:
                self._error = exc
            raise

    def results(self) -> tuple[Capture, ...]:
        """Return captures in spec order; raise if any hook failed or never fired."""
        if self._error is not None:
            raise self._error
        missing = [i for i, c in enumerate(self._captures) if c is None]
        if missing:
            raise CaptureError(
                f"capture hooks for spec indices {missing} did not fire; was a forward pass run "
                "inside the capture_residual() block?"
            )
        return tuple(c for c in self._captures if c is not None)


@contextmanager
def capture_residual(
    model: torch.nn.Module,
    specs: Sequence[CaptureSpec],
    attention_mask: torch.Tensor | None,
) -> Iterator[CaptureSession]:
    """Register read-only residual hooks for ``specs``; always remove them on exit.

    Run exactly one forward (or one ``generate``) call inside the block, then call
    ``session.results()``.
    """
    layers = get_decoder_layers(model)
    num_layers = len(layers)
    resolved = [resolve_layer(s.layer, num_layers) for s in specs]
    session = CaptureSession(specs, resolved, attention_mask, _hidden_size(model))
    handles: list[torch.utils.hooks.RemovableHandle] = []
    try:
        for slot, (spec, layer_idx) in enumerate(zip(specs, resolved, strict=True)):
            layer = layers[layer_idx]
            if spec.boundary == "pre":

                def pre_hook(
                    module: torch.nn.Module,
                    args: tuple[Any, ...],
                    kwargs: dict[str, Any],
                    _slot: int = slot,
                ) -> None:
                    hs = args[0] if args else kwargs.get("hidden_states")
                    session._safe_record(_slot, hs)
                    return None

                handles.append(layer.register_forward_pre_hook(pre_hook, with_kwargs=True))
            else:

                def post_hook(
                    module: torch.nn.Module,
                    args: tuple[Any, ...],
                    output: Any,
                    _slot: int = slot,
                ) -> None:
                    hs = output[0] if isinstance(output, tuple) else output
                    session._safe_record(_slot, hs)
                    return None

                handles.append(layer.register_forward_hook(post_hook))
        yield session
    finally:
        for handle in handles:
            handle.remove()


def _hook_dicts(module: torch.nn.Module) -> dict[str, dict[Any, Any]]:
    names = (
        "_forward_hooks",
        "_forward_pre_hooks",
        "_forward_hooks_with_kwargs",
        "_forward_pre_hooks_with_kwargs",
        "_forward_hooks_always_called",
    )
    return {n: getattr(module, n) for n in names if isinstance(getattr(module, n, None), dict)}


def count_hooks(model: torch.nn.Module) -> int:
    """Number of forward / forward-pre hooks registered on ``model`` and its submodules."""
    total = 0
    for module in model.modules():
        dicts = _hook_dicts(module)
        total += len(dicts.get("_forward_hooks", {})) + len(dicts.get("_forward_pre_hooks", {}))
    return total


def assert_no_hooks(model: torch.nn.Module) -> None:
    """Raise RuntimeError if any module has a forward or forward-pre hook (or hook-kwargs entry)."""
    offenders: list[str] = []
    for name, module in model.named_modules():
        for dict_name, d in _hook_dicts(module).items():
            if d:
                offenders.append(f"{name or '<root>'}.{dict_name}={len(d)}")
    if offenders:
        raise RuntimeError(f"model has leftover hooks: {', '.join(offenders)}")


_CHECKSUM_CHUNK = 1 << 24  # elements per reduction chunk (~128 MiB as float64)


def parameter_checksum(model: torch.nn.Module) -> str:
    """Deterministic sha256 digest over (name, shape, dtype, float64 sum, sum of squares, abs sum).

    Reductions run on the parameter's device in fixed-size chunks (bounded extra memory); only
    three scalars per parameter are moved to CPU. Intended to detect accidental weight mutation
    (e.g. by hooks), not as a cryptographic or collision-resistant fingerprint: permutations of
    values within a tensor are not detected.
    """
    names: list[tuple[str, tuple[int, ...], str]] = []
    stats: list[torch.Tensor] = []
    with torch.no_grad():
        for name, param in model.named_parameters():
            acc = torch.zeros(3, dtype=torch.float64, device=param.device)
            for chunk in param.detach().reshape(-1).split(_CHECKSUM_CHUNK):
                c = chunk.to(torch.float64)
                acc += torch.stack([c.sum(), (c * c).sum(), c.abs().sum()])
            stats.append(acc.cpu())
            names.append((name, tuple(param.shape), str(param.dtype)))
    digest = hashlib.sha256()
    for (name, shape, dtype), s in zip(names, stats, strict=True):
        digest.update(f"{name}|{shape}|{dtype}|".encode())
        digest.update(struct.pack("<3d", *(float(x) for x in s.tolist())))
    return digest.hexdigest()
