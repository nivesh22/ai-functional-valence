"""Milestone 4 residual-stream interventions (R08): target suppression, orthogonal sham, no-op.

Definition (see :class:`~functional_valence.config.InterventionPlan`): at every layer ``l`` in
``intervention_layers`` (``"post"`` boundary = output of ``model.model.layers[l]``), at an
explicit list of absolute token positions only, ADD

- target: ``delta_l = -k * norm_l * unit(B_l)``
- sham:   ``delta_l = -k * norm_l * s_l`` with ``s_l`` a fixed random unit vector orthogonal
  to ``B_l`` (seeded per layer, see :func:`make_sham_vector`)
- noop:   ``delta_l = 0`` (the same hooks are registered and fire; nothing changes)

so target and sham are norm-matched by construction. ``duration="history_only"``: hooks are
registered for the teacher-forced history pass and removed before any continuation /
decision-time forward (see :mod:`functional_valence.steering.replay`).

Hooks never touch weights. Each hook adds ``delta`` only on forward calls whose
``cache_position`` covers ALL intervened positions (the history pass or a full single forward);
a call covering none of them is left untouched (e.g. a cached continuation pass) and a call
covering only some raises (ambiguous). The addition is done in float32 and cast back to the
model dtype once (one rounding in bf16).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator

from functional_valence.activations.hooks import assert_no_hooks, get_decoder_layers
from functional_valence.config import InterventionMode
from functional_valence.models.base import resolve_layer
from functional_valence.seeding import derive_seed

ORTHO_TOL = 1e-6
UNIT_TOL = 1e-6


class InterventionError(RuntimeError):
    """An intervention hook was misused or a manipulation invariant failed."""


# ============================================================================================
# Spec
# ============================================================================================


class VectorRef(BaseModel):
    """Per-layer direction used to build ``delta_l`` (referenced, never inlined)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    layer: int = Field(ge=0)
    direction_id: str
    vectors_sha256: str
    norm: float = Field(gt=0)  # norm_l: class-mean-difference norm of B_l


class InterventionSpec(BaseModel):
    """What is applied, where and for how long. Same layers/positions/norm for every mode."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: InterventionMode
    k: float = Field(ge=0)  # dose multiplier, in units of norm_l
    layers: tuple[int, ...]
    vectors: tuple[VectorRef, ...]
    positions: tuple[int, ...]  # absolute token indices in the full prompt (explicit list)
    boundary: Literal["post"] = "post"
    # Hooks are removed before the continuation / decision-time forward.
    duration: Literal["history_only"] = "history_only"
    sham_seed: int | None = None  # required for mode == "sham"

    @model_validator(mode="after")
    def _check(self) -> InterventionSpec:
        if not self.layers or list(self.layers) != sorted(set(self.layers)):
            raise ValueError("layers must be non-empty, sorted and unique")
        if tuple(v.layer for v in self.vectors) != self.layers:
            raise ValueError("vectors must give exactly one VectorRef per layer, in layer order")
        if not self.positions or list(self.positions) != sorted(set(self.positions)):
            raise ValueError("positions must be non-empty, sorted and unique")
        if self.positions[0] < 0:
            raise ValueError("positions must be non-negative absolute indices")
        if self.mode == "sham" and self.sham_seed is None:
            raise ValueError("mode='sham' requires sham_seed")
        return self

    @property
    def intervention_id(self) -> str:
        """Stable short id (sha256 of the canonical JSON)."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True).encode()
        return f"iv-{self.mode}-{hashlib.sha256(payload).hexdigest()[:16]}"


# ============================================================================================
# Vectors
# ============================================================================================


def _unit64(v: np.ndarray, name: str) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    if v.ndim != 1 or not np.all(np.isfinite(v)):
        raise ValueError(f"{name} must be a finite 1-D vector")
    n = float(np.linalg.norm(v))
    if abs(n - 1.0) > UNIT_TOL:
        raise ValueError(f"{name} must be unit-norm, got ||v||={n}")
    return v / n


def make_sham_vector(unit_b: np.ndarray, seed: int) -> np.ndarray:
    """Random Gaussian unit vector Gram-Schmidt-orthogonalised to ``unit_b`` (float64).

    ``seed`` seeds ``np.random.Generator(PCG64(seed))`` directly; per-layer seeds are derived by
    :func:`intervention_vectors` as ``derive_seed(sham_seed, "sham", layer)``.
    """
    u = _unit64(unit_b, "unit_b")
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    g = rng.standard_normal(size=(u.shape[0],))
    for _ in range(2):  # twice for numerical stability
        g = np.asarray(g - u * float(g @ u), dtype=np.float64)
    g = g / float(np.linalg.norm(g))
    dot = float(g @ u)
    if abs(dot) >= ORTHO_TOL:
        raise InterventionError(f"sham vector not orthogonal to B: |dot|={abs(dot):.3e}")
    return g


def sham_layer_seed(sham_seed: int, layer: int) -> int:
    return derive_seed(sham_seed, "sham", int(layer))


def intervention_vectors(
    mode: InterventionMode,
    b_units: Mapping[int, np.ndarray],
    b_norms: Mapping[int, float],
    k: float,
    sham_seed: int | None,
) -> dict[int, np.ndarray]:
    """Per-layer ``delta_l`` (float64): target ``-k*norm_l*unit_l``, sham ``-k*norm_l*sham_l``,
    noop zeros. Target and sham are norm-matched (``||delta_l|| = k*norm_l``, asserted)."""
    if set(b_units) != set(b_norms):
        raise ValueError(f"b_units layers {sorted(b_units)} != b_norms layers {sorted(b_norms)}")
    if k < 0 or not np.isfinite(k):
        raise ValueError(f"k must be finite and >= 0, got {k}")
    if mode == "sham" and sham_seed is None:
        raise ValueError("mode='sham' requires sham_seed")
    out: dict[int, np.ndarray] = {}
    for layer in sorted(b_units):
        unit = _unit64(b_units[layer], f"b_units[{layer}]")
        norm = float(b_norms[layer])
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError(f"b_norms[{layer}] must be finite and > 0, got {norm}")
        if mode == "target":
            direction = unit
        elif mode == "sham":
            assert sham_seed is not None
            direction = make_sham_vector(unit, sham_layer_seed(sham_seed, layer))
        elif mode == "noop":
            direction = np.zeros_like(unit)
        else:
            raise ValueError(f"unknown mode {mode!r}")
        delta = -float(k) * norm * direction
        expected = 0.0 if mode == "noop" else float(k) * norm
        got = float(np.linalg.norm(delta))
        if not np.isclose(got, expected, rtol=1e-9, atol=1e-12):
            raise InterventionError(f"layer {layer}: ||delta||={got} != k*norm_l={expected}")
        out[layer] = delta
    return out


# ============================================================================================
# Hooks
# ============================================================================================


@dataclass
class LayerLog:
    """R08 log for one intervened layer (projections are raw dots on the B unit, mean over the
    intervened positions, measured on the actual tensors before and after the addition)."""

    layer: int
    delta_norm: float
    n_positions: int
    calls_applied: int = 0
    calls_skipped: int = 0
    pre_proj: float | None = None  # first applied call
    post_proj: float | None = None
    applied_change_norm: float | None = None  # mean over positions of ||h_post - h_pre||

    @property
    def proj_change(self) -> float | None:
        if self.pre_proj is None or self.post_proj is None:
            return None
        return self.post_proj - self.pre_proj

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "delta_norm": self.delta_norm,
            "n_positions": self.n_positions,
            "calls_applied": self.calls_applied,
            "calls_skipped": self.calls_skipped,
            "pre_proj": self.pre_proj,
            "post_proj": self.post_proj,
            "proj_change": self.proj_change,
            "applied_change_norm": self.applied_change_norm,
        }


@dataclass
class InterventionSession:
    logs: dict[int, LayerLog] = field(default_factory=dict)

    def as_dict(self) -> dict[int, dict[str, Any]]:
        return {layer: lg.to_dict() for layer, lg in sorted(self.logs.items())}

    def assert_applied(self) -> None:
        """Every hooked layer applied exactly one call (the history / full pass)."""
        bad = {lg.layer: lg.calls_applied for lg in self.logs.values() if lg.calls_applied != 1}
        if bad:
            raise InterventionError(f"intervention hooks applied != 1 time per layer: {bad}")


def _call_positions(kwargs: dict[str, Any], seq: int, device: torch.device) -> torch.Tensor:
    cp = kwargs.get("cache_position")
    if isinstance(cp, torch.Tensor):
        return cp.reshape(-1)
    pid = kwargs.get("position_ids")
    if isinstance(pid, torch.Tensor):
        return pid.reshape(-1, pid.shape[-1])[0]
    return torch.arange(seq, device=device)


@contextmanager
def apply_intervention(
    model: torch.nn.Module,
    deltas: Mapping[int, np.ndarray],
    positions: Sequence[int],
    log: bool = True,
    b_units: Mapping[int, np.ndarray] | None = None,
    check_no_hooks: bool = True,
) -> Iterator[InterventionSession]:
    """Register additive post-block hooks for ``deltas`` at absolute ``positions``.

    Yields an :class:`InterventionSession` whose ``logs`` hold, per layer, the delta norm, the
    number of applied/skipped calls and (if ``log`` and ``b_units`` has that layer) the mean
    projection onto ``b_units[l]`` at the intervened positions before and after the addition.
    Hooks are removed in ``finally``; on normal exit :func:`assert_no_hooks` is also checked
    (pass ``check_no_hooks=False`` when nesting inside another hook context, e.g. an outer
    ``capture_residual``; inner contexts must exit first).
    """
    pos_list = [int(p) for p in positions]
    if not pos_list or pos_list != sorted(set(pos_list)) or pos_list[0] < 0:
        raise ValueError("positions must be non-empty, sorted, unique and non-negative")
    layers = get_decoder_layers(model)
    n_layers = len(layers)
    hidden = int(getattr(model.config, "hidden_size", 0)) or None
    param = next(model.parameters())
    device = param.device
    pos_t = torch.tensor(pos_list, dtype=torch.long, device=device)
    session = InterventionSession()
    prepared: list[tuple[int, torch.Tensor, torch.Tensor | None]] = []
    for layer, delta in sorted(deltas.items()):
        resolved = resolve_layer(int(layer), n_layers)
        d = np.asarray(delta, dtype=np.float64)
        if d.ndim != 1 or (hidden is not None and d.shape[0] != hidden):
            raise ValueError(f"delta for layer {layer} has shape {d.shape}, expected ({hidden},)")
        if not np.all(np.isfinite(d)):
            raise ValueError(f"delta for layer {layer} is not finite")
        d_t = torch.as_tensor(d.copy(), dtype=torch.float32, device=device)
        u_t = None
        if log and b_units is not None and layer in b_units:
            u_t = torch.as_tensor(np.array(b_units[layer], dtype=np.float64), dtype=torch.float32,
                                  device=device)  # fmt: skip
        session.logs[resolved] = LayerLog(
            layer=resolved, delta_norm=float(np.linalg.norm(d)), n_positions=len(pos_list)
        )
        prepared.append((resolved, d_t, u_t))

    handles: list[torch.utils.hooks.RemovableHandle] = []
    try:
        for resolved, d_t, u_t in prepared:

            def hook(
                module: torch.nn.Module,
                args: tuple[Any, ...],
                kwargs: dict[str, Any],
                output: Any,
                _layer: int = resolved,
                _d: torch.Tensor = d_t,
                _u: torch.Tensor | None = u_t,
            ) -> Any:
                hs = output[0] if isinstance(output, tuple) else output
                if not isinstance(hs, torch.Tensor) or hs.dim() != 3:
                    raise InterventionError(f"layer {_layer}: unexpected output {type(hs)}")
                lg = session.logs[_layer]
                call_pos = _call_positions(kwargs, hs.shape[1], hs.device)
                match = call_pos.unsqueeze(0) == pos_t.to(call_pos.device).unsqueeze(1)
                found = match.any(dim=1)
                if not bool(found.any()):
                    lg.calls_skipped += 1
                    return None
                if not bool(found.all()):
                    raise InterventionError(
                        f"layer {_layer}: forward call covers only some intervened positions"
                    )
                idx = match.float().argmax(dim=1).to(hs.device)
                sel = hs[:, idx, :].float()
                new_sel = sel + _d
                new_hs = hs.clone()
                new_hs[:, idx, :] = new_sel.to(hs.dtype)
                lg.calls_applied += 1
                if log and lg.calls_applied == 1:
                    applied = new_hs[:, idx, :].float()
                    lg.applied_change_norm = float((applied - sel).norm(dim=-1).mean())
                    if _u is not None:
                        lg.pre_proj = float((sel @ _u).mean())
                        lg.post_proj = float((applied @ _u).mean())
                if isinstance(output, tuple):
                    return (new_hs, *output[1:])
                return new_hs

            handles.append(layers[resolved].register_forward_hook(hook, with_kwargs=True))
        yield session
    finally:
        for h in handles:
            h.remove()
    if check_no_hooks:
        assert_no_hooks(model)
