"""Build the configured :class:`~functional_valence.models.base.ModelAdapter`."""

from __future__ import annotations

from functional_valence.config import RunConfig
from functional_valence.models.base import ModelAdapter
from functional_valence.models.mock import MockAdapter


def build_adapter(cfg: RunConfig, local_files_only: bool = True) -> ModelAdapter:
    """Dispatch on ``cfg.model.adapter``: ``mock`` (torch-free), ``tiny`` or ``hf``.

    ``hf`` loads from the local cache only unless ``local_files_only=False``.
    """
    kind = cfg.model.adapter
    if kind == "mock":
        return MockAdapter(
            num_layers=cfg.model.tiny_num_layers,
            hidden_size=cfg.model.tiny_hidden_size,
            seed=cfg.seed,
            max_context_tokens=cfg.limits.max_context_tokens,
        )
    if kind in ("tiny", "hf"):
        from functional_valence.models.hf import HFAdapter

        return HFAdapter.from_config(
            cfg.model, cfg.limits, local_files_only=local_files_only, seed=cfg.seed
        )
    raise ValueError(f"unknown adapter kind {kind!r}")
