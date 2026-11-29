"""Opt-in GPU integration tests on the real, locally cached Qwen3-1.7B (FV_RUN_GPU=1)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch

from functional_valence.config import load_config
from functional_valence.experiments.smoke import run_smoke
from functional_valence.runstore import RunStatus, RunStore

pytestmark = pytest.mark.gpu

REPO = Path(__file__).resolve().parents[2]
LOCAL_CFG = REPO / "configs" / "local.yaml"
PEAK_LIMIT_MIB = 7.5 * 1024


@pytest.fixture(scope="module")
def smoke_run(tmp_path_factory: pytest.TempPathFactory) -> RunStore:
    if not torch.cuda.is_available():
        pytest.fail("FV_RUN_GPU=1 but CUDA is unavailable")
    cfg = load_config(LOCAL_CFG)
    cfg = cfg.model_copy(update={"runs_dir": str(tmp_path_factory.mktemp("runs"))})
    return RunStore.open(run_smoke(cfg))


def test_full_smoke_passes(smoke_run: RunStore) -> None:
    man = smoke_run.manifest
    assert man.status == RunStatus.done, man.error
    assert man.synthetic is False
    assert man.checks and all(c.passed for c in man.checks.values()), man.checks
    meta = man.provenance["model_metadata"]
    assert meta["revision"] == load_config(LOCAL_CFG).model.revision
    assert meta["num_layers"] == 28 and meta["hidden_size"] == 2048
    caps = smoke_run.load_arrays("smoke_captures")
    assert set(caps) == {f"L{i}_{b}" for i in (0, 14, 27) for b in ("pre", "post")}
    assert all(v.shape == (2048,) for v in caps.values())


def test_peak_memory_under_budget(smoke_run: RunStore) -> None:
    metrics = smoke_run.manifest.metrics
    assert metrics["long_ctx_tokens"] == 1900
    assert metrics["peak_reserved_mib_overall"] < PEAK_LIMIT_MIB
    assert metrics["peak_allocated_mib_overall"] < PEAK_LIMIT_MIB


def test_chat_template_non_thinking() -> None:
    from functional_valence.models.hf import HFAdapter

    cfg = load_config(LOCAL_CFG)
    assert cfg.model.enable_thinking is False
    adapter = HFAdapter.from_config(cfg.model, cfg.limits)
    try:
        msgs = [{"role": "user", "content": cfg.smoke.prompt}]
        rendered = adapter.render_chat(msgs)
        # Qwen3 non-thinking mode emits an *empty* think block after the generation prompt.
        blocks = re.findall(r"<think>(.*?)</think>", rendered, flags=re.S)
        assert blocks and all(b.strip() == "" for b in blocks), rendered
        assert rendered.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        ids = adapter.encode_messages(msgs)
        assert adapter.tokenizer.decode(ids) == rendered
        result = adapter.generate(msgs, cfg.generation)
        assert "<think>" not in result.text and "</think>" not in result.text
    finally:
        adapter.close()
