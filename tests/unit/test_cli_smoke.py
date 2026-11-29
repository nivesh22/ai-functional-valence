"""CLI, smoke run and HFAdapter guard rails on the tiny random-init model (CPU, no download)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from functional_valence.cli import main
from functional_valence.config import CaptureSpec, GenerationConfig, Limits, ModelConfig, RunConfig
from functional_valence.experiments import smoke as smoke_mod
from functional_valence.models import MockAdapter, build_adapter
from functional_valence.models.hf import HFAdapter
from functional_valence.models.memory import gpu_memory_snapshot, measure
from functional_valence.runstore import RunStatus, RunStore

REPO = Path(__file__).resolve().parents[2]
SMOKE_CFG = str(REPO / "configs" / "smoke.yaml")
EXPECTED_CHECKS = {
    "deterministic_repeat",
    "hook_noop_generation",
    "capture_shapes",
    "teacher_forced_matches_prefill",
    "layer_indexing",
    "weights_unchanged",
    "no_leaked_hooks",
}
MSGS = [{"role": "user", "content": "Describe a small grid world in one sentence."}]


def _tiny_cfg(**limits: int) -> tuple[ModelConfig, Limits]:
    return ModelConfig(adapter="tiny", name="tiny", dtype="float32", device="cpu"), Limits(**limits)


def _only_run(runs_dir: Path) -> RunStore:
    runs = [p for p in runs_dir.iterdir() if p.is_dir()]
    assert len(runs) == 1, runs
    return RunStore.open(runs[0])


def test_smoke_cli_tiny_passes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["smoke", "--config", SMOKE_CFG, "--runs-dir", str(tmp_path)]) == 0
    store = _only_run(tmp_path)
    man = store.manifest
    assert man.status == RunStatus.done
    assert man.synthetic is True
    assert set(man.checks) == EXPECTED_CHECKS
    assert all(c.passed for c in man.checks.values()), man.checks
    assert man.provenance["model_metadata"]["synthetic"] is True
    for metric in ("load_ms", "gen_tokens_per_sec", "short_prompt_tokens", "forward_ms"):
        assert metric in man.metrics
    caps = store.load_arrays("smoke_captures")
    # default layers for 2 layers: {0, 1}; boundaries pre/post
    assert set(caps) == {"L0_pre", "L0_post", "L1_pre", "L1_post"}
    assert all(v.shape == (64,) and v.dtype == np.float32 for v in caps.values())
    assert all(np.isfinite(v).all() for v in caps.values())
    tokens = store.load_arrays("smoke_tokens")
    assert tokens["new_token_ids"].shape == (8,)
    events = list(store.iter_events())
    assert [e.condition for e in events] == ["nohook", "repeat", "hook"]
    assert all(e.prompt_hash and len(e.prompt_hash) == 64 for e in events)
    report = (store.run_dir / "report.md").read_text(encoding="utf-8")
    assert "SYNTHETIC" in report and "| weights_unchanged | PASS |" in report
    assert "PASS  layer_indexing" in capsys.readouterr().out


def test_smoke_long_context_on_tiny(tmp_path: Path) -> None:
    cfg = RunConfig.model_validate(
        {
            **yaml.safe_load(Path(SMOKE_CFG).read_text("utf-8")),
            "runs_dir": str(tmp_path),
            "smoke": {"long_context_tokens": 200, "layers": [-1]},
        }
    )
    run_dir = smoke_mod.run_smoke(cfg)
    man = RunStore.open(run_dir).manifest
    assert man.status == RunStatus.done
    assert man.metrics["long_ctx_tokens"] == 200
    assert man.metrics["long_ctx_forward_vs_prefill_max_abs_diff"] <= smoke_mod.FP32_ATOL
    assert set(RunStore.open(run_dir).load_arrays("smoke_captures")) == {"L1_pre", "L1_post"}


def test_smoke_failed_check_marks_run_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    counter = iter(range(100))
    monkeypatch.setattr(smoke_mod, "parameter_checksum", lambda m: f"sum-{next(counter)}")
    assert main(["smoke", "--config", SMOKE_CFG, "--runs-dir", str(tmp_path)]) == 1
    store = _only_run(tmp_path)
    assert store.manifest.status == RunStatus.failed
    assert "weights_unchanged" in (store.manifest.error or "")
    assert store.manifest.checks["weights_unchanged"].passed is False
    report = (store.run_dir / "report.md").read_text(encoding="utf-8")
    assert "**failed**" in report and "| weights_unchanged | FAIL |" in report


def test_smoke_rejects_mock_adapter(tmp_path: Path) -> None:
    cfg = RunConfig(
        name="m", synthetic=True, runs_dir=str(tmp_path), model=ModelConfig(adapter="mock")
    )
    with pytest.raises(ValueError, match="requires adapter 'tiny' or 'hf'"):
        smoke_mod.run_smoke(cfg)


def test_doctor_on_smoke_config(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["doctor", "--config", SMOKE_CFG]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    assert report["adapter"] == "tiny"
    assert isinstance(report["cuda_available"], bool)
    assert report["disk"]["runs_dir"]["free_gib"] > 0
    assert "torch_version" in report["provenance"]


def test_doctor_cuda_unavailable_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    raw = yaml.safe_load(Path(SMOKE_CFG).read_text("utf-8"))
    raw["model"]["device"] = "cuda"
    path = tmp_path / "cuda.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert main(["doctor", "--config", str(path)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert any("uv sync --extra cu128" in p for p in report["problems"])


def test_doctor_reports_missing_hf_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = {
        "name": "hf-missing",
        "model": {
            "adapter": "hf",
            "name": "Qwen/Qwen3-1.7B",
            "revision": "0" * 40,
            "device": "cpu",
            "cache_dir": str(tmp_path / "empty-cache"),
        },
    }
    path = tmp_path / "hf.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert main(["doctor", "--config", str(path)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["model_files"]["complete"] is False
    assert "config.json" in report["model_files"]["missing"]


def test_cuda_unavailable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model_cfg = ModelConfig(adapter="tiny", dtype="float32", device="cuda")
    with pytest.raises(RuntimeError, match="uv sync --extra cu128") as info:
        HFAdapter.from_config(model_cfg, Limits())
    assert "nvidia-smi" in str(info.value)


def test_hf_missing_cache_raises_with_download_hint(tmp_path: Path) -> None:
    model_cfg = ModelConfig(
        adapter="hf", revision="0" * 40, device="cpu", cache_dir=str(tmp_path / "nothing")
    )
    with pytest.raises(FileNotFoundError, match="hf download Qwen/Qwen3-1.7B"):
        HFAdapter.from_config(model_cfg, Limits())


def test_context_limit_rejections() -> None:
    adapter = HFAdapter.from_config(*_tiny_cfg(max_context_tokens=40, max_new_tokens=16))
    prompt = [{"role": "user", "content": "x" * 10}]
    n = len(adapter.encode_messages(prompt))
    assert n <= 40
    with pytest.raises(ValueError, match="exceeds max_context_tokens"):
        adapter.encode_messages([{"role": "user", "content": "x" * 100}])
    with pytest.raises(ValueError, match="prompt \\+ max_new_tokens"):
        adapter.generate(prompt, GenerationConfig(max_new_tokens=41 - n))
    with pytest.raises(ValueError, match="exceeds max_context_tokens"):
        adapter.forward_capture([65] * 41, (CaptureSpec(layer=0),))
    with pytest.raises(ValueError, match="limits.max_new_tokens"):
        adapter.generate(prompt, GenerationConfig(max_new_tokens=17))


def test_intervention_and_sampling_rejected() -> None:
    adapter = HFAdapter.from_config(*_tiny_cfg())
    with pytest.raises(NotImplementedError, match="Milestone 4"):
        adapter.generate(MSGS, GenerationConfig(max_new_tokens=2), intervention_spec=object())
    with pytest.raises(NotImplementedError, match="sampling"):
        adapter.generate(MSGS, GenerationConfig(max_new_tokens=2, do_sample=True))


def test_tiny_adapter_generate_and_capture() -> None:
    adapter = HFAdapter.from_config(*_tiny_cfg())
    specs = (CaptureSpec(layer=-1, boundary="post"), CaptureSpec(layer=0, boundary="pre"))
    r = adapter.generate(MSGS, GenerationConfig(max_new_tokens=4), capture_specs=specs)
    assert len(r.new_token_ids) == 4
    assert r.timings.prefill_ms is not None and r.timings.total_ms >= r.timings.prefill_ms
    assert [c.resolved_layer for c in r.captures] == [1, 0]
    fwd = adapter.forward_capture(list(r.prompt_token_ids), specs)
    for a, b in zip(fwd.captures, r.captures, strict=True):
        np.testing.assert_allclose(a.vectors, b.vectors, atol=1e-5)
    meta = adapter.metadata()
    assert meta["adapter"] == "tiny" and meta["synthetic"] is True
    assert meta["num_layers"] == 2 and meta["hidden_size"] == 64
    assert "transformers_version" in meta and "torch_version" in meta
    adapter.close()
    with pytest.raises(RuntimeError, match="closed"):
        adapter.forward_capture([65], specs)


def test_factory_dispatch() -> None:
    mock = build_adapter(RunConfig(name="m", synthetic=True, model=ModelConfig(adapter="mock")))
    assert isinstance(mock, MockAdapter)
    tiny = build_adapter(
        RunConfig(
            name="t",
            synthetic=True,
            model=ModelConfig(adapter="tiny", dtype="float32", device="cpu"),
        )
    )
    assert isinstance(tiny, HFAdapter) and tiny.synthetic


def test_measure_and_snapshot() -> None:
    with measure("x") as m:
        sum(range(1000))
    assert m.elapsed_ms >= 0
    assert m.peak_allocated_mib >= 0
    snap = gpu_memory_snapshot()
    assert set(snap) >= {"allocated_mib", "reserved_mib", "max_allocated_mib", "max_reserved_mib"}


def test_milestone3_commands_report_usage_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Former Milestone 3 stubs are implemented now (see tests/unit/test_recurrence_pipeline.py).
    assert main(["experiment"]) == 2
    assert "experiment needs --config" in capsys.readouterr().err
    assert main(["analyze", "--run", str(tmp_path / "missing")]) == 1
    assert "analyze failed" in capsys.readouterr().err
