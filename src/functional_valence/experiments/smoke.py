"""Milestone 1 smoke run: load, generate, capture, verify hooks and indexing, benchmark memory/time.

Every verification is recorded as a named check in the run manifest; any failed check fails the
run (after all checks that can still run have been recorded). OOM and non-finite activations
stop the run immediately. Nothing is retried with different settings.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from functional_valence.activations.hooks import (
    NonFiniteActivationError,
    assert_no_hooks,
    count_hooks,
    parameter_checksum,
)
from functional_valence.config import CaptureSpec, RunConfig
from functional_valence.models.base import Capture, GenerationResult
from functional_valence.models.factory import build_adapter
from functional_valence.models.hf import HFAdapter
from functional_valence.models.memory import Measurement, gpu_memory_snapshot, measure
from functional_valence.provenance import collect_provenance
from functional_valence.runstore.atomic import atomic_write_text
from functional_valence.runstore.store import RunStore
from functional_valence.seeding import build_seed_manifest, seed_everything

REPORT_NAME = "report.md"
FILLER_SENTENCE = "The small table stands near the window in a quiet room. "
# Teacher-forced vs. generate-prefill tolerance. float32: absolute, per element. Reduced
# precision: relative L2 error per vector (elementwise relative error is meaningless near 0).
FP32_ATOL = 1e-5
LOWP_REL_L2 = 1e-2


class SmokeCheckError(RuntimeError):
    """One or more smoke checks failed."""


def default_layers(num_layers: int) -> list[int]:
    return sorted({0, num_layers // 2, num_layers - 1})


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _by_key(captures: tuple[Capture, ...]) -> dict[tuple[int, str], np.ndarray]:
    return {(c.resolved_layer, c.spec.boundary): c.vectors for c in captures}


def _compare(
    a: dict[tuple[int, str], np.ndarray], b: dict[tuple[int, str], np.ndarray], dtype: str
) -> dict[str, Any]:
    """Compare two capture dicts; returns pass flag plus measured differences."""
    if a.keys() != b.keys():
        return {"passed": False, "reason": f"key mismatch {sorted(a)} vs {sorted(b)}"}
    max_abs = 0.0
    max_rel = 0.0
    exact = True
    for key in a:
        x, y = a[key].astype(np.float64), b[key].astype(np.float64)
        if x.shape != y.shape:
            return {"passed": False, "reason": f"shape mismatch at {key}: {x.shape} vs {y.shape}"}
        diff = np.abs(x - y)
        exact = exact and bool(np.all(diff == 0))
        max_abs = max(max_abs, float(diff.max()))
        denom = float(np.linalg.norm(y))
        max_rel = max(max_rel, float(np.linalg.norm(x - y)) / denom if denom > 0 else 0.0)
    if dtype == "float32":
        passed, rule = max_abs <= FP32_ATOL, f"max_abs_diff <= {FP32_ATOL}"
    else:
        passed, rule = max_rel <= LOWP_REL_L2, f"max_rel_l2 <= {LOWP_REL_L2}"
    return {
        "passed": passed,
        "rule": rule,
        "bitwise_equal": exact,
        "max_abs_diff": max_abs,
        "max_rel_l2": max_rel,
        "n_vectors": len(a),
    }


def _gen_metrics(prefix: str, r: GenerationResult, m: Measurement) -> dict[str, Any]:
    t = r.timings
    out: dict[str, Any] = {
        f"{prefix}_prompt_tokens": len(r.prompt_token_ids),
        f"{prefix}_new_tokens": t.new_tokens,
        f"{prefix}_total_ms": round(t.total_ms, 2),
        f"{prefix}_ttft_ms": None if t.prefill_ms is None else round(t.prefill_ms, 2),
        f"{prefix}_tokens_per_sec": round(t.new_tokens / (t.total_ms / 1000.0), 2)
        if t.total_ms > 0
        else None,
        f"{prefix}_peak_allocated_mib": m.peak_allocated_mib,
        f"{prefix}_peak_reserved_mib": m.peak_reserved_mib,
    }
    if t.decode_ms and t.new_tokens > 1:
        out[f"{prefix}_decode_tokens_per_sec"] = round((t.new_tokens - 1) / (t.decode_ms / 1e3), 2)
    return out


def run_smoke(cfg: RunConfig, local_files_only: bool = True) -> Path:
    """Run the Milestone 1 smoke protocol; return the run directory (raises on failure)."""
    determinism = seed_everything(cfg.seed)
    seeds = build_seed_manifest(cfg.seed, ["sampling"], deterministic=determinism).model_dump()
    with measure("load") as load_m:
        adapter = build_adapter(cfg, local_files_only=local_files_only)
    if not isinstance(adapter, HFAdapter):
        raise ValueError(
            f"smoke requires adapter 'tiny' or 'hf' (torch model with hooks), got "
            f"{cfg.model.adapter!r}"
        )
    store: RunStore | None = None
    try:
        meta = adapter.metadata()
        store = RunStore.create(
            cfg.runs_dir, cfg, seeds=seeds, provenance=collect_provenance(cfg, meta)
        )
        with store.running():
            _run_steps(cfg, adapter, store, load_m)
    finally:
        adapter.close()
        if store is not None:
            text = render_report(store)
            atomic_write_text(store.run_dir / REPORT_NAME, text)
            print(_summary(store))
    return store.run_dir


def _run_steps(cfg: RunConfig, adapter: HFAdapter, store: RunStore, load_m: Measurement) -> None:
    failures: list[str] = []
    peaks: list[Measurement] = [load_m]

    def check(name: str, passed: bool, detail: str | dict[str, Any] = "") -> None:
        store.record_check(name, passed, detail)
        if not passed:
            failures.append(name)

    def metrics(values: dict[str, Any]) -> None:
        for k, v in values.items():
            if v is not None:
                store.record_metric(k, v)

    try:
        _steps(cfg, adapter, store, load_m, check, metrics, peaks)
    except torch.cuda.OutOfMemoryError as exc:
        store.record_check("no_oom", False, str(exc)[:1000])
        raise RuntimeError(
            "CUDA out of memory during the smoke run; stopping (no automatic retry with other "
            "settings). Lower limits.max_context_tokens / smoke.long_context_tokens or close "
            f"other GPU processes. Original error: {str(exc)[:300]}"
        ) from exc
    except NonFiniteActivationError as exc:
        store.record_check("finite_activations", False, str(exc))
        raise
    finally:
        metrics(
            {
                "peak_allocated_mib_overall": max(m.peak_allocated_mib for m in peaks),
                "peak_reserved_mib_overall": max(m.peak_reserved_mib for m in peaks),
            }
        )
    if failures:
        raise SmokeCheckError(f"smoke checks failed: {failures}")


def _steps(
    cfg: RunConfig,
    adapter: HFAdapter,
    store: RunStore,
    load_m: Measurement,
    check: Callable[..., None],
    metrics: Callable[[dict[str, Any]], None],
    peaks: list[Measurement],
) -> None:
    model = adapter.model
    assert model is not None
    snap = gpu_memory_snapshot()
    metrics(
        {
            "load_ms": round(load_m.elapsed_ms, 2),
            "load_peak_allocated_mib": load_m.peak_allocated_mib,
            "load_peak_reserved_mib": load_m.peak_reserved_mib,
            "after_load_allocated_mib": snap["allocated_mib"],
            "gpu_total_mib": snap["total_mib"],
        }
    )
    assert_no_hooks(model)  # a fresh model must start hook-free (accelerate etc.)

    # 2. weight checksum before
    checksum_before = parameter_checksum(model)

    # 3. determinism without hooks
    messages = [{"role": "user", "content": cfg.smoke.prompt}]
    prompt_hash = _sha256(cfg.smoke.prompt)
    gen_cfg = cfg.generation
    results: dict[str, GenerationResult] = {}
    for label in ("nohook", "repeat"):
        with measure(f"gen_{label}") as m:
            r = adapter.generate(messages, gen_cfg)
        peaks.append(m)
        results[label] = r
        store.log_event(
            phase="smoke_generation",
            condition=label,
            prompt_hash=prompt_hash,
            token_index=len(r.prompt_token_ids) - 1,
            elapsed_ms=r.timings.total_ms,
        )
        if label == "nohook":
            metrics(_gen_metrics("gen", r, m))
    r1, r2 = results["nohook"], results["repeat"]
    metrics({"short_prompt_tokens": len(r1.prompt_token_ids)})
    store.record_metric("generated_text", r1.text)
    check(
        "deterministic_repeat",
        r1.new_token_ids == r2.new_token_ids and r1.prompt_token_ids == r2.prompt_token_ids,
        {"new_tokens": len(r1.new_token_ids), "second_run_new_tokens": len(r2.new_token_ids)},
    )

    # 4. generation with capture hooks must not change outputs
    layers = (
        cfg.smoke.layers if cfg.smoke.layers is not None else default_layers(adapter.num_layers)
    )
    specs = tuple(
        CaptureSpec(layer=layer, boundary=b) for layer in layers for b in cfg.smoke.boundaries
    )
    with measure("gen_hook") as m:
        r3 = adapter.generate(messages, gen_cfg, capture_specs=specs)
    peaks.append(m)
    metrics(_gen_metrics("gen_hook", r3, m))
    store.log_event(
        phase="smoke_generation",
        condition="hook",
        prompt_hash=prompt_hash,
        token_index=len(r3.prompt_token_ids) - 1,
        elapsed_ms=r3.timings.total_ms,
    )
    check(
        "hook_noop_generation",
        r3.new_token_ids == r1.new_token_ids,
        {"n_specs": len(specs), "new_tokens": len(r3.new_token_ids)},
    )
    last_pos = len(r3.prompt_token_ids) - 1
    shape_problems = [
        f"L{c.resolved_layer}_{c.spec.boundary}: shape={c.vectors.shape} dtype={c.vectors.dtype} "
        f"pos={c.token_positions}"
        for c in r3.captures
        if c.vectors.shape != (1, adapter.hidden_size)
        or c.vectors.dtype != np.float32
        or not np.isfinite(c.vectors).all()
        or c.token_positions != (last_pos,)
    ]
    hooks_left = count_hooks(model)
    check(
        "capture_shapes",
        not shape_problems and len(r3.captures) == len(specs) and hooks_left == 0,
        {
            "expected_shape": [1, adapter.hidden_size],
            "expected_position": last_pos,
            "n_captures": len(r3.captures),
            "problems": shape_problems,
            "hooks_after_generate": hooks_left,
            "note": "prefill-only capture: decode-step hook calls are ignored, so the kept "
            "vector is at the last prompt position",
        },
    )

    # 5. teacher-forced replay must match the generate() prefill capture
    prompt_ids = list(r3.prompt_token_ids)
    with measure("forward") as m:
        fwd = adapter.forward_capture(prompt_ids, specs)
    peaks.append(m)
    metrics({"forward_ms": round(fwd.timings.total_ms, 2)})
    cmp = _compare(_by_key(fwd.captures), _by_key(r3.captures), cfg.model.dtype)
    check("teacher_forced_matches_prefill", bool(cmp.pop("passed")), cmp)
    metrics(
        {
            "teacher_forced_vs_prefill_max_abs_diff": cmp.get("max_abs_diff"),
            "teacher_forced_vs_prefill_max_rel_l2": cmp.get("max_rel_l2"),
        }
    )

    # layer indexing against output_hidden_states (all layers, both boundaries)
    all_specs = tuple(
        CaptureSpec(layer=i, boundary=b) for i in range(adapter.num_layers) for b in ("pre", "post")
    )
    fwd_hs, hs = adapter.forward_with_hidden_states(prompt_ids, all_specs)
    caps = _by_key(fwd_hs.captures)
    last = adapter.num_layers - 1
    mismatches: list[str] = []
    for i in range(adapter.num_layers):
        if not np.array_equal(caps[(i, "pre")][0], hs[i]):
            mismatches.append(f"pre[{i}] != hidden_states[{i}]")
        if i < last and not np.array_equal(caps[(i, "post")][0], hs[i + 1]):
            mismatches.append(f"post[{i}] != hidden_states[{i + 1}]")
    post_last = caps[(last, "post")][0]
    normed = adapter.final_norm(post_last)
    # Re-applying the final RMSNorm outside the model (different tensor shape, so possibly a
    # different reduction order) is held to the same rule as the teacher-forced comparison.
    norm_cmp = _compare({(last, "post"): normed}, {(last, "post"): hs[-1]}, cfg.model.dtype)
    raw_diff = float(np.abs(post_last.astype(np.float64) - hs[-1]).max())
    if not norm_cmp["passed"]:
        mismatches.append(f"final_norm(post[{last}]) differs from hidden_states[-1]: {norm_cmp}")
    check(
        "layer_indexing",
        not mismatches,
        {
            "num_layers": adapter.num_layers,
            "hidden_states_len": int(hs.shape[0]),
            "mismatches": mismatches,
            "last_post_vs_hidden_states_last_max_abs_diff": raw_diff,
            "final_norm(last_post)_vs_hidden_states_last": {
                k: norm_cmp[k] for k in ("rule", "bitwise_equal", "max_abs_diff", "max_rel_l2")
            },
        },
    )

    # 6. long-context benchmark
    n_long = cfg.smoke.long_context_tokens
    if n_long:
        filler = adapter.encode_text(FILLER_SENTENCE)
        reps = n_long // max(len(filler), 1) + 1
        long_ids = (filler * reps)[:n_long]
        with measure("long_forward") as m:
            lf = adapter.forward_capture(long_ids, specs)
        peaks.append(m)
        with measure("long_gen") as mg:
            lg = adapter.generate_from_ids(long_ids, gen_cfg, capture_specs=specs)
        peaks.append(mg)
        long_cmp = _compare(_by_key(lf.captures), _by_key(lg.captures), cfg.model.dtype)
        store.log_event(
            phase="smoke_long_context",
            prompt_hash=_sha256(json.dumps(long_ids)),
            token_index=n_long - 1,
            elapsed_ms=lg.timings.total_ms,
        )
        metrics(
            {
                "long_ctx_tokens": n_long,
                "long_ctx_forward_ms": round(lf.timings.total_ms, 2),
                "long_ctx_forward_tokens_per_sec": round(n_long / (lf.timings.total_ms / 1e3), 1),
                "long_ctx_forward_peak_allocated_mib": m.peak_allocated_mib,
                "long_ctx_forward_peak_reserved_mib": m.peak_reserved_mib,
                **_gen_metrics("long_ctx_gen", lg, mg),
                "long_ctx_forward_vs_prefill_max_abs_diff": long_cmp.get("max_abs_diff"),
                "long_ctx_forward_vs_prefill_max_rel_l2": long_cmp.get("max_rel_l2"),
            }
        )

    # 7. no weight mutation, no leaked hooks
    checksum_after = parameter_checksum(model)
    check(
        "weights_unchanged",
        checksum_after == checksum_before,
        {"before": checksum_before, "after": checksum_after},
    )
    try:
        assert_no_hooks(model)
        check("no_leaked_hooks", True, {"hooks": 0})
    except RuntimeError as exc:
        check("no_leaked_hooks", False, str(exc))

    # 8. artifacts
    store.save_arrays(
        "smoke_captures",
        **{f"L{c.resolved_layer}_{c.spec.boundary}": c.vectors[0] for c in r3.captures},
    )
    store.save_arrays(
        "smoke_tokens",
        prompt_token_ids=np.asarray(r1.prompt_token_ids, dtype=np.int64),
        new_token_ids=np.asarray(r1.new_token_ids, dtype=np.int64),
    )


# --------------------------------------------------------------------------- reporting
def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.6g}"
    if isinstance(v, dict | list):
        return json.dumps(v, default=str).replace("|", "\\|")
    return str(v).replace("|", "\\|").replace("\n", " ")


def render_report(store: RunStore) -> str:
    man = store.manifest
    prov = man.provenance
    meta = prov.get("model_metadata", {})
    lines: list[str] = []
    if man.synthetic:
        lines += [
            "> **SYNTHETIC RUN** — random-init / mock model. Numbers below are pipeline checks, "
            "NOT measurements of any real model.",
            "",
        ]
    lines += [
        f"# Smoke report: {man.run_id}",
        "",
        f"- Status: **{man.status.value}**" + (f" — error: `{man.error}`" if man.error else ""),
        f"- Synthetic: {man.synthetic}",
        f"- Model: {meta.get('model_name')} (adapter `{meta.get('adapter')}`)",
        f"- Revision: {meta.get('revision')}",
        f"- dtype / device / attention: {meta.get('dtype')} / {meta.get('device')} / "
        f"{meta.get('attn_implementation')}",
        f"- Layers x hidden: {meta.get('num_layers')} x {meta.get('hidden_size')}; "
        f"enable_thinking={meta.get('enable_thinking')}",
        f"- Hardware: GPU {prov.get('gpu_name')} "
        f"({_mib(prov.get('gpu_total_memory_bytes'))}), driver {prov.get('nvidia_driver_version')}",
        f"- Software: torch {prov.get('torch_version')} (CUDA {prov.get('torch_cuda_version')}), "
        f"transformers {prov.get('transformers_version')}, python {prov.get('python_version')}",
        f"- Platform: {prov.get('platform')}",
        f"- Config hash: `{man.config_hash}`; git: {prov.get('git')}",
        "",
        "## Checks",
        "",
        "| check | passed | detail |",
        "|---|---|---|",
    ]
    for name, res in man.checks.items():
        lines.append(f"| {name} | {'PASS' if res.passed else 'FAIL'} | {_fmt(res.detail)} |")
    lines += ["", "## Metrics", "", "| metric | value |", "|---|---|"]
    for name, value in man.metrics.items():
        lines.append(f"| {name} | {_fmt(value)} |")
    lines += [
        "",
        "Memory in MiB (CUDA allocator; 0 on CPU). `*_ttft_ms` = time to first token; "
        "`*_tokens_per_sec` = new tokens / total generate time; `*_decode_tokens_per_sec` = "
        "(new tokens - 1) / time after the first token.",
        "",
        "## Artifacts",
        "",
    ]
    for key, art in man.artifacts.items():
        lines.append(f"- `{key}`: {art.path} sha256={art.sha256[:16]}…")
    lines.append("")
    return "\n".join(lines)


def _mib(n: Any) -> str:
    return f"{n / 2**20:.0f} MiB" if isinstance(n, int | float) else "n/a"


def _summary(store: RunStore) -> str:
    man = store.manifest
    head = f"[{'SYNTHETIC ' if man.synthetic else ''}smoke] {man.run_id}: {man.status.value}"
    rows = [f"  {'PASS' if r.passed else 'FAIL'}  {n}" for n, r in man.checks.items()]
    tail = [f"  report: {store.run_dir / REPORT_NAME}"]
    if man.error:
        tail.insert(0, f"  error: {man.error}")
    return "\n".join([head, *rows, *tail])
