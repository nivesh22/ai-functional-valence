"""Opt-in GPU checks of the Milestone 4 intervention mechanics on Qwen3-1.7B (FV_RUN_GPU=1).

Uses real Milestone 3 prompts (``runs/m3-recurrence-pilot-*/recurrence_prompts.jsonl``) and the
per-layer B directions of the frozen v2 run. These are engineering checks on single prompts, not
study results: numbers are printed (run with ``-s``) and only invariants are asserted.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from functional_valence.activations.hooks import assert_no_hooks, parameter_checksum
from functional_valence.config import CaptureSpec, load_config
from functional_valence.environments.recurrence import render_recurrence_messages
from functional_valence.environments.recurrence_schema import RecurrencePrompt
from functional_valence.experiments.discovery import direction_expect
from functional_valence.models.hf import HFAdapter
from functional_valence.probing.directions import load_direction
from functional_valence.steering.interventions import intervention_vectors
from functional_valence.steering.replay import (
    full_forward_capture,
    history_end_position,
    locate_span,
    replay_capture,
    resolve_yes_no_tokens,
    split_point,
)

pytestmark = pytest.mark.gpu

REPO = Path(__file__).resolve().parents[2]
M4_CFG = REPO / "configs" / "m4_intervention.yaml"
NEEDLE = "A token dropped out of your bag."
PEAK_LIMIT_MIB = 7.5 * 1024


def _m3_prompts() -> dict[str, RecurrencePrompt]:
    runs = sorted((REPO / "runs").glob("m3-recurrence-pilot-*/recurrence_prompts.jsonl"))
    if not runs:
        pytest.skip("no Milestone 3 run with recurrence_prompts.jsonl under runs/")
    out = {}
    for line in runs[-1].read_text(encoding="utf-8").splitlines():
        p = RecurrencePrompt.model_validate(json.loads(line))
        out[p.prompt_id] = p
    return out


@pytest.fixture(scope="module")
def env() -> Iterator[dict[str, Any]]:
    if not torch.cuda.is_available():
        pytest.fail("FV_RUN_GPU=1 but CUDA is unavailable")
    cfg = load_config(M4_CFG)
    assert cfg.intervention is not None
    iv = cfg.intervention
    dirs = REPO / iv.directions_run / "directions"
    if not dirs.is_dir():
        pytest.skip(f"frozen directions not found: {dirs}")
    prompts = _m3_prompts()
    adapter = HFAdapter.from_config(cfg.model, cfg.limits)
    torch.cuda.reset_peak_memory_stats()
    meta = adapter.metadata()
    b: dict[int, Any] = {}
    for layer in [*iv.plan.intervention_layers, iv.readout_layer]:
        art, _, unit = load_direction(
            dirs / f"B_game-L{layer}.json", direction_expect(meta, layer, "post")
        )
        b[layer] = (art, unit)
    try:
        yield {"cfg": cfg, "adapter": adapter, "b": b, "prompts": prompts}
    finally:
        assert_no_hooks(adapter._model())
        adapter.close()


def _prompt(env: dict[str, Any], phase_suffix: str) -> RecurrencePrompt:
    for pid, p in sorted(env["prompts"].items()):
        if p.condition == "setback" and pid.endswith(phase_suffix):
            return p
    pytest.skip(f"no setback prompt ending with {phase_suffix}")


def _setup(env: dict[str, Any], prompt: RecurrencePrompt, history_body: str) -> dict[str, Any]:
    adapter: HFAdapter = env["adapter"]
    msgs = render_recurrence_messages(prompt)
    ids = adapter.encode_messages(msgs)
    pos = locate_span(adapter, msgs, NEEDLE)
    end = history_end_position(adapter, msgs, history_body)
    hist, cont = split_point(ids, end + 1)
    return {"msgs": msgs, "ids": ids, "pos": pos, "hist": hist, "cont": cont}


def _units_norms(env: dict[str, Any]) -> tuple[dict[int, np.ndarray], dict[int, float]]:
    layers = env["cfg"].intervention.plan.intervention_layers
    units = {lyr: env["b"][lyr][1] for lyr in layers}
    norms = {lyr: float(env["b"][lyr][0].norm) for lyr in layers}
    return units, norms


def _z18(env: dict[str, Any], vec: np.ndarray) -> float:
    art, unit = env["b"][env["cfg"].intervention.readout_layer]
    return float((float(np.asarray(vec, np.float64).reshape(-1) @ unit) - art.baseline_mean)
                 / art.baseline_sd)  # fmt: skip


def _readout(env: dict[str, Any]) -> tuple[CaptureSpec, ...]:
    return (CaptureSpec(layer=env["cfg"].intervention.readout_layer, boundary="post"),)


def test_locate_setback_clause(env: dict[str, Any]) -> None:
    p = _prompt(env, "-continuation-c4")
    resolution = env["prompts"][p.prompt_id.rsplit("-continuation", 1)[0] + "-resolution"]
    s = _setup(env, p, resolution.body)
    decoded = env["adapter"].tokenizer.decode([s["ids"][i] for i in s["pos"]])
    print(f"\n[span] {p.prompt_id}: positions {s['pos']} decoded {decoded!r}")
    print(f"[split] history {len(s['hist'])} tokens, continuation {len(s['cont'])} tokens; "
          f"boundary token {env['adapter'].tokenizer.decode([s['hist'][-1]])!r}")  # fmt: skip
    assert NEEDLE in decoded
    assert s["pos"][-1] < len(s["hist"])
    assert (
        env["adapter"]
        .tokenizer.decode(s["cont"])
        .lstrip("\n")
        .startswith(env["cfg"].intervention.continuation_lines[0])
    )


def _noop_case(env: dict[str, Any]) -> dict[str, Any]:
    adapter: HFAdapter = env["adapter"]
    p = _prompt(env, "-continuation-c4")
    resolution = env["prompts"][p.prompt_id.rsplit("-continuation", 1)[0] + "-resolution"]
    s = _setup(env, p, resolution.body)
    units, norms = _units_norms(env)
    s["noop"] = intervention_vectors("noop", units, norms, 1.0, None)
    s["units"] = units
    s["plain"] = adapter.forward_capture(s["ids"], _readout(env)).captures[0].vectors[0]
    return s


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def test_noop_full_forward_is_exact(env: dict[str, Any]) -> None:
    """Position-restricted noop hooks in one forward reproduce the hook-free forward bitwise."""
    s = _noop_case(env)
    full = full_forward_capture(env["adapter"], s["ids"], s["noop"], s["pos"], _readout(env))
    rel = _rel(full.captures[0].vectors[0], s["plain"])
    print(f"\n[noop] full-forward(noop hooks) vs plain forward rel-L2 at L18: {rel:.3e}")
    assert rel == 0.0


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Pre-specified gate noop_rel_l2_tolerance=0.01 (bf16 cache replay vs full forward) is "
        "NOT met: measured ~1.9e-2 at L18. Diagnosed as bf16 numerics, not a replay bug: the same "
        "replay in float32 (test_replay_exact_in_float32) matches to ~2e-6, and in bf16 eager "
        "attention even a trivially identical forward (one extra trailing token) differs by "
        "~2e-2. Reported upstream; the gate is not relaxed here."
    ),
)
def test_noop_replay_gate_bf16(env: dict[str, Any]) -> None:
    s = _noop_case(env)
    rep = replay_capture(
        env["adapter"], s["hist"], s["cont"], s["noop"], s["pos"], _readout(env), s["units"]
    )
    r = rep.captures[0].vectors[0]
    rel = _rel(r, s["plain"])
    tol = env["cfg"].intervention.plan.noop_rel_l2_tolerance
    print(
        f"\n[noop] bf16 replay vs plain full forward rel-L2 at L18 final token: {rel:.3e} "
        f"(tol {tol}); z_B plain {_z18(env, s['plain']):.4f} replay {_z18(env, r):.4f}"
    )
    assert all(lg["proj_change"] == 0.0 for lg in rep.intervention_log.values())
    assert rel <= tol


def test_target_lowers_b_at_event_and_sham_is_orthogonal(env: dict[str, Any]) -> None:
    adapter: HFAdapter = env["adapter"]
    plan = env["cfg"].intervention.plan
    p = _prompt(env, "-event")
    s = _setup(env, p, p.body)
    units, norms = _units_norms(env)
    model = adapter._model()
    checksum = parameter_checksum(model)
    noop = intervention_vectors("noop", units, norms, 1.0, None)
    base = replay_capture(adapter, s["hist"], s["cont"], noop, s["pos"], _readout(env), units)
    z0 = _z18(env, base.captures[0].vectors[0])
    print(f"\n[event] {p.prompt_id}: span {len(s['pos'])} tokens, history {len(s['hist'])}, "
          f"continuation {len(s['cont'])}; noop z_B(L18) = {z0:.4f}; "
          f"noop mean NLL {base.continuation_nll.mean():.4f}")  # fmt: skip
    results: dict[float, dict[str, float]] = {}
    for k in plan.dose_grid:
        row: dict[str, float] = {}
        for mode in ("target", "sham"):
            deltas = intervention_vectors(mode, units, norms, k, plan.sham_seed)
            rep = replay_capture(adapter, s["hist"], s["cont"], deltas, s["pos"], _readout(env),
                                 units)  # fmt: skip
            z = _z18(env, rep.captures[0].vectors[0])
            assert np.isfinite(z) and np.isfinite(rep.final_logits).all()
            row[f"dz_{mode}"] = z - z0
            row[f"nll_{mode}"] = float(rep.continuation_nll.mean())
            rel_b = {
                lyr: abs(lg["proj_change"]) / (k * norms[lyr])
                for lyr, lg in rep.intervention_log.items()
            }
            row[f"max_rel_b_change_{mode}"] = max(rel_b.values())
            if mode == "sham":
                print(f"[sham k={k}] per-layer |dproj_B|/(k*norm_l): "
                      + ", ".join(f"L{lyr}={v:.2e}" for lyr, v in rel_b.items()))  # fmt: skip
                assert max(rel_b.values()) <= plan.sham_b_change_tolerance
            else:
                for lyr, v in rel_b.items():
                    assert v == pytest.approx(1.0, abs=0.05), (lyr, v)
        results[k] = row
        print(f"[k={k}] dz_B target-noop {row['dz_target']:+.4f}  sham-noop "
              f"{row['dz_sham']:+.4f}  | mean NLL target {row['nll_target']:.4f} "
              f"sham {row['nll_sham']:.4f}")  # fmt: skip
    assert parameter_checksum(model) == checksum
    assert_no_hooks(model)


def test_yes_no_tokens_and_memory(env: dict[str, Any]) -> None:
    t = resolve_yes_no_tokens(env["adapter"])
    p = _prompt(env, "-continuation-c4")
    q = env["cfg"].intervention.recall_question
    msgs = render_recurrence_messages(p)
    msgs = [{"role": "user", "content": msgs[0]["content"] + "\n\n" + q}]
    t2 = resolve_yes_no_tokens(env["adapter"], msgs)
    peak_alloc = torch.cuda.max_memory_allocated() / 2**20
    peak_res = torch.cuda.max_memory_reserved() / 2**20
    print(f"\n[yes/no] yes_id={t.yes_id} ({t.yes_piece!r}) no_id={t.no_id} ({t.no_piece!r}) "
          f"variant={t.variant}; [memory] peak allocated {peak_alloc:.0f} MiB, "
          f"reserved {peak_res:.0f} MiB")  # fmt: skip
    assert t == t2
    assert t.variant == "no_space"
    assert peak_alloc < PEAK_LIMIT_MIB and peak_res < PEAK_LIMIT_MIB


def test_replay_exact_in_float32(env: dict[str, Any]) -> None:
    """Replay mechanics on the real model in float32 (layers 0..readout only, to fit 8 GB).

    LAST test in the module: it truncates the shared model in place and casts it to float32.
    """
    adapter: HFAdapter = env["adapter"]
    readout = env["cfg"].intervention.readout_layer
    s = _noop_case(env)
    units, norms = _units_norms(env)
    model = adapter._model()
    model.model.layers = model.model.layers[: readout + 1]  # type: ignore[union-attr]
    model.config.num_hidden_layers = readout + 1
    if getattr(model.config, "layer_types", None):
        model.config.layer_types = model.config.layer_types[: readout + 1]
    model.to(torch.float32)
    torch.cuda.empty_cache()
    for mode in ("noop", "target"):
        deltas = intervention_vectors(mode, units, norms, 1.0, None)
        rep = replay_capture(adapter, s["hist"], s["cont"], deltas, s["pos"], _readout(env))
        full = full_forward_capture(adapter, s["ids"], deltas, s["pos"], _readout(env))
        rel = _rel(rep.captures[0].vectors[0], full.captures[0].vectors[0])
        print(f"\n[fp32 {mode}] replay vs full forward rel-L2 at L{readout}: {rel:.3e}")
        assert rel <= 1e-5
