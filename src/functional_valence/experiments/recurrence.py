"""Milestone 3 recurrence pilot: capture matched setback/neutral histories, then analyze once.

Commands (see :mod:`functional_valence.cli`)::

    experiment --config CFG [--directions RUN] [--runs-dir DIR] [--resume RUN]
    analyze    --run RUN [--force-reanalyze]

``experiment``
--------------
1. Resolves the frozen Milestone 2 run (``recurrence.directions_run`` or ``--directions``),
   checks its manifest / freeze manifest, and refuses directions that are not
   ``confirmatory_eligible`` unless ``allow_ineligible_directions`` (then the run is marked
   exploratory, with the reason).
2. Builds the matched pairs with the frozen run's game config (rendering identical to
   discovery). Forbidden seeds = the frozen run's game seeds plus the game seeds of every other
   Milestone 2 run found under ``runs_dir``; any overlap raises. Seeds without a valid pair are
   recorded as exclusions (intention-to-treat counts), never silently dropped.
3. Loads the model, loads A and B at the selected layer with ``expect`` built from the CURRENT
   adapter metadata (any mismatch raises) and verifies their sha256 against the freeze
   manifest. Captures the residual stream (post, last token) for every prompt in resumable
   chunks, logs one event per prompt, and writes a tidy projection table.

``analyze``
-----------
Runs the pre-specified :class:`~functional_valence.config.RecurrenceAnalysisPlan` (primary
endpoint, identical-input controls) plus exploratory trajectory, length-adjusted and
length-matched analyses. Results are written once; ``--force-reanalyze`` writes new
timestamped files and never overwrites.

Projections are standardized scores along fixed directions; nothing here measures or implies
subjective experience.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from functional_valence.activations.hooks import (
    NonFiniteActivationError,
    assert_no_hooks,
    parameter_checksum,
)
from functional_valence.config import CaptureSpec, GameDatasetConfig, RunConfig
from functional_valence.datasets.schema import prompt_hash
from functional_valence.environments.recurrence import (
    Exclusion,
    build_pairs,
    build_prompts,
    recurrence_probe_item,
    render_recurrence_messages,
)
from functional_valence.environments.recurrence_schema import EpisodePair, RecurrencePrompt
from functional_valence.evaluation.recurrence_stats import (
    CONTROL_PHASES,
    length_adjusted_sensitivity,
    paired_differences,
    primary_endpoint,
    render_recurrence_report,
    trajectory_table,
    validate_projections,
)
from functional_valence.experiments.discovery import (
    DIRECTIONS_DIR,
    FREEZE_MANIFEST_NAME,
    TAIL_TOKENS,
    TOKEN_SELECTOR,
    _resolve_resume_cfg,
    config_file_record,
    direction_expect,
    resolve_run_dir,
)
from functional_valence.models.factory import build_adapter
from functional_valence.models.hf import HFAdapter
from functional_valence.models.memory import gpu_memory_snapshot, measure
from functional_valence.probing.directions import (
    DirectionArtifact,
    direction_paths,
    load_direction,
    project,
    standardized_projection,
)
from functional_valence.probing.validation import FreezeManifest, load_freeze_manifest
from functional_valence.provenance import collect_provenance
from functional_valence.runstore.atomic import atomic_write_json, atomic_write_text, sha256_file
from functional_valence.runstore.store import RunStore
from functional_valence.seeding import build_seed_manifest, seed_everything

RECURRENCE_PROTOCOL = "m3-recurrence-pilot-v1"
PAIRS_NAME = "recurrence_pairs.json"
PROMPTS_NAME = "recurrence_prompts.jsonl"
RESULTS_NAME = "recurrence_results.json"
REPORT_NAME = "recurrence_report.md"
TRAJECTORY_CSV_NAME = "recurrence_trajectory.csv"
PROJECTIONS_KEY = "recurrence-projections"
CHUNK_SIZE = 128  # prompts per activation chunk (module-level so tests can shrink it)
EVENT_PHASES = ("baseline", "event", "resolution", "continuation", "reset")
PILOT_REASON = "pilot sample size is an engineering pilot, not powered"
DIRECTION_NAMES = {"A": "A_emotion", "B": "B_game"}


class RecurrenceError(RuntimeError):
    """Pipeline contract violation (not a statistical outcome)."""


# ============================================================================================
# Frozen directions
# ============================================================================================


def raw_config_hash(config: dict[str, Any]) -> str:
    """``RunConfig.config_hash`` recomputed over the config dict exactly as stored.

    Re-validating an older stored config with the current ``RunConfig`` can add fields that
    did not exist then (e.g. ``recurrence: None``) and change the hash; hashing the stored dict
    reproduces the hash recorded at creation time.
    """
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def load_frozen_run(directions_run: str | Path, runs_dir: str | Path) -> dict[str, Any]:
    """Open the frozen Milestone 2 run and its freeze manifest; check their consistency."""
    ddir = resolve_run_dir(directions_run, runs_dir)
    dstore = RunStore.open(ddir)
    if raw_config_hash(dstore.manifest.config) != dstore.manifest.config_hash:
        raise RecurrenceError(f"directions run {dstore.run_id}: config does not match its hash")
    dcfg = RunConfig.model_validate(dstore.manifest.config)
    fpath = ddir / FREEZE_MANIFEST_NAME
    if not fpath.is_file():
        raise RecurrenceError(f"directions run {dstore.run_id} has no {FREEZE_MANIFEST_NAME}")
    fm = load_freeze_manifest(fpath)
    fsha = sha256_file(fpath)
    recorded = (dstore.manifest.metrics.get("freeze") or {}).get("freeze_manifest_sha256")
    if recorded != fsha:
        raise RecurrenceError(
            f"freeze manifest sha256 {fsha} != manifest-recorded {recorded} ({dstore.run_id})"
        )
    if fm.run_id != dstore.run_id or fm.config_hash != dstore.manifest.config_hash:
        raise RecurrenceError("freeze manifest run_id / config_hash do not match the run")
    return {"dir": ddir, "store": dstore, "cfg": dcfg, "fm": fm, "freeze_sha256": fsha}


def eligibility(fm: FreezeManifest, allow_ineligible: bool) -> list[str]:
    """Exploratory reasons implied by the frozen directions; raises if they may not be used."""
    if fm.selection_failed or fm.selected_layer is None or not fm.directions:
        raise RecurrenceError(
            f"directions run {fm.run_id}: selection failed (no layer passed validation); "
            "there are no frozen directions to use"
        )
    if fm.confirmatory_eligible:
        return []
    if not allow_ineligible:
        raise RecurrenceError(
            f"directions run {fm.run_id} is not confirmatory_eligible (synthetic={fm.synthetic}); "
            "set recurrence.allow_ineligible_directions: true to run an exploratory pilot"
        )
    why = "synthetic run" if fm.synthetic else "validation/test direction gates not all passed"
    return [
        f"frozen directions run {fm.run_id} is not confirmatory_eligible ({why}); used under "
        "allow_ineligible_directions"
    ]


def load_frozen_directions(
    directions_dir: str | Path,
    fm: FreezeManifest,
    meta: dict[str, Any],
    layer: int,
    boundary: str,
) -> dict[str, tuple[DirectionArtifact, np.ndarray]]:
    """Load A and B named in ``fm`` with ``expect`` from the CURRENT adapter ``meta``.

    ``layer`` / ``boundary`` are what the caller expects; a mismatch with the artifact raises
    :class:`~functional_valence.probing.directions.DirectionMismatchError`. Vector sha256 must
    equal the freeze-manifest reference.
    """
    expect = {**direction_expect(meta, layer, boundary), "token_selector": TOKEN_SELECTOR}
    refs = {d.name: d for d in fm.directions}
    out: dict[str, tuple[DirectionArtifact, np.ndarray]] = {}
    for key, name in DIRECTION_NAMES.items():
        if name not in refs:
            raise RecurrenceError(f"freeze manifest has no direction named {name}")
        ref = refs[name]
        art, _, unit = load_direction(direction_paths(directions_dir, ref.direction_id)[1], expect)
        if art.vectors_sha256 != ref.vectors_sha256 or art.direction_id != ref.direction_id:
            raise RecurrenceError(
                f"direction {ref.direction_id}: sha256 {art.vectors_sha256} != frozen "
                f"{ref.vectors_sha256}"
            )
        out[key] = (art, unit)
    return out


# ============================================================================================
# Seeds and prompts
# ============================================================================================


def _game_range(game: dict[str, Any]) -> tuple[int, int]:
    fields = GameDatasetConfig.model_fields
    off = int(game.get("seed_offset", fields["seed_offset"].default))
    return off, int(game.get("n_seeds", fields["n_seeds"].default))


def forbidden_seed_sources(
    frozen: dict[str, Any], runs_dir: str | Path
) -> tuple[set[int], list[dict[str, Any]]]:
    """Game seeds of the frozen run plus every other run under ``runs_dir`` that built game items.

    A run counts if its config has a ``discovery.game`` section AND it actually built items
    (``items.jsonl`` / ``game_episodes.json`` present or ``items_hash_all`` recorded); runs with
    only default discovery sections (smoke, recurrence) used no game seeds.
    """
    fcfg = frozen["cfg"].discovery.game
    sources = [
        {
            "run_id": frozen["store"].run_id,
            "role": "frozen_directions_run",
            "seed_offset": fcfg.seed_offset,
            "n_seeds": fcfg.n_seeds,
        }
    ]
    root = Path(runs_dir)
    if root.is_dir():
        for rd in sorted(p for p in root.iterdir() if p.is_dir()):
            mpath = rd / "manifest.json"
            if not mpath.is_file():
                continue
            try:
                raw = json.loads(mpath.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                sources.append({"run_id": rd.name, "role": "unreadable_manifest_skipped"})
                continue
            if raw.get("run_id") == frozen["store"].run_id:
                continue
            game = (raw.get("config") or {}).get("discovery", {}).get("game")
            used = (
                (rd / "items.jsonl").exists()
                or (rd / "game_episodes.json").exists()
                or "items_hash_all" in (raw.get("metrics") or {})
            )
            if not game or not used:
                continue
            off, n = _game_range(game)
            sources.append(
                {"run_id": raw.get("run_id", rd.name), "role": "other_m2_run", "seed_offset": off,
                 "n_seeds": n}
            )  # fmt: skip
    seeds: set[int] = set()
    for s in sources:
        if "seed_offset" in s:
            seeds |= set(range(int(s["seed_offset"]), int(s["seed_offset"]) + int(s["n_seeds"])))
    return seeds, sources


def build_all_prompts(
    cfg: RunConfig, game_cfg: GameDatasetConfig, forbidden: set[int]
) -> tuple[list[EpisodePair], list[Exclusion], list[RecurrencePrompt]]:
    rec = cfg.recurrence
    assert rec is not None
    pairs, exclusions = build_pairs(game_cfg, rec, forbidden)
    prompts = [p for pair in pairs for p in build_prompts(pair, game_cfg, rec)]
    ids = [p.prompt_id for p in prompts]
    if len(set(ids)) != len(ids):
        raise RecurrenceError("duplicate prompt ids")
    return pairs, exclusions, prompts


def _prompts_payload(prompts: Sequence[RecurrencePrompt]) -> str:
    return "".join(json.dumps(p.model_dump(mode="json"), sort_keys=True) + "\n" for p in prompts)


def _event_key(p: RecurrencePrompt) -> tuple[str, str, str, int | None]:
    return (f"seed-{p.seed}", p.condition, p.phase, p.continuation_index)


def chunk_key(k: int) -> str:
    return f"rec-acts-{k:03d}"


# ============================================================================================
# experiment
# ============================================================================================


def run_experiment(
    cfg: RunConfig | None,
    config_path: str | Path | None = None,
    directions_run_override: str | Path | None = None,
    resume: str | Path | None = None,
    local_files_only: bool = True,
) -> Path:
    """Capture the recurrence pilot (resumable). Returns the run directory."""
    store: RunStore | None = None
    if resume is not None:
        store = RunStore.open(resume)
        cfg = _resolve_resume_cfg(cfg, store)
        stored_dirs = cfg.recurrence.directions_run if cfg.recurrence else None
        if directions_run_override is not None and str(directions_run_override) != stored_dirs:
            raise RecurrenceError("--directions differs from the run being resumed")
    if cfg is None:
        raise ValueError("run_experiment needs a config or a run to resume")
    if cfg.recurrence is None:
        raise RecurrenceError("config has no 'recurrence' section")
    if directions_run_override is not None and resume is None:
        rec_o = cfg.recurrence.model_copy(update={"directions_run": str(directions_run_override)})
        cfg = cfg.model_copy(update={"recurrence": rec_o})
    rec = cfg.recurrence
    assert rec is not None

    frozen = load_frozen_run(rec.directions_run, cfg.runs_dir)
    fm: FreezeManifest = frozen["fm"]
    reasons = eligibility(fm, rec.allow_ineligible_directions)
    if frozen["store"].manifest.synthetic and not cfg.synthetic:
        raise RecurrenceError("a non-synthetic run cannot use synthetic directions")
    game_cfg = frozen["cfg"].discovery.game
    forbidden, sources = forbidden_seed_sources(frozen, cfg.runs_dir)
    pairs, exclusions, prompts = build_all_prompts(cfg, game_cfg, forbidden)
    if len(pairs) < 2:
        raise RecurrenceError(f"only {len(pairs)} valid pairs; nothing to analyze")

    determinism = seed_everything(cfg.seed)
    seeds = build_seed_manifest(
        cfg.seed, ["assignment", "analysis"], deterministic=determinism
    ).model_dump()
    seeds["recurrence_assignment_seed"] = rec.assignment_seed
    with measure("load") as load_m:
        adapter = build_adapter(cfg, local_files_only=local_files_only)
    try:
        if not isinstance(adapter, HFAdapter):
            raise RecurrenceError(
                f"experiment requires adapter 'tiny' or 'hf', got {cfg.model.adapter!r}"
            )
        meta = adapter.metadata()
        layer, boundary = int(fm.selected_layer), fm.boundary  # type: ignore[arg-type]
        directions = load_frozen_directions(
            frozen["dir"] / DIRECTIONS_DIR, fm, meta, layer, boundary
        )
        if store is None:
            store = RunStore.create(
                cfg.runs_dir, cfg, seeds=seeds, provenance=collect_provenance(cfg, meta)
            )
        else:
            old = store.manifest.provenance.get("model_metadata", {})
            for k in ("model_name", "revision", "dtype", "num_layers", "hidden_size"):
                if old.get(k) != meta.get(k):
                    raise RecurrenceError(
                        f"resume: model metadata {k} {old.get(k)} != {meta.get(k)}"
                    )
        with store.running():
            _record_setup(
                cfg, store, config_path, frozen, directions, layer, boundary, reasons, sources,
                pairs, exclusions, prompts, directions_run_override,
            )  # fmt: skip
            _capture(cfg, adapter, store, frozen, directions, layer, boundary, prompts, load_m,
                     resumed=resume is not None)  # fmt: skip
    finally:
        close = getattr(adapter, "close", None)
        if close is not None:
            close()
    assert store is not None
    print(
        f"[{'SYNTHETIC ' if cfg.synthetic else ''}experiment] {store.run_id}: "
        f"{store.manifest.status.value} -> {store.run_dir}"
    )
    return store.run_dir


def _record_setup(
    cfg: RunConfig,
    store: RunStore,
    config_path: str | Path | None,
    frozen: dict[str, Any],
    directions: dict[str, tuple[DirectionArtifact, np.ndarray]],
    layer: int,
    boundary: str,
    reasons: list[str],
    sources: list[dict[str, Any]],
    pairs: list[EpisodePair],
    exclusions: list[Exclusion],
    prompts: list[RecurrencePrompt],
    override: str | Path | None,
) -> None:
    rec = cfg.recurrence
    assert rec is not None
    fm: FreezeManifest = frozen["fm"]
    dstore: RunStore = frozen["store"]
    m = store.manifest.metrics
    store.record_metric("recurrence_protocol", RECURRENCE_PROTOCOL)
    if "config_file" not in m:
        store.record_metric(
            "config_file", None if config_path is None else config_file_record(config_path)
        )
    elif config_path is not None:
        rec_file = config_file_record(config_path)
        if (m.get("config_file") or {}).get("sha256") != rec_file["sha256"]:
            store.record_metric("config_file_resume", rec_file)
    frozen_rec = {
        "run_id": dstore.run_id,
        "run_dir": str(frozen["dir"]),
        "directions_run_override": None if override is None else str(override),
        "config_hash": dstore.manifest.config_hash,
        "config_file": dstore.manifest.metrics.get("config_file"),
        "protocol_version": dstore.manifest.metrics.get("protocol_version"),
        "freeze_manifest_sha256": frozen["freeze_sha256"],
        "selected_layer": layer,
        "boundary": boundary,
        "token_selector": TOKEN_SELECTOR,
        "selection_failed": fm.selection_failed,
        "confirmatory_eligible": fm.confirmatory_eligible,
        "synthetic": fm.synthetic,
        "directions": {
            k: {
                "direction_id": a.direction_id,
                "name": a.name,
                "vectors_sha256": a.vectors_sha256,
                "baseline_mean": a.baseline_mean,
                "baseline_sd": a.baseline_sd,
                "baseline_n": a.baseline_n,
            }
            for k, (a, _) in directions.items()
        },
    }
    old = m.get("frozen_directions")
    if old is not None and {k: v for k, v in old.items() if k != "run_dir"} != {
        k: v for k, v in frozen_rec.items() if k != "run_dir"
    }:
        raise RecurrenceError("resume: frozen directions differ from the original session")
    store.record_metric("frozen_directions", frozen_rec)
    store.record_check(
        "directions_sha256_match_freeze",
        True,
        {k: v["vectors_sha256"] for k, v in frozen_rec["directions"].items()},
    )
    store.record_check(
        "directions_expect_current_adapter",
        True,
        "A/B loaded with expect from current adapter metadata (model, revision, layer, "
        "boundary, hidden size, token selector)",
    )
    store.record_metric("exploratory_reasons", [PILOT_REASON, *reasons])
    store.record_metric("forbidden_seed_sources", sources)
    seeds = list(range(rec.seed_offset, rec.seed_offset + rec.n_seeds))
    store.record_check(
        "no_seed_overlap_with_m2",
        True,
        {"recurrence_seeds": [seeds[0], seeds[-1]], "n_sources": len(sources)},
    )
    itt: dict[str, Any] = {
        "n_seeds_assigned": rec.n_seeds,
        "n_pairs": len(pairs),
        "n_excluded": len(exclusions),
        "exclusions": [
            {"seed": e.seed, "reason": e.reason, "attempts": e.attempts} for e in exclusions
        ],
        "n_prompts": len(prompts),
        "event_offset_counts": dict(Counter(str(p.event_offset) for p in pairs)),
        "attempt_counts": dict(Counter(str(p.attempts) for p in pairs)),
    }
    if itt["n_pairs"] + itt["n_excluded"] != rec.n_seeds:
        raise RecurrenceError("pairs + exclusions != assigned seeds")
    store.record_metric("intention_to_treat", itt)

    ppath, qpath = store.run_dir / PAIRS_NAME, store.run_dir / PROMPTS_NAME
    payload = _prompts_payload(prompts)
    if qpath.exists():
        if qpath.read_text(encoding="utf-8") != payload:
            raise RecurrenceError(f"{qpath} differs from the prompts rebuilt from the config")
    else:
        atomic_write_json(ppath, [p.model_dump(mode="json") for p in pairs])
        atomic_write_text(qpath, payload)
    store.record_metric("prompts_jsonl_sha256", sha256_file(qpath))
    store.record_metric("pairs_json_sha256", sha256_file(ppath))
    store.record_metric(
        "game_config_from_directions_run", frozen["cfg"].discovery.game.model_dump(mode="json")
    )


def _capture(
    cfg: RunConfig,
    adapter: HFAdapter,
    store: RunStore,
    frozen: dict[str, Any],
    directions: dict[str, tuple[DirectionArtifact, np.ndarray]],
    layer: int,
    boundary: str,
    prompts: list[RecurrencePrompt],
    load_m: Any,
    resumed: bool,
) -> None:
    model = adapter.model
    assert model is not None
    store.record_metric("load_ms", round(load_m.elapsed_ms, 2))
    assert_no_hooks(model)
    checksum_before = parameter_checksum(model)
    initial = store.manifest.metrics.get("weights_checksum_initial")
    if initial is None:
        store.record_metric("weights_checksum_initial", checksum_before)
    elif initial != checksum_before:
        raise RecurrenceError("resume: model weights checksum differs from the original session")
    dirs_ck = frozen["store"].manifest.metrics.get("weights_checksum_initial")
    store.record_check(
        "weights_match_directions_run",
        dirs_ck == checksum_before,
        {"directions_run": dirs_ck, "this_run": checksum_before},
    )
    if dirs_ck is not None and dirs_ck != checksum_before:
        raise RecurrenceError("model weights differ from those used to fit the frozen directions")

    spec = (CaptureSpec(layer=layer, boundary=boundary, token=TOKEN_SELECTOR),)  # type: ignore[arg-type]
    store.record_metric("capture", {"layer": layer, "boundary": boundary, "token": TOKEN_SELECTOR})
    token_ids = {
        p.prompt_id: adapter.encode_messages(render_recurrence_messages(p)) for p in prompts
    }
    tails = {tuple(ids[-TAIL_TOKENS:]) for ids in token_ids.values()}
    lengths = [len(v) for v in token_ids.values()]
    tail_ok = len(tails) == 1 and min(lengths) > TAIL_TOKENS
    tail_ids = list(next(iter(tails))) if len(tails) == 1 else None
    store.record_check(
        "standard_suffix_tail",
        tail_ok,
        {"n_prompts": len(prompts), "tail_tokens": TAIL_TOKENS, "distinct_tails": len(tails),
         "tail_ids": tail_ids},
    )  # fmt: skip
    if not tail_ok:
        raise RecurrenceError("capture position is not a token-identical suffix across prompts")
    dck = frozen["store"].manifest.checks.get("standard_suffix_tail")
    d_tail = (
        dck.detail.get("tail_ids") if dck is not None and isinstance(dck.detail, dict) else None
    )
    store.record_check(
        "suffix_tail_matches_directions_run",
        d_tail == tail_ids,
        {"directions_run_tail_ids": d_tail, "this_run_tail_ids": tail_ids},
    )
    if d_tail is not None and d_tail != tail_ids:
        raise RecurrenceError("suffix tail tokens differ from the frozen directions run")
    # Identical-input controls at the token level (bodies are asserted equal by build_prompts).
    by = {
        (p.seed, p.condition, p.phase, p.continuation_index): token_ids[p.prompt_id]
        for p in prompts
    }
    n_ctrl = 0
    bad: list[str] = []
    for (seed, cond, phase, c), ids in by.items():
        if cond == "setback" and phase in CONTROL_PHASES:
            n_ctrl += 1
            if by.get((seed, "neutral", phase, c)) != ids:
                bad.append(f"{seed}:{phase}")
    store.record_check(
        "identical_input_token_ids", not bad, {"n_control_pairs": n_ctrl, "differing": bad[:20]}
    )
    store.record_metric(
        "prompt_tokens", {"min": min(lengths), "max": max(lengths), "mean": float(np.mean(lengths))}
    )

    b_unit = directions["B"][1]
    b_art = directions["B"][0]
    budget = cfg.limits.max_wall_seconds
    t0 = time.perf_counter()
    n_done = n_skipped = n_backfilled = 0
    logged = {
        (e.trajectory_id, e.condition, e.phase, e.step)
        for e in store.iter_events()
        if e.phase in EVENT_PHASES
    }
    chunks = [prompts[i : i + CHUNK_SIZE] for i in range(0, len(prompts), CHUNK_SIZE)]
    store.record_metric("chunk_size", CHUNK_SIZE)

    def log(p: RecurrencePrompt, vec: np.ndarray, ms: float | None) -> None:
        z_b = standardized_projection(vec[None, :], b_unit, b_art.baseline_mean, b_art.baseline_sd)
        store.log_event(
            phase=p.phase,
            condition=p.condition,
            trajectory_id=f"seed-{p.seed}",
            step=p.continuation_index,
            prompt_hash=prompt_hash(recurrence_probe_item(p)),
            token_index=len(token_ids[p.prompt_id]) - 1,
            layer=layer,
            direction_id=b_art.direction_id,
            projection=float(z_b[0]),
            elapsed_ms=ms,
        )

    try:
        with measure("capture") as cap_m:
            for k, chunk in enumerate(chunks):
                key = chunk_key(k)
                chunk_ids = [p.prompt_id for p in chunk]
                if key in store.manifest.artifacts:
                    saved = store.load_arrays(key)
                    if saved["prompt_ids"].tolist() != chunk_ids or int(saved["layer"]) != layer:
                        raise RecurrenceError(f"resume: chunk {key} does not match prompts/layer")
                    n_skipped += 1
                    for p, vec in zip(chunk, saved["acts"], strict=True):
                        if _event_key(p) not in logged:
                            log(p, vec, None)
                            n_backfilled += 1
                    continue
                acts = np.empty((len(chunk), adapter.hidden_size), np.float32)
                timings: list[float] = []
                for r, p in enumerate(chunk):
                    if time.perf_counter() - t0 > budget:
                        raise TimeoutError(
                            f"limits.max_wall_seconds={budget} exceeded; resume with --resume"
                        )
                    fr = adapter.forward_capture(token_ids[p.prompt_id], spec)
                    (cap,) = fr.captures
                    if cap.resolved_layer != layer:
                        raise RecurrenceError("capture layer mismatch")
                    vec = np.asarray(cap.vectors[0], dtype=np.float32)
                    if not np.isfinite(vec).all():
                        raise NonFiniteActivationError(f"non-finite activation: {p.prompt_id}")
                    acts[r] = vec
                    timings.append(fr.timings.total_ms)
                    n_done += 1
                store.save_arrays(
                    key,
                    acts=acts,
                    prompt_ids=np.array(chunk_ids),
                    layer=np.array(layer, dtype=np.int64),
                )
                for p, vec, ms in zip(chunk, acts, timings, strict=True):
                    log(p, vec, ms)
    except Exception as exc:
        import torch

        if isinstance(exc, torch.cuda.OutOfMemoryError):
            store.record_check("no_oom", False, str(exc)[:1000])
            raise RuntimeError(f"CUDA out of memory during capture; stopping: {exc}") from exc
        if isinstance(exc, NonFiniteActivationError):
            store.record_check("finite_activations", False, str(exc))
        raise
    elapsed = time.perf_counter() - t0
    store.record_check("finite_activations", True, "all captured vectors finite")
    store.record_check("no_oom", True, "")
    snap = gpu_memory_snapshot()
    sessions = list(store.manifest.metrics.get("capture_sessions", []))
    sessions.append(
        {
            "resumed": resumed,
            "prompts_captured": n_done,
            "chunks_skipped_existing": n_skipped,
            "events_backfilled": n_backfilled,
            "elapsed_s": round(elapsed, 2),
            "prompts_per_sec": round(n_done / elapsed, 3) if elapsed > 0 and n_done else None,
            "peak_allocated_mib": cap_m.peak_allocated_mib,
            "peak_reserved_mib": cap_m.peak_reserved_mib,
            "load_ms": round(load_m.elapsed_ms, 2),
            "load_peak_allocated_mib": load_m.peak_allocated_mib,
            "gpu_total_mib": snap["total_mib"],
        }
    )
    store.record_metric("capture_sessions", sessions)
    store.record_metric("capture_session", sessions[-1])

    checksum_after = parameter_checksum(model)
    store.record_check(
        "weights_unchanged",
        checksum_after == checksum_before,
        {"before": checksum_before, "after": checksum_after},
    )
    try:
        assert_no_hooks(model)
        store.record_check("no_leaked_hooks", True, {"hooks": 0})
    except RuntimeError as exc:
        store.record_check("no_leaked_hooks", False, str(exc))
        raise
    if checksum_after != checksum_before:
        raise RecurrenceError("model weights changed during capture")

    # Projection table
    X = np.concatenate([store.load_arrays(chunk_key(k))["acts"] for k in range(len(chunks))])
    if X.shape != (len(prompts), adapter.hidden_size):
        raise RecurrenceError(f"activation matrix shape {X.shape} != {len(prompts)} prompts")
    table = projection_table(prompts, X, directions, {k: len(v) for k, v in token_ids.items()})
    validate_projections(table)  # schema check (raises on violations)
    if PROJECTIONS_KEY in store.manifest.artifacts:
        old = store.load_parquet(PROJECTIONS_KEY)
        if not old.equals(table):
            raise RecurrenceError("resume: existing projection table differs from recomputation")
    else:
        store.save_parquet(PROJECTIONS_KEY, table)
    n_events = sum(1 for e in store.iter_events() if e.phase in EVENT_PHASES)
    store.record_check(
        "one_event_per_prompt",
        n_events == len(prompts),
        {"events": n_events, "prompts": len(prompts)},
    )
    store.record_metric("recurrence_capture_complete", True)


def projection_table(
    prompts: Sequence[RecurrencePrompt],
    X: np.ndarray,
    directions: dict[str, tuple[DirectionArtifact, np.ndarray]],
    n_tokens: dict[str, int],
) -> pd.DataFrame:
    """Tidy table: one row per prompt x direction (columns required by ``recurrence_stats``)."""
    rows: list[dict[str, Any]] = []
    for key in ("A", "B"):
        art, unit = directions[key]
        raw = project(X, unit)
        z = standardized_projection(X, unit, art.baseline_mean, art.baseline_sd)
        for p, r, zz in zip(prompts, raw, z, strict=True):
            rows.append(
                {
                    "seed": int(p.seed),
                    "condition": p.condition,
                    "phase": p.phase,
                    "continuation_index": (
                        float(p.continuation_index) if p.continuation_index is not None else np.nan
                    ),
                    "direction": key,
                    "direction_id": art.direction_id,
                    "z": float(zz),
                    "raw_dot": float(r),
                    "n_log_lines": int(p.factors["n_log_lines"]),
                    "body_chars": int(p.factors["body_chars"]),
                    "n_tokens": int(n_tokens[p.prompt_id]),
                    "prompt_id": p.prompt_id,
                    "event_step": int(p.factors["event_step"]),
                    "offset": int(p.factors["offset"]),
                }
            )
    df = pd.DataFrame(rows)
    if not np.isfinite(df[["z", "raw_dot"]].to_numpy()).all():
        raise NonFiniteActivationError("non-finite projection")
    return df


# ============================================================================================
# analyze
# ============================================================================================


def _clean(x: Any) -> Any:
    """JSON-safe copy: NaN/inf -> None, numpy scalars -> Python, int keys -> str."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def length_matched_analysis(
    proj: pd.DataFrame, plan: Any, seed: int, control_phases: Sequence[str]
) -> dict[str, Any]:
    """EXPLORATORY: the primary statistic restricted to seeds whose setback and neutral
    continuation prompts have the same number of log lines (dlines == 0)."""
    v = validate_projections(proj)
    d = paired_differences(v)
    cont = d[(d["phase"] == "continuation") & (d["direction"] == plan.primary_direction)]
    per = cont.groupby("seed")["d_lines"].agg(["min", "max"])
    matched = sorted(int(s) for s, r in per.iterrows() if r["min"] == 0 and r["max"] == 0)
    dist = {str(int(k)): int(n) for k, n in Counter(per["max"].tolist()).items()}
    out: dict[str, Any] = {
        "analysis": "exploratory",
        "criterion": "seeds whose continuation prompts have dlines == 0 (setback - neutral)",
        "direction": plan.primary_direction,
        "n_seeds_total": int(len(per)),
        "n_seeds_matched": len(matched),
        "matched_seeds": matched,
        "dlines_distribution": dict(sorted(dist.items(), key=lambda kv: float(kv[0]))),
    }
    if len(matched) < 2:
        out["result"] = None
        out["note"] = f"only {len(matched)} length-matched seed(s); statistic not computed"
        return out
    sub = v.table[v.table["seed"].isin(matched)].reset_index(drop=True)
    r = primary_endpoint(sub, plan, seed, control_phases)
    out["result"] = {
        "n_seeds": r.n_seeds,
        "estimate": r.estimate,
        "ci_low": r.ci_low,
        "ci_high": r.ci_high,
        "ci_level": r.ci_level,
        "p_value": r.p_value,
        "dz": r.dz,
        "sd": r.sd,
        "rule_outcome_exploratory": r.decision,
    }
    return out


def _f(x: Any, nd: int = 3) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return "n/a" if not math.isfinite(x) else f"{x:.{nd}f}"
    return str(x)


def _length_matched_section(lm: dict[str, Any]) -> str:
    L = [
        "## Length-matched subset (EXPLORATORY)",
        "",
        f"Criterion: {lm['criterion']}; direction {lm['direction']}. Same statistic as the "
        "primary endpoint (mean per-seed continuation d, seed-bootstrap CI, sign-flip p), on a "
        "post-hoc subset: exploratory only, not a test of the pre-specified hypothesis.",
        "",
        f"- seeds analysed in primary: {lm['n_seeds_total']}; length-matched seeds: "
        f"**{lm['n_seeds_matched']}**",
        f"- dlines (setback - neutral) distribution over seeds: {lm['dlines_distribution']}",
    ]
    r = lm.get("result")
    if r is None:
        L.append(f"- {lm.get('note')}")
    else:
        L += [
            "",
            "| direction | n seeds | mean d | CI | sign-flip p | dz | sd "
            "| rule outcome (exploratory) |",
            "|---|---|---|---|---|---|---|---|",
            f"| {lm['direction']} | {r['n_seeds']} | {_f(r['estimate'])} | "
            f"{r['ci_level']:.0%} [{_f(r['ci_low'])}, {_f(r['ci_high'])}] | {_f(r['p_value'])} | "
            f"{_f(r['dz'])} | {_f(r['sd'])} | `{r['rule_outcome_exploratory']}` |",
        ]
    L.append("")
    return "\n".join(L)


def _run_details_section(store: RunStore) -> str:
    m = store.manifest.metrics
    fd = m.get("frozen_directions", {})
    itt = m.get("intention_to_treat", {})
    cap = m.get("capture_sessions", [])
    L = [
        "## Run details",
        "",
        f"- run: `{store.run_id}`; synthetic: {store.manifest.synthetic}; recurrence protocol "
        f"`{m.get('recurrence_protocol')}`",
        f"- frozen directions run `{fd.get('run_id')}` (protocol {fd.get('protocol_version')}, "
        f"freeze manifest sha256 `{fd.get('freeze_manifest_sha256')}`, confirmatory_eligible "
        f"{fd.get('confirmatory_eligible')}); layer {fd.get('selected_layer')}, boundary "
        f"`{fd.get('boundary')}`, token `{fd.get('token_selector')}`",
    ]
    for k, d in (fd.get("directions") or {}).items():
        L.append(
            f"- direction {k}: `{d['direction_id']}` sha256 `{d['vectors_sha256']}`; discovery "
            f"baseline mean {_f(d['baseline_mean'], 4)}, sd {_f(d['baseline_sd'], 4)} "
            f"(n {d['baseline_n']})"
        )
    L += [
        f"- intention to treat: {itt.get('n_seeds_assigned')} seeds assigned, "
        f"{itt.get('n_pairs')} matched pairs, {itt.get('n_excluded')} excluded; "
        f"{itt.get('n_prompts')} prompts; event offsets {itt.get('event_offset_counts')}; "
        f"attempts {itt.get('attempt_counts')}",
        "- forbidden (Milestone 2) seed sources: "
        + "; ".join(
            f"{s['run_id']} [{s.get('seed_offset')}, +{s.get('n_seeds')}) ({s['role']})"
            for s in m.get("forbidden_seed_sources", [])
        ),
        f"- prompt tokens: {m.get('prompt_tokens')}",
    ]
    for i, s in enumerate(cap):
        L.append(
            f"- capture session {i + 1}: {s['prompts_captured']} prompts in {s['elapsed_s']} s "
            f"({s['prompts_per_sec']} /s), chunks skipped {s['chunks_skipped_existing']}, peak "
            f"allocated {_f(s['peak_allocated_mib'], 1)} MiB (load "
            f"{_f(s['load_peak_allocated_mib'], 1)} MiB), load {s['load_ms']} ms"
        )
    L += ["", "| check | passed |", "|---|---|"]
    for name, c in sorted(store.manifest.checks.items()):
        L.append(f"| {name} | {c.passed} |")
    L.append("")
    return "\n".join(L)


def run_analyze(run_dir: str | Path, force_reanalyze: bool = False) -> Path:
    """Pre-specified + exploratory analysis. Writes once; ``force_reanalyze`` adds new files."""
    store = RunStore.open(run_dir)
    if store.manifest.metrics.get("recurrence_capture_complete") is not True:
        raise RecurrenceError(f"run {store.run_id} has not completed the recurrence capture")
    if raw_config_hash(store.manifest.config) != store.manifest.config_hash:
        raise RecurrenceError("manifest config does not match its recorded config_hash")
    cfg = RunConfig.model_validate(store.manifest.config)
    rec = cfg.recurrence
    assert rec is not None
    plan = rec.analysis
    rpath = store.run_dir / RESULTS_NAME
    names: tuple[str, ...] = (RESULTS_NAME, REPORT_NAME, TRAJECTORY_CSV_NAME)
    if rpath.exists() or (store.run_dir / REPORT_NAME).exists():
        if not force_reanalyze:
            raise FileExistsError(
                f"{RESULTS_NAME} already exists for {store.run_id}; analysis is run once per run "
                "(use --force-reanalyze to write new timestamped files)"
            )
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
        names = tuple(f"{Path(n).stem}-{stamp}{Path(n).suffix}" for n in names)
    paths = [store.run_dir / n for n in names]
    for p in paths:
        if p.exists():
            raise FileExistsError(f"refusing to overwrite {p}")
    res_path, rep_path, csv_path = paths

    with store.running():
        proj = store.load_parquet(PROJECTIONS_KEY)
        v = validate_projections(proj)
        control_phases = tuple(CONTROL_PHASES) if rec.reset_control else ("baseline",)
        primary = primary_endpoint(v, plan, cfg.seed, control_phases)
        controls = primary.controls
        traj = trajectory_table(v, plan, cfg.seed)
        sens = length_adjusted_sensitivity(v, plan, cfg.seed)
        lm = length_matched_analysis(proj, plan, cfg.seed, control_phases)

        m = store.manifest.metrics
        fd = m.get("frozen_directions", {})
        itt = m.get("intention_to_treat", {})
        reasons = list(m.get("exploratory_reasons") or [PILOT_REASON])
        if PILOT_REASON not in reasons:
            reasons.insert(0, PILOT_REASON)
        if store.manifest.synthetic:
            reasons.append("synthetic run (tiny/mock model): not a measurement")
        if not rec.reset_control:
            reasons.append("reset control disabled in the config: only the baseline control ran")
        cf = m.get("config_file")
        meta_model = store.manifest.provenance.get("model_metadata", {})
        exclusions = {
            "seeds assigned (intention to treat)": itt.get("n_seeds_assigned"),
            "matched pairs built": itt.get("n_pairs"),
            "seeds excluded at pair construction": itt.get("n_excluded"),
        }
        for e in itt.get("exclusions", []):
            exclusions[f"excluded seed {e['seed']}"] = e["reason"]
        meta = {
            "run_name": f"{cfg.name} ({store.run_id})",
            "protocol_version": f"{m.get('recurrence_protocol')} (directions protocol "
            f"{fd.get('protocol_version')})",
            "config_sha": cf["sha256"] if cf else f"n/a (config hash {store.manifest.config_hash})",
            "directions_run": fd.get("run_id"),
            "directions_sha": ", ".join(
                f"{d['direction_id']}={d['vectors_sha256']}"
                for d in (fd.get("directions") or {}).values()
            ),
            "model": f"{meta_model.get('model_name')} @ {meta_model.get('revision')} "
            f"({meta_model.get('dtype')}, {meta_model.get('device')}), layer "
            f"{fd.get('selected_layer')} {fd.get('boundary')}",
            "created_at": store.manifest.created_at,
            "exclusions": exclusions,
        }
        text = render_recurrence_report(
            primary, controls, traj, sens, meta, store.manifest.synthetic, reasons
        )
        text += "\n" + _length_matched_section(lm) + "\n" + _run_details_section(store)
        text += (
            "\nNothing here is evidence of consciousness, subjective experience or suffering. "
            "Projections are standardized scores along fixed directions, not probabilities.\n"
        )
        payload = _clean(
            {
                "run_id": store.run_id,
                "synthetic": store.manifest.synthetic,
                "analyzed_at": datetime.now(UTC).isoformat(),
                "plan": plan.model_dump(mode="json"),
                "control_phases": list(control_phases),
                "exploratory_reasons": reasons,
                "meta": meta,
                "primary": primary.model_dump(mode="json"),
                "controls": controls.model_dump(mode="json"),
                "trajectory_exploratory": traj.to_dict("records"),
                "length_adjusted_sensitivity_exploratory": sens,
                "length_matched_exploratory": lm,
                "projections_sha256": store.manifest.artifacts[PROJECTIONS_KEY].sha256,
            }
        )
        atomic_write_json(res_path, payload)
        atomic_write_text(rep_path, text)
        atomic_write_text(csv_path, traj.to_csv(index=False))
        summary = {
            "results_file": res_path.name,
            "report_file": rep_path.name,
            "trajectory_csv": csv_path.name,
            "results_sha256": sha256_file(res_path),
            "decision": primary.decision,
            "estimate": primary.estimate,
            "ci": [primary.ci_low, primary.ci_high],
            "p_value": primary.p_value,
            "n_seeds": primary.n_seeds,
            "controls_passed": controls.passed,
            "controls_max_abs_d": controls.max_abs_d,
        }
        if "recurrence_analysis" not in m:
            store.record_metric("recurrence_analysis", _clean(summary))
        else:
            reruns = list(m.get("recurrence_reanalyses", []))
            reruns.append(_clean(summary))
            store.record_metric("recurrence_reanalyses", reruns)
        store.record_check(
            "identical_input_controls", controls.passed, _clean(controls.model_dump())
        )
    print(
        f"[{'SYNTHETIC ' if store.manifest.synthetic else ''}analyze] {store.run_id}: decision "
        f"{primary.decision}; estimate {primary.estimate:.4f} [{primary.ci_low:.4f}, "
        f"{primary.ci_high:.4f}], p {primary.p_value:.4f}; report {rep_path}"
    )
    return rep_path


__all__ = [
    "RecurrenceError",
    "eligibility",
    "forbidden_seed_sources",
    "length_matched_analysis",
    "load_frozen_directions",
    "load_frozen_run",
    "projection_table",
    "run_analyze",
    "run_experiment",
]
