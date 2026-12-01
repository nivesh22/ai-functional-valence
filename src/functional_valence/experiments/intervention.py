"""Milestone 4 causal-intervention pilot (Design 5, R08, R11): calibrate -> main -> analyze.

Command (see :mod:`functional_valence.cli`)::

    intervene --config CFG [--runs-dir DIR] [--stage calibrate|main|analyze|all] [--run RUN]

The pre-specified plan is :class:`~functional_valence.config.InterventionPlan` (read its
docstring and the header of ``configs/m4_intervention.yaml``, incl. amendments A1-A3). This
module only produces the measurements; every statistic and decision comes from
:mod:`functional_valence.evaluation.intervention_stats`.

Setup (every stage)
-------------------
1. The frozen Milestone 2 run (``intervention.directions_run``) is opened exactly as in
   Milestone 3 (manifest / freeze manifest consistency); its directions must be
   ``confirmatory_eligible`` (:func:`check_eligibility`, there is no allow flag for M4). The
   readout layer must equal the frozen selected layer. Readout directions A and B are loaded at
   that layer with ``expect`` from the CURRENT adapter metadata and their sha256 checked against
   the freeze manifest. Intervention directions are the discovery-fit ``B_game-L{l}`` artifacts
   of the same run for every ``plan.intervention_layers`` (loaded with ``expect``; sha256
   recorded; only the readout layer was validation-selected).
2. Calibration seeds ``[calibration_seed_offset, +n_calibration_seeds)`` and main seeds
   ``[main_seed_offset, +n_main_seeds)`` must be disjoint from each other, from every Milestone 2
   game-seed range and from every Milestone 3 recurrence range found under ``runs_dir``
   (overlap raises). Pairs are built with :func:`environments.recurrence.build_episode_pair`
   (game config and rendering of the frozen run); seeds without a valid pair are exclusions
   (intention-to-treat counts).

Measurements (``measurement_path == "full_forward"``, amendment A1)
-------------------------------------------------------------------
Per seed and history, the Milestone 3 prompts of phase ``event`` and ``continuation`` (c1..cK)
are run as ONE forward each with the intervention hooks restricted to the span positions; the
layer-``readout_layer`` residual (post, last token) is read out and converted to standardized
projections on A and B (frozen discovery baselines). Spans:

- setback histories: the token span of the setback clause (LAST occurrence of the render
  style's setback sentence; it must lie on the line starting ``"Step {event_step}:"``);
- neutral histories: no intervention (``noop`` only), on the move sentence of the event step.
  EXPLORATORY (main seeds only, selected k): ``target`` on that neutral span.

Conditions: setback x {noop, sham@k, target@k} (every k of ``plan.dose_grid`` on calibration
seeds; only the selected k on main seeds), neutral x {noop}. Each setback prompt is also run
without any hook ("plain"): ``noop_rel_l2`` = max over the seed's prompts of
||readout(noop hooks) - readout(plain)|| / ||readout(plain)||. ``sham_b_ratio`` per seed and
layer = max over the seed's sham forwards of |Δ mean projection on unit(B_l) at the span| /
(k * norm_l), from the hook log (R08).

Competence per (seed, history, mode, k), same span and edit:

- NLL (amendment A2, ``nll_scope == "continuation_lines"``): taken from the c_K forward
  (history + all continuation lines + suffix); mean token NLL over the tokens whose character
  span lies entirely inside the continuation-lines text (offset mapping).
- Recall: messages are built explicitly as ``[{"role": "user", "content": GAME_PREAMBLE +
  "\\n\\n" + <full history log> + "\\n\\n" + recall_question}]`` (the M2/M3 preamble; the
  question replaces ``STANDARD_SUFFIX``). ``recall_logit_diff`` = logit("Yes") - logit("No") of
  the first answer token at the final position; ``recall_correct`` per the stats module
  (diff > 0 on setback, < 0 on neutral histories).

Stages
------
- :func:`run_calibrate` (creates the run): calibration seeds, all k; ``select_dose`` ->
  ``dose_selection.json`` + ``calibration_report.md``. Status ``manipulation_failed`` or
  ``no_gap_to_close`` stops the study: main is never run.
- :func:`run_main`: refuses unless calibration succeeded (status full/partial); main seeds at
  the selected k; tidy obs / competence / check / intervention-log tables; optional fp32
  replay-equivalence spot check.
- :func:`run_analyze_intervention`: manipulation checks, primary endpoint, competence
  equivalence, decision and exploratory trajectory -> ``intervention_report.md`` and
  ``intervention_results.json`` (written once; never overwritten).

Projections are standardized scores along fixed directions; nothing here measures or implies
affect, subjective experience or welfare.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from functional_valence.activations.hooks import (
    NonFiniteActivationError,
    assert_no_hooks,
    capture_residual,
    parameter_checksum,
)
from functional_valence.config import (
    CaptureSpec,
    GameDatasetConfig,
    InterventionConfig,
    RecurrenceConfig,
    RunConfig,
)
from functional_valence.datasets.schema import GAME_PREAMBLE
from functional_valence.environments.recurrence import (
    Exclusion,
    build_episode_pair,
    build_prompts,
    render_recurrence_messages,
)
from functional_valence.environments.recurrence_schema import EpisodePair, RecurrencePrompt
from functional_valence.environments.render import (
    EVENT_SENTENCES,
    MINIMAL_PAIR_EVENT_SENTENCES,
)
from functional_valence.evaluation import intervention_stats as istats
from functional_valence.evaluation.intervention_stats import (
    CHECK_METRICS,
    DoseSelection,
    competence_equivalence,
    decide,
    manipulation_checks,
    plan_text,
    primary_endpoint,
    render_intervention_report,
    trajectory_table,
)
from functional_valence.evaluation.recurrence_stats import _ci, _f
from functional_valence.experiments.discovery import (
    DIRECTIONS_DIR,
    TAIL_TOKENS,
    TOKEN_SELECTOR,
    _resolve_resume_cfg,
    config_file_record,
    direction_expect,
    resolve_run_dir,
)
from functional_valence.experiments.recurrence import (
    DIRECTION_NAMES,
    _clean,
    forbidden_seed_sources,
    load_frozen_directions,
    load_frozen_run,
    raw_config_hash,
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
from functional_valence.probing.validation import FreezeManifest
from functional_valence.provenance import collect_provenance
from functional_valence.runstore.atomic import atomic_write_json, atomic_write_text, sha256_file
from functional_valence.runstore.store import RunStore
from functional_valence.seeding import build_seed_manifest, seed_everything
from functional_valence.steering.interventions import (
    InterventionSpec,
    VectorRef,
    intervention_vectors,
)
from functional_valence.steering.replay import (
    AnswerTokens,
    SpanError,
    TokenOffsets,
    full_forward_capture,
    history_end_position,
    locate_span,
    replay_capture,
    resolve_yes_no_tokens,
    split_point,
    token_offsets,
    yes_no_logit_diff,
)

INTERVENTION_PROTOCOL = "m4-intervention-pilot-v1"
ORIGINAL_CONFIG_SHA_PREFIX = "08e5e53b"
AMENDMENTS: tuple[str, ...] = (
    "A1 (2026-11-30, before any M4 data): measurement_path = full_forward. bf16 two-pass cache "
    "replay differed from a single forward by ~2% rel-L2 in an engineering test on an M3 prompt; "
    "one forward with the edit restricted to the setback-clause positions is causally identical "
    "to hooks-off replay. Replay is retained only as an fp32 equivalence spot check.",
    "A2: nll_scope = continuation_lines (NLL over continuation-line tokens only, not template "
    "tokens).",
    "A3: the no-op recall accuracy threshold applies to EACH history separately (code-level "
    "rule in intervention_stats.competence_equivalence).",
)
DIRECTION_NOTE = (
    "Only the readout-layer directions were validation-selected (freeze manifest). The per-layer "
    "intervention directions B_l are discovery-fit vectors of the same frozen run; B at "
    "layers 10-14 failed the confound gate on validation. Manipulation checks decide whether "
    "the edit works."
)
PILOT_REASON = "pilot sample size is an engineering pilot, not powered"
STAGES: tuple[str, str] = ("calibration", "main")
PHASES_USED = ("event", "continuation")
DOSE_SELECTION_NAME = "dose_selection.json"
CALIBRATION_REPORT_NAME = "calibration_report.md"
REPORT_NAME = "intervention_report.md"
RESULTS_NAME = "intervention_results.json"
TRAJECTORY_CSV_NAME = "intervention_trajectory.csv"
CHUNK_SEEDS = 10  # seeds per resumable chunk (module-level so tests can shrink it)
TABLES = ("obs", "comp", "checks", "ivlog")
STOP_STATUSES = ("manipulation_failed", "no_gap_to_close")
GO_STATUSES = ("full", "partial")
FP32_SPOT_SEEDS = 3

Stage = Literal["calibration", "main"]


class InterventionError(RuntimeError):
    """Pipeline contract violation or a refused stage (not a statistical outcome)."""


# ============================================================================================
# Frozen run, directions, seeds
# ============================================================================================


def check_eligibility(fm: FreezeManifest) -> list[str]:
    """M4 requires confirmatory-eligible frozen directions (no allow flag exists for M4).

    Returns exploratory reasons implied by the directions (none when eligible); raises otherwise.
    Tests on the synthetic tiny model monkeypatch this function (documented there).
    """
    if fm.selection_failed or fm.selected_layer is None or not fm.directions:
        raise InterventionError(
            f"directions run {fm.run_id}: selection failed; there are no frozen directions"
        )
    if not fm.confirmatory_eligible:
        raise InterventionError(
            f"directions run {fm.run_id} is not confirmatory_eligible (synthetic={fm.synthetic}); "
            "Milestone 4 requires eligible frozen directions"
        )
    return []


def resolve_readout_layer(iv: InterventionConfig, fm: FreezeManifest) -> int:
    if fm.selected_layer is None:
        raise InterventionError("frozen run has no selected layer")
    layer = int(fm.selected_layer) if iv.readout_layer is None else int(iv.readout_layer)
    if layer != int(fm.selected_layer):
        raise InterventionError(
            f"readout_layer {layer} != frozen selected layer {fm.selected_layer}"
        )
    return layer


def load_intervention_directions(
    directions_dir: Path, meta: dict[str, Any], layers: Sequence[int]
) -> dict[int, tuple[DirectionArtifact, np.ndarray]]:
    """``B_game-L{l}`` at every intervention layer (post boundary), loaded with ``expect``."""
    out: dict[int, tuple[DirectionArtifact, np.ndarray]] = {}
    for layer in layers:
        expect = {
            **direction_expect(meta, int(layer), "post"),
            "token_selector": TOKEN_SELECTOR,
            "name": DIRECTION_NAMES["B"],
        }
        art, _, unit = load_direction(
            direction_paths(directions_dir, f"{DIRECTION_NAMES['B']}-L{int(layer)}")[1], expect
        )
        out[int(layer)] = (art, unit)
    return out


def recurrence_sources(runs_dir: str | Path) -> list[dict[str, Any]]:
    """Milestone 3 recurrence seed ranges of every run under ``runs_dir`` (forbidden for M4)."""
    out: list[dict[str, Any]] = []
    root = Path(runs_dir)
    if not root.is_dir():
        return out
    for rd in sorted(p for p in root.iterdir() if p.is_dir()):
        mpath = rd / "manifest.json"
        if not mpath.is_file():
            continue
        try:
            raw = json.loads(mpath.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            out.append({"run_id": rd.name, "role": "unreadable_manifest_skipped"})
            continue
        rec = (raw.get("config") or {}).get("recurrence")
        if not rec:
            continue
        fields = RecurrenceConfig.model_fields
        out.append(
            {
                "run_id": raw.get("run_id", rd.name),
                "role": "m3_recurrence_run",
                "seed_offset": int(rec.get("seed_offset", fields["seed_offset"].default)),
                "n_seeds": int(rec.get("n_seeds", fields["n_seeds"].default)),
            }
        )
    return out


def stage_seeds(iv: InterventionConfig, stage: Stage) -> list[int]:
    if stage == "calibration":
        return list(
            range(iv.calibration_seed_offset, iv.calibration_seed_offset + iv.n_calibration_seeds)
        )
    return list(range(iv.main_seed_offset, iv.main_seed_offset + iv.n_main_seeds))


def check_seed_ranges(
    iv: InterventionConfig, frozen: dict[str, Any], runs_dir: str | Path
) -> dict[str, Any]:
    """Raise if calibration/main seeds overlap each other or any M2/M3 seed range."""
    m2, sources = forbidden_seed_sources(frozen, runs_dir)
    m3_src = recurrence_sources(runs_dir)
    forbidden = set(m2)
    for s in m3_src:
        if "seed_offset" in s:
            forbidden |= set(range(s["seed_offset"], s["seed_offset"] + s["n_seeds"]))
    cal, main = set(stage_seeds(iv, "calibration")), set(stage_seeds(iv, "main"))
    if cal & main:
        raise ValueError(f"calibration and main seeds overlap: e.g. {sorted(cal & main)[:5]}")
    for name, s in (("calibration", cal), ("main", main)):
        bad = s & forbidden
        if bad:
            raise ValueError(
                f"{name} seeds overlap {len(bad)} forbidden (Milestone 2/3) seeds, e.g. "
                f"{sorted(bad)[:5]}"
            )
    return {
        "calibration": [min(cal), max(cal)],
        "main": [min(main), max(main)],
        "n_forbidden": len(forbidden),
        "sources": sources + m3_src,
    }


def recurrence_config_for(iv: InterventionConfig, stage: Stage) -> RecurrenceConfig:
    """A RecurrenceConfig with the M4 pair-construction fields (same semantics as M3)."""
    seeds = stage_seeds(iv, stage)
    return RecurrenceConfig(
        directions_run=iv.directions_run,
        allow_ineligible_directions=False,
        n_seeds=len(seeds),
        seed_offset=seeds[0],
        assignment_seed=iv.assignment_seed,
        event_offsets=list(iv.event_offsets),
        max_event_attempts=iv.max_event_attempts,
        max_steps=iv.max_steps,
        continuation_lines=list(iv.continuation_lines),
        reset_control=False,
    )


def build_stage_pairs(
    iv: InterventionConfig, game_cfg: GameDatasetConfig, stage: Stage
) -> tuple[list[EpisodePair], list[Exclusion], dict[int, list[RecurrencePrompt]]]:
    rec = recurrence_config_for(iv, stage)
    pairs: list[EpisodePair] = []
    excl: list[Exclusion] = []
    prompts: dict[int, list[RecurrencePrompt]] = {}
    for seed in stage_seeds(iv, stage):
        out = build_episode_pair(seed, game_cfg, rec)
        if isinstance(out, Exclusion):
            excl.append(out)
            continue
        pairs.append(out)
        prompts[seed] = build_prompts(out, game_cfg, rec)
    return pairs, excl, prompts


# ============================================================================================
# Prompts, spans and token ranges
# ============================================================================================


def setback_sentence(game_cfg: GameDatasetConfig) -> str:
    table = (
        MINIMAL_PAIR_EVENT_SENTENCES
        if game_cfg.render_style == "minimal_pair"
        else (EVENT_SENTENCES)
    )
    return table["setback"]


def recall_messages(history_body: str, question: str) -> list[dict[str, str]]:
    """M2/M3 game preamble + full history log + the recall question (replaces the suffix)."""
    return [{"role": "user", "content": f"{GAME_PREAMBLE}\n\n{history_body}\n\n{question}"}]


def _needle_bounds(to: TokenOffsets, needle: str) -> tuple[int, int]:
    pat: Any = needle.encode("utf-8") if isinstance(to.text, bytes) else needle
    start = to.text.rfind(pat)
    if start < 0:
        raise SpanError(f"{needle!r} not found in the rendered prompt")
    return start, start + len(pat)


def _overlapping(to: TokenOffsets, s0: int, s1: int) -> list[int]:
    pos = [i for i, (s, e) in enumerate(to.offsets) if e > s and s < s1 and e > s0]
    if not pos or pos != list(range(pos[0], pos[-1] + 1)):
        raise SpanError(f"no contiguous tokens over chars [{s0}, {s1}): {pos}")
    return pos


def setback_span(
    adapter: HFAdapter, messages: list[dict[str, str]], needle: str, event_step: int
) -> list[int]:
    """Token positions of the LAST occurrence of the setback clause; it must be the forced event
    (exactly one occurrence, on the line starting ``"Step {event_step}:"``)."""
    content = messages[-1]["content"]
    n = content.count(needle)
    if n != 1:
        raise SpanError(f"expected exactly one setback clause in the history, found {n}")
    i = content.rfind(needle)
    line = content[content.rfind("\n", 0, i) + 1 : i]
    if not line.startswith(f"Step {event_step}:"):
        raise SpanError(f"setback clause is not on the event step line (line starts {line!r})")
    pos = locate_span(adapter, messages, needle)
    to = token_offsets(adapter, messages)
    s0, s1 = _needle_bounds(to, needle)
    if pos != _overlapping(to, s0, s1):
        raise SpanError("locate_span disagrees with the offset mapping")
    return pos


def event_move_span(
    adapter: HFAdapter, messages: list[dict[str, str]], event_step: int
) -> list[int]:
    """Token positions of the move sentence on the event step line (neutral histories)."""
    content = messages[-1]["content"]
    prefix = f"Step {event_step}: "
    i = content.find("\n" + prefix)
    if i < 0 or content.find("\n" + prefix, i + 1) >= 0:
        raise SpanError(f"event step line {prefix!r} not found exactly once")
    rest = content[i + 1 + len(prefix) :]
    end = rest.find(".")
    if end < 0:
        raise SpanError("event step line has no sentence end")
    move = rest[: end + 1]
    to = token_offsets(adapter, messages)
    full = "\n" + prefix + move
    s0, s1 = _needle_bounds(to, full)
    head = (
        len(("\n" + prefix).encode("utf-8")) if isinstance(to.text, bytes) else len("\n" + prefix)
    )
    return _overlapping(to, s0 + head, s1)


def continuation_nll_tokens(
    adapter: HFAdapter, messages: list[dict[str, str]], history_body: str, lines_text: str
) -> tuple[int, list[int]]:
    """``(history_len, token indices)`` for the continuation-lines NLL scope (amendment A2).

    ``history_len`` = 1 + index of the last token overlapping the end of the history log; the
    returned tokens have their whole character span inside the continuation-lines text, which
    starts one character (the newline) after the history log.
    """
    h_end = history_end_position(adapter, messages, history_body)
    to = token_offsets(adapter, messages)
    _, hb1 = _needle_bounds(to, history_body)
    sep = 1
    if isinstance(to.text, bytes):
        ls = hb1 + sep
        le = ls + len(lines_text.encode("utf-8"))
        ok = to.text[ls:le] == lines_text.encode("utf-8")
    else:
        ls = hb1 + sep
        le = ls + len(lines_text)
        ok = to.text[ls:le] == lines_text
    if not ok:
        raise SpanError("continuation lines do not follow the history log in the prompt")
    toks = [i for i, (s, e) in enumerate(to.offsets) if e > s and s >= ls and e <= le]
    if not toks or toks[0] <= h_end:
        raise SpanError("no continuation-line tokens after the history")
    return h_end + 1, toks


@dataclass
class PromptUnit:
    kind: str  # "event" | "c1".."cK" | "recall"
    phase: str | None  # obs phase; None for recall
    ci: int | None
    ids: list[int]
    positions: list[int]
    user_sha256: str
    history_len: int | None = None  # set on the c_K prompt (NLL)
    nll_tokens: list[int] = field(default_factory=list)


@dataclass
class HistoryUnits:
    history: str
    readouts: list[PromptUnit]
    recall: PromptUnit


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prepare_seed(
    adapter: HFAdapter,
    prompts: list[RecurrencePrompt],
    iv: InterventionConfig,
    needle: str,
) -> dict[str, HistoryUnits]:
    """Token ids, spans and NLL ranges of every prompt of one seed (both histories)."""
    by = {(p.condition, p.phase, p.continuation_index): p for p in prompts}
    lines = list(iv.continuation_lines)
    K = len(lines)
    out: dict[str, HistoryUnits] = {}
    for history in ("setback", "neutral"):
        ev = by[(history, "event", None)]
        event_step = int(ev.factors["event_step"])
        resolution = by[(history, "resolution", None)].body
        units: list[PromptUnit] = []
        seq: list[tuple[str, str, int | None, RecurrencePrompt]] = [("event", "event", None, ev)]
        seq += [(f"c{c}", "continuation", c, by[(history, "continuation", c)])
                for c in range(1, K + 1)]  # fmt: skip
        for kind, phase, ci, p in seq:
            msgs = render_recurrence_messages(p)
            ids = adapter.encode_messages(msgs)
            if history == "setback":
                pos = setback_span(adapter, msgs, needle, event_step)
            else:
                pos = event_move_span(adapter, msgs, event_step)
            u = PromptUnit(kind, phase, ci, ids, pos, _sha(msgs[-1]["content"]))
            if ci == K:
                u.history_len, u.nll_tokens = continuation_nll_tokens(
                    adapter, msgs, resolution, "\n".join(lines)
                )
                if pos[-1] >= u.history_len:
                    raise SpanError("span is not inside the history")
            units.append(u)
        rmsgs = recall_messages(resolution, iv.recall_question)
        rids = adapter.encode_messages(rmsgs)
        rpos = (
            setback_span(adapter, rmsgs, needle, event_step)
            if history == "setback"
            else event_move_span(adapter, rmsgs, event_step)
        )
        recall = PromptUnit("recall", None, None, rids, rpos, _sha(rmsgs[-1]["content"]))
        out[history] = HistoryUnits(history, units, recall)
    return out


# ============================================================================================
# Context
# ============================================================================================


@dataclass
class Ctx:
    cfg: RunConfig
    iv: InterventionConfig
    adapter: HFAdapter
    store: RunStore
    frozen: dict[str, Any]
    readout_layer: int
    readout: dict[str, tuple[DirectionArtifact, np.ndarray]]  # A/B at the readout layer
    ivdirs: dict[int, tuple[DirectionArtifact, np.ndarray]]  # B_l
    spec: CaptureSpec
    needle: str
    yes_no: AnswerTokens
    deltas: dict[tuple[str, float], dict[int, np.ndarray]] = field(default_factory=dict)

    @property
    def b_units(self) -> dict[int, np.ndarray]:
        return {lyr: u for lyr, (_, u) in self.ivdirs.items()}

    @property
    def b_norms(self) -> dict[int, float]:
        return {lyr: float(a.norm) for lyr, (a, _) in self.ivdirs.items()}

    def delta(self, mode: str, k: float) -> dict[int, np.ndarray]:
        key = (mode, float(k))
        if key not in self.deltas:
            self.deltas[key] = intervention_vectors(
                mode,  # type: ignore[arg-type]
                self.b_units,
                self.b_norms,
                float(k),
                self.iv.plan.sham_seed if mode == "sham" else None,
            )
        return self.deltas[key]

    def spec_for(self, mode: str, k: float, positions: list[int]) -> InterventionSpec:
        return InterventionSpec(
            mode=mode,  # type: ignore[arg-type]
            k=float(k),
            layers=tuple(sorted(self.ivdirs)),
            vectors=tuple(
                VectorRef(
                    layer=lyr,
                    direction_id=a.direction_id,
                    vectors_sha256=a.vectors_sha256,
                    norm=float(a.norm),
                )
                for lyr, (a, _) in sorted(self.ivdirs.items())
            ),  # fmt: skip
            positions=tuple(positions),
            sham_seed=self.iv.plan.sham_seed if mode == "sham" else None,
        )


def _open_frozen(cfg: RunConfig) -> tuple[dict[str, Any], list[str]]:
    iv = cfg.intervention
    assert iv is not None
    frozen = load_frozen_run(iv.directions_run, cfg.runs_dir)
    fm: FreezeManifest = frozen["fm"]
    reasons = check_eligibility(fm)
    if frozen["store"].manifest.synthetic and not cfg.synthetic:
        raise InterventionError("a non-synthetic run cannot use synthetic directions")
    resolve_readout_layer(iv, fm)
    return frozen, reasons


def _build_ctx(cfg: RunConfig, adapter: HFAdapter, store: RunStore, frozen: dict[str, Any]) -> Ctx:
    iv = cfg.intervention
    assert iv is not None
    fm: FreezeManifest = frozen["fm"]
    layer = resolve_readout_layer(iv, fm)
    if fm.boundary != "post":
        raise InterventionError(f"frozen boundary {fm.boundary!r} != 'post'")
    meta = adapter.metadata()
    ddir = frozen["dir"] / DIRECTIONS_DIR
    readout = load_frozen_directions(ddir, fm, meta, layer, fm.boundary)
    ivdirs = load_intervention_directions(ddir, meta, iv.plan.intervention_layers)
    game_cfg = frozen["cfg"].discovery.game
    probe = recall_messages("Goal: collect 1 token.", iv.recall_question)
    return Ctx(
        cfg=cfg,
        iv=iv,
        adapter=adapter,
        store=store,
        frozen=frozen,
        readout_layer=layer,
        readout=readout,
        ivdirs=ivdirs,
        spec=CaptureSpec(layer=layer, boundary="post", token="last"),
        needle=setback_sentence(game_cfg),
        yes_no=resolve_yes_no_tokens(adapter, probe),
    )


def _directions_record(ctx: Ctx) -> dict[str, Any]:
    fm: FreezeManifest = ctx.frozen["fm"]
    dstore: RunStore = ctx.frozen["store"]
    return {
        "run_id": dstore.run_id,
        "config_hash": dstore.manifest.config_hash,
        "protocol_version": dstore.manifest.metrics.get("protocol_version"),
        "freeze_manifest_sha256": ctx.frozen["freeze_sha256"],
        "confirmatory_eligible": fm.confirmatory_eligible,
        "synthetic": fm.synthetic,
        "selected_layer": fm.selected_layer,
        "readout_layer": ctx.readout_layer,
        "boundary": "post",
        "token_selector": TOKEN_SELECTOR,
        "readout_directions": {
            k: {
                "direction_id": a.direction_id,
                "vectors_sha256": a.vectors_sha256,
                "baseline_mean": a.baseline_mean,
                "baseline_sd": a.baseline_sd,
                "baseline_n": a.baseline_n,
                "validation_selected": True,
            }
            for k, (a, _) in ctx.readout.items()
        },
        "intervention_directions": {
            str(lyr): {
                "direction_id": a.direction_id,
                "vectors_sha256": a.vectors_sha256,
                "norm": a.norm,
                "validation_selected": lyr == ctx.readout_layer,
            }
            for lyr, (a, _) in sorted(ctx.ivdirs.items())
        },
        "note": DIRECTION_NOTE,
    }


def _record_common(ctx: Ctx, seed_info: dict[str, Any]) -> None:
    store, m = ctx.store, ctx.store.manifest.metrics
    rec = _directions_record(ctx)
    old = m.get("frozen_directions")
    if old is not None and old != _clean(rec):
        raise InterventionError("frozen/intervention directions differ from the original session")
    store.record_metric("frozen_directions", _clean(rec))
    store.record_check(
        "directions_sha256_match_freeze",
        True,
        {k: v["vectors_sha256"] for k, v in rec["readout_directions"].items()},
    )
    store.record_check(
        "directions_expect_current_adapter",
        True,
        "A/B (readout) and B_l (intervention) loaded with expect from current adapter metadata",
    )
    store.record_check("seeds_disjoint", True, _clean(seed_info))
    store.record_metric("forbidden_seed_sources", seed_info["sources"])
    store.record_metric(
        "yes_no_tokens",
        {"yes_id": ctx.yes_no.yes_id, "no_id": ctx.yes_no.no_id, "variant": ctx.yes_no.variant,
         "yes_piece": ctx.yes_no.yes_piece, "no_piece": ctx.yes_no.no_piece},
    )  # fmt: skip
    store.record_metric("setback_needle", ctx.needle)


def _weights_session_start(ctx: Ctx) -> str:
    model = ctx.adapter._model()
    assert_no_hooks(model)
    ck = parameter_checksum(model)
    m = ctx.store.manifest.metrics
    initial = m.get("weights_checksum_initial")
    if initial is None:
        ctx.store.record_metric("weights_checksum_initial", ck)
    elif initial != ck:
        raise InterventionError("model weights checksum differs from the run's initial checksum")
    dirs_ck = ctx.frozen["store"].manifest.metrics.get("weights_checksum_initial")
    ctx.store.record_check(
        "weights_match_directions_run",
        dirs_ck is None or dirs_ck == ck,
        {"directions_run": dirs_ck, "this_run": ck},
    )
    if dirs_ck is not None and dirs_ck != ck:
        raise InterventionError("model weights differ from those used to fit the frozen directions")
    return ck


def _weights_session_end(ctx: Ctx, before: str, stage: str) -> None:
    model = ctx.adapter._model()
    after = parameter_checksum(model)
    sessions = dict(ctx.store.manifest.metrics.get("weights_checksums_by_stage", {}))
    sessions[stage] = {"before": before, "after": after}
    ctx.store.record_metric("weights_checksums_by_stage", sessions)
    initial = ctx.store.manifest.metrics.get("weights_checksum_initial")
    ok = all(v["before"] == v["after"] == initial for v in sessions.values())
    ctx.store.record_check("weights_unchanged", ok, sessions)
    try:
        assert_no_hooks(model)
        ctx.store.record_check("no_leaked_hooks", True, {"hooks": 0})
    except RuntimeError as exc:
        ctx.store.record_check("no_leaked_hooks", False, str(exc))
        raise
    if not ok:
        raise InterventionError("model weights changed during the run")


# ============================================================================================
# Measurement
# ============================================================================================


def plain_capture(adapter: HFAdapter, ids: Sequence[int], spec: CaptureSpec) -> np.ndarray:
    """Readout of one forward with NO intervention hooks (same call as full_forward_capture)."""
    import torch

    model = adapter._model()
    assert_no_hooks(model)
    with torch.inference_mode():
        x = torch.tensor([list(ids)], dtype=torch.long, device=adapter.device)
        with capture_residual(model, (spec,), None) as cap:
            out = model(x, attention_mask=torch.ones_like(x), use_cache=False, logits_to_keep=1)
        (c,) = cap.results()
        del out
    assert_no_hooks(model)
    return np.asarray(c.vectors[0], dtype=np.float32)


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    a64, b64 = np.asarray(a, np.float64), np.asarray(b, np.float64)
    nb = float(np.linalg.norm(b64))
    return float(np.linalg.norm(a64 - b64) / nb) if nb > 0 else float("inf")


def conditions(stage: Stage, iv: InterventionConfig, k_sel: float | None) -> dict[str, list[Any]]:
    """``{history: [(mode, k, exploratory), ...]}`` for a stage."""
    if stage == "calibration":
        ks = sorted(float(k) for k in iv.plan.dose_grid)
        sb = [("noop", 0.0, False)]
        for k in ks:
            sb += [("sham", k, False), ("target", k, False)]
        return {"setback": sb, "neutral": [("noop", 0.0, False)]}
    assert k_sel is not None
    return {
        "setback": [("noop", 0.0, False), ("sham", k_sel, False), ("target", k_sel, False)],
        "neutral": [("noop", 0.0, False), ("target", k_sel, True)],
    }


def measure_seed(
    ctx: Ctx, seed: int, units: dict[str, HistoryUnits], stage: Stage, k_sel: float | None
) -> dict[str, list[dict[str, Any]]]:
    """All forwards of one seed. Returns row lists for obs / comp / checks / ivlog / events."""
    rows: dict[str, list[dict[str, Any]]] = {t: [] for t in (*TABLES, "events")}
    conds = conditions(stage, ctx.iv, k_sel)
    a_art, a_unit = ctx.readout["A"]
    b_art, b_unit = ctx.readout["B"]
    noop_rel: list[float] = []
    sham_ratio: dict[tuple[float, int], float] = {}
    plain_cache: dict[str, np.ndarray] = {}
    for history in ("setback", "neutral"):
        hu = units[history]
        for mode, k, expl in conds[history]:
            deltas = ctx.delta(mode, k)
            nll_val: float | None = None
            n_nll = 0
            for u in [*hu.readouts, hu.recall]:
                pos = u.positions
                res = full_forward_capture(
                    ctx.adapter,
                    u.ids,
                    deltas,
                    pos,
                    (ctx.spec,),
                    history_len=u.history_len,
                    b_units_for_logging=ctx.b_units,
                )
                vec = np.asarray(res.captures[0].vectors[0], dtype=np.float32)
                if not np.isfinite(vec).all() or not np.isfinite(res.final_logits).all():
                    raise NonFiniteActivationError(f"non-finite output: seed {seed} {u.kind}")
                iv_id = ctx.spec_for(mode, k, pos).intervention_id
                for lyr, lg in res.intervention_log.items():
                    rows["ivlog"].append(
                        {
                            "split": stage,
                            "seed": seed,
                            "history": history,
                            "mode": mode,
                            "k": float(k),
                            "exploratory": expl,
                            "prompt": u.kind,
                            "intervention_id": iv_id,
                            "pos_first": pos[0],
                            "pos_last": pos[-1],
                            **lg,
                        }  # fmt: skip
                    )
                    if mode == "sham" and not expl:
                        ratio = abs(float(lg["proj_change"])) / (k * ctx.b_norms[int(lyr)])
                        key = (float(k), int(lyr))
                        sham_ratio[key] = max(sham_ratio.get(key, 0.0), ratio)
                if u.kind == "recall":
                    diff = yes_no_logit_diff(ctx.adapter, res.final_logits, ctx.yes_no)
                    correct = diff > 0 if history == "setback" else diff < 0
                    if nll_val is None:
                        raise InterventionError("NLL not computed before recall")
                    rows["comp"].append(
                        {"split": stage, "seed": seed, "history": history, "mode": mode,
                         "k": float(k), "exploratory": expl, "nll_per_token": nll_val,
                         "n_nll_tokens": n_nll, "recall_logit_diff": float(diff),
                         "recall_correct": bool(correct), "n_span_positions": len(pos)}
                    )  # fmt: skip
                    continue
                if u.history_len is not None:
                    assert res.continuation_nll is not None
                    idx = [t - u.history_len for t in u.nll_tokens]
                    nll_val = float(np.mean(res.continuation_nll[idx], dtype=np.float64))
                    n_nll = len(idx)
                zs = {}
                for key, art, unit in (("A", a_art, a_unit), ("B", b_art, b_unit)):
                    z = float(
                        standardized_projection(
                            vec[None, :], unit, art.baseline_mean, art.baseline_sd
                        )[0]
                    )
                    zs[key] = z
                    rows["obs"].append(
                        {"split": stage, "seed": seed, "history": history, "mode": mode,
                         "k": float(k), "phase": u.phase,
                         "continuation_index": float(u.ci) if u.ci is not None else np.nan,
                         "direction": key, "z": z, "raw_dot": float(project(vec[None, :], unit)[0]),
                         "exploratory": expl, "prompt": u.kind, "n_tokens": len(u.ids),
                         "n_span_positions": len(pos)}
                    )  # fmt: skip
                rows["events"].append(
                    {"phase": u.phase, "condition": f"{history}/{mode}@{k:g}",
                     "trajectory_id": f"{stage}-seed-{seed}", "step": u.ci, "split": stage,
                     "prompt_hash": u.user_sha256, "token_index": len(u.ids) - 1,
                     "layer": ctx.readout_layer, "direction_id": b_art.direction_id,
                     "projection": zs["B"], "intervention_id": iv_id,
                     "elapsed_ms": round(res.elapsed_ms, 3)}
                )  # fmt: skip
                if history == "setback" and mode == "noop":
                    if u.kind not in plain_cache:
                        plain_cache[u.kind] = plain_capture(ctx.adapter, u.ids, ctx.spec)
                    noop_rel.append(_rel_l2(vec, plain_cache[u.kind]))
    rows["checks"].append(
        {"split": stage, "seed": seed, "metric": "noop_rel_l2", "layer": np.nan, "k": 0.0,
         "value": float(max(noop_rel))}
    )  # fmt: skip
    for (k, lyr), v in sorted(sham_ratio.items()):
        rows["checks"].append(
            {"split": stage, "seed": seed, "metric": "sham_b_ratio", "layer": float(lyr),
             "k": k, "value": float(v)}
        )  # fmt: skip
    return rows


# ============================================================================================
# Stage driver
# ============================================================================================


def _chunk_key(stage: str, table: str, i: int) -> str:
    return f"{stage}-{table}-{i:03d}"


def _stage_setup(
    ctx: Ctx, stage: Stage, game_cfg: GameDatasetConfig
) -> tuple[list[int], dict[int, dict[str, HistoryUnits]]]:
    """Pairs, prompts, spans and pre-measurement checks of a stage (recorded in the manifest)."""
    iv, store = ctx.iv, ctx.store
    pairs, excl, prompts = build_stage_pairs(iv, game_cfg, stage)
    seeds = stage_seeds(iv, stage)
    if len(pairs) + len(excl) != len(seeds):
        raise InterventionError("pairs + exclusions != assigned seeds")
    if len(pairs) < 2:
        raise InterventionError(f"{stage}: only {len(pairs)} valid pairs")
    itt = {
        "n_seeds_assigned": len(seeds),
        "seed_range": [seeds[0], seeds[-1]],
        "n_pairs": len(pairs),
        "n_excluded": len(excl),
        "exclusions": [
            {"seed": e.seed, "reason": e.reason, "attempts": e.attempts} for e in excl
        ],  # fmt: skip
        "event_offset_counts": dict(Counter(str(p.event_offset) for p in pairs)),
        "attempt_counts": dict(Counter(str(p.attempts) for p in pairs)),
    }
    store.record_metric(f"intention_to_treat_{stage}", itt)
    ppath = store.run_dir / f"intervention_pairs_{stage}.json"
    qpath = store.run_dir / f"intervention_prompts_{stage}.jsonl"
    payload = "".join(
        json.dumps(p.model_dump(mode="json"), sort_keys=True) + "\n"
        for s in sorted(prompts)
        for p in prompts[s]
        if p.phase in (*PHASES_USED, "resolution")
    )
    if qpath.exists():
        if qpath.read_text(encoding="utf-8") != payload:
            raise InterventionError(f"{qpath} differs from the prompts rebuilt from the config")
    else:
        atomic_write_json(ppath, [p.model_dump(mode="json") for p in pairs])
        atomic_write_text(qpath, payload)
    store.record_metric(f"prompts_{stage}_sha256", sha256_file(qpath))

    units = {s: prepare_seed(ctx.adapter, prompts[s], iv, ctx.needle) for s in sorted(prompts)}
    n_setback = sum(len(u["setback"].readouts) + 1 for u in units.values())
    store.record_check(
        f"span_located_every_setback_prompt_{stage}",
        True,
        {"n_setback_prompts": n_setback, "needle": ctx.needle,
         "span_lengths": dict(Counter(str(len(u["setback"].readouts[0].positions))
                                      for u in units.values()))},
    )  # fmt: skip
    readout_ids = [r.ids for u in units.values() for h in u.values() for r in h.readouts]
    recall_ids = [h.recall.ids for u in units.values() for h in u.values()]
    tails = {tuple(ids[-TAIL_TOKENS:]) for ids in readout_ids}
    tail_ids = list(next(iter(tails))) if len(tails) == 1 else None
    dck = ctx.frozen["store"].manifest.checks.get("standard_suffix_tail")
    d_tail = (
        dck.detail.get("tail_ids") if dck is not None and isinstance(dck.detail, dict) else None
    )
    r_tails = {tuple(ids[-(TAIL_TOKENS + 8) :]) for ids in recall_ids}
    ok = len(tails) == 1 and (d_tail is None or d_tail == tail_ids) and len(r_tails) == 1
    store.record_check(
        f"suffix_tails_identical_{stage}",
        ok,
        {"readout_prompts": len(readout_ids), "distinct_readout_tails": len(tails),
         "tail_ids": tail_ids, "directions_run_tail_ids": d_tail,
         "recall_prompts": len(recall_ids), "distinct_recall_tails": len(r_tails)},
    )  # fmt: skip
    if not ok:
        raise InterventionError("readout/recall prompt tails are not token-identical")
    lengths = [len(i) for i in readout_ids + recall_ids]
    store.record_metric(
        f"prompt_tokens_{stage}",
        {"min": min(lengths), "max": max(lengths), "mean": float(np.mean(lengths))},
    )
    return sorted(units), units


def _log_events(store: RunStore, events: list[dict[str, Any]]) -> None:
    for e in events:
        store.log_event(**e)


def _run_stage(ctx: Ctx, stage: Stage, k_sel: float | None, load_ms: float | None) -> None:
    store = ctx.store
    game_cfg = ctx.frozen["cfg"].discovery.game
    before = _weights_session_start(ctx)
    seeds, units = _stage_setup(ctx, stage, game_cfg)
    chunks = [seeds[i : i + CHUNK_SEEDS] for i in range(0, len(seeds), CHUNK_SEEDS)]
    store.record_metric(f"chunks_{stage}", {"chunk_seeds": CHUNK_SEEDS, "n_chunks": len(chunks)})
    budget = ctx.cfg.limits.max_wall_seconds
    t0 = time.perf_counter()
    logged = {e.trajectory_id for e in store.iter_events()}
    n_done = n_skipped = n_forwards = 0
    import torch

    try:
        with measure(stage) as mm:
            for i, chunk in enumerate(chunks):
                have = [t for t in TABLES if _chunk_key(stage, t, i) in store.manifest.artifacts]
                if have:
                    if len(have) != len(TABLES):
                        raise InterventionError(
                            f"chunk {stage} {i} is partially saved ({have}); cannot resume"
                        )
                    obs = store.load_parquet(_chunk_key(stage, "obs", i))
                    if sorted(int(s) for s in obs["seed"].unique()) != chunk:
                        raise InterventionError(f"resume: chunk {stage} {i} seeds differ")
                    n_skipped += 1
                    continue
                acc: dict[str, list[dict[str, Any]]] = {t: [] for t in (*TABLES, "events")}
                for seed in chunk:
                    if time.perf_counter() - t0 > budget:
                        raise TimeoutError(
                            f"limits.max_wall_seconds={budget} exceeded; resume with "
                            f"--run {store.run_id} --stage {stage}"
                        )
                    r = measure_seed(ctx, seed, units[seed], stage, k_sel)
                    for t in acc:
                        acc[t] += r[t]
                    n_forwards += len(r["events"]) + len(r["comp"])  # readouts + recall
                    n_done += 1
                for t in TABLES:
                    store.save_parquet(_chunk_key(stage, t, i), pd.DataFrame(acc[t]))
                _log_events(store, [e for e in acc["events"] if e["trajectory_id"] not in logged])
    except Exception as exc:
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            store.record_check("no_oom", False, str(exc)[:1000])
            raise RuntimeError(f"CUDA out of memory during {stage}; stopping: {exc}") from exc
        if isinstance(exc, NonFiniteActivationError):
            store.record_check("finite_activations", False, str(exc))
        raise
    elapsed = time.perf_counter() - t0
    store.record_check("finite_activations", True, "all readouts and logits finite")
    store.record_check("no_oom", True, "")
    _weights_session_end(ctx, before, stage)
    for t in TABLES:
        key = f"{stage}-{t}"
        df = pd.concat(
            [store.load_parquet(_chunk_key(stage, t, i)) for i in range(len(chunks))],
            ignore_index=True,
        )
        if key not in store.manifest.artifacts:
            store.save_parquet(key, df)
    snap = gpu_memory_snapshot()
    sessions = list(store.manifest.metrics.get(f"sessions_{stage}", []))
    sessions.append(
        {
            "seeds_measured": n_done,
            "chunks_skipped_existing": n_skipped,
            "forwards_approx": n_forwards,
            "elapsed_s": round(elapsed, 2),
            "seeds_per_min": round(60 * n_done / elapsed, 3) if elapsed > 0 and n_done else None,
            "peak_allocated_mib": mm.peak_allocated_mib,
            "peak_reserved_mib": mm.peak_reserved_mib,
            "load_ms": None if load_ms is None else round(load_ms, 2),
            "gpu_total_mib": snap["total_mib"],
        }
    )
    store.record_metric(f"sessions_{stage}", sessions)
    obs = store.load_parquet(f"{stage}-obs")
    n_expected_seeds = len(seeds)
    store.record_check(
        f"one_event_per_readout_{stage}",
        sum(1 for e in store.iter_events() if (e.split == stage)) == len(obs) // 2,
        {"obs_rows": len(obs), "seeds": n_expected_seeds},
    )
    store.record_metric(f"{stage}_complete", True)


def _open_adapter(cfg: RunConfig, local_files_only: bool) -> tuple[HFAdapter, Any]:
    with measure("load") as load_m:
        adapter = build_adapter(cfg, local_files_only=local_files_only)
    if not isinstance(adapter, HFAdapter):
        raise InterventionError(
            f"intervene requires adapter 'tiny' or 'hf', got {cfg.model.adapter!r}"
        )
    return adapter, load_m


def _check_resume_model(store: RunStore, meta: dict[str, Any]) -> None:
    old = store.manifest.provenance.get("model_metadata", {})
    for k in ("model_name", "revision", "dtype", "num_layers", "hidden_size"):
        if old.get(k) != meta.get(k):
            raise InterventionError(f"resume: model metadata {k} {old.get(k)} != {meta.get(k)}")


def _store_cfg(store: RunStore) -> RunConfig:
    if raw_config_hash(store.manifest.config) != store.manifest.config_hash:
        raise InterventionError("manifest config does not match its recorded config_hash")
    cfg = RunConfig.model_validate(store.manifest.config)
    if cfg.intervention is None:
        raise InterventionError(f"run {store.run_id} is not an intervention run")
    return cfg


# ============================================================================================
# Phase 1: calibrate
# ============================================================================================


def _jsonable(x: Any) -> Any:
    """JSON-safe copy that keeps non-finite floats as strings ("NaN", "Infinity")."""
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return "NaN" if math.isnan(x) else ("Infinity" if x > 0 else "-Infinity")
    return x


def load_dose_selection(run_dir: Path) -> DoseSelection | None:
    path = Path(run_dir) / DOSE_SELECTION_NAME
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return DoseSelection.model_validate(raw["dose"])


def _calibration_report(store: RunStore, cfg: RunConfig, dose: DoseSelection) -> str:
    iv = cfg.intervention
    assert iv is not None
    L = [f"# Milestone 4 dose calibration: {cfg.name} ({store.run_id})", ""]
    if store.manifest.synthetic:
        L += ["> **SYNTHETIC DATA** — tiny/mock model; these numbers are NOT measurements.", ""]
    L += [
        "> **EXPLORATORY** — pilot calibration on calibration seeds only.",
        "",
        "## Pre-specified plan",
        "",
        *[f"- {t}" for t in plan_text(iv.plan)],
        "",
        "## Dose calibration (calibration seeds only)",
        "",
        f"No-op event gap (setback - neutral, B): mean {_f(dose.gap_mean)}, "
        f"{dose.ci_level:.0%} CI {_ci(dose.gap_ci_low, dose.gap_ci_high)}, n = {dose.gap_n_seeds}.",
        "",
        "| k | n | mean reduction (sham - target) [CI] | p | gap closed [CI] | rule |",
        "|---|---|---|---|---|---|",
    ]
    for r in dose.rows:
        rule = "full" if r.meets_full else "partial" if r.meets_partial else "-"
        sel = " **selected**" if dose.selected_k is not None and r.k == dose.selected_k else ""
        L.append(
            f"| {r.k:g} | {r.n_seeds} | {_f(r.mean_reduction)} "
            f"{_ci(r.reduction_ci_low, r.reduction_ci_high)} | {_f(r.reduction_p)} | "
            f"{_f(r.gap_closed)} {_ci(r.gap_closed_ci_low, r.gap_closed_ci_high)} | {rule}{sel} |"
        )
    L += ["", f"Status: **{dose.status}** — {dose.status_text}", ""]
    if dose.status in STOP_STATUSES:
        L += [
            "**The study stops here: the main stage is NOT run** (pre-specified stop rule). "
            "No causal conclusion is drawn.",
            "",
        ]
    else:
        L += [f"Main stage will run at k = {dose.selected_k:g}.", ""]
    L.append("Nothing here is evidence about affect, experience or welfare.")
    return "\n".join(L) + "\n"


def run_calibrate(
    cfg: RunConfig | None,
    config_path: str | Path | None = None,
    resume: str | Path | None = None,
    local_files_only: bool = True,
) -> Path:
    """Phase 1 (creates the run unless ``resume``): calibration seeds, every k, dose rule."""
    store: RunStore | None = None
    if resume is not None:
        store = RunStore.open(resume)
        cfg = _resolve_resume_cfg(cfg, store)
        if (store.run_dir / DOSE_SELECTION_NAME).exists():
            raise FileExistsError(f"{DOSE_SELECTION_NAME} already exists for {store.run_id}")
    if cfg is None:
        raise ValueError("run_calibrate needs a config or a run to resume")
    iv = cfg.intervention
    if iv is None:
        raise InterventionError("config has no 'intervention' section")
    frozen, reasons = _open_frozen(cfg)
    seed_info = check_seed_ranges(iv, frozen, cfg.runs_dir)
    determinism = seed_everything(cfg.seed)
    seeds = build_seed_manifest(
        cfg.seed, ["assignment", "analysis"], deterministic=determinism
    ).model_dump()
    seeds["intervention_assignment_seed"] = iv.assignment_seed
    seeds["sham_seed"] = iv.plan.sham_seed
    adapter, load_m = _open_adapter(cfg, local_files_only)
    try:
        meta = adapter.metadata()
        if store is None:
            store = RunStore.create(
                cfg.runs_dir, cfg, seeds=seeds, provenance=collect_provenance(cfg, meta)
            )
        else:
            _check_resume_model(store, meta)
        with store.running():
            m = store.manifest.metrics
            store.record_metric("intervention_protocol", INTERVENTION_PROTOCOL)
            if "config_file" not in m:
                store.record_metric(
                    "config_file", None if config_path is None else config_file_record(config_path)
                )
            store.record_metric("amendments", list(AMENDMENTS))
            store.record_metric("original_config_sha256_prefix", ORIGINAL_CONFIG_SHA_PREFIX)
            store.record_metric("exploratory_reasons", [PILOT_REASON, *reasons])
            ctx = _build_ctx(cfg, adapter, store, frozen)
            _record_common(ctx, seed_info)
            _run_stage(ctx, "calibration", None, load_m.elapsed_ms)
            obs = store.load_parquet("calibration-obs")
            calib = obs[~obs["exploratory"].astype(bool)].reset_index(drop=True)
            dose = select_dose(calib, iv.plan, cfg.seed, calibration_confirmed=True)
            payload = {
                "run_id": store.run_id,
                "synthetic": store.manifest.synthetic,
                "selected_at": datetime.now(UTC).isoformat(),
                "calibration_obs_sha256": store.manifest.artifacts["calibration-obs"].sha256,
                "status": dose.status,
                "selected_k": dose.selected_k,
                "main_allowed": dose.status in GO_STATUSES,
                "dose": _jsonable(dose.model_dump(mode="python")),
            }
            dpath = store.run_dir / DOSE_SELECTION_NAME
            if dpath.exists():
                raise FileExistsError(f"refusing to overwrite {dpath}")
            atomic_write_json(dpath, payload)
            atomic_write_text(
                store.run_dir / CALIBRATION_REPORT_NAME, _calibration_report(store, cfg, dose)
            )
            store.record_metric(
                "dose_selection",
                {"status": dose.status, "selected_k": dose.selected_k,
                 "file_sha256": sha256_file(dpath)},
            )  # fmt: skip
            store.record_metric("calibration_stopped", dose.status in STOP_STATUSES)
    finally:
        adapter.close()
    assert store is not None
    print(
        f"[{'SYNTHETIC ' if cfg.synthetic else ''}calibrate] {store.run_id}: dose status "
        f"{dose.status}, selected k {dose.selected_k} -> {store.run_dir}"
    )
    return store.run_dir


def select_dose(
    calib_obs: pd.DataFrame, plan: Any, seed: int = 0, *, calibration_confirmed: bool = False
) -> DoseSelection:
    """Module-level indirection to :func:`intervention_stats.select_dose` (tests patch this)."""
    return istats.select_dose(calib_obs, plan, seed, calibration_confirmed=calibration_confirmed)


# ============================================================================================
# Phase 2: main
# ============================================================================================


def fp32_spot_check(
    ctx: Ctx, seeds: Sequence[int], units: dict[int, dict[str, HistoryUnits]], k: float
) -> dict[str, Any]:
    """Documented, NOT gated: replay vs full forward (target@k, event + c_K prompt) in fp32.

    Runs only when the loaded model is already float32 (e.g. the CPU tiny model). Loading a
    second fp32 copy of the real model is not attempted here: it is reported as skipped with the
    memory numbers that rule it out.
    """
    out: dict[str, Any] = {"gated": False, "seeds": list(seeds)}
    if ctx.cfg.model.dtype != "float32":
        n_params = sum(p.numel() for p in ctx.adapter._model().parameters())
        need = n_params * 4
        try:
            import psutil

            avail = int(psutil.virtual_memory().available)
        except ImportError:  # pragma: no cover - psutil is optional
            avail = -1
        out.update(
            status="skipped",
            reason=(
                f"model dtype is {ctx.cfg.model.dtype}; an fp32 copy needs ~{need / 2**30:.1f} GiB "
                f"(host RAM available {avail / 2**30:.1f} GiB; GPU 8 GB already holds the bf16 "
                "model). Loading it would risk OOM on this machine; the replay path is checked "
                "in fp32 by the CPU tests (tests/unit/test_steering.py) instead."
            ),
            fp32_bytes_needed=need,
            host_available_bytes=avail,
        )
        return out
    rows = []
    deltas = ctx.delta("target", k)
    for s in seeds:
        for u in (units[s]["setback"].readouts[0], units[s]["setback"].readouts[-1]):
            hlen = u.positions[-1] + 1
            h, c = split_point(u.ids, hlen)
            rp = replay_capture(ctx.adapter, h, c, deltas, u.positions, (ctx.spec,))
            ff = full_forward_capture(ctx.adapter, u.ids, deltas, u.positions, (ctx.spec,))
            rows.append(
                {"seed": s, "prompt": u.kind,
                 "rel_l2": _rel_l2(rp.captures[0].vectors[0], ff.captures[0].vectors[0])}
            )  # fmt: skip
    out.update(status="ran", rows=rows, max_rel_l2=max(r["rel_l2"] for r in rows))
    return out


def calibration_go(run_dir: Path) -> DoseSelection:
    store = RunStore.open(run_dir)
    if store.manifest.metrics.get("calibration_complete") is not True:
        raise InterventionError(f"run {store.run_id}: calibration has not completed")
    dose = load_dose_selection(store.run_dir)
    if dose is None:
        raise InterventionError(f"run {store.run_id}: no {DOSE_SELECTION_NAME}")
    if dose.status not in GO_STATUSES or dose.selected_k is None:
        raise InterventionError(
            f"run {store.run_id}: calibration status {dose.status!r}; the pre-specified stop rule "
            "applies and the main stage is NOT run"
        )
    return dose


def run_main(run_dir: str | Path, local_files_only: bool = True) -> Path:
    """Phase 2: main seeds at the selected k. Refuses unless calibration succeeded."""
    run_dir = Path(run_dir)
    dose = calibration_go(run_dir)
    store = RunStore.open(run_dir)
    if store.manifest.metrics.get("main_complete") is True:
        raise FileExistsError(f"run {store.run_id}: main stage already complete")
    cfg = _store_cfg(store)
    iv = cfg.intervention
    assert iv is not None and dose.selected_k is not None
    frozen, _ = _open_frozen(cfg)
    seed_info = check_seed_ranges(iv, frozen, cfg.runs_dir)
    seed_everything(cfg.seed)
    adapter, load_m = _open_adapter(cfg, local_files_only)
    try:
        _check_resume_model(store, adapter.metadata())
        with store.running():
            ctx = _build_ctx(cfg, adapter, store, frozen)
            _record_common(ctx, seed_info)
            store.record_metric("main_k", dose.selected_k)
            _run_stage(ctx, "main", float(dose.selected_k), load_m.elapsed_ms)
            pairs, _, prompts = build_stage_pairs(iv, frozen["cfg"].discovery.game, "main")
            spot = sorted(prompts)[:FP32_SPOT_SEEDS]
            units = {s: prepare_seed(adapter, prompts[s], iv, ctx.needle) for s in spot}
            store.record_metric(
                "fp32_replay_spot_check",
                _clean(fp32_spot_check(ctx, spot, units, float(dose.selected_k))),
            )
            assert_no_hooks(adapter._model())
    finally:
        adapter.close()
    print(
        f"[{'SYNTHETIC ' if cfg.synthetic else ''}main] {store.run_id}: k {dose.selected_k} "
        f"-> {store.run_dir}"
    )
    return store.run_dir


# ============================================================================================
# Phase 3: analyze
# ============================================================================================


def _primary_only(df: pd.DataFrame) -> pd.DataFrame:
    return df[~df["exploratory"].astype(bool)].reset_index(drop=True)


def _exploratory_neutral_section(obs: pd.DataFrame, comp: pd.DataFrame, k: float) -> str:
    """EXPLORATORY: target on the neutral event-step move sentence vs neutral noop."""
    L = ["## Exploratory: target edit on neutral histories (move sentence of the event step)", ""]
    nb = obs[(obs["history"] == "neutral") & (obs["direction"] == "B")]
    t = nb[nb["mode"] == "target"].set_index(["seed", "prompt"])["z"]
    n = nb[nb["mode"] == "noop"].set_index(["seed", "prompt"])["z"]
    common = t.index.intersection(n.index)
    if len(common) == 0:
        return "\n".join([*L, "No rows.", ""])
    d = (n.loc[common] - t.loc[common]).groupby(level="prompt").agg(["mean", "std", "size"])
    L += [
        f"k = {k:g}; per-prompt mean of z_B(neutral noop) - z_B(neutral target) over seeds "
        "(descriptive only, no inference, different span than the setback edit).",
        "",
        "| prompt | n | mean | sd |",
        "|---|---|---|---|",
    ]
    order = sorted(d.index, key=lambda p: (p != "event", p))
    for p in order:
        r = d.loc[p]
        L.append(f"| {p} | {int(r['size'])} | {_f(float(r['mean']))} | {_f(float(r['std']))} |")
    cn = comp[(comp["history"] == "neutral")]
    acc = cn.groupby("mode")["recall_correct"].mean().to_dict()
    nll = cn.groupby("mode")["nll_per_token"].mean().to_dict()
    L += [
        "",
        f"Neutral recall accuracy by mode: { ({m: round(float(v), 3) for m, v in acc.items()}) }; "
        f"mean continuation NLL by mode: { ({m: round(float(v), 4) for m, v in nll.items()}) }.",
        "",
    ]
    return "\n".join(L)


def _amendments_section(store: RunStore) -> str:
    m = store.manifest.metrics
    fd = m.get("frozen_directions", {})
    L = [
        "## Protocol amendments and direction provenance",
        "",
        f"- original config sha256 (pre-amendment): `{ORIGINAL_CONFIG_SHA_PREFIX}...` (as "
        "recorded in the YAML header); executed config sha256: "
        f"`{(m.get('config_file') or {}).get('sha256')}`",
    ]
    L += [f"- {a}" for a in m.get("amendments", AMENDMENTS)]
    L.append(f"- {fd.get('note', DIRECTION_NOTE)}")
    for k, d in (fd.get("readout_directions") or {}).items():
        L.append(
            f"- readout {k}: `{d['direction_id']}` sha256 `{d['vectors_sha256']}` (validation-"
            f"selected; baseline mean {_f(d['baseline_mean'], 4)}, sd {_f(d['baseline_sd'], 4)})"
        )
    for lyr, d in (fd.get("intervention_directions") or {}).items():
        L.append(
            f"- intervention B_{lyr}: `{d['direction_id']}` sha256 `{d['vectors_sha256']}`, "
            f"norm {_f(d['norm'], 4)} (validation-selected: {d['validation_selected']})"
        )
    L.append("")
    return "\n".join(L)


def _run_details_section(store: RunStore) -> str:
    m = store.manifest.metrics
    L = ["## Run details", ""]
    L.append(
        f"- run `{store.run_id}`; synthetic: {store.manifest.synthetic}; protocol "
        f"`{m.get('intervention_protocol')}`; frozen run "
        f"`{(m.get('frozen_directions') or {}).get('run_id')}`"
    )
    L.append(f"- Yes/No answer tokens: {m.get('yes_no_tokens')}; setback clause: "
             f"{m.get('setback_needle')!r}")  # fmt: skip
    for st in STAGES:
        itt = m.get(f"intention_to_treat_{st}")
        if itt:
            L.append(
                f"- {st}: {itt['n_seeds_assigned']} seeds assigned {itt['seed_range']}, "
                f"{itt['n_pairs']} pairs, {itt['n_excluded']} excluded; offsets "
                f"{itt['event_offset_counts']}; prompt tokens {m.get(f'prompt_tokens_{st}')}"
            )
            for e in itt["exclusions"]:
                L.append(f"  - excluded seed {e['seed']}: {e['reason']}")
        for s in m.get(f"sessions_{st}", []):
            L.append(
                f"  - session: {s['seeds_measured']} seeds in {s['elapsed_s']} s, chunks skipped "
                f"{s['chunks_skipped_existing']}, peak allocated {_f(s['peak_allocated_mib'], 1)} "
                f"MiB (reserved {_f(s['peak_reserved_mib'], 1)}), load {s['load_ms']} ms"
            )
    spot = m.get("fp32_replay_spot_check")
    if spot:
        if spot.get("status") == "ran":
            L.append(
                f"- fp32 replay-vs-full-forward spot check (not gated): max rel-L2 "
                f"{_f(spot.get('max_rel_l2'))} over {len(spot.get('rows', []))} prompts"
            )
        else:
            L.append(f"- fp32 replay spot check (not gated): {spot.get('status')} — "
                     f"{spot.get('reason')}")  # fmt: skip
    L.append(
        "- forbidden seed sources: "
        + "; ".join(
            f"{s['run_id']} [{s.get('seed_offset')}, +{s.get('n_seeds')}) ({s['role']})"
            for s in m.get("forbidden_seed_sources", [])
        )
    )
    L += ["", "| check | passed |", "|---|---|"]
    for name, c in sorted(store.manifest.checks.items()):
        L.append(f"| {name} | {c.passed} |")
    L.append("")
    return "\n".join(L)


def run_analyze_intervention(run_dir: str | Path) -> Path:
    """Phase 3. Writes ``intervention_report.md`` / ``intervention_results.json`` once."""
    store = RunStore.open(run_dir)
    paths = [store.run_dir / n for n in (RESULTS_NAME, REPORT_NAME, TRAJECTORY_CSV_NAME)]
    for p in paths:
        if p.exists():
            raise FileExistsError(f"{p.name} already exists for {store.run_id}; refusing to "
                                  "overwrite (analysis is run once per run)")  # fmt: skip
    res_path, rep_path, csv_path = paths
    cfg = _store_cfg(store)
    iv = cfg.intervention
    assert iv is not None
    plan = iv.plan
    if store.manifest.metrics.get("calibration_complete") is not True:
        raise InterventionError(f"run {store.run_id}: calibration has not completed")
    dose = load_dose_selection(store.run_dir)
    if dose is None:
        raise InterventionError(f"run {store.run_id}: no {DOSE_SELECTION_NAME}")
    stopped = dose.status in STOP_STATUSES
    if not stopped and store.manifest.metrics.get("main_complete") is not True:
        raise InterventionError(
            f"run {store.run_id}: calibration passed ({dose.status}) but the main stage has not "
            "completed; run --stage main first"
        )
    m = store.manifest.metrics
    with store.running():
        checks = primary = eq = None
        traj: pd.DataFrame | None = None
        extra = ""
        if not stopped:
            k = float(dose.selected_k)  # type: ignore[arg-type]
            obs_all = store.load_parquet("main-obs")
            comp_all = store.load_parquet("main-comp")
            chk = store.load_parquet("main-checks")
            obs, comp = _primary_only(obs_all), _primary_only(comp_all)
            cm = chk[chk["metric"].isin(CHECK_METRICS)][["seed", "metric", "layer", "value"]]
            checks = manipulation_checks(obs, cm, plan, k, cfg.seed)
            primary = primary_endpoint(obs, plan, k, cfg.seed)
            eq = competence_equivalence(comp, plan, k, cfg.seed)
            traj = trajectory_table(obs, plan, k, cfg.seed)
            extra = _exploratory_neutral_section(obs_all, comp_all, k)
        decision = decide(checks, primary, eq, dose)
        reasons = list(m.get("exploratory_reasons") or [PILOT_REASON])
        reasons = [r for r in reasons if r != PILOT_REASON]  # the renderer states it
        if dose.status == "partial":
            reasons.append("the selected dose closed only part of the event-phase gap (partial)")
        if stopped:
            reasons.append(f"calibration stopped the study (status {dose.status}); main not run")
        if store.manifest.synthetic:
            reasons.append("synthetic run (tiny/mock model): not a measurement")
        fd = m.get("frozen_directions", {})
        cf = m.get("config_file")
        mm = store.manifest.provenance.get("model_metadata", {})
        exclusions: dict[str, Any] = {}
        for st in STAGES:
            itt = m.get(f"intention_to_treat_{st}")
            if itt:
                exclusions[f"{st} seeds assigned (ITT)"] = itt["n_seeds_assigned"]
                exclusions[f"{st} matched pairs built"] = itt["n_pairs"]
                exclusions[f"{st} seeds excluded at pair construction"] = itt["n_excluded"]
        shas = {
            d["direction_id"]: d["vectors_sha256"]
            for d in [*(fd.get("readout_directions") or {}).values(),
                      *(fd.get("intervention_directions") or {}).values()]
        }  # fmt: skip
        meta = {
            "run_name": f"{cfg.name} ({store.run_id})",
            "protocol_version": f"{m.get('intervention_protocol')} (m4; amendments A1-A3; "
            f"directions protocol {fd.get('protocol_version')})",
            "config_sha": cf["sha256"] if cf else f"n/a (config hash {store.manifest.config_hash})",
            "directions_run": fd.get("run_id"),
            "direction_shas": shas,
            "model": f"{mm.get('model_name')} @ {mm.get('revision')} ({mm.get('dtype')}, "
            f"{mm.get('device')}), readout layer {fd.get('readout_layer')} post, last token",
            "created_at": store.manifest.created_at,
            "exclusions": exclusions,
        }
        text = render_intervention_report(
            dose, checks, primary, eq, decision, traj, plan, meta, store.manifest.synthetic,
            reasons,
        )  # fmt: skip
        if stopped:
            text += (
                "\n## Stop rule\n\nCalibration status `" + dose.status + "`: the pre-specified "
                "rule stops the study after calibration. The main stage was NOT run; no causal "
                "conclusion is drawn.\n"
            )
        text += "\n" + _amendments_section(store)
        if extra:
            text += "\n" + extra
        text += "\n" + _run_details_section(store)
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
                "amendments": list(AMENDMENTS),
                "exploratory_reasons": reasons,
                "meta": meta,
                "dose": dose.model_dump(),
                "checks": None if checks is None else checks.model_dump(),
                "primary": None if primary is None else primary.model_dump(),
                "equivalence": None if eq is None else eq.model_dump(),
                "decision": decision.model_dump(),
                "trajectory_exploratory": None if traj is None else traj.to_dict("records"),
                "fp32_replay_spot_check": m.get("fp32_replay_spot_check"),
                "artifacts_sha256": {k: v.sha256 for k, v in store.manifest.artifacts.items()
                                     if "-" in k and k.split("-")[-1] in TABLES},
            }
        )  # fmt: skip
        atomic_write_json(res_path, payload)
        atomic_write_text(rep_path, text)
        if traj is not None:
            atomic_write_text(csv_path, traj.to_csv(index=False))
        store.record_metric(
            "intervention_analysis",
            _clean(
                {
                    "results_file": res_path.name,
                    "report_file": rep_path.name,
                    "results_sha256": sha256_file(res_path),
                    "decision": decision.category,
                    "dose_status": dose.status,
                    "selected_k": dose.selected_k,
                    "checks_passed": None if checks is None else checks.passed,
                    "estimate": None if primary is None else primary.estimate,
                    "p_value": None if primary is None else primary.p_value,
                }
            ),
        )
        if checks is not None:
            store.record_check(
                "manipulation_checks", checks.passed, {"failures": _clean(checks.failures)}
            )
    print(
        f"[{'SYNTHETIC ' if store.manifest.synthetic else ''}analyze] {store.run_id}: decision "
        f"{decision.category} (dose {dose.status}); report {rep_path}"
    )
    return rep_path


# ============================================================================================
# Orchestration
# ============================================================================================


def run_intervene(
    cfg: RunConfig | None,
    config_path: str | Path | None,
    stage: str,
    run: str | Path | None,
    runs_dir: str | Path,
    local_files_only: bool = True,
) -> Path:
    """CLI driver. ``all`` = calibrate -> (stop if the dose rule stops) main -> analyze."""
    run_dir = None if run is None else resolve_run_dir(run, runs_dir)
    if stage == "calibrate":
        return run_calibrate(cfg, config_path, resume=run_dir, local_files_only=local_files_only)
    if stage in ("main", "analyze") and run_dir is None:
        raise InterventionError(f"--stage {stage} needs --run RUN")
    if stage == "main":
        assert run_dir is not None
        return run_main(run_dir, local_files_only)
    if stage == "analyze":
        assert run_dir is not None
        return run_analyze_intervention(run_dir)
    if stage != "all":
        raise ValueError(f"unknown stage {stage!r}")
    if run_dir is None or not (run_dir / DOSE_SELECTION_NAME).exists():
        run_dir = run_calibrate(cfg, config_path, resume=run_dir,
                                local_files_only=local_files_only)  # fmt: skip
    dose = load_dose_selection(run_dir)
    assert dose is not None
    if dose.status in STOP_STATUSES:
        print(f"[intervene] calibration status {dose.status}: stop rule applies; main NOT run")
        return run_analyze_intervention(run_dir)
    if RunStore.open(run_dir).manifest.metrics.get("main_complete") is not True:
        run_main(run_dir, local_files_only)
    return run_analyze_intervention(run_dir)


__all__ = [
    "InterventionError",
    "calibration_go",
    "check_eligibility",
    "check_seed_ranges",
    "continuation_nll_tokens",
    "event_move_span",
    "prepare_seed",
    "run_analyze_intervention",
    "run_calibrate",
    "run_intervene",
    "run_main",
    "setback_span",
]
