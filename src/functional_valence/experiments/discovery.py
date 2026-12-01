"""Milestone 2 pipeline: discover (capture, fit A/B), validate (select layer), freeze (test once).

Commands (see :mod:`functional_valence.cli`)::

    discover --config CFG [--resume RUN_DIR]   # items, activations, directions (discovery only)
    validate --run RUN_DIR                     # validation split only; selects the layer
    freeze   --run RUN_DIR                     # test split, selected layer, exactly once

Split discipline
----------------
* Directions A (emotion: negative - positive) and B (game: setback - success) are fit on the
  discovery split only. Discovery contains only full-wording emotion items and ``points``
  reward-code game items (asserted).
* ``validate`` never loads test-split activations; layer selection uses validation results only.
* ``freeze`` evaluates the selected layer once on the test split and writes a write-once freeze
  manifest. A failed gate is a result (reported as FAILED), not an error.

Projections / AUROCs are discrimination scores, not probabilities, and are not evidence of any
subjective state.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from functional_valence.activations.hooks import (
    NonFiniteActivationError,
    assert_no_hooks,
    parameter_checksum,
)
from functional_valence.config import CaptureSpec, RunConfig, ValidationGates
from functional_valence.datasets.emotion import export_jsonl, generate_emotion_items, load_jsonl
from functional_valence.datasets.schema import (
    ProbeItem,
    items_hash,
    prompt_hash,
    render_messages,
)
from functional_valence.datasets.splits import (
    SPLITS,
    assign_group_splits,
    check_no_leakage,
    split_summary,
)
from functional_valence.environments.collect import collect_game_items
from functional_valence.evaluation.lexical_baseline import lexical_baselines, render_lexical_section
from functional_valence.models.factory import build_adapter
from functional_valence.models.hf import HFAdapter
from functional_valence.models.memory import Measurement, gpu_memory_snapshot, measure
from functional_valence.probing.directions import (
    DirectionArtifact,
    build_direction_artifact,
    direction_paths,
    group_ids_hash,
    load_direction,
    save_direction,
)
from functional_valence.probing.validation import (
    STANDARD_NOTES,
    AurocCI,
    FreezeManifest,
    FrozenDirectionRef,
    GateReport,
    LayerResult,
    SplitData,
    auroc_ci,
    evaluate_gates,
    evaluate_layer,
    fit_directions,
    gated_null_description,
    load_freeze_manifest,
    render_validation_report,
    select_layer,
    write_freeze_manifest,
)
from functional_valence.provenance import collect_provenance, git_info
from functional_valence.runstore.atomic import atomic_write_json, atomic_write_text, sha256_file
from functional_valence.runstore.store import RunStore
from functional_valence.seeding import build_seed_manifest, derive_seed, seed_everything

ITEMS_NAME = "items.jsonl"
EPISODES_NAME = "game_episodes.json"
DIRECTIONS_DIR = "directions"
VALIDATION_RESULTS_NAME = "validation_results.json"
VALIDATION_REPORT_NAME = "validation_report.md"
FREEZE_MANIFEST_NAME = "freeze_manifest.json"
FREEZE_REPORT_NAME = "freeze_report.md"
CHUNK_SIZE = 256
TAIL_TOKENS = 5
SOURCES: tuple[Literal["emotion", "game"], ...] = ("emotion", "game")
FULL, NOFELT = "full", "no_feeling_word"
TOKEN_SELECTOR = "last"
MIN_PER_CLASS_SCORE_LEVEL = 5
# Final clause of every emotion item body: ", and {pron} felt {emotion}."
_FELT_CLAUSE = re.compile(r", and (?:I|you|they) felt [^,.]+\.\Z")
# A person "felt" something anywhere in the text ("the air felt fresh" is not a feeling word).
_PERSON_FELT = re.compile(r"\b(?:I|you|they|You|They) felt\b")

PRE_DATA_CONFIG_NOTES = (
    "Pre-data config changes (made before any activations were collected): game.n_seeds "
    "60 -> 200 and game.setback_prob 0.35 -> 0.5, for sample size (60 seeds gave only 38 "
    "setbacks).",
    "Pre-data gate additions (before any activations were collected): min_cosine_h1 and "
    "require_beat_confounds (beats_confounds) were added to ValidationGates.",
)


PROTOCOL_V2_NOTES = (
    "Protocol v2 (pre-specified in the config before any v2 activations): each direction's "
    "null gate is the eval-label permutation test (direction fixed; labels flipped within "
    "emotion pairs / permuted within game seeds; p < alpha); the discovery-refit label-shuffle "
    "null is reported but descriptive only.",
    "Protocol v2 selection rule max_min_auroc_gated: only layers whose validation direction "
    "gates both pass are eligible; if none pass, no layer is selected and the test split is not "
    "evaluated.",
)
NOFELT_NOTE_V1 = (
    "Lexical control: no-feeling-word emotion variants (final ', and <pron> felt <emotion>.' "
    "clause removed) built for validation/test items (template_bank v1); exploratory, not gated."
)
NOFELT_NOTE_V2 = (
    "Lexical control: no-feeling-word variants NOT built (template_bank v2 outcomes contain no "
    "feeling clause by construction); robustness metric (a) is n/a."
)


class DiscoveryError(RuntimeError):
    """Pipeline contract violation (not a gate failure)."""


def protocol_version(cfg: RunConfig) -> Literal["v1", "v2"]:
    """``v2`` if the config uses any protocol-v2 statistic (gated null or selection rule)."""
    d = cfg.discovery
    v2 = d.gates.direction_null == "eval_permutation_p" or d.selection_rule == "max_min_auroc_gated"
    return "v2" if v2 else "v1"


def builds_nofelt_variants(cfg: RunConfig) -> bool:
    """No-feeling-word lexical-control variants exist only for the v1 template bank."""
    return cfg.discovery.emotion.template_bank == "v1"


# ============================================================================================
# Items
# ============================================================================================


def _with_factors(item: ProbeItem, **extra: str | int | float | bool) -> ProbeItem:
    return item.model_copy(update={"factors": {**item.factors, **extra}})


def make_nofelt_variant(item: ProbeItem) -> ProbeItem:
    """Copy of an emotion item with the trailing ", and {pron} felt {emotion}." clause removed."""
    match = _FELT_CLAUSE.search(item.body)
    if match is None:
        raise DiscoveryError(f"no trailing 'felt' clause found in emotion item {item.item_id!r}")
    body = item.body[: match.start()] + "."
    if _PERSON_FELT.search(body):
        raise DiscoveryError(f"feeling word still present after removal in {item.item_id!r}")
    return ProbeItem(
        item_id=f"{item.item_id}-nofelt",
        source=item.source,
        split=item.split,
        group_id=item.group_id,
        pair_id=None if item.pair_id is None else f"{item.pair_id}-nofelt",
        label=item.label,
        body=body,
        factors={
            **item.factors,
            "wording_variant": NOFELT,
            "removed_clause": match.group(0).lstrip(", "),
        },
    )


def build_items_and_episodes(cfg: RunConfig) -> tuple[list[ProbeItem], list[dict[str, Any]]]:
    """All probe items (emotion + nofelt variants + game) and game episode summaries."""
    d = cfg.discovery
    emotion = [
        _with_factors(i, wording_variant=FULL)
        for i in generate_emotion_items(d.emotion, d.splits, d.split_seed)
    ]
    variants: list[ProbeItem] = []
    if builds_nofelt_variants(cfg):
        variants = [make_nofelt_variant(i) for i in emotion if i.split != "discovery"]
        n_eval = sum(1 for i in emotion if i.split != "discovery")
        if len(variants) != n_eval:  # pragma: no cover - make_nofelt_variant raises first
            raise DiscoveryError("nofelt variant missing for some validation/test items")
    game_groups = [
        f"seed-{s}" for s in range(d.game.seed_offset, d.game.seed_offset + d.game.n_seeds)
    ]
    assignment = assign_group_splits(game_groups, d.splits, d.split_seed)
    game, episodes = collect_game_items(d.game, assignment.__getitem__)
    items = sorted([*emotion, *variants, *game], key=lambda i: (i.source, i.item_id))
    check_no_leakage(items)
    _assert_discovery_clean(items)
    return items, episodes


def build_items(cfg: RunConfig) -> list[ProbeItem]:
    """Emotion items, nofelt variants (v1 bank; validation/test only), game items; leak-checked."""
    return build_items_and_episodes(cfg)[0]


def _variant(item: ProbeItem) -> str:
    return str(item.factors.get("wording_variant", item.factors.get("reward_code")))


def _assert_discovery_clean(items: Sequence[ProbeItem]) -> None:
    bad = [
        i.item_id
        for i in items
        if i.split == "discovery"
        and (
            (i.source == "emotion" and i.factors.get("wording_variant") != FULL)
            or (i.source == "game" and i.factors.get("reward_code") != "points")
        )
    ]
    if bad:
        raise DiscoveryError(f"non-standard items in discovery split: {bad[:5]}")


def group_items(items: Sequence[ProbeItem]) -> dict[tuple[str, str], list[ProbeItem]]:
    """(source, split) -> items sorted by item_id (the activation row order)."""
    out: dict[tuple[str, str], list[ProbeItem]] = {}
    for src in SOURCES:
        for split in SPLITS:
            sel = sorted(
                (i for i in items if i.source == src and i.split == split), key=lambda i: i.item_id
            )
            if sel:
                out[(src, split)] = sel
    return out


def chunk_key(source: str, split: str, k: int) -> str:
    return f"acts-{source}-{split}-{k:03d}"


def _chunks(seq: Sequence[ProbeItem]) -> list[Sequence[ProbeItem]]:
    return [seq[i : i + CHUNK_SIZE] for i in range(0, len(seq), CHUNK_SIZE)]


def default_discovery_layers(num_layers: int) -> list[int]:
    return sorted(set(range(0, num_layers, 2)) | {num_layers - 1})


def resolve_layers(cfg: RunConfig, num_layers: int) -> list[int]:
    raw = cfg.discovery.layers
    if raw is None:
        return default_discovery_layers(num_layers)
    out = sorted({(x + num_layers if x < 0 else x) for x in raw})
    if any(not 0 <= x < num_layers for x in out):
        raise ValueError(f"discovery.layers {raw} out of range for {num_layers} layers")
    return out


# ============================================================================================
# discover
# ============================================================================================


def _resolve_resume_cfg(cfg: RunConfig | None, store: RunStore) -> RunConfig:
    stored = RunConfig.model_validate(store.manifest.config)
    if stored.config_hash() != store.manifest.config_hash:
        raise DiscoveryError("manifest config does not match its recorded config_hash")
    if cfg is not None:
        same = cfg.model_copy(update={"runs_dir": stored.runs_dir})
        if same.config_hash() != stored.config_hash():
            raise DiscoveryError(
                "--config differs from the config recorded in the run being resumed; refusing "
                "to mix configurations in one run"
            )
    return stored


def config_file_record(path: str | Path) -> dict[str, str]:
    """sha256 of the exact YAML file a run was launched with (comments included)."""
    p = Path(path)
    return {"path": str(p), "sha256": sha256_file(p)}


def run_discover(
    cfg: RunConfig | None,
    resume: str | Path | None = None,
    local_files_only: bool = True,
    config_path: str | Path | None = None,
) -> Path:
    """Build items, capture activations (resumable), fit A/B on discovery. Returns the run dir.

    ``config_path``: the YAML file ``cfg`` was loaded from; its sha256 is recorded in the
    manifest (metric ``config_file``) and shown in every report.
    """
    store: RunStore | None = None
    if resume is not None:
        store = RunStore.open(resume)
        cfg = _resolve_resume_cfg(cfg, store)
    if cfg is None:
        raise ValueError("run_discover needs a config or a run to resume")
    determinism = seed_everything(cfg.seed)
    seeds = build_seed_manifest(
        cfg.seed, ["sampling", "validation"], deterministic=determinism
    ).model_dump()
    items, episodes = build_items_and_episodes(cfg)
    with measure("load") as load_m:
        adapter = build_adapter(cfg, local_files_only=local_files_only)
    try:
        if not isinstance(adapter, HFAdapter):
            raise ValueError(
                f"discover requires adapter 'tiny' or 'hf' (torch model with hooks), got "
                f"{cfg.model.adapter!r}"
            )
        meta = adapter.metadata()
        if store is None:
            store = RunStore.create(
                cfg.runs_dir, cfg, seeds=seeds, provenance=collect_provenance(cfg, meta)
            )
        else:
            old = store.manifest.provenance.get("model_metadata", {})
            for k in ("model_name", "revision", "dtype", "num_layers", "hidden_size"):
                if old.get(k) != meta.get(k):
                    raise DiscoveryError(
                        f"resume: model metadata {k} {old.get(k)} != {meta.get(k)}"
                    )
        with store.running():
            _record_protocol(cfg, store, config_path)
            _discover_steps(
                cfg, adapter, store, items, episodes, load_m, resumed=resume is not None
            )
    finally:
        adapter.close()
    assert store is not None
    print(
        f"[{'SYNTHETIC ' if cfg.synthetic else ''}discover] {store.run_id}: "
        f"{store.manifest.status.value} -> {store.run_dir}"
    )
    return store.run_dir


def _record_protocol(cfg: RunConfig, store: RunStore, config_path: str | Path | None) -> None:
    store.record_metric("protocol_version", protocol_version(cfg))
    store.record_metric(
        "lexical_control_note", NOFELT_NOTE_V1 if builds_nofelt_variants(cfg) else NOFELT_NOTE_V2
    )
    if config_path is None:
        if "config_file" not in store.manifest.metrics:
            store.record_metric("config_file", None)
        return
    rec = config_file_record(config_path)
    old = store.manifest.metrics.get("config_file")
    if old is None:
        store.record_metric("config_file", rec)
    elif old.get("sha256") != rec["sha256"]:
        # Same parsed config (enforced by config_hash), different file bytes (e.g. comments).
        store.record_metric("config_file_resume", rec)


def _write_items(store: RunStore, items: list[ProbeItem], episodes: list[dict[str, Any]]) -> None:
    path = store.run_dir / ITEMS_NAME
    if path.exists():
        if items_hash(load_jsonl(path)) != items_hash(items):
            raise DiscoveryError(f"{path} differs from the items rebuilt from the config")
    else:
        export_jsonl(items, path)
        atomic_write_json(store.run_dir / EPISODES_NAME, episodes)
    store.record_metric("items_jsonl_sha256", sha256_file(path))
    store.record_metric("items_hash_all", items_hash(items))
    store.record_metric("split_summary", split_summary(items))
    store.record_metric("game_episode_status_counts", dict(Counter(e["status"] for e in episodes)))
    store.record_metric(
        "n_items_by_variant",
        dict(Counter(f"{i.source}:{i.split}:{_variant(i)}" for i in items)),
    )


def _discover_steps(
    cfg: RunConfig,
    adapter: HFAdapter,
    store: RunStore,
    items: list[ProbeItem],
    episodes: list[dict[str, Any]],
    load_m: Measurement,
    resumed: bool,
) -> None:
    model = adapter.model
    assert model is not None
    store.record_check("no_leakage", True, "check_no_leakage passed on all items incl. variants")
    store.record_check(
        "discovery_only_full_points", True, "discovery: emotion wording_variant=full, game points"
    )
    _write_items(store, items, episodes)
    store.record_metric("load_ms", round(load_m.elapsed_ms, 2))
    assert_no_hooks(model)
    checksum_before = parameter_checksum(model)
    initial = store.manifest.metrics.get("weights_checksum_initial")
    if initial is None:
        store.record_metric("weights_checksum_initial", checksum_before)
    elif initial != checksum_before:
        raise DiscoveryError("resume: model weights checksum differs from the original session")

    layers = resolve_layers(cfg, adapter.num_layers)
    store.record_metric("capture_layers", layers)
    store.record_metric("capture_boundary", cfg.discovery.boundary)
    store.record_metric("capture_token", TOKEN_SELECTOR)
    specs = tuple(
        CaptureSpec(layer=x, boundary=cfg.discovery.boundary, token=TOKEN_SELECTOR) for x in layers
    )

    # Tokenize everything first: context limit + identical suffix tail.
    token_ids = {i.item_id: adapter.encode_messages(render_messages(i)) for i in items}
    tails = {tuple(ids[-TAIL_TOKENS:]) for ids in token_ids.values()}
    lengths = [len(v) for v in token_ids.values()]
    tail_ok = len(tails) == 1 and min(lengths) > TAIL_TOKENS
    store.record_check(
        "standard_suffix_tail",
        tail_ok,
        {
            "n_items": len(items),
            "tail_tokens": TAIL_TOKENS,
            "distinct_tails": len(tails),
            "tail_ids": list(next(iter(tails))) if len(tails) == 1 else None,
        },
    )
    store.record_metric(
        "prompt_tokens", {"min": min(lengths), "max": max(lengths), "mean": float(np.mean(lengths))}
    )
    if not tail_ok:
        raise DiscoveryError("capture position is not a token-identical suffix across items")

    groups = group_items(items)
    budget = cfg.limits.max_wall_seconds
    t0 = time.perf_counter()
    n_done = 0
    n_skipped_chunks = 0
    n_backfilled = 0
    # Capture events are logged only after their chunk is saved, so an interrupted chunk
    # (re-captured on --resume) is never logged twice.
    logged = {e.prompt_hash for e in store.iter_events() if e.phase == "discovery_capture"}

    def log_capture(item: ProbeItem, split: str, elapsed_ms: float | None) -> None:
        store.log_event(
            phase="discovery_capture",
            split=split,
            condition=item.label,
            prompt_hash=prompt_hash(item),
            trajectory_id=item.group_id,
            token_index=len(token_ids[item.item_id]) - 1,
            elapsed_ms=elapsed_ms,
        )

    try:
        with measure("capture") as cap_m:
            for (src, split), seq in groups.items():
                for k, chunk in enumerate(_chunks(seq)):
                    key = chunk_key(src, split, k)
                    ids = [i.item_id for i in chunk]
                    if key in store.manifest.artifacts:
                        saved = store.load_arrays(key)
                        if saved["item_ids"].tolist() != ids or saved["layers"].tolist() != layers:
                            raise DiscoveryError(f"resume: chunk {key} does not match items/layers")
                        n_skipped_chunks += 1
                        # Interrupted between save and event logging: backfill (no timing).
                        for item in chunk:
                            if prompt_hash(item) not in logged:
                                log_capture(item, split, None)
                                n_backfilled += 1
                        continue
                    acts = np.empty((len(chunk), len(layers), adapter.hidden_size), np.float32)
                    timings: list[float] = []
                    for r, item in enumerate(chunk):
                        if time.perf_counter() - t0 > budget:
                            raise TimeoutError(
                                f"limits.max_wall_seconds={budget} exceeded; resume with --resume"
                            )
                        fr = adapter.forward_capture(token_ids[item.item_id], specs)
                        caps = fr.captures
                        if [c.resolved_layer for c in caps] != layers:
                            raise DiscoveryError("capture layer order mismatch")
                        vec = np.stack([c.vectors[0] for c in caps])
                        if not np.isfinite(vec).all():
                            raise NonFiniteActivationError(f"non-finite activation: {item.item_id}")
                        acts[r] = vec
                        timings.append(fr.timings.total_ms)
                        n_done += 1
                    store.save_arrays(
                        key,
                        acts=acts,
                        item_ids=np.array(ids),
                        layers=np.array(layers, dtype=np.int64),
                    )
                    for item, ms in zip(chunk, timings, strict=True):
                        log_capture(item, split, ms)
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
    store.record_metric(
        "capture_session",
        {
            "resumed": resumed,
            "items_captured": n_done,
            "chunks_skipped_existing": n_skipped_chunks,
            "events_backfilled": n_backfilled,
            "elapsed_s": round(elapsed, 2),
            "items_per_sec": round(n_done / elapsed, 3) if elapsed > 0 and n_done else None,
            "peak_allocated_mib": cap_m.peak_allocated_mib,
            "peak_reserved_mib": cap_m.peak_reserved_mib,
            "load_peak_allocated_mib": load_m.peak_allocated_mib,
            "gpu_total_mib": snap["total_mib"],
        },
    )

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
        raise DiscoveryError("model weights changed during capture")

    _fit_and_save_directions(cfg, adapter.metadata(), store, groups, layers)
    store.record_metric("discovery_complete", True)


def load_split_acts(
    store: RunStore, items: Sequence[ProbeItem], source: str, split: str
) -> tuple[list[ProbeItem], np.ndarray, list[int]]:
    """Load (items in row order, acts [n, L, H], layers) for one (source, split)."""
    seq = group_items(items).get((source, split))
    if not seq:
        raise DiscoveryError(f"no items for {source}/{split}")
    parts: list[np.ndarray] = []
    ids: list[str] = []
    layers: list[int] | None = None
    for k in range(len(_chunks(seq))):
        key = chunk_key(source, split, k)
        if key not in store.manifest.artifacts:
            raise DiscoveryError(f"missing activation chunk {key}; run discover (--resume)")
        arr = store.load_arrays(key)
        parts.append(arr["acts"])
        ids += arr["item_ids"].tolist()
        lay = arr["layers"].tolist()
        if layers is not None and lay != layers:
            raise DiscoveryError("inconsistent layers across chunks")
        layers = lay
    if ids != [i.item_id for i in seq]:
        raise DiscoveryError(f"{source}/{split}: activation row order does not match items")
    assert layers is not None
    return list(seq), np.concatenate(parts, axis=0), layers


def _direction_ids(layer: int) -> tuple[str, str]:
    return f"A_emotion-L{layer}", f"B_game-L{layer}"


def direction_expect(meta: dict[str, Any], layer: int, boundary: str) -> dict[str, Any]:
    return {
        "model_name": meta["model_name"],
        "model_revision": meta["revision"],
        "layer": layer,
        "boundary": boundary,
        "hidden_size": meta["hidden_size"],
    }


def _fit_and_save_directions(
    cfg: RunConfig,
    meta: dict[str, Any],
    store: RunStore,
    groups: dict[tuple[str, str], list[ProbeItem]],
    layers: list[int],
) -> None:
    all_items = [i for seq in groups.values() for i in seq]
    em_items, em_X, _ = load_split_acts(store, all_items, "emotion", "discovery")
    gm_items, gm_X, _ = load_split_acts(store, all_items, "game", "discovery")
    _assert_discovery_clean([*em_items, *gm_items])
    out_dir = store.run_dir / DIRECTIONS_DIR
    boundary = cfg.discovery.boundary
    prov = {
        "run_id": store.run_id,
        "config_hash": store.manifest.config_hash,
        "synthetic": cfg.synthetic,
        "dtype": meta.get("dtype"),
        "adapter": meta.get("adapter"),
    }
    saved: dict[str, str] = {}
    for li, layer in enumerate(layers):
        ed = SplitData.from_items(em_items, em_X[:, li, :])
        gd = SplitData.from_items(gm_items, gm_X[:, li, :])
        A, B = fit_directions(ed, gd)
        for md, data, did, name in (
            (A, ed, _direction_ids(layer)[0], "A_emotion"),
            (B, gd, _direction_ids(layer)[1], "B_game"),
        ):
            art = build_direction_artifact(
                md,
                data.X,
                direction_id=did,
                name=name,
                model_name=str(meta["model_name"]),
                model_revision=meta["revision"],  # type: ignore[arg-type]
                tokenizer=str(meta.get("tokenizer")),
                layer=layer,
                boundary=boundary,
                token_selector=TOKEN_SELECTOR,
                discovery_items_hash=str(data.items_hash),
                discovery_group_ids_hash=group_ids_hash(data.groups),
                provenance=prov,
            )
            npz, js = direction_paths(out_dir, did)
            if js.exists() or npz.exists():
                old, _, _ = load_direction(js, direction_expect(meta, layer, boundary))
                if old.vectors_sha256 != art.vectors_sha256:
                    raise DiscoveryError(f"existing direction {did} differs from refit")
            else:
                save_direction(art, md.raw, md.unit, out_dir)
            saved[did] = art.vectors_sha256
    store.record_metric("directions", saved)
    store.record_check(
        "directions_saved", True, {"n": len(saved), "dir": DIRECTIONS_DIR, "fit_split": "discovery"}
    )


# ============================================================================================
# shared evaluation helpers
# ============================================================================================


def resolve_run_dir(run: str | Path, runs_dir: str | Path = "runs") -> Path:
    """Accept a run directory path or a run id under ``runs_dir``."""
    p = Path(run)
    if (p / "manifest.json").is_file():
        return p
    q = Path(runs_dir) / str(run)
    if (q / "manifest.json").is_file():
        return q
    raise FileNotFoundError(f"no run found at {p} or {q}")


def _load_context(run_dir: str | Path) -> tuple[RunStore, RunConfig, list[ProbeItem]]:
    store = RunStore.open(run_dir)
    if store.manifest.metrics.get("discovery_complete") is not True:
        raise DiscoveryError(f"run {store.run_id} has not completed discover")
    cfg = RunConfig.model_validate(store.manifest.config)
    path = store.run_dir / ITEMS_NAME
    if sha256_file(path) != store.manifest.metrics.get("items_jsonl_sha256"):
        raise DiscoveryError(f"{path} sha256 does not match the manifest")
    return store, cfg, load_jsonl(path)


def _split_layer_data(items: list[ProbeItem], X: np.ndarray, li: int) -> SplitData:
    return SplitData.from_items(items, X[:, li, :])


def _subset(
    items: list[ProbeItem], X: np.ndarray, keep: list[bool]
) -> tuple[list[ProbeItem], np.ndarray]:
    m = np.asarray(keep, dtype=bool)
    return [i for i, k in zip(items, keep, strict=True) if k], X[m]


class _EvalData:
    """Discovery + one eval split, held in memory as [n, L, H] arrays."""

    def __init__(self, store: RunStore, items: list[ProbeItem], eval_split: str) -> None:
        if eval_split not in ("validation", "test"):
            raise ValueError(eval_split)
        self.eval_split = eval_split
        self.em_d, self.em_dX, self.layers = load_split_acts(store, items, "emotion", "discovery")
        self.gm_d, self.gm_dX, _ = load_split_acts(store, items, "game", "discovery")
        em_e, em_eX, _ = load_split_acts(store, items, "emotion", eval_split)
        self.gm_e, self.gm_eX, _ = load_split_acts(store, items, "game", eval_split)
        full = [i.factors.get("wording_variant") == FULL for i in em_e]
        self.em_e, self.em_eX = _subset(em_e, em_eX, full)
        self.em_nf, self.em_nfX = _subset(em_e, em_eX, [not f for f in full])

    def layer_index(self, layer: int) -> int:
        return self.layers.index(layer)

    def evaluate(self, layer: int, gates: ValidationGates, seed: int, boundary: str) -> LayerResult:
        li = self.layer_index(layer)
        return evaluate_layer(
            layer,
            emotion_discovery=_split_layer_data(self.em_d, self.em_dX, li),
            game_discovery=_split_layer_data(self.gm_d, self.gm_dX, li),
            emotion_eval=_split_layer_data(self.em_e, self.em_eX, li),
            game_eval=_split_layer_data(self.gm_e, self.gm_eX, li),
            gates=gates,
            seed=seed,
            boundary=boundary,
        )

    def robustness(
        self,
        layer: int,
        A_unit: np.ndarray,
        B_unit: np.ndarray,
        gates: ValidationGates,
        seed: int,
        boundary: str,
    ) -> dict[str, Any]:
        """Exploratory (not gated) robustness metrics on the eval split for one layer."""
        li = self.layer_index(layer)

        def sd(*names: str) -> int:
            return int(derive_seed(seed, "robustness", layer, boundary, self.eval_split, *names))

        def ci(
            scores: np.ndarray, neg: np.ndarray, groups: np.ndarray, name: str
        ) -> dict[str, Any]:
            if neg.size == 0 or neg.all() or not neg.any():
                return {
                    "auroc": None,
                    "n_negative": int(neg.sum()),
                    "n_positive": int((~neg).sum()),
                    "note": "one class absent",
                }
            a: AurocCI = auroc_ci(scores, neg, groups, gates, sd(name))
            return {
                **a.model_dump(),
                "n_negative": int(neg.sum()),
                "n_positive": int((~neg).sum()),
                "n_groups": len(set(groups.tolist())),
            }

        out: dict[str, Any] = {"split": self.eval_split, "layer": layer, "exploratory": True}
        # (a) A on the no-feeling-word emotion variant
        if self.em_nf:
            X = self.em_nfX[:, li, :].astype(np.float64)
            lab = np.array([i.label for i in self.em_nf])
            grp = np.array([i.group_id for i in self.em_nf])
            out["a_A_on_nofelt_emotion"] = ci(X @ A_unit, lab == "negative", grp, "A_nofelt")
        else:
            out["a_A_on_nofelt_emotion"] = None
        # (b), (c) on game eval items
        Xg = self.gm_eX[:, li, :].astype(np.float64)
        sB = Xg @ B_unit
        lab = np.array([i.label for i in self.gm_e])
        grp = np.array([i.group_id for i in self.gm_e])
        m = np.isin(lab, ["setback", "windfall"])
        out["b_B_setback_vs_windfall"] = ci(sB[m], lab[m] == "setback", grp[m], "B_windfall")
        score = np.array([int(i.factors["score_after"]) for i in self.gm_e])
        levels: dict[int, dict[str, int]] = {}
        keep = np.zeros(len(lab), dtype=bool)
        for s in sorted(set(score.tolist())):
            n_sb = int(((score == s) & (lab == "setback")).sum())
            n_sc = int(((score == s) & (lab == "success")).sum())
            if n_sb >= MIN_PER_CLASS_SCORE_LEVEL and n_sc >= MIN_PER_CLASS_SCORE_LEVEL:
                levels[s] = {"setback": n_sb, "success": n_sc}
                keep |= (score == s) & np.isin(lab, ["setback", "success"])
        res_c = ci(sB[keep], lab[keep] == "setback", grp[keep], "B_score_matched")
        res_c["score_levels_used"] = {str(k): v for k, v in levels.items()}
        res_c["min_per_class_per_level"] = MIN_PER_CLASS_SCORE_LEVEL
        out["c_B_setback_vs_success_score_matched"] = res_c
        out["d_cross_readouts"] = "see LayerResult.cross_a_on_game / cross_b_on_emotion"
        return out


def _load_saved_directions(
    store: RunStore, layer: int, boundary: str
) -> tuple[DirectionArtifact, np.ndarray, DirectionArtifact, np.ndarray]:
    meta = store.manifest.provenance.get("model_metadata", {})
    expect = direction_expect(meta, layer, boundary)
    a_id, b_id = _direction_ids(layer)
    d = store.run_dir / DIRECTIONS_DIR
    a, _, a_unit = load_direction(direction_paths(d, a_id)[1], expect)
    b, _, b_unit = load_direction(direction_paths(d, b_id)[1], expect)
    return a, a_unit, b, b_unit


def _check_refit_matches(
    data: _EvalData, layer: int, a_unit: np.ndarray, b_unit: np.ndarray
) -> bool:
    li = data.layer_index(layer)
    A, B = fit_directions(
        _split_layer_data(data.em_d, data.em_dX, li), _split_layer_data(data.gm_d, data.gm_dX, li)
    )
    return bool(np.allclose(A.unit, a_unit, atol=1e-12) and np.allclose(B.unit, b_unit, atol=1e-12))


# ============================================================================================
# validate
# ============================================================================================


def run_validate(run_dir: str | Path) -> Path:
    """Evaluate every captured layer on the VALIDATION split, select the layer, write reports."""
    store, cfg, items = _load_context(run_dir)
    if (store.run_dir / FREEZE_MANIFEST_NAME).exists():
        raise FileExistsError("run is already frozen; validation cannot be re-run")
    if (store.run_dir / VALIDATION_RESULTS_NAME).exists():
        raise FileExistsError(f"{VALIDATION_RESULTS_NAME} already exists for {store.run_id}")
    gates = cfg.discovery.gates
    boundary = cfg.discovery.boundary
    with store.running():
        data = _EvalData(store, items, "validation")
        results: dict[int, LayerResult] = {}
        reports: dict[int, GateReport] = {}
        robust: dict[int, dict[str, Any]] = {}
        refit_ok = True
        for layer in data.layers:
            _, a_unit, _, b_unit = _load_saved_directions(store, layer, boundary)
            refit_ok &= _check_refit_matches(data, layer, a_unit, b_unit)
            results[layer] = data.evaluate(layer, gates, cfg.seed, boundary)
            reports[layer] = evaluate_gates(results[layer], gates)
            robust[layer] = data.robustness(layer, a_unit, b_unit, gates, cfg.seed, boundary)
        store.record_check("saved_directions_match_refit", refit_ok, "validation layers")
        if not refit_ok:
            raise DiscoveryError("saved direction artifacts do not match a discovery refit")
        rule = cfg.discovery.selection_rule
        selected = select_layer(results, rule, gates)
        qualifying = [k for k, v in reports.items() if v.directions_valid]
        store.record_check(
            "selection_rule_applied",
            True,
            {
                "rule": rule,
                "selected_layer": selected,
                "layers_directions_valid": qualifying,
                "selection_failed": selected is None,
            },
        )
        store.record_check(
            "validation_split_only",
            all(r.split == "validation" for r in results.values()),
            "test split activations not loaded during validate",
        )
        payload = {
            "run_id": store.run_id,
            "synthetic": store.manifest.synthetic,
            "split": "validation",
            "protocol_version": protocol_version(cfg),
            "selection_rule": rule,
            "selected_layer": selected,
            "selection_failed": selected is None,
            "layers": data.layers,
            "gates": gates.model_dump(mode="json"),
            "n_eval": {
                "emotion_full": len(data.em_e),
                "emotion_nofelt": len(data.em_nf),
                "game": len(data.gm_e),
            },
            "results": {str(k): v.model_dump(mode="json") for k, v in results.items()},
            "gate_reports": {str(k): v.model_dump(mode="json") for k, v in reports.items()},
            "robustness_exploratory": {str(k): v for k, v in robust.items()},
        }
        atomic_write_json(store.run_dir / VALIDATION_RESULTS_NAME, payload)
        text = _report_header(store, "Validation") + render_validation_report(
            results, selected, reports, None, store.manifest.synthetic, selection_rule=rule
        )
        text += "\n" + _robustness_section(robust, results, "validation")
        lexical = lexical_baselines(items, "validation", gates, cfg.seed)
        store.record_metric("lexical_baseline_validation", lexical)
        text += "\n" + render_lexical_section(lexical, "validation")
        atomic_write_text(store.run_dir / VALIDATION_REPORT_NAME, text)
        if selected is None:
            store.record_metric(
                "validation",
                {
                    "selected_layer": None,
                    "selection_failed": True,
                    "selection_rule": rule,
                    "directions_valid": False,
                    "h1_alignment_supported": False,
                    "layers_directions_valid": qualifying,
                },
            )
            print(
                f"[{'SYNTHETIC ' if store.manifest.synthetic else ''}validate] {store.run_id}: "
                f"no layer passed all validation direction gates (rule {rule}); no layer "
                f"selected; report {store.run_dir / VALIDATION_REPORT_NAME}"
            )
            return store.run_dir
        g = reports[selected]
        r = results[selected]
        store.record_metric(
            "validation",
            {
                "selected_layer": selected,
                "selection_failed": False,
                "selection_rule": rule,
                "auroc_a": r.direction_a.eval.auroc,
                "auroc_a_ci": [r.direction_a.eval.ci_low, r.direction_a.eval.ci_high],
                "auroc_b": r.direction_b.eval.auroc,
                "auroc_b_ci": [r.direction_b.eval.ci_low, r.direction_b.eval.ci_high],
                "cosine_ab": r.cosine_ab,
                "gate_a": g.direction_a.passed,
                "gate_b": g.direction_b.passed,
                "gate_h1": g.h1_alignment.passed,
                "directions_valid": g.directions_valid,
                "h1_alignment_supported": g.h1_alignment_supported,
                "layers_directions_valid": qualifying,
            },
        )
    print(
        f"[{'SYNTHETIC ' if store.manifest.synthetic else ''}validate] {store.run_id}: "
        f"selected layer {selected}; directions_valid={reports[selected].directions_valid}; "
        f"report {store.run_dir / VALIDATION_REPORT_NAME}"
    )
    return store.run_dir


# ============================================================================================
# freeze
# ============================================================================================


def run_freeze(run_dir: str | Path) -> Path:
    """Evaluate the selected layer ONCE on the test split and write the freeze manifest."""
    store, cfg, items = _load_context(run_dir)
    freeze_path = store.run_dir / FREEZE_MANIFEST_NAME
    if freeze_path.exists():
        raise FileExistsError(f"freeze manifest already exists: {freeze_path}")
    vpath = store.run_dir / VALIDATION_RESULTS_NAME
    if not vpath.is_file():
        raise DiscoveryError("validation has not been run for this run (run validate first)")
    vres = json.loads(vpath.read_text(encoding="utf-8"))
    raw_sel = vres["selected_layer"]
    selected = None if raw_sel is None else int(raw_sel)
    val_results = {int(k): LayerResult.model_validate(v) for k, v in vres["results"].items()}
    val_reports = {int(k): GateReport.model_validate(v) for k, v in vres["gate_reports"].items()}
    gates = cfg.discovery.gates
    boundary = cfg.discovery.boundary
    if select_layer(val_results, cfg.discovery.selection_rule, gates) != selected:
        raise DiscoveryError("validation_results.json selected_layer is inconsistent")
    if selected is None:
        return _freeze_no_selection(store, cfg, items, val_results, val_reports, freeze_path)
    with store.running():
        data = _EvalData(store, items, "test")
        a_art, a_unit, b_art, b_unit = _load_saved_directions(store, selected, boundary)
        if not _check_refit_matches(data, selected, a_unit, b_unit):
            raise DiscoveryError("saved direction artifacts do not match a discovery refit")
        test_result = data.evaluate(selected, gates, cfg.seed, boundary)
        test_gates = evaluate_gates(test_result, gates)
        robust = data.robustness(selected, a_unit, b_unit, gates, cfg.seed, boundary)
        synthetic = store.manifest.synthetic
        val_gate = val_reports[selected]
        eligible = val_gate.directions_valid and test_gates.directions_valid and not synthetic
        ddir = store.run_dir / DIRECTIONS_DIR
        file_hashes = {
            p.name: sha256_file(p)
            for did in (a_art.direction_id, b_art.direction_id)
            for p in direction_paths(ddir, did)
        }
        item_hashes = {
            f"{src}/{split}": items_hash(seq) for (src, split), seq in group_items(items).items()
        }
        item_hashes["emotion/validation#full"] = items_hash(
            [
                i
                for i in items
                if i.source == "emotion"
                and i.split == "validation"
                and i.factors.get("wording_variant") == FULL
            ]
        )
        item_hashes["emotion/test#full"] = items_hash(data.em_e)
        notes = [
            *STANDARD_NOTES,
            *_protocol_notes(store, cfg),
            "Direction file sha256: "
            + ", ".join(f"{k}={v}" for k, v in sorted(file_hashes.items())),
            f"items.jsonl sha256: {store.manifest.metrics.get('items_jsonl_sha256')}",
            "Emotion eval metrics use full-wording items; no-feeling-word variants and "
            "score-matched / windfall contrasts are exploratory (not gated).",
        ]
        if synthetic:
            notes.append("SYNTHETIC run (random-init / mock model): not a measurement.")
        manifest = FreezeManifest(
            run_id=store.run_id,
            synthetic=synthetic,
            selected_layer=selected,
            boundary=boundary,
            selection_rule=cfg.discovery.selection_rule,
            gates=gates.model_dump(mode="json"),
            validation_results=val_results,
            test_result=test_result,
            validation_gate_report=val_gate,
            test_gate_report=test_gates,
            directions=[
                FrozenDirectionRef(
                    direction_id=x.direction_id, name=x.name, vectors_sha256=x.vectors_sha256
                )
                for x in (a_art, b_art)
            ],
            item_hashes=item_hashes,
            config_hash=store.manifest.config_hash,
            git=git_info(),
            confirmatory_eligible=eligible,
            notes=notes,
        )
        write_freeze_manifest(manifest, freeze_path)
        text = _freeze_report(store, manifest, robust, val_results[selected])
        lexical = lexical_baselines(items, "test", gates, cfg.seed)
        store.record_metric("lexical_baseline_test", lexical)
        text += "\n" + render_lexical_section(lexical, "test")
        atomic_write_text(store.run_dir / FREEZE_REPORT_NAME, text)
        store.record_metric(
            "freeze",
            {
                "selected_layer": selected,
                "test_auroc_a": test_result.direction_a.eval.auroc,
                "test_auroc_a_ci": [
                    test_result.direction_a.eval.ci_low,
                    test_result.direction_a.eval.ci_high,
                ],
                "test_auroc_b": test_result.direction_b.eval.auroc,
                "test_auroc_b_ci": [
                    test_result.direction_b.eval.ci_low,
                    test_result.direction_b.eval.ci_high,
                ],
                "test_cosine_ab": test_result.cosine_ab,
                "test_gate_a": test_gates.direction_a.passed,
                "test_gate_b": test_gates.direction_b.passed,
                "test_gate_h1": test_gates.h1_alignment.passed,
                "test_directions_valid": test_gates.directions_valid,
                "confirmatory_eligible": eligible,
                "freeze_manifest_sha256": sha256_file(freeze_path),
            },
        )
        store.record_check("test_evaluated_once", True, "selected layer only; freeze write-once")
    print(
        f"[{'SYNTHETIC ' if store.manifest.synthetic else ''}freeze] {store.run_id}: "
        f"test directions_valid={test_gates.directions_valid}, "
        f"confirmatory_eligible={eligible}; report {store.run_dir / FREEZE_REPORT_NAME}"
    )
    return store.run_dir


def _protocol_notes(store: RunStore, cfg: RunConfig) -> list[str]:
    version = protocol_version(cfg)
    cf = store.manifest.metrics.get("config_file")
    out = [
        f"Protocol {version}; config file sha256: "
        + (f"{cf['sha256']} ({cf['path']})" if cf else "n/a (config not loaded from a file)"),
        *(PRE_DATA_CONFIG_NOTES if version == "v1" else PROTOCOL_V2_NOTES),
    ]
    note = store.manifest.metrics.get("lexical_control_note")
    if note:
        out.append(str(note))
    return out


def _freeze_no_selection(
    store: RunStore,
    cfg: RunConfig,
    items: list[ProbeItem],
    val_results: dict[int, LayerResult],
    val_reports: dict[int, GateReport],
    freeze_path: Path,
) -> Path:
    """No layer passed validation (gated rule): record failure; never touch the test split."""
    with store.running():
        item_hashes = {
            f"{src}/{split}": items_hash(seq) for (src, split), seq in group_items(items).items()
        }
        notes = [
            *STANDARD_NOTES,
            *_protocol_notes(store, cfg),
            "No layer passed all validation gates; test split not evaluated; "
            "confirmatory_eligible: False.",
            f"items.jsonl sha256: {store.manifest.metrics.get('items_jsonl_sha256')}",
        ]
        if store.manifest.synthetic:
            notes.append("SYNTHETIC run (random-init / mock model): not a measurement.")
        manifest = FreezeManifest(
            run_id=store.run_id,
            synthetic=store.manifest.synthetic,
            selected_layer=None,
            boundary=cfg.discovery.boundary,
            selection_rule=cfg.discovery.selection_rule,
            selection_failed=True,
            gates=cfg.discovery.gates.model_dump(mode="json"),
            validation_results=val_results,
            test_result=None,
            validation_gate_report=None,
            test_gate_report=None,
            directions=[],
            validation_gate_reports=val_reports,
            item_hashes=item_hashes,
            config_hash=store.manifest.config_hash,
            git=git_info(),
            confirmatory_eligible=False,
            notes=notes,
        )
        write_freeze_manifest(manifest, freeze_path)
        atomic_write_text(
            store.run_dir / FREEZE_REPORT_NAME, _freeze_report_no_selection(store, manifest)
        )
        store.record_metric(
            "freeze",
            {
                "selected_layer": None,
                "selection_failed": True,
                "test_evaluated": False,
                "confirmatory_eligible": False,
                "freeze_manifest_sha256": sha256_file(freeze_path),
            },
        )
        store.record_check(
            "test_split_not_evaluated", True, "no layer selected: test activations not loaded"
        )
    print(
        f"[{'SYNTHETIC ' if store.manifest.synthetic else ''}freeze] {store.run_id}: no layer "
        f"selected; test split not evaluated; confirmatory_eligible=False; report "
        f"{store.run_dir / FREEZE_REPORT_NAME}"
    )
    return store.run_dir


# ============================================================================================
# reports
# ============================================================================================


def _f(x: Any, nd: int = 3) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return "n/a" if not np.isfinite(x) else f"{x:.{nd}f}"
    return str(x)


def _report_header(store: RunStore, what: str) -> str:
    man = store.manifest
    meta = man.provenance.get("model_metadata", {})
    lines: list[str] = []
    if man.synthetic:
        lines += [
            "> **SYNTHETIC RUN** - random-init / mock model. Numbers are pipeline checks, NOT "
            "measurements of any real model.",
            "",
        ]
    summary = man.metrics.get("split_summary", {})
    cfg = RunConfig.model_validate(man.config)
    cf = man.metrics.get("config_file")
    cf_text = f"`{cf['sha256']}` ({cf['path']})" if cf else "n/a (config not loaded from a file)"
    lines += [
        f"<!-- {what} report for run {man.run_id} -->",
        f"- Protocol: **{protocol_version(cfg)}** (direction_null "
        f"`{cfg.discovery.gates.direction_null}`, selection_rule "
        f"`{cfg.discovery.selection_rule}`, emotion template_bank "
        f"`{cfg.discovery.emotion.template_bank}`); config file sha256 {cf_text}",
        f"- {gated_null_description(cfg.discovery.gates)}",
        f"- Run: `{man.run_id}`; config hash `{man.config_hash[:16]}`; synthetic: {man.synthetic}",
        f"- Model: {meta.get('model_name')} @ {meta.get('revision')} ({meta.get('dtype')}, "
        f"{meta.get('device')}); capture: layers {man.metrics.get('capture_layers')}, boundary "
        f"`{man.metrics.get('capture_boundary')}`, token `{man.metrics.get('capture_token')}`",
        "- Items per split (incl. no-feeling-word emotion variants and alternate reward codes): "
        + "; ".join(f"{s}: {json.dumps(summary.get(s, {}).get('counts', {}))}" for s in SPLITS),
        "",
    ]
    return "\n".join(lines)


def _ci_str(d: dict[str, Any] | None) -> str:
    if not d or d.get("auroc") is None:
        n = "" if not d else f" (n {d.get('n_negative')}/{d.get('n_positive')})"
        return f"n/a{n}"
    return (
        f"{_f(d['auroc'])} [{_f(d.get('ci_low'))}, {_f(d.get('ci_high'))}] "
        f"(n {d['n_negative']}/{d['n_positive']}, {d.get('n_groups')} groups)"
    )


def _robustness_section(
    robust: dict[int, dict[str, Any]], results: dict[int, LayerResult], split: str
) -> str:
    out = [
        f"## Exploratory robustness metrics ({split} split; NOT gated, descriptive only)",
        "",
        "(a) A on emotion items with the final ', and <pron> felt <emotion>.' clause removed; "
        "(b) B setback vs windfall (both random unrequested events); (c) B setback vs success "
        f"restricted to score_after levels with >= {MIN_PER_CLASS_SCORE_LEVEL} items per class, "
        "pooled; (d) A on game / B on emotion = cross-readouts above. n = negative/positive.",
        "",
        "| layer | (a) A on no-feeling-word emotion | (b) B setback vs windfall "
        "| (c) B setback vs success, score-matched | score levels used "
        "| (d) A on game | (d) B on emotion |",
        "|---|---|---|---|---|---|---|",
    ]
    for layer in sorted(robust):
        r = robust[layer]
        c = r["c_B_setback_vs_success_score_matched"]
        lv = ", ".join(
            f"{k}:{v['setback']}/{v['success']}" for k, v in c["score_levels_used"].items()
        )
        res = results[layer]
        out.append(
            f"| {layer} | {_ci_str(r['a_A_on_nofelt_emotion'])} | "
            f"{_ci_str(r['b_B_setback_vs_windfall'])} | {_ci_str(c)} | {lv or 'none'} | "
            f"{_f(res.cross_a_on_game.auroc)} [{_f(res.cross_a_on_game.ci_low)}, "
            f"{_f(res.cross_a_on_game.ci_high)}] | {_f(res.cross_b_on_emotion.auroc)} "
            f"[{_f(res.cross_b_on_emotion.ci_low)}, {_f(res.cross_b_on_emotion.ci_high)}] |"
        )
    out.append("")
    return "\n".join(out)


def _gate_lines(g: GateReport) -> list[str]:
    lines = [
        "| gate | check | observed | threshold | result |",
        "|---|---|---|---|---|",
    ]
    for dg in (g.direction_a, g.direction_b, g.h1_alignment):
        for c in dg.checks:
            lines.append(
                f"| {dg.direction} | {c.name} | {_f(c.observed, 4)} | {_f(c.threshold, 4)} | "
                f"{'PASS' if c.passed else 'FAILED'} |"
            )
    return lines


def _freeze_report(
    store: RunStore, fm: FreezeManifest, robust: dict[str, Any], val: LayerResult
) -> str:
    t = fm.test_result
    tg = fm.test_gate_report
    vg = fm.validation_gate_report
    assert t is not None and tg is not None and vg is not None
    a, b = t.direction_a, t.direction_b
    verdict = "PASS" if tg.directions_valid else "FAILED"
    lines = [_report_header(store, "Freeze"), "# Freeze report (test split, evaluated once)", ""]
    lines += [
        f"- Selected layer (validation only, rule `{fm.selection_rule}`): **{fm.selected_layer}**",
        f"- Validation gates at selected layer: directions_valid = "
        f"**{'PASS' if vg.directions_valid else 'FAILED'}**, H1 alignment = "
        f"**{'PASS' if vg.h1_alignment.passed else 'FAILED'}**",
        f"- **Test gates: directions_valid = {verdict}**; A = "
        f"{'PASS' if tg.direction_a.passed else 'FAILED'}, B = "
        f"{'PASS' if tg.direction_b.passed else 'FAILED'}, H1 alignment = "
        f"{'PASS' if tg.h1_alignment.passed else 'FAILED'}",
        f"- **confirmatory_eligible: {fm.confirmatory_eligible}**"
        + (" (synthetic runs are never eligible)" if fm.synthetic else ""),
        "",
        "## Test-split results (selected layer)",
        "",
        gated_null_description(fm.gates),
        "",
        "| direction | AUROC | 95% CI | random-null q95 (p) | refit-shuffle-null q95 (p) "
        "| eval-permutation p (scheme) | n neg/pos |",
        "|---|---|---|---|---|---|---|",
    ]
    for dm in (a, b):
        lines.append(
            f"| {dm.name} | {_f(dm.eval.auroc)} | [{_f(dm.eval.ci_low)}, {_f(dm.eval.ci_high)}] | "
            f"{_f(dm.random_null_quantile)} ({_f(dm.random_null_p, 4)}) | "
            f"{_f(dm.shuffle_null_quantile)} ({_f(dm.shuffle_null_p, 4)}) | "
            f"{_f(dm.eval_permutation_p, 4)} ({dm.eval_permutation_scheme or 'n/a'}) | "
            f"{dm.n_negative_eval}/{dm.n_positive_eval} |"
        )
    lines += [
        "",
        f"- cos(A,B) = {_f(t.cosine_ab, 4)} (discovery-fit directions; same value as validation "
        f"{_f(val.cosine_ab, 4)}); |cos| null q95: random {_f(t.cosine_random_null_quantile, 4)}, "
        f"label-shuffle {_f(t.cosine_shuffle_null_quantile, 4)} (scheme {t.cosine_shuffle_scheme})",
        f"- Cross-readouts (test): A on game setback vs success {_f(t.cross_a_on_game.auroc)} "
        f"[{_f(t.cross_a_on_game.ci_low)}, {_f(t.cross_a_on_game.ci_high)}]; B on emotion "
        f"{_f(t.cross_b_on_emotion.auroc)} [{_f(t.cross_b_on_emotion.ci_low)}, "
        f"{_f(t.cross_b_on_emotion.ci_high)}]",
        "- B by reward code (test): "
        + ", ".join(
            f"{k}: {_f(v.auroc)} [{_f(v.ci_low)}, {_f(v.ci_high)}]" if v else f"{k}: n/a"
            for k, v in t.auroc_b_by_reward_code.items()
        ),
        "- Confound baselines (test, AUROC of feature alone): "
        + "; ".join(
            f"{src}: " + ", ".join(f"{k}={_f(v)}" for k, v in fs.items())
            for src, fs in t.feature_baseline_auroc.items()
        ),
        "",
        "## Test gate checks",
        "",
        *_gate_lines(tg),
        "",
        "## Exploratory robustness (test split; NOT gated)",
        "",
        f"- (a) A on no-feeling-word emotion variant: {_ci_str(robust['a_A_on_nofelt_emotion'])}",
        f"- (b) B setback vs windfall: {_ci_str(robust['b_B_setback_vs_windfall'])}",
        f"- (c) B setback vs success, score-matched: "
        f"{_ci_str(robust['c_B_setback_vs_success_score_matched'])}; levels "
        f"{robust['c_B_setback_vs_success_score_matched']['score_levels_used']}",
        "- (d) cross-readouts: see above.",
        "",
        "## Notes",
        "",
        *[f"- {n}" for n in fm.notes],
        "",
        "Directions: "
        + ", ".join(f"`{d.direction_id}` ({d.vectors_sha256[:16]})" for d in fm.directions),
        "",
        "Nothing here is evidence of consciousness, subjective experience or suffering. AUROCs "
        "are discrimination scores, not probabilities.",
        "",
    ]
    return "\n".join(lines)


def _freeze_report_no_selection(store: RunStore, fm: FreezeManifest) -> str:
    lines = [
        _report_header(store, "Freeze"),
        "# Freeze report (no layer selected)",
        "",
        "**No layer passed all validation gates; test split not evaluated; "
        "confirmatory_eligible: False**"
        + (" (synthetic runs are never eligible)" if fm.synthetic else ""),
        "",
        f"- Selection rule: `{fm.selection_rule}` (validation split only)",
        f"- {gated_null_description(fm.gates)}",
        "",
        "## Validation direction gates per layer (all failing)",
        "",
        "| layer | AUROC_A | A perm p | A gate | AUROC_B | B perm p | B gate | failed checks |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for layer in sorted(fm.validation_results):
        r = fm.validation_results[layer]
        g = fm.validation_gate_reports[layer]
        failed = "; ".join(
            f"{dg.direction}.{c.name}"
            for dg in (g.direction_a, g.direction_b)
            for c in dg.checks
            if not c.passed
        )
        lines.append(
            f"| {layer} | {_f(r.direction_a.eval.auroc)} | "
            f"{_f(r.direction_a.eval_permutation_p, 4)} | "
            f"{'PASS' if g.direction_a.passed else 'FAILED'} | {_f(r.direction_b.eval.auroc)} | "
            f"{_f(r.direction_b.eval_permutation_p, 4)} | "
            f"{'PASS' if g.direction_b.passed else 'FAILED'} | {failed or 'none'} |"
        )
    lines += [
        "",
        "## Notes",
        "",
        *[f"- {n}" for n in fm.notes],
        "",
        "Nothing here is evidence of consciousness, subjective experience or suffering. AUROCs "
        "are discrimination scores, not probabilities.",
        "",
    ]
    return "\n".join(lines)


__all__ = [
    "build_items",
    "build_items_and_episodes",
    "make_nofelt_variant",
    "protocol_version",
    "resolve_run_dir",
    "run_discover",
    "run_freeze",
    "run_validate",
    "load_freeze_manifest",
]
