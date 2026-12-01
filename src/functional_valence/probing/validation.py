"""Direction validation, layer selection, pre-specified gates and the freeze manifest (R06).

Workflow (see RESEARCH_DESIGN.md, Design 2-3):

1. For every candidate layer, :func:`evaluate_layer` fits A (emotion: negative - positive) and
   B (game: setback - success) independently on their discovery splits and evaluates them on
   the **validation** split.
2. :func:`select_layer` picks the layer from validation results only (protocol v2's gated rule
   may select no layer at all).
3. The **test** split is evaluated once, for the selected layer only, and everything is
   recorded in a write-once :class:`FreezeManifest` (with no selection, the test split is not
   evaluated and the manifest records ``selection_failed``).

Direction null gate (``ValidationGates.direction_null``): v1 ``refit_shuffle_quantile`` compares
the observed AUROC with a quantile of discovery-label-shuffle refits; v2 ``eval_permutation_p``
keeps the direction fixed and permutes eval labels (p < alpha). Both are always computed.

Gate failures are results, not errors: :func:`evaluate_gates` never raises because a gate
failed. AUROCs and projections are discrimination scores, not probabilities, and say nothing
about subjective experience.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from functional_valence import SCHEMA_VERSION
from functional_valence.config import ValidationGates
from functional_valence.datasets.schema import ProbeItem, items_hash
from functional_valence.probing import metrics as M
from functional_valence.probing.directions import (
    MeanDiff,
    baseline_stats,
    fit_mean_difference,
    group_ids_hash,
    standardized_projection,
)
from functional_valence.runstore.atomic import TMP_PREFIX
from functional_valence.runstore.schema import utc_now_iso
from functional_valence.seeding import derive_seed

EMOTION_NEG, EMOTION_POS = "negative", "positive"
GAME_NEG, GAME_POS = "setback", "success"
GAME_DESCRIPTIVE_LABELS = ("setback", "success", "neutral", "windfall")
DEFAULT_FEATURES = ("length", "step", "score_after")
_ALLOWED_LABELS = {
    "emotion": {EMOTION_NEG, EMOTION_POS},
    "game": {GAME_NEG, GAME_POS, "neutral", "windfall"},
}

STANDARD_NOTES = (
    "Observed-vs-own outcome contrasts are not tested in M2.",
    "Layer selected on the validation split only; test split evaluated once, for the "
    "selected layer, at freeze time.",
    "AUROCs and standardized projections are discrimination scores, not probabilities.",
    "Bootstrap CIs resample groups (templates / game seeds) and treat the fitted direction as "
    "fixed: they do not include discovery-fit uncertainty.",
)


# --------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SplitData:
    """Activations + labels for one (source, split) at one layer. Rows align with ``labels``."""

    source: Literal["emotion", "game"]
    split: Literal["discovery", "validation", "test"]
    X: np.ndarray  # [n, d] float
    labels: np.ndarray  # [n] str
    groups: np.ndarray  # [n] str, split units
    pair_ids: np.ndarray | None = None  # [n] str (emotion pairs) or None
    factors: Mapping[str, np.ndarray] = field(default_factory=dict)  # each [n]
    items_hash: str | None = None

    def __post_init__(self) -> None:
        X = np.asarray(self.X)
        if X.ndim != 2 or not np.issubdtype(X.dtype, np.floating):
            raise ValueError(f"X must be a 2-D float array, got {X.dtype} {X.shape}")
        n = X.shape[0]
        labels = np.asarray(self.labels).astype(str)
        groups = np.asarray(self.groups).astype(str)
        if labels.shape != (n,) or groups.shape != (n,):
            raise ValueError("labels / groups must have one entry per row of X")
        bad = set(labels.tolist()) - _ALLOWED_LABELS[self.source]
        if bad:
            raise ValueError(f"labels {sorted(bad)} are not valid for source {self.source!r}")
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "groups", groups)
        if self.pair_ids is not None:
            p = np.asarray(self.pair_ids).astype(str)
            if p.shape != (n,):
                raise ValueError("pair_ids must have one entry per row of X")
            object.__setattr__(self, "pair_ids", p)
        for k, v in self.factors.items():
            if np.asarray(v).shape != (n,):
                raise ValueError(f"factor {k!r} must have one entry per row of X")

    @classmethod
    def from_items(cls, items: Sequence[ProbeItem], X: np.ndarray) -> SplitData:
        """Build from ProbeItems (all one source + split). Adds factor ``length`` = len(body)."""
        if not items:
            raise ValueError("no items")
        sources = {i.source for i in items}
        splits = {i.split for i in items}
        if len(sources) != 1 or len(splits) != 1:
            raise ValueError(f"items must share one source and split, got {sources} / {splits}")
        if np.asarray(X).shape[0] != len(items):
            raise ValueError("X rows must match items")
        keys = sorted({k for i in items for k in i.factors})
        factors: dict[str, np.ndarray] = {
            k: np.array([i.factors.get(k) for i in items], dtype=object) for k in keys
        }
        factors["length"] = np.array([len(i.body) for i in items], dtype=np.float64)
        pair = [i.pair_id for i in items]
        return cls(
            source=items[0].source,
            split=items[0].split,
            X=np.asarray(X),
            labels=np.array([i.label for i in items]),
            groups=np.array([i.group_id for i in items]),
            pair_ids=None if all(p is None for p in pair) else np.array(pair, dtype=object),
            factors=factors,
            items_hash=items_hash(list(items)),
        )

    def binary(self) -> tuple[np.ndarray, np.ndarray]:
        """Row mask of the two discovery classes and is_negative for those rows."""
        neg, pos = (EMOTION_NEG, EMOTION_POS) if self.source == "emotion" else (GAME_NEG, GAME_POS)
        keep = np.isin(self.labels, [neg, pos])
        return keep, self.labels[keep] == neg


# --------------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------------


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AurocCI(_Model):
    auroc: float
    ci_low: float | None
    ci_high: float | None
    n_boot_valid: int
    n_boot_skipped: int


class MeanCI(_Model):
    mean: float
    ci_low: float
    ci_high: float
    n: int
    n_groups: int


class DirectionMetrics(_Model):
    name: str
    norm: float
    n_negative_discovery: int
    n_positive_discovery: int
    n_negative_eval: int
    n_positive_eval: int
    baseline_mean: float
    baseline_sd: float
    eval: AurocCI
    random_null_quantile: float  # quantile of max(auc, 1 - auc) over random directions
    random_null_p: float
    shuffle_null_quantile: float  # quantile of raw AUROC of shuffled-label refits
    shuffle_null_p: float
    shuffle_scheme: str
    # Protocol v2: direction fixed, eval labels permuted (pairs / within groups / global).
    # Always computed by evaluate_layer; gated only when gates.direction_null is
    # "eval_permutation_p". None in results written before v2.
    eval_permutation_p: float | None = None
    eval_permutation_scheme: str | None = None


class LayerResult(_Model):
    """All validation metrics for one layer on one eval split. Floats only, no arrays."""

    schema_version: str = SCHEMA_VERSION
    layer: int
    boundary: str
    split: Literal["validation", "test"]
    seed: int
    n_boot: int
    n_null: int
    ci_level: float
    null_quantile_level: float
    direction_a: DirectionMetrics
    direction_b: DirectionMetrics
    auroc_b_by_reward_code: dict[str, AurocCI | None]
    cross_a_on_game: AurocCI
    cross_b_on_emotion: AurocCI
    cosine_ab: float
    cosine_random_null_quantile: float  # quantile of |cos| (random unit vectors vs B)
    cosine_random_null_p: float
    cosine_shuffle_null_quantile: float  # quantile of |cos| (shuffled refits of A and B)
    cosine_shuffle_null_p: float
    cosine_shuffle_scheme: str
    # direction ("A" | "B") -> game label -> mean standardized projection with cluster CI
    game_label_projection: dict[str, dict[str, MeanCI]]
    # source -> feature -> AUROC of the feature alone (ROC convention of metrics.auroc)
    feature_baseline_auroc: dict[str, dict[str, float | None]]
    discovery_items_hash: dict[str, str | None]
    eval_items_hash: dict[str, str | None]
    discovery_group_ids_hash: dict[str, str]

    @property
    def min_auroc(self) -> float:
        return min(self.direction_a.eval.auroc, self.direction_b.eval.auroc)


# --------------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------------


def fit_directions(
    emotion_discovery: SplitData, game_discovery: SplitData
) -> tuple[MeanDiff, MeanDiff]:
    """Fit A on emotion discovery and B on game discovery, independently."""
    for sd, src in ((emotion_discovery, "emotion"), (game_discovery, "game")):
        if sd.source != src or sd.split != "discovery":
            raise ValueError(f"expected {src}/discovery, got {sd.source}/{sd.split}")
    kA, nA = emotion_discovery.binary()
    kB, nB = game_discovery.binary()
    return (
        fit_mean_difference(emotion_discovery.X[kA], nA),
        fit_mean_difference(game_discovery.X[kB], nB),
    )


def auroc_ci(
    scores: np.ndarray, neg: np.ndarray, groups: np.ndarray, gates: ValidationGates, seed: int
) -> AurocCI:
    """AUROC of ``scores`` plus its cluster-bootstrap CI (``gates.n_bootstrap``, ``ci_level``)."""
    a = M.auroc(scores, neg)
    ci = M.cluster_bootstrap_ci(scores, neg, groups, gates.n_bootstrap, gates.ci_level, seed)
    ok = ci.boot.size > 0
    return AurocCI(
        auroc=a,
        ci_low=ci.low if ok else None,
        ci_high=ci.high if ok else None,
        n_boot_valid=int(ci.boot.size),
        n_boot_skipped=ci.n_skipped,
    )


_auroc_ci = auroc_ci  # backward-compatible private alias


def _numeric(v: np.ndarray) -> np.ndarray | None:
    try:
        f = np.asarray(v, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    return f if np.all(np.isfinite(f)) else None


def _check_disjoint(a: SplitData, b: SplitData) -> None:
    overlap = set(a.groups.tolist()) & set(b.groups.tolist())
    if overlap:
        raise ValueError(
            f"{a.source}: {len(overlap)} group ids appear in both {a.split} and {b.split} "
            f"(split leakage), e.g. {sorted(overlap)[:3]}"
        )


def evaluate_layer(
    layer: int,
    *,
    emotion_discovery: SplitData,
    game_discovery: SplitData,
    emotion_eval: SplitData,
    game_eval: SplitData,
    gates: ValidationGates,
    seed: int,
    boundary: str = "post",
    feature_names: Sequence[str] = DEFAULT_FEATURES,
) -> LayerResult:
    """Fit A and B on discovery, evaluate everything on one eval split (validation or test).

    Raises only on malformed input (wrong sources/splits, split leakage, missing classes in an
    eval set, zero-norm direction). Weak or null signal is reported in the result.
    """
    split = emotion_eval.split
    if split not in ("validation", "test") or game_eval.split != split:
        raise ValueError(
            f"eval splits must both be validation or test, got {split}/{game_eval.split}"
        )
    if emotion_eval.source != "emotion" or game_eval.source != "game":
        raise ValueError("emotion_eval / game_eval have the wrong source")
    _check_disjoint(emotion_discovery, emotion_eval)
    _check_disjoint(game_discovery, game_eval)
    d = emotion_discovery.X.shape[1]
    for s in (game_discovery, emotion_eval, game_eval):
        if s.X.shape[1] != d:
            raise ValueError("all activation matrices must share hidden size")

    def sd(*names: str | int) -> int:
        return int(derive_seed(seed, "validation", layer, boundary, split, *names))

    q = gates.max_null_quantile
    n_null = gates.n_null
    A, B = fit_directions(emotion_discovery, game_discovery)

    kAd, nAd = emotion_discovery.binary()
    kBd, nBd = game_discovery.binary()
    kAe, nAe = emotion_eval.binary()
    kBe, nBe = game_eval.binary()
    XAd, XBd = emotion_discovery.X[kAd], game_discovery.X[kBd]
    XAe, XBe = emotion_eval.X[kAe], game_eval.X[kBe]
    gAe, gBe = emotion_eval.groups[kAe], game_eval.groups[kBe]

    def direction_metrics(
        name: str,
        md: MeanDiff,
        X_all_disc: np.ndarray,
        Xd: np.ndarray,
        nd: np.ndarray,
        groups_d: np.ndarray,
        pairs_d: np.ndarray | None,
        Xe: np.ndarray,
        ne: np.ndarray,
        ge: np.ndarray,
        pairs_e: np.ndarray | None,
    ) -> DirectionMetrics:
        b_mean, b_sd = baseline_stats(X_all_disc, md.unit)
        scores = Xe.astype(np.float64) @ md.unit
        ev = auroc_ci(scores, ne, ge, gates, sd(name, "boot"))
        rnull = M.random_direction_null(Xe, ne, n_null, sd(name, "random_null"))
        snull = M.label_shuffle_null(
            Xd, nd, groups_d, Xe, ne, n_null, sd(name, "shuffle_null"), pair_ids=pairs_d
        )
        # Fixed direction, permuted eval labels: pairs (emotion) else within groups (game).
        pnull = M.eval_permutation_null(
            scores, ne, n_null, sd(name, "eval_permutation"), pair_ids=pairs_e, groups=ge
        )
        return DirectionMetrics(
            name=name,
            norm=md.norm,
            n_negative_discovery=md.n_negative,
            n_positive_discovery=md.n_positive,
            n_negative_eval=int(ne.sum()),
            n_positive_eval=int((~ne).sum()),
            baseline_mean=b_mean,
            baseline_sd=b_sd,
            eval=ev,
            random_null_quantile=rnull.quantile(q),
            random_null_p=M.null_p_value(ev.auroc, rnull.best_sign),
            shuffle_null_quantile=float(np.quantile(snull.values, q)),
            shuffle_null_p=M.null_p_value(ev.auroc, snull.values),
            shuffle_scheme=snull.scheme,
            eval_permutation_p=M.permutation_p_value(ev.auroc, pnull),
            eval_permutation_scheme=pnull.scheme,
        )

    pairs_Ad = emotion_discovery.pair_ids[kAd] if emotion_discovery.pair_ids is not None else None
    pairs_Ae = emotion_eval.pair_ids[kAe] if emotion_eval.pair_ids is not None else None
    dm_a = direction_metrics(
        "A_emotion", A, emotion_discovery.X, XAd, nAd, emotion_discovery.groups[kAd], pairs_Ad,
        XAe, nAe, gAe, pairs_Ae,
    )  # fmt: skip
    dm_b = direction_metrics(
        "B_game", B, game_discovery.X, XBd, nBd, game_discovery.groups[kBd], None,
        XBe, nBe, gBe, None,
    )  # fmt: skip

    # Per reward code (B on game setback vs success).
    by_code: dict[str, AurocCI | None] = {}
    if "reward_code" in game_eval.factors:
        codes = np.asarray(game_eval.factors["reward_code"]).astype(str)[kBe]
        scoresB = XBe.astype(np.float64) @ B.unit
        for c in sorted(set(codes.tolist())):
            m = codes == c
            if nBe[m].all() or not nBe[m].any():
                by_code[c] = None
                continue
            by_code[c] = auroc_ci(scoresB[m], nBe[m], gBe[m], gates, sd("B", "code", c))

    # Cross-readouts.
    cross_a = auroc_ci(XBe.astype(np.float64) @ A.unit, nBe, gBe, gates, sd("A_on_game"))
    cross_b = auroc_ci(XAe.astype(np.float64) @ B.unit, nAe, gAe, gates, sd("B_on_emotion"))

    # Cosine and its nulls (discovery-only quantities).
    cos_ab = M.cosine(A.raw, B.raw)
    cr = np.abs(M.cosine_null_random(B.unit, n_null, sd("cos_random")))
    cs = M.cosine_null_shuffle(
        XAd, nAd, XBd, nBd, n_null, sd("cos_shuffle"),
        pairsA=pairs_Ad, groupsA=emotion_discovery.groups[kAd], groupsB=game_discovery.groups[kBd],
    )  # fmt: skip
    cs_abs = np.abs(cs.values)

    # Descriptive standardized projections of each game label under A and B.
    proj: dict[str, dict[str, MeanCI]] = {}
    for dname, md, dm in (("A", A, dm_a), ("B", B, dm_b)):
        z = standardized_projection(game_eval.X, md.unit, dm.baseline_mean, dm.baseline_sd)
        proj[dname] = {}
        for lab in GAME_DESCRIPTIVE_LABELS:
            m = game_eval.labels == lab
            if not m.any():
                continue
            ci = M.cluster_bootstrap_mean_ci(
                z[m], game_eval.groups[m], gates.n_bootstrap, gates.ci_level, sd("proj", dname, lab)
            )
            proj[dname][lab] = MeanCI(
                mean=float(z[m].mean()),
                ci_low=ci.low,
                ci_high=ci.high,
                n=int(m.sum()),
                n_groups=len(set(game_eval.groups[m].tolist())),
            )

    # Confound baselines.
    feats: dict[str, dict[str, float | None]] = {}
    for src, data, keep, neg in (
        ("emotion", emotion_eval, kAe, nAe),
        ("game", game_eval, kBe, nBe),
    ):
        feats[src] = {}
        for f in feature_names:
            if f not in data.factors:
                continue
            v = _numeric(np.asarray(data.factors[f])[keep])
            feats[src][f] = None if v is None else M.feature_baseline_auroc(v, neg)

    return LayerResult(
        layer=layer,
        boundary=boundary,
        split=split,
        seed=seed,
        n_boot=gates.n_bootstrap,
        n_null=n_null,
        ci_level=gates.ci_level,
        null_quantile_level=q,
        direction_a=dm_a,
        direction_b=dm_b,
        auroc_b_by_reward_code=by_code,
        cross_a_on_game=cross_a,
        cross_b_on_emotion=cross_b,
        cosine_ab=cos_ab,
        cosine_random_null_quantile=float(np.quantile(cr, q)),
        cosine_random_null_p=M.null_p_value(cos_ab, cr),
        cosine_shuffle_null_quantile=float(np.quantile(cs_abs, q)),
        cosine_shuffle_null_p=M.null_p_value(cos_ab, cs_abs),
        cosine_shuffle_scheme=cs.scheme,
        game_label_projection=proj,
        feature_baseline_auroc=feats,
        discovery_items_hash={
            "emotion": emotion_discovery.items_hash,
            "game": game_discovery.items_hash,
        },
        eval_items_hash={"emotion": emotion_eval.items_hash, "game": game_eval.items_hash},
        discovery_group_ids_hash={
            "emotion": group_ids_hash(emotion_discovery.groups),
            "game": group_ids_hash(game_discovery.groups),
        },
    )


# --------------------------------------------------------------------------------------------
# Layer selection
# --------------------------------------------------------------------------------------------


SELECTION_RULES = ("max_min_auroc", "max_min_auroc_gated")


def select_layer(
    results_by_layer: Mapping[int, LayerResult],
    rule: str = "max_min_auroc",
    gates: ValidationGates | None = None,
) -> int | None:
    """Pick a layer from VALIDATION-split results only.

    * ``max_min_auroc`` (v1): maximize ``min(AUROC_A, AUROC_B)``; never returns None.
    * ``max_min_auroc_gated`` (v2): same, restricted to layers whose validation gate report
      (:func:`evaluate_gates` with ``gates``, required) has ``directions_valid``; returns
      ``None`` if no layer qualifies (no selection: the test split must then not be evaluated).

    Ties go to the lower layer. Raises ``ValueError`` if any result is not from the validation
    split (test results must never influence selection) or keys disagree with ``result.layer``.
    """
    if rule not in SELECTION_RULES:
        raise ValueError(f"unknown selection rule {rule!r}")
    if rule == "max_min_auroc_gated" and gates is None:
        raise ValueError("selection rule 'max_min_auroc_gated' requires gates")
    if not results_by_layer:
        raise ValueError("no layer results")
    for k, r in results_by_layer.items():
        if r.split != "validation":
            raise ValueError(
                f"select_layer accepts validation-split results only; layer {k} is {r.split!r}"
            )
        if r.layer != k:
            raise ValueError(f"results_by_layer key {k} != result.layer {r.layer}")
    candidates = list(results_by_layer)
    if rule == "max_min_auroc_gated":
        assert gates is not None
        candidates = [
            k for k in candidates if evaluate_gates(results_by_layer[k], gates).directions_valid
        ]
        if not candidates:
            return None
    return min(candidates, key=lambda k: (-results_by_layer[k].min_auroc, k))


# --------------------------------------------------------------------------------------------
# Gates
# --------------------------------------------------------------------------------------------


class GateCheck(_Model):
    name: str
    observed: float | None
    threshold: float
    passed: bool
    reason: str


class DirectionGate(_Model):
    direction: str
    passed: bool
    checks: list[GateCheck]

    @property
    def reasons(self) -> list[str]:
        return [c.reason for c in self.checks if not c.passed]


class GateReport(_Model):
    layer: int
    split: Literal["validation", "test"]
    gates: dict[str, Any]
    direction_a: DirectionGate
    direction_b: DirectionGate
    h1_alignment: DirectionGate
    directions_valid: bool  # A and B both pass
    h1_alignment_supported: bool  # directions valid AND cosine beats both nulls


def _check(name: str, observed: float | None, threshold: float, what: str) -> GateCheck:
    ok = observed is not None and np.isfinite(observed) and observed > threshold
    obs = "undefined" if observed is None else f"{observed:.4f}"
    verdict = "PASS" if ok else "FAIL"
    return GateCheck(
        name=name,
        observed=observed,
        threshold=threshold,
        passed=bool(ok),
        reason=f"{verdict}: {what} = {obs} {'>' if ok else '<='} {threshold:.4f}",
    )


def _check_below(name: str, observed: float | None, threshold: float, what: str) -> GateCheck:
    """Like :func:`_check` but passes iff ``observed < threshold`` (p-values vs alpha)."""
    ok = observed is not None and np.isfinite(observed) and observed < threshold
    obs = "undefined" if observed is None else f"{observed:.4f}"
    verdict = "PASS" if ok else "FAIL"
    return GateCheck(
        name=name,
        observed=observed,
        threshold=threshold,
        passed=bool(ok),
        reason=f"{verdict}: {what} = {obs} {'<' if ok else '>='} {threshold:.4f}",
    )


def _direction_gate(
    dm: DirectionMetrics,
    gates: ValidationGates,
    confounds: dict[str, float | None] | None = None,
) -> DirectionGate:
    checks = [
        _check("ci_low", dm.eval.ci_low, gates.min_auroc_ci_low, f"{dm.name} AUROC CI low"),
        _check(
            "random_null",
            dm.eval.auroc,
            dm.random_null_quantile,
            f"{dm.name} AUROC vs random-direction null q{gates.max_null_quantile:g}",
        ),
    ]
    if gates.direction_null == "eval_permutation_p":
        # v2: fixed direction, eval labels permuted; the refit-shuffle null stays descriptive.
        checks.append(
            _check_below(
                "eval_permutation",
                dm.eval_permutation_p,
                gates.alpha,
                f"{dm.name} eval-permutation p",
            )
        )
    else:
        checks.append(
            _check(
                "shuffle_null",
                dm.eval.auroc,
                dm.shuffle_null_quantile,
                f"{dm.name} AUROC vs label-shuffle null q{gates.max_null_quantile:g}",
            )
        )
    if gates.require_beat_confounds and confounds:
        # Sign-free: a feature that separates in either direction counts as a confound.
        best_name, best = max(
            ((k, max(v, 1.0 - v)) for k, v in confounds.items() if v is not None),
            key=lambda kv: kv[1],
            default=(None, None),
        )
        if best is not None:
            checks.append(
                _check(
                    "beats_confounds",
                    dm.eval.auroc,
                    best,
                    f"{dm.name} AUROC vs best single confound feature ({best_name})",
                )
            )
    return DirectionGate(direction=dm.name, passed=all(c.passed for c in checks), checks=checks)


def evaluate_gates(result: LayerResult, gates: ValidationGates) -> GateReport:
    """Apply the pre-specified gates. Never raises on failure: failures are results.

    The H1 alignment gate (cosine(A, B) above the |cos| null quantiles) is reported
    separately; its failure is a negative result for H1, not an invalid measurement.
    """
    ga = _direction_gate(result.direction_a, gates, result.feature_baseline_auroc.get("emotion"))
    gb = _direction_gate(result.direction_b, gates, result.feature_baseline_auroc.get("game"))
    q = gates.max_null_quantile
    h1_checks = [
        _check(
            "cosine_shuffle_null",
            result.cosine_ab,
            result.cosine_shuffle_null_quantile,
            f"cosine(A,B) vs label-shuffle |cos| null q{q:g}",
        ),
        _check(
            "cosine_random_null",
            result.cosine_ab,
            result.cosine_random_null_quantile,
            f"cosine(A,B) vs random-vector |cos| null q{q:g}",
        ),
        _check(
            "cosine_min",
            result.cosine_ab,
            gates.min_cosine_h1,
            "cosine(A,B) vs pre-specified minimum",
        ),
    ]
    h1 = DirectionGate(
        direction="H1_alignment", passed=all(c.passed for c in h1_checks), checks=h1_checks
    )
    valid = ga.passed and gb.passed
    return GateReport(
        layer=result.layer,
        split=result.split,
        gates=gates.model_dump(mode="json"),
        direction_a=ga,
        direction_b=gb,
        h1_alignment=h1,
        directions_valid=valid,
        h1_alignment_supported=valid and h1.passed,
    )


# --------------------------------------------------------------------------------------------
# Freeze manifest
# --------------------------------------------------------------------------------------------


class FrozenDirectionRef(_Model):
    direction_id: str
    name: str
    vectors_sha256: str


class FreezeManifest(_Model):
    """Write-once record of the frozen selection and its single test-split evaluation.

    ``selection_failed`` (protocol v2, rule ``max_min_auroc_gated``): no layer passed the
    validation direction gates, so nothing was selected and the test split was NOT evaluated;
    ``selected_layer``, ``test_result``, ``validation_gate_report`` and ``test_gate_report`` are
    then None, ``directions`` is empty and ``validation_gate_reports`` holds every layer's
    validation gates (all failing). Otherwise those fields are required.
    """

    schema_version: str = SCHEMA_VERSION
    run_id: str
    frozen_at: str = Field(default_factory=utc_now_iso)
    synthetic: bool
    selected_layer: int | None
    boundary: str
    selection_rule: str
    selection_split: Literal["validation"] = "validation"
    selection_failed: bool = False
    gates: dict[str, Any]
    validation_results: dict[int, LayerResult]
    test_result: LayerResult | None
    validation_gate_report: GateReport | None
    test_gate_report: GateReport | None
    directions: list[FrozenDirectionRef]
    # Only filled when selection_failed (the per-layer validation gates behind the failure).
    validation_gate_reports: dict[int, GateReport] = Field(default_factory=dict)
    # "<source>/<split>" -> items_hash
    item_hashes: dict[str, str]
    config_hash: str
    git: dict[str, Any] = Field(default_factory=dict)
    # = validation gates pass AND test gates pass AND not synthetic (enforced).
    confirmatory_eligible: bool
    notes: list[str] = Field(default_factory=lambda: list(STANDARD_NOTES))

    @model_validator(mode="after")
    def _consistent(self) -> FreezeManifest:
        for k, r in self.validation_results.items():
            if r.split != "validation" or r.layer != k:
                raise ValueError(
                    f"validation_results[{k}] is not a validation result for layer {k}"
                )
        if self.selection_failed:
            return self._consistent_no_selection()
        if (
            self.selected_layer is None
            or self.test_result is None
            or self.validation_gate_report is None
            or self.test_gate_report is None
        ):
            raise ValueError(
                "selected_layer, test_result, validation_gate_report and test_gate_report are "
                "required unless selection_failed"
            )
        if self.validation_gate_reports:
            raise ValueError("validation_gate_reports is only used when selection_failed")
        if self.selected_layer not in self.validation_results:
            raise ValueError("selected_layer has no validation result")
        if self.test_result.split != "test" or self.test_result.layer != self.selected_layer:
            raise ValueError("test_result must be the test-split result of the selected layer only")
        vg, tg = self.validation_gate_report, self.test_gate_report
        if vg.split != "validation" or vg.layer != self.selected_layer:
            raise ValueError(
                "validation_gate_report must be for the selected layer, validation split"
            )
        if tg.split != "test" or tg.layer != self.selected_layer:
            raise ValueError("test_gate_report must be for the selected layer, test split")
        # Synthetic (mock / tiny) runs are never confirmatory, whatever their gates say.
        expected = vg.directions_valid and tg.directions_valid and not self.synthetic
        if self.confirmatory_eligible != expected:
            raise ValueError(
                f"confirmatory_eligible={self.confirmatory_eligible} but validation gates, test "
                f"gates and synthetic={self.synthetic} give {expected}"
            )
        return self

    def _consistent_no_selection(self) -> FreezeManifest:
        if self.selection_rule != "max_min_auroc_gated":
            raise ValueError("selection can only fail under selection_rule 'max_min_auroc_gated'")
        present = {
            "selected_layer": self.selected_layer,
            "test_result": self.test_result,
            "validation_gate_report": self.validation_gate_report,
            "test_gate_report": self.test_gate_report,
        }
        bad = [k for k, v in present.items() if v is not None]
        if self.directions:
            bad.append("directions")
        if bad:
            raise ValueError(
                f"selection_failed manifest must not carry {bad}: the test split is not "
                "evaluated when no layer is selected"
            )
        if not self.validation_results or set(self.validation_gate_reports) != set(
            self.validation_results
        ):
            raise ValueError("validation_gate_reports must cover every validation layer")
        for k, g in self.validation_gate_reports.items():
            if g.split != "validation" or g.layer != k:
                raise ValueError(f"validation_gate_reports[{k}] is not layer {k} / validation")
            if g.directions_valid:
                raise ValueError(
                    f"selection_failed but layer {k} passes its validation direction gates"
                )
        if self.confirmatory_eligible:
            raise ValueError("confirmatory_eligible must be False when selection_failed")
        return self


def write_freeze_manifest(manifest: FreezeManifest, path: str | Path) -> Path:
    """Atomically create ``path``; raise ``FileExistsError`` if it already exists.

    The file is written to a temp file then hard-linked into place, so creation is atomic and
    exclusive (a concurrent writer cannot overwrite it). The test split is evaluated once.
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(
            f"freeze manifest already exists: {path} (test split is evaluated once)"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        manifest.model_dump(mode="json"),
        sort_keys=True,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )
    fd, tmp_name = tempfile.mkstemp(prefix=TMP_PREFIX + path.name + ".", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write((text + "\n").encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path)  # fails with FileExistsError if path appeared meanwhile
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink()
    return path


def load_freeze_manifest(path: str | Path) -> FreezeManifest:
    with Path(path).open("r", encoding="utf-8") as f:
        return FreezeManifest.model_validate(json.load(f))


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------


def _f(x: float | None, nd: int = 3) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def _ci(a: AurocCI) -> str:
    return f"[{_f(a.ci_low)}, {_f(a.ci_high)}]"


def _pf(ok: bool) -> str:
    return "PASS" if ok else "FAILED"


def _p(x: float | None) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.4f}"


_RULE_TEXT = {
    "max_min_auroc": "max min(AUROC_A, AUROC_B) on validation split; ties to lower layer",
    "max_min_auroc_gated": "max min(AUROC_A, AUROC_B) on validation split among layers where "
    "both direction gates pass; ties to lower layer",
}


def gated_null_description(gates: Mapping[str, Any] | ValidationGates) -> str:
    """One line saying which direction null is gated and which is descriptive only."""
    g = gates.model_dump(mode="json") if isinstance(gates, ValidationGates) else dict(gates)
    q = float(g.get("max_null_quantile", 0.95))
    if g.get("direction_null", "refit_shuffle_quantile") == "eval_permutation_p":
        return (
            "Gated direction null: `eval_permutation_p` (direction fixed, eval labels permuted "
            f"within pairs / groups; gate: p < alpha = {float(g.get('alpha', 0.05)):g}). The "
            f"discovery-refit label-shuffle null (q{q:g}) is reported but descriptive only."
        )
    return (
        f"Gated direction null: `refit_shuffle_quantile` (AUROC > q{q:g} of the discovery-refit "
        "label-shuffle null). The eval-permutation p is reported but descriptive only."
    )


def render_validation_report(
    results_by_layer: Mapping[int, LayerResult],
    selected_layer: int | None,
    gate_reports: Mapping[int, GateReport],
    test_result: LayerResult | None,
    synthetic: bool,
    test_gate_report: GateReport | None = None,
    selection_rule: str = "max_min_auroc",
) -> str:
    """Markdown validation report. Failed layers / gates are shown as FAILED, never hidden."""
    out: list[str] = []
    if synthetic:
        out += [
            "> **SYNTHETIC DATA** - these numbers come from mock / synthetic activations and are "
            "NOT measurements of any model.",
            "",
        ]
    out += ["# Direction validation report", ""]
    rule_text = _RULE_TEXT.get(selection_rule, selection_rule)
    no_selection = selected_layer is None and selection_rule == "max_min_auroc_gated"
    if selected_layer is not None:
        out.append(f"Selected layer: **{selected_layer}** (rule: {rule_text}).")
    elif no_selection:
        out.append(
            "Selected layer: **none** - no layer passed all validation direction gates (rule: "
            f"{rule_text}). The test split will not be evaluated."
        )
    else:
        out.append("Selected layer: none.")
    out.append("")
    first_gates = next(iter(gate_reports.values()), None)
    if first_gates is not None:
        out += [gated_null_description(first_gates.gates), ""]

    out += [
        "## Per-layer validation results",
        "",
        "| layer | AUROC_A | A 95% CI | A null q (rand/shuf) | A perm p | A gate | AUROC_B "
        "| B 95% CI | B null q (rand/shuf) | B perm p | B gate | cos(A,B) "
        "| cos null q (rand/shuf) | H1 gate | directions |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for layer in sorted(results_by_layer):
        r = results_by_layer[layer]
        g = gate_reports.get(layer)
        a, b = r.direction_a, r.direction_b
        ga = _pf(g.direction_a.passed) if g else "n/a"
        gb = _pf(g.direction_b.passed) if g else "n/a"
        gh = _pf(g.h1_alignment.passed) if g else "n/a"
        gv = _pf(g.directions_valid) if g else "n/a"
        mark = " (selected)" if layer == selected_layer else ""
        out.append(
            f"| {layer}{mark} | {_f(a.eval.auroc)} | {_ci(a.eval)} | "
            f"{_f(a.random_null_quantile)}/{_f(a.shuffle_null_quantile)} | "
            f"{_p(a.eval_permutation_p)} | {ga} | "
            f"{_f(b.eval.auroc)} | {_ci(b.eval)} | "
            f"{_f(b.random_null_quantile)}/{_f(b.shuffle_null_quantile)} | "
            f"{_p(b.eval_permutation_p)} | {gb} | "
            f"{_f(r.cosine_ab)} | {_f(r.cosine_random_null_quantile)}/"
            f"{_f(r.cosine_shuffle_null_quantile)} | {gh} | {gv} |"
        )
    out.append("")

    failed = [
        (layer, c.reason)
        for layer, g in sorted(gate_reports.items())
        for dg in (g.direction_a, g.direction_b, g.h1_alignment)
        for c in dg.checks
        if not c.passed
    ]
    out += ["## Failed gate checks", ""]
    out += [f"- FAILED layer {layer}: {reason}" for layer, reason in failed] or ["- none"]
    out.append("")

    out += [
        "## Cross-readouts and reward codes",
        "",
        "| layer | A on game (setback vs success) | B on emotion (neg vs pos) | B by reward code |",
        "|---|---|---|---|",
    ]
    for layer in sorted(results_by_layer):
        r = results_by_layer[layer]
        codes = (
            ", ".join(
                f"{c}: {_f(v.auroc) if v else 'n/a (one class)'}"
                for c, v in r.auroc_b_by_reward_code.items()
            )
            or "n/a"
        )
        out.append(
            f"| {layer} | {_f(r.cross_a_on_game.auroc)} {_ci(r.cross_a_on_game)} | "
            f"{_f(r.cross_b_on_emotion.auroc)} {_ci(r.cross_b_on_emotion)} | {codes} |"
        )
    out.append("")

    out += [
        "## Confound baselines (AUROC of a nuisance feature alone)",
        "",
        "| layer | source | feature | AUROC | max(AUROC, 1-AUROC) |",
        "|---|---|---|---|---|",
    ]
    for layer in sorted(results_by_layer):
        for src, fs in results_by_layer[layer].feature_baseline_auroc.items():
            for f, v in fs.items():
                best = None if v is None else max(v, 1 - v)
                out.append(f"| {layer} | {src} | {f} | {_f(v)} | {_f(best)} |")
    out.append("")

    out += [
        "## Game-label standardized projections (descriptive)",
        "",
        "| layer | direction | label | mean z | 95% CI | n | groups |",
        "|---|---|---|---|---|---|---|",
    ]
    for layer in sorted(results_by_layer):
        for dname, labs in results_by_layer[layer].game_label_projection.items():
            for lab, m in labs.items():
                out.append(
                    f"| {layer} | {dname} | {lab} | {_f(m.mean)} | [{_f(m.ci_low)}, "
                    f"{_f(m.ci_high)}] | {m.n} | {m.n_groups} |"
                )
    out.append("")

    out += ["## Test split (selected layer only, evaluated once)", ""]
    if test_result is None:
        out.append("Not evaluated.")
        if no_selection:
            out.append("No layer was selected, so the test split is never evaluated in this run.")
    else:
        a, b = test_result.direction_a, test_result.direction_b
        out.append(
            f"Layer {test_result.layer}: AUROC_A {_f(a.eval.auroc)} {_ci(a.eval)}, "
            f"AUROC_B {_f(b.eval.auroc)} {_ci(b.eval)}, cos(A,B) {_f(test_result.cosine_ab)}."
        )
        if test_gate_report is not None:
            out.append(
                f"Test gates: A {_pf(test_gate_report.direction_a.passed)}, "
                f"B {_pf(test_gate_report.direction_b.passed)}, "
                f"H1 {_pf(test_gate_report.h1_alignment.passed)}."
            )
    out.append("")

    out += [
        "## Limitations",
        "",
        "- AUROCs and standardized projections are discrimination scores along a direction, "
        "not probabilities or calibrated likelihoods.",
        "- A direction that separates negative from positive text may encode learned outcome "
        "semantics (what setbacks are *about*) rather than any functional state; alignment of A "
        "and B is compatible with shared lexical / semantic content.",
        "- Items within a game episode or emotion template are not independent; CIs use a "
        "cluster bootstrap over templates / game seeds, and CIs treat the fitted direction as "
        "fixed (discovery-fit uncertainty is not included).",
        "- The selected layer is chosen on validation, so its validation metrics are "
        "optimistically biased; the test split is the unbiased check.",
        "- Observed-vs-own outcome contrasts are not tested here.",
        "- Nothing here is evidence of consciousness, subjective experience or suffering.",
        "",
    ]
    return "\n".join(out)
