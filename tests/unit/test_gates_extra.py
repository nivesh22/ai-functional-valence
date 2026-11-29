"""Gates added before data collection: min_cosine_h1 and beats_confounds (synthetic inputs)."""

from __future__ import annotations

import pytest

from functional_valence.config import ValidationGates
from functional_valence.probing.validation import (
    AurocCI,
    DirectionMetrics,
    LayerResult,
    evaluate_gates,
)

GATES = ValidationGates(n_bootstrap=100, n_null=100)


def _dm(name: str, auroc: float = 0.9, ci_low: float = 0.8) -> DirectionMetrics:
    return DirectionMetrics(
        name=name,
        norm=1.0,
        n_negative_discovery=10,
        n_positive_discovery=10,
        n_negative_eval=10,
        n_positive_eval=10,
        baseline_mean=0.0,
        baseline_sd=1.0,
        eval=AurocCI(auroc=auroc, ci_low=ci_low, ci_high=0.99, n_boot_valid=100, n_boot_skipped=0),
        random_null_quantile=0.6,
        random_null_p=0.01,
        shuffle_null_quantile=0.6,
        shuffle_null_p=0.01,
        shuffle_scheme="pairs",
    )


def _result(
    cosine: float = 0.5,
    emotion_feats: dict[str, float | None] | None = None,
    game_feats: dict[str, float | None] | None = None,
    auroc_a: float = 0.9,
    auroc_b: float = 0.9,
) -> LayerResult:
    ci = AurocCI(auroc=0.5, ci_low=0.4, ci_high=0.6, n_boot_valid=100, n_boot_skipped=0)
    return LayerResult(
        layer=3,
        boundary="post",
        split="validation",
        seed=0,
        n_boot=100,
        n_null=100,
        ci_level=0.95,
        null_quantile_level=0.95,
        direction_a=_dm("A_emotion", auroc_a),
        direction_b=_dm("B_game", auroc_b),
        auroc_b_by_reward_code={},
        cross_a_on_game=ci,
        cross_b_on_emotion=ci,
        cosine_ab=cosine,
        cosine_random_null_quantile=0.02,
        cosine_random_null_p=0.01,
        cosine_shuffle_null_quantile=0.03,
        cosine_shuffle_null_p=0.01,
        cosine_shuffle_scheme="A:pairs,B:within_group",
        game_label_projection={},
        feature_baseline_auroc={
            "emotion": emotion_feats if emotion_feats is not None else {"length": 0.5},
            "game": game_feats if game_feats is not None else {"length": 0.5, "step": 0.55},
        },
        discovery_items_hash={"emotion": None, "game": None},
        eval_items_hash={"emotion": None, "game": None},
        discovery_group_ids_hash={"emotion": "x", "game": "y"},
    )


def _h1(rep):  # type: ignore[no-untyped-def]
    return {c.name: c for c in rep.h1_alignment.checks}


# ------------------------------------------------------------------ min_cosine_h1


def test_cosine_above_nulls_but_below_minimum_fails_h1() -> None:
    rep = evaluate_gates(_result(cosine=0.05), GATES)
    checks = _h1(rep)
    assert checks["cosine_shuffle_null"].passed and checks["cosine_random_null"].passed
    assert not checks["cosine_min"].passed
    assert checks["cosine_min"].threshold == pytest.approx(GATES.min_cosine_h1)
    assert not rep.h1_alignment.passed
    assert rep.directions_valid and not rep.h1_alignment_supported


def test_cosine_above_minimum_passes_h1() -> None:
    rep = evaluate_gates(_result(cosine=0.2), GATES)
    assert _h1(rep)["cosine_min"].passed
    assert rep.h1_alignment.passed and rep.h1_alignment_supported


def test_cosine_min_is_strict_and_configurable() -> None:
    at = evaluate_gates(_result(cosine=GATES.min_cosine_h1), GATES)
    assert not _h1(at)["cosine_min"].passed  # observed must exceed the threshold
    loose = GATES.model_copy(update={"min_cosine_h1": 0.0})
    assert _h1(evaluate_gates(_result(cosine=0.05), loose))["cosine_min"].passed


def test_negative_cosine_fails_h1() -> None:
    rep = evaluate_gates(_result(cosine=-0.5), GATES)
    assert not rep.h1_alignment.passed
    assert not any(c.passed for c in rep.h1_alignment.checks)


def test_h1_needs_valid_directions() -> None:
    rep = evaluate_gates(_result(cosine=0.5, auroc_a=0.55), GATES)
    assert rep.h1_alignment.passed
    assert not rep.direction_a.passed and not rep.h1_alignment_supported


# ------------------------------------------------------------------ beats_confounds


def _confound(gate):  # type: ignore[no-untyped-def]
    return next((c for c in gate.checks if c.name == "beats_confounds"), None)


def test_direction_below_confound_fails() -> None:
    rep = evaluate_gates(_result(game_feats={"length": 0.5, "step": 0.95}), GATES)
    c = _confound(rep.direction_b)
    assert c is not None and not c.passed
    assert c.threshold == pytest.approx(0.95)
    assert "step" in c.reason
    assert not rep.direction_b.passed and not rep.directions_valid
    assert rep.direction_a.passed  # emotion confounds unaffected


def test_confound_is_sign_free() -> None:
    rep = evaluate_gates(_result(game_feats={"score_after": 0.05}), GATES)
    c = _confound(rep.direction_b)
    assert c is not None and c.threshold == pytest.approx(0.95) and not c.passed


def test_direction_above_confound_passes() -> None:
    rep = evaluate_gates(_result(game_feats={"length": 0.7, "step": 0.4}), GATES)
    c = _confound(rep.direction_b)
    assert c is not None and c.passed and c.threshold == pytest.approx(0.7)
    assert rep.directions_valid


def test_confound_equal_to_direction_fails() -> None:
    rep = evaluate_gates(_result(emotion_feats={"length": 0.9}), GATES)
    assert not _confound(rep.direction_a).passed


def test_undefined_confounds_ignored_and_gate_can_be_disabled() -> None:
    rep = evaluate_gates(_result(game_feats={"step": None}), GATES)
    assert _confound(rep.direction_b) is None
    rep = evaluate_gates(_result(game_feats={}), GATES)
    assert _confound(rep.direction_b) is None
    off = GATES.model_copy(update={"require_beat_confounds": False})
    rep = evaluate_gates(_result(game_feats={"step": 0.99}), off)
    assert _confound(rep.direction_b) is None and rep.direction_b.passed


# ------------------------------------------------------------------ eval_permutation_p (v2)

V2 = GATES.model_copy(update={"direction_null": "eval_permutation_p"})


def _with_p(res: LayerResult, p: float | None) -> LayerResult:
    return res.model_copy(
        update={"direction_a": res.direction_a.model_copy(update={"eval_permutation_p": p})}
    )


def _perm(gate):  # type: ignore[no-untyped-def]
    return next(c for c in gate.checks if c.name == "eval_permutation")


def test_eval_permutation_gate_is_strict_less_than_alpha() -> None:
    ok = _perm(evaluate_gates(_with_p(_result(), 0.001), V2).direction_a)
    assert ok.passed and ok.reason == "PASS: A_emotion eval-permutation p = 0.0010 < 0.0500"
    at = _perm(evaluate_gates(_with_p(_result(), 0.05), V2).direction_a)
    assert not at.passed and at.reason.startswith("FAIL") and ">=" in at.reason


def test_eval_permutation_gate_fails_when_p_missing() -> None:
    # Results written before v2 carry no permutation p: the v2 gate cannot pass on them.
    rep = evaluate_gates(_result(), V2)
    c = _perm(rep.direction_a)
    assert c.observed is None and not c.passed and "undefined" in c.reason
    assert not rep.directions_valid
    # ...while the v1 gate ignores the missing p.
    assert evaluate_gates(_result(), GATES).directions_valid
