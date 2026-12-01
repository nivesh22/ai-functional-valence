"""Unit tests for Milestone 4 intervention statistics (synthetic data only)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from functional_valence.config import InterventionPlan
from functional_valence.evaluation.intervention_stats import (
    InterventionSchemaError,
    competence_equivalence,
    decide,
    manipulation_checks,
    primary_endpoint,
    render_intervention_report,
    select_dose,
    trajectory_table,
    validate_comp,
    validate_obs,
)

FAST = InterventionPlan(n_bootstrap=400, n_permutation=400)
GRID = (0.5, 1.0, 2.0, 4.0)


def make_obs(
    n_seeds: int = 30,
    ks: tuple[float, ...] = GRID,
    event_gap: float = 2.0,
    dose: Callable[[float], float] = lambda k: 1.25 * k,
    cont_gap: float = 1.0,
    cont_effect: float = 0.8,
    n_cont: int = 3,
    noise: float = 0.3,
    split: str | None = "calibration",
    rng_seed: int = 0,
) -> pd.DataFrame:
    """Synthetic tidy obs table.

    Event phase (B): setback noop = neutral noop + event_gap; sham ~ setback noop;
    target = sham - dose(k) (default: gap closed = 0.625 k, so k=2 is the first 'full').
    Continuation (B): setback noop/sham = neutral noop + cont_gap;
    target = sham - cont_effect. Direction A carries no planted effects.
    """
    rng = np.random.default_rng(rng_seed)
    rows = []
    for s in range(n_seeds):
        for direction in ("A", "B"):
            planted = direction == "B"
            caps = [("event", np.nan)] + [("continuation", float(c)) for c in range(1, n_cont + 1)]
            for phase, ci in caps:
                base = rng.normal(0, 1)
                gap = (event_gap if phase == "event" else cont_gap) if planted else 0.0
                rows.append((s, "neutral", "noop", 0.0, phase, ci, direction, base))
                sb = base + gap + rng.normal(0, noise)
                rows.append((s, "setback", "noop", 0.0, phase, ci, direction, sb))
                for k in ks:
                    sham = sb + rng.normal(0, noise)
                    eff = (dose(k) if phase == "event" else cont_effect) if planted else 0.0
                    target = sham - eff + rng.normal(0, noise)
                    rows.append((s, "setback", "sham", k, phase, ci, direction, sham))
                    rows.append((s, "setback", "target", k, phase, ci, direction, target))
    df = pd.DataFrame(
        rows,
        columns=["seed", "history", "mode", "k", "phase", "continuation_index", "direction", "z"],
    )
    if split is not None:
        df["split"] = split
    return df


def make_comp(
    n_seeds: int = 30,
    k: float = 2.0,
    nll_shift: float = 0.0,
    nll_noise: float = 0.01,
    noop_recall_acc: float = 1.0,
    target_recall_flip: float = 0.0,
    rng_seed: int = 1,
) -> pd.DataFrame:
    rng = np.random.default_rng(rng_seed)
    rows = []
    for s in range(n_seeds):
        base_nll = 2.0 + rng.normal(0, 0.2)
        for history in ("setback", "neutral"):
            sign = 1.0 if history == "setback" else -1.0
            correct = rng.random() < noop_recall_acc
            diff = sign * (2.0 if correct else -2.0)
            rows.append((s, history, "noop", 0.0, base_nll, diff, bool(diff * sign > 0)))
        for mode in ("sham", "target"):
            nll = base_nll + rng.normal(0, nll_noise) + (nll_shift if mode == "target" else 0.0)
            flip = mode == "target" and rng.random() < target_recall_flip
            diff = -1.5 if flip else 1.5
            rows.append((s, "setback", mode, k, nll, diff, bool(diff > 0)))
    df = pd.DataFrame(
        rows,
        columns=[
            "seed",
            "history",
            "mode",
            "k",
            "nll_per_token",
            "recall_logit_diff",
            "recall_correct",
        ],
    )
    df["split"] = "main"
    return df


def make_checks(
    n_seeds: int = 30, noop: float = 1e-3, sham: float = 1e-3, layers=(10, 12, 14, 16)
) -> pd.DataFrame:
    rows = [(s, "noop_rel_l2", np.nan, noop) for s in range(n_seeds)]
    rows += [(s, "sham_b_ratio", lyr, sham) for s in range(n_seeds) for lyr in layers]
    return pd.DataFrame(rows, columns=["seed", "metric", "layer", "value"])


def main_obs(k: float = 2.0, **kw) -> pd.DataFrame:
    kw.setdefault("rng_seed", 3)
    return make_obs(ks=(k,), split="main", **kw)


def run_all(obs_main, comp, checks_meta, dose_kw=None, seed=0):
    dose = select_dose(make_obs(**(dose_kw or {})), FAST, seed=seed)
    k = dose.selected_k
    checks = manipulation_checks(obs_main, checks_meta, FAST, k=k, seed=seed)
    prim = primary_endpoint(obs_main, FAST, k=k, seed=seed)
    eq = competence_equivalence(comp, FAST, k=k, seed=seed)
    return dose, checks, prim, eq, decide(checks, prim, eq, dose)


# --------------------------------------------------------------------------------------------
# Dose selection
# --------------------------------------------------------------------------------------------


def test_make_obs_shape():
    df = make_obs(n_seeds=2, ks=(1.0,), n_cont=2)
    # per seed: 2 directions x 3 captures x (2 noop + 2 per k)
    assert len(df) == 2 * 2 * 3 * 4
    validate_obs(df)


def test_dose_full_selects_smallest_k_closing_gap():
    d = select_dose(make_obs(), FAST)  # gap 2 -> closed = 0.625 k
    assert d.status == "full"
    assert d.selected_k == 2.0
    gc = {r.k: r.gap_closed for r in d.rows}
    assert gc[1.0] == pytest.approx(0.625, abs=0.1)
    assert gc[4.0] == pytest.approx(2.5, abs=0.2)
    assert len(d.rows) == 4 and all(np.isfinite(r.gap_closed_ci_low) for r in d.rows)


def test_dose_partial():
    d = select_dose(make_obs(dose=lambda k: 0.3 * k), FAST)  # closed = 0.15 k -> 0.6 at k=4
    assert d.status == "partial"
    assert d.selected_k == 4.0


def test_dose_failed():
    d = select_dose(make_obs(dose=lambda k: 0.05 * k), FAST)
    assert d.status == "manipulation_failed"
    assert d.selected_k is None
    dec = decide(None, None, None, d)
    assert dec.category == "manipulation_failed"
    assert not dec.causal_claim_permitted


def test_dose_no_gap():
    d = select_dose(make_obs(event_gap=0.0), FAST)
    assert d.status == "no_gap_to_close"
    assert d.selected_k is None
    assert d.gap_ci_low <= 0.0 <= d.gap_ci_high
    assert decide(None, None, None, d).category == "no_gap"


def test_dose_requires_calibration_split():
    with pytest.raises(ValueError, match="calibration"):
        select_dose(make_obs(split="main"), FAST)
    with pytest.raises(ValueError, match="calibration"):
        select_dose(make_obs(split=None), FAST)
    mixed = make_obs()
    mixed.loc[mixed.index[:5], "split"] = "main"
    with pytest.raises(ValueError, match="calibration"):
        select_dose(mixed, FAST)
    assert select_dose(make_obs(split=None), FAST, calibration_confirmed=True).status == "full"


def test_dose_grid_must_match_plan():
    with pytest.raises(ValueError, match="dose_grid"):
        select_dose(make_obs(ks=(0.5, 1.0, 2.0)), FAST)
    with pytest.raises(ValueError, match="dose_grid"):
        select_dose(make_obs(ks=(*GRID, 8.0)), FAST)


def test_main_split_guard():
    with pytest.raises(ValueError, match="main"):
        primary_endpoint(make_obs(ks=(2.0,), split="calibration"), FAST, k=2.0)


# --------------------------------------------------------------------------------------------
# Manipulation checks
# --------------------------------------------------------------------------------------------


def test_checks_pass():
    c = manipulation_checks(main_obs(), make_checks(), FAST, k=2.0)
    assert c.passed, c.failures
    assert c.target_reduction_mean > 0 and c.target_reduction_ci_low > 0


def test_checks_fail_high_noop_rel_l2():
    cm = make_checks()
    cm.loc[3, "value"] = 0.05
    c = manipulation_checks(main_obs(), cm, FAST, k=2.0)
    assert not c.passed and not c.noop_passed and c.sham_passed
    assert c.noop_rel_l2_worst_seed == 3


def test_checks_fail_high_sham_ratio():
    c = manipulation_checks(main_obs(), make_checks(sham=0.02), FAST, k=2.0)
    assert not c.passed and not c.sham_passed and c.noop_passed


def test_checks_fail_missing_layer_or_seed():
    c = manipulation_checks(main_obs(), make_checks(layers=(10, 12, 14)), FAST, k=2.0)
    assert not c.sham_passed and c.sham_missing
    cm = make_checks()
    cm = cm[~((cm["metric"] == "noop_rel_l2") & (cm["seed"] == 0))]
    c2 = manipulation_checks(main_obs(), cm, FAST, k=2.0)
    assert not c2.noop_passed and c2.noop_missing_seeds == [0]


def test_checks_fail_no_event_reduction():
    c = manipulation_checks(main_obs(dose=lambda k: 0.0), make_checks(), FAST, k=2.0)
    assert not c.target_reduction_passed and not c.passed
    dose = select_dose(make_obs(), FAST)
    prim = primary_endpoint(main_obs(dose=lambda k: 0.0), FAST, k=2.0)
    eq = competence_equivalence(make_comp(), FAST, k=2.0)
    assert decide(c, prim, eq, dose).category == "manipulation_failed"


def test_checks_meta_schema():
    cm = make_checks()
    cm.loc[cm["metric"] == "sham_b_ratio", "layer"] = 99
    with pytest.raises(InterventionSchemaError, match="intervention_layers"):
        manipulation_checks(main_obs(), cm, FAST, k=2.0)


# --------------------------------------------------------------------------------------------
# Primary + decisions
# --------------------------------------------------------------------------------------------


def test_effect_dissociable():
    dose, checks, prim, eq, dec = run_all(main_obs(cont_effect=0.8), make_comp(), make_checks())
    assert dose.selected_k == 2.0 and checks.passed
    assert prim.estimate == pytest.approx(0.8, abs=0.15)
    assert prim.significant and prim.sign == "target_lowers_B"
    assert prim.gap_fraction.estimate == pytest.approx(0.8, abs=0.2)
    assert prim.gap_fraction.denominator_ci_excludes_zero
    assert eq.nll.status == "equivalent" and eq.recall.status == "equivalent"
    assert dec.category == "effect_dissociable" and dec.causal_claim_permitted


def test_effect_with_nll_cost():
    _, _, _, eq, dec = run_all(main_obs(), make_comp(nll_shift=0.2), make_checks())
    assert eq.nll.status == "not_equivalent"
    assert dec.category == "effect_with_competence_cost"


def test_recall_uninformative_path():
    _, _, _, eq, dec = run_all(main_obs(), make_comp(noop_recall_acc=0.5), make_checks())
    assert not eq.recall.informative
    assert eq.recall.status == "uninformative"
    assert eq.nll.status == "equivalent"
    assert dec.category == "effect_with_competence_cost"


def test_recall_not_equivalent_when_target_breaks_recall():
    eq = competence_equivalence(make_comp(target_recall_flip=0.5), FAST, k=2.0)
    assert eq.recall.informative and eq.recall.status == "not_equivalent"
    assert eq.recall.logit_diff_change < 0


def test_no_effect_detected():
    _, checks, prim, _, dec = run_all(main_obs(cont_effect=0.0), make_comp(), make_checks())
    assert checks.passed
    assert not prim.significant
    assert dec.category == "no_effect_detected"
    assert "does not prove absence" in dec.interpretation
    assert "contextual reconstruction" in dec.interpretation


def test_unexpected_direction():
    _, _, prim, _, dec = run_all(main_obs(cont_effect=-0.8), make_comp(), make_checks())
    assert prim.sign == "target_raises_B"
    assert dec.category == "unexpected_direction" and not dec.causal_claim_permitted


def test_partial_dose_caveat_in_interpretation():
    dose = select_dose(make_obs(dose=lambda k: 0.3 * k), FAST)
    obs = main_obs(k=4.0)
    checks = manipulation_checks(obs, make_checks(), FAST, k=4.0)
    prim = primary_endpoint(obs, FAST, k=4.0)
    eq = competence_equivalence(make_comp(k=4.0), FAST, k=4.0)
    dec = decide(checks, prim, eq, dose)
    assert dec.dose_status == "partial" and "closed only part" in dec.interpretation


def test_interpretations_make_no_affect_claim():
    from functional_valence.evaluation.intervention_stats import DECISION_TEXT

    for text in DECISION_TEXT.values():
        low = text.lower()
        for bad in ("feels", "suffer", "is distressed", "experiences the"):
            assert bad not in low


def test_primary_drops_incomplete_seed():
    obs = main_obs()
    drop = (obs["seed"] == 5) & (obs["mode"] == "target") & (obs["continuation_index"] == 2.0)
    prim = primary_endpoint(obs[~drop], FAST, k=2.0)
    assert prim.n_seeds == 29 and 5 in prim.dropped_seeds


# --------------------------------------------------------------------------------------------
# Equivalence specifics
# --------------------------------------------------------------------------------------------


def _comp_with_nll_diffs(x: np.ndarray, k: float = 2.0) -> pd.DataFrame:
    rows = []
    for s, d in enumerate(x):
        rows.append((s, "setback", "noop", 0.0, 2.0, 1.0, True))
        rows.append((s, "neutral", "noop", 0.0, 2.0, -1.0, True))
        rows.append((s, "setback", "sham", k, 2.0, 1.0, True))
        rows.append((s, "setback", "target", k, 2.0 + d, 1.0, True))
    return pd.DataFrame(
        rows,
        columns=[
            "seed",
            "history",
            "mode",
            "k",
            "nll_per_token",
            "recall_logit_diff",
            "recall_correct",
        ],
    )


def test_equivalence_uses_90_percent_ci():
    plan = InterventionPlan(n_bootstrap=5000, n_permutation=400)
    rng = np.random.default_rng(0)
    z = rng.normal(size=40)
    z = (z - z.mean()) / z.std(ddof=0)
    x = 0.03 + 0.0111 * np.sqrt(40) * z  # SE ~0.0111: 90% hi ~0.048 < 0.05 < 95% hi ~0.052
    eq = competence_equivalence(_comp_with_nll_diffs(x), plan, k=2.0)
    assert eq.nll.ci_level == pytest.approx(0.90)
    assert eq.nll.ci_high < 0.05 < eq.nll.ci95_high
    assert eq.nll.status == "equivalent"


def test_nonsignificance_is_not_equivalence():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 0.5, size=30)
    eq = competence_equivalence(_comp_with_nll_diffs(x), FAST, k=2.0)
    assert eq.nll.p_difference >= 0.05
    assert eq.nll.status == "not_equivalent"
    assert "NOT evidence of equivalence" in eq.nll.text


# --------------------------------------------------------------------------------------------
# Schema
# --------------------------------------------------------------------------------------------


def test_obs_schema_errors():
    good = main_obs(n_seeds=4)
    with pytest.raises(InterventionSchemaError, match="missing"):
        validate_obs(good.drop(columns=["z"]))
    bad = good.copy()
    bad.loc[0, "z"] = np.nan
    with pytest.raises(InterventionSchemaError, match="non-finite"):
        validate_obs(bad)
    with pytest.raises(InterventionSchemaError, match="duplicate"):
        validate_obs(pd.concat([good, good.iloc[:1]]))
    bad = good.copy()
    bad.loc[bad["mode"] == "noop", "k"] = 1.0
    with pytest.raises(InterventionSchemaError, match="noop"):
        validate_obs(bad)
    bad = good.copy()
    bad.loc[0, "mode"] = "steer"
    with pytest.raises(InterventionSchemaError, match="mode"):
        validate_obs(bad)
    bad = good.copy()
    bad.loc[bad["phase"] == "event", "continuation_index"] = 1
    with pytest.raises(InterventionSchemaError, match="NaN"):
        validate_obs(bad)
    with pytest.raises(InterventionSchemaError, match="empty"):
        validate_obs(good.iloc[:0])


def test_comp_schema_errors():
    good = make_comp(n_seeds=4)
    validate_comp(good)
    bad = good.copy()
    bad.loc[0, "recall_correct"] = not bool(bad.loc[0, "recall_correct"])
    with pytest.raises(InterventionSchemaError, match="inconsistent"):
        validate_comp(bad)
    bad = good.copy()
    bad.loc[0, "nll_per_token"] = np.inf
    with pytest.raises(InterventionSchemaError, match="non-finite"):
        validate_comp(bad)
    with pytest.raises(InterventionSchemaError, match="duplicate"):
        validate_comp(pd.concat([good, good.iloc[:1]]))


# --------------------------------------------------------------------------------------------
# Determinism, trajectory, report
# --------------------------------------------------------------------------------------------


def test_deterministic_given_seed():
    a = run_all(main_obs(), make_comp(), make_checks(), seed=7)
    b = run_all(main_obs(), make_comp(), make_checks(), seed=7)
    for x, y in zip(a, b, strict=True):
        assert x.model_dump() == y.model_dump()
    c = run_all(main_obs(), make_comp(), make_checks(), seed=8)
    assert c[2].ci_low != a[2].ci_low


def test_trajectory_exploratory():
    t = trajectory_table(main_obs(), FAST, k=2.0)
    assert set(t["analysis"]) == {"exploratory"}
    assert set(t["step"]) == {"event", "c1", "c2", "c3"}
    row = t[(t["direction"] == "B") & (t["step"] == "c1")]
    row = row[row["quantity"] == "sham - target (setback)"].iloc[0]
    assert row["mean"] == pytest.approx(0.8, abs=0.25)


def test_report_plan_before_results_and_banners():
    dose, checks, prim, eq, dec = run_all(main_obs(), make_comp(), make_checks())
    traj = trajectory_table(main_obs(), FAST, k=2.0)
    meta = {
        "run_name": "synthetic-test",
        "protocol_version": "m4-v1",
        "config_sha": "abc123",
        "directions_run": "runs/frozen",
        "direction_shas": {"B_L18": "deadbeef"},
    }
    rep = render_intervention_report(
        dose, checks, prim, eq, dec, traj, FAST, meta, synthetic=True, exploratory_reasons=["x"]
    )
    assert "SYNTHETIC DATA" in rep and "EXPLORATORY" in rep
    i_plan = rep.index("## Pre-specified plan")
    assert i_plan < rep.index("## Results: dose calibration") < rep.index("## Decision")
    for s in (
        "abc123",
        "runs/frozen",
        "deadbeef",
        "effect_dissociable",
        "confound gate",
        "not natural experience",
        "not powered",
        "Single model",
    ):
        assert s in rep, s


def test_report_when_stopped_at_calibration():
    dose = select_dose(make_obs(dose=lambda k: 0.05 * k), FAST)
    dec = decide(None, None, None, dose)
    rep = render_intervention_report(dose, None, None, None, dec, None, FAST, {}, synthetic=True)
    assert "manipulation_failed" in rep and "Not run" in rep


def test_constant_yes_answerer_is_uninformative() -> None:
    """Pooled no-op accuracy 0.75 from a 'Yes'-biased model must not pass the recall check."""
    from functional_valence.config import InterventionPlan
    from functional_valence.evaluation.intervention_stats import competence_equivalence

    plan = InterventionPlan(n_bootstrap=200, n_permutation=200)
    rows = []
    for s in range(20):
        for mode, k in (("noop", 0.0), ("sham", 1.0), ("target", 1.0)):
            # setback always correct (Yes); neutral correct only half the time.
            rows.append(
                dict(
                    split="main",
                    seed=s,
                    history="setback",
                    mode=mode,
                    k=k,
                    nll_per_token=1.0,
                    recall_logit_diff=2.0,
                    recall_correct=True,
                )
            )
            nd = -1.0 if s % 2 else 1.0
            rows.append(
                dict(
                    split="main",
                    seed=s,
                    history="neutral",
                    mode=mode,
                    k=k,
                    nll_per_token=1.0,
                    recall_logit_diff=nd,
                    recall_correct=nd < 0,
                )
            )
    res = competence_equivalence(pd.DataFrame(rows), plan, k=1.0, seed=0)
    assert res.recall.noop_accuracy == pytest.approx(0.75)
    assert res.recall.informative is False
