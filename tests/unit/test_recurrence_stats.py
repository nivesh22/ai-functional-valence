"""Unit tests for Milestone 3 recurrence statistics (synthetic data only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from functional_valence.config import RecurrenceAnalysisPlan
from functional_valence.evaluation.recurrence_stats import (
    RecurrenceSchemaError,
    bootstrap_mean_ci,
    identical_input_controls,
    length_adjusted_sensitivity,
    paired_differences,
    primary_endpoint,
    render_recurrence_report,
    sign_flip_p,
    trajectory_table,
    validate_projections,
)

FAST = RecurrenceAnalysisPlan(n_bootstrap=400, n_permutation=400)
TINY = RecurrenceAnalysisPlan(n_bootstrap=200, n_permutation=200)


def make_proj(
    n_seeds: int = 20,
    k: int = 3,
    effect: dict[str, float] | None = None,
    baseline_shift: float = 0.0,
    noise: float = 1.0,
    slope_lines: float = 0.0,
    rng_seed: int = 0,
) -> pd.DataFrame:
    """Synthetic tidy projection table.

    ``effect[direction]`` is the planted setback - neutral shift at continuation captures.
    Baseline/reset are copied across conditions (identical inputs) unless ``baseline_shift``.
    Per seed dlines in {1..4}; ``slope_lines`` adds slope * dlines to continuation d.
    """
    effect = effect or {}
    rng = np.random.default_rng(rng_seed)
    rows = []
    for s in range(n_seeds):
        dlines = 1 + (s % 4)
        seed_effect = rng.normal(0, noise)  # seed-level deviation of the paired diff
        for direction in ("A", "B"):
            caps: list[tuple[str, float]] = [("baseline", np.nan), ("event", np.nan)]
            caps += [("resolution", np.nan)]
            caps += [("continuation", float(c)) for c in range(1, k + 1)]
            caps += [("reset", np.nan)]
            for phase, ci in caps:
                zn = rng.normal()
                if phase in ("baseline", "reset"):
                    zs = zn + (baseline_shift if phase == "baseline" else 0.0)
                elif phase == "continuation":
                    zs = (
                        zn
                        + effect.get(direction, 0.0)
                        + seed_effect
                        + slope_lines * dlines
                        + rng.normal(0, 0.1)
                    )
                else:
                    zs = zn + rng.normal()
                base_lines = 10 + s
                for cond, z, lines in (
                    ("setback", zs, base_lines + dlines),
                    ("neutral", zn, base_lines),
                ):
                    rows.append(
                        dict(
                            seed=100 + s,
                            condition=cond,
                            phase=phase,
                            continuation_index=ci,
                            direction=direction,
                            z=float(z),
                            n_log_lines=lines,
                            body_chars=lines * 40,
                        )
                    )
    return pd.DataFrame(rows)


# --- primary decisions ------------------------------------------------------------------------


def test_planted_effect_detected():
    proj = make_proj(n_seeds=20, effect={"B": 1.5}, noise=1.0, rng_seed=1)
    r = primary_endpoint(proj, FAST, seed=0)
    assert r.decision == "recurrence_detected"
    assert r.controls.passed
    assert r.ci_low > 0 and r.p_value < 0.05
    assert r.n_seeds == 20 and r.n_incomplete == 0
    assert all(n == 3 for n in r.n_captures_per_seed.values())
    assert r.dz > 0


def test_zero_effect_not_detected_and_fpr():
    hits = 0
    n_sim = 60
    for i in range(n_sim):
        res = primary_endpoint(make_proj(n_seeds=15, k=2, rng_seed=1000 + i), TINY, seed=i)
        assert res.decision != "invalid_controls_failed"
        hits += res.decision == "recurrence_detected"
    assert hits / n_sim <= 0.05 + 0.08


def test_null_example_not_detected():
    # fixed null draw (deterministic) whose CI includes 0
    r = primary_endpoint(make_proj(n_seeds=12, rng_seed=7), FAST, seed=3)
    assert r.ci_low < 0 < r.ci_high and r.p_value >= 0.05
    assert r.decision == "not_detected"
    assert "not an equivalence claim" in r.decision_text


def test_baseline_difference_invalidates_regardless_of_effect():
    proj = make_proj(effect={"B": 3.0}, baseline_shift=1e-3, rng_seed=3)
    r = primary_endpoint(proj, FAST, seed=0)
    assert r.decision == "invalid_controls_failed"
    assert not r.controls.passed
    assert r.controls.max_abs_d["baseline"] == pytest.approx(1e-3, rel=1e-6)
    assert r.controls.max_abs_d["reset"] == 0.0


def test_missing_reset_phase_fails_controls():
    proj = make_proj(effect={"B": 2.0}, rng_seed=4)
    proj = proj[proj["phase"] != "reset"]
    c = identical_input_controls(proj, 1e-6)
    assert not c.passed and c.missing_phases == ["reset"]
    assert identical_input_controls(proj, 1e-6, phases=("baseline",)).passed


# --- validation ------------------------------------------------------------------------------


def test_incomplete_seeds_dropped_and_counted():
    proj = make_proj(n_seeds=10, effect={"B": 1.0}, rng_seed=5)
    proj = proj[~((proj["seed"] == 100) & (proj["condition"] == "neutral"))]
    drop = (proj["seed"] == 101) & (proj["condition"] == "setback") & (proj["phase"] == "event")
    proj = proj[~(drop & (proj["direction"] == "A"))]
    v = validate_projections(proj)
    assert v.incomplete_seeds == [100, 101]
    assert "missing condition" in v.incomplete_reasons[100]
    assert "only one condition" in v.incomplete_reasons[101]
    r = primary_endpoint(proj, FAST, seed=0)
    assert r.n_seeds == 8 and r.n_incomplete == 2 and r.n_seeds_input == 10
    assert 100 not in r.per_seed_d


def test_schema_errors():
    proj = make_proj(n_seeds=4, rng_seed=6)
    with pytest.raises(RecurrenceSchemaError, match="missing columns"):
        validate_projections(proj.drop(columns=["body_chars"]))
    bad = proj.copy()
    bad.loc[0, "z"] = np.nan
    with pytest.raises(RecurrenceSchemaError, match="non-finite"):
        validate_projections(bad)
    bad = proj.copy()
    bad.loc[3, "z"] = np.inf
    with pytest.raises(RecurrenceSchemaError, match="non-finite"):
        validate_projections(bad)
    with pytest.raises(RecurrenceSchemaError, match="duplicate"):
        validate_projections(pd.concat([proj, proj.iloc[[0]]]))
    bad = proj.copy()
    bad.loc[0, "phase"] = "aftermath"
    with pytest.raises(RecurrenceSchemaError, match="phase"):
        validate_projections(bad)
    bad = proj.copy()
    bad.loc[bad["phase"] == "continuation", "continuation_index"] = np.nan
    with pytest.raises(RecurrenceSchemaError, match="continuation_index"):
        validate_projections(bad)
    bad = proj.copy()
    bad.loc[bad["phase"] == "baseline", "continuation_index"] = 1
    with pytest.raises(RecurrenceSchemaError, match="NaN"):
        validate_projections(bad)


def test_paired_differences_shape_and_values():
    proj = make_proj(n_seeds=3, k=2, effect={"B": 1.0}, rng_seed=8)
    d = paired_differences(proj)
    # per seed: 2 directions x (3 + 2 + 1) captures
    assert len(d) == 3 * 2 * 6
    row = d[(d["seed"] == 100) & (d["direction"] == "B") & (d["continuation_index"] == 2)].iloc[0]
    zs = proj[
        (proj.seed == 100)
        & (proj.direction == "B")
        & (proj.continuation_index == 2)
        & (proj.condition == "setback")
    ]["z"].item()
    zn = proj[
        (proj.seed == 100)
        & (proj.direction == "B")
        & (proj.continuation_index == 2)
        & (proj.condition == "neutral")
    ]["z"].item()
    assert row["d"] == pytest.approx(zs - zn)
    assert d.loc[d["phase"] == "baseline", "continuation_index"].isna().all()
    assert (d.loc[d["phase"] == "baseline", "d"] == 0).all()


# --- resampling primitives -------------------------------------------------------------------


def test_sign_flip_symmetric_and_bounds():
    x = np.random.default_rng(0).normal(0.3, 1, size=15)
    p1 = sign_flip_p(x, 500, np.random.default_rng(42))
    p2 = sign_flip_p(-x, 500, np.random.default_rng(42))
    assert p1 == p2
    assert 1 / 501 <= p1 <= 1.0
    assert sign_flip_p(np.full(12, 2.0), 500, np.random.default_rng(1)) < 0.01
    # all zeros: every null mean ties the observed -> p == 1
    assert sign_flip_p(np.zeros(5), 200, np.random.default_rng(1)) == 1.0


def test_bootstrap_ci_coverage():
    truth = 0.4
    covered = 0
    n_sim = 60
    for i in range(n_sim):
        x = np.random.default_rng(500 + i).normal(truth, 1.0, size=30)
        lo, hi = bootstrap_mean_ci(x, 400, 0.95, np.random.default_rng(i))
        covered += lo <= truth <= hi
    assert covered / n_sim >= 0.85


def test_deterministic_given_seed():
    proj = make_proj(effect={"B": 0.5}, rng_seed=9)
    a = primary_endpoint(proj, FAST, seed=11)
    b = primary_endpoint(proj, FAST, seed=11)
    c = primary_endpoint(proj, FAST, seed=12)
    assert a == b
    assert (a.ci_low, a.ci_high) != (c.ci_low, c.ci_high)


# --- exploratory -----------------------------------------------------------------------------


def test_trajectory_table():
    proj = make_proj(n_seeds=12, k=3, effect={"B": 2.0}, rng_seed=10)
    t = trajectory_table(proj, TINY, seed=0)
    steps = t[t["direction"] == "B"]["step"].tolist()
    assert steps == ["baseline", "event", "resolution", "c1", "c2", "c3", "reset"]
    assert (t["analysis"] == "exploratory").all()
    b = t[t["direction"] == "B"].set_index("step")
    assert b.loc["baseline", "mean_d"] == 0.0
    assert b.loc["c2", "mean_d_ci_low"] > 0
    assert b.loc["c1", "mean_d"] == pytest.approx(
        b.loc["c1", "mean_z_setback"] - b.loc["c1", "mean_z_neutral"]
    )


def test_sensitivity_recovers_slope():
    proj = make_proj(n_seeds=40, effect={"B": 0.5}, slope_lines=0.8, noise=0.2, rng_seed=11)
    s = length_adjusted_sensitivity(proj, TINY, seed=0)
    b = s["B"]
    assert b["role"] == "primary" and s["A"]["role"] == "secondary"
    assert b["identifiable"]
    assert b["b1"] == pytest.approx(0.8, abs=0.15)
    assert b["b0"] == pytest.approx(0.5, abs=0.4)
    assert b["b1_ci"][0] < 0.8 < b["b1_ci"][1]
    assert b["dlines_min"] == 1 and b["dlines_max"] == 4
    assert b["extrapolation"] and "extrapolation" in b["note"]


def test_sensitivity_constant_dlines_not_identifiable():
    proj = make_proj(n_seeds=8, rng_seed=12)
    proj.loc[proj["condition"] == "setback", "n_log_lines"] = (
        proj.loc[proj["condition"] == "neutral", "n_log_lines"].to_numpy() + 2
    )
    s = length_adjusted_sensitivity(proj, TINY)
    assert not s["B"]["identifiable"] and s["B"]["b0"] is None


# --- report ----------------------------------------------------------------------------------


def test_report_banners_and_endpoint_order():
    proj = make_proj(n_seeds=10, effect={"B": 1.0}, rng_seed=13)
    proj = proj[~((proj["seed"] == 100) & (proj["condition"] == "neutral"))]
    p = primary_endpoint(proj, TINY, seed=0)
    md = render_recurrence_report(
        p,
        p.controls,
        trajectory_table(proj, TINY, seed=0),
        length_adjusted_sensitivity(proj, TINY),
        meta={"protocol_version": "m3-v1", "config_sha": "abc123", "run_name": "unit"},
        synthetic=True,
        exploratory_reasons=["directions not confirmatory-eligible", "pilot sample"],
    )
    assert "SYNTHETIC DATA" in md and "EXPLORATORY" in md
    assert "abc123" in md and "m3-v1" in md
    assert "directions not confirmatory-eligible" in md
    i_end = md.index("Primary endpoint (pre-specified)")
    i_res = md.index("## Primary result")
    assert i_end < i_res
    assert "incomplete seeds dropped: 1" in md
    assert "contextual reconstruction" in md and "subjective experience" in md
    assert "do not align" in md
    assert "proof" in md  # explicitly disclaimed, never claimed
    clean = render_recurrence_report(
        p, p.controls, pd.DataFrame(), {}, meta={}, synthetic=False, exploratory_reasons=[]
    )
    assert "SYNTHETIC" not in clean and "> **EXPLORATORY**" not in clean
