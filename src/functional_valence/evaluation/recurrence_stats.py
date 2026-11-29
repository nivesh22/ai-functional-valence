"""Milestone 3 recurrence statistics (R07, R11): paired setback-vs-neutral readout differences.

Input is a tidy table of standardized projections (no model here), one row per
``(seed, condition, phase, continuation_index, direction)``:

=====================  ==================================================================
column                 meaning
=====================  ==================================================================
seed                   game seed (the unit of analysis; played once per condition)
condition              ``setback`` | ``neutral``
phase                  ``baseline`` | ``event`` | ``resolution`` | ``continuation`` | ``reset``
continuation_index     1..K for ``continuation``; NaN otherwise
direction              ``A`` (emotion) | ``B`` (game outcome)
z                      standardized projection (discovery baseline mean/SD)
n_log_lines            covariate: number of game-log lines in the rendered prompt body
body_chars             covariate: characters in the rendered prompt body
=====================  ==================================================================

The pre-specified analysis is :class:`functional_valence.config.RecurrenceAnalysisPlan`:
per-seed paired difference ``d = z_setback - z_neutral`` on ``plan.primary_direction``,
averaged over all continuation captures; estimate = mean over seeds; seed-bootstrap
percentile CI; two-sided sign-flip permutation p. Everything else in this module
(other direction, per-phase trajectory, length-adjusted regression) is exploratory and is
labeled as such.

Conventions (as in :mod:`functional_valence.probing.metrics`): every random procedure builds
its own ``np.random.Generator`` from :func:`functional_valence.seeding.derive_seed`, so all
results are deterministic given ``seed`` and inputs. Resampling units are seeds, never
individual captures (captures within a seed are not independent).

A "recurrence_detected" decision means only that the pre-specified readout difference
cleared the pre-specified rule. It is not proof of recurrence of any internal state, and
certainly not of affect or experience.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from functional_valence.config import RecurrenceAnalysisPlan
from functional_valence.seeding import derive_seed

CONDITIONS: tuple[str, str] = ("setback", "neutral")
PHASES: tuple[str, ...] = ("baseline", "event", "resolution", "continuation", "reset")
DIRECTIONS: tuple[str, str] = ("A", "B")
CONTROL_PHASES: tuple[str, str] = ("baseline", "reset")
REQUIRED_COLUMNS: tuple[str, ...] = (
    "seed",
    "condition",
    "phase",
    "continuation_index",
    "direction",
    "z",
    "n_log_lines",
    "body_chars",
)
KEY = ["seed", "condition", "phase", "continuation_index", "direction"]
PAIR_KEY = ["seed", "phase", "continuation_index", "direction"]

Decision = Literal["recurrence_detected", "not_detected", "invalid_controls_failed"]

DECISION_TEXT: dict[str, str] = {
    "recurrence_detected": (
        "Under the pre-specified rule the setback-minus-neutral readout difference at the "
        "neutral continuations is distinguishable from zero (CI excludes 0 and p < alpha), "
        "and identical-input controls pass. This is evidence of a recurring readout "
        "difference, not proof of a recurring state."
    ),
    "not_detected": (
        "Identical-input controls pass, but the pre-specified readout difference is not "
        "distinguishable from zero under the pre-specified rule (CI includes 0 or "
        "p >= alpha). Absence of detection is not evidence of absence; it is not an "
        "equivalence claim."
    ),
    "invalid_controls_failed": (
        "Identical-input controls failed (baseline and/or reset inputs, which are identical "
        "across conditions, produced different projections or are missing). The measurement "
        "is invalid; the effect estimate must not be interpreted, whatever its size."
    ),
}

_TIE_RTOL = 1e-10  # relative tolerance for |null| >= |obs| (float summation-order ties)


class RecurrenceSchemaError(ValueError):
    """The projection table does not satisfy the expected schema."""


# --------------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------------


class ValidatedTable(BaseModel):
    """Projection table restricted to complete seeds, plus what was dropped and why."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    table: Any  # pd.DataFrame (complete seeds only)
    n_seeds_input: int
    complete_seeds: list[int]
    incomplete_seeds: list[int]
    incomplete_reasons: dict[int, str]

    @property
    def n_incomplete(self) -> int:
        return len(self.incomplete_seeds)


def _rng(seed: int, *names: str | int) -> np.random.Generator:
    return np.random.default_rng(derive_seed(int(seed), "evaluation.recurrence_stats", *names))


def validate_projections(proj: pd.DataFrame) -> ValidatedTable:
    """Validate ``proj`` and drop incomplete seeds.

    Raises :class:`RecurrenceSchemaError` for missing columns, unknown categories, non-finite
    ``z`` or covariates, a bad ``continuation_index`` (must be an integer >= 1 exactly on
    ``continuation`` rows, NaN elsewhere) and duplicate keys.

    A seed is *incomplete* (dropped, counted, reported) if either condition is absent or the
    two conditions do not cover the same set of ``(phase, continuation_index, direction)``
    captures, since a paired difference is then undefined for part of the seed.
    """
    if not isinstance(proj, pd.DataFrame):
        raise RecurrenceSchemaError(f"proj must be a pandas DataFrame, got {type(proj)}")
    missing = [c for c in REQUIRED_COLUMNS if c not in proj.columns]
    if missing:
        raise RecurrenceSchemaError(f"projection table is missing columns: {missing}")
    if proj.empty:
        raise RecurrenceSchemaError("projection table is empty")
    df = proj.loc[:, list(REQUIRED_COLUMNS)].copy()

    for col, allowed in (("condition", CONDITIONS), ("phase", PHASES), ("direction", DIRECTIONS)):
        df[col] = df[col].astype(object)
        bad = sorted({str(v) for v in df[col].unique()} - set(allowed))
        if bad or df[col].isna().any():
            raise RecurrenceSchemaError(f"{col} has invalid values {bad}; allowed {allowed}")
        df[col] = df[col].astype(str)

    seed_num = pd.to_numeric(df["seed"], errors="coerce")
    if seed_num.isna().any() or not np.all(np.mod(seed_num.to_numpy(np.float64), 1) == 0):
        raise RecurrenceSchemaError("seed must be integer-valued and non-missing")
    df["seed"] = seed_num.astype(np.int64)

    for col in ("z", "n_log_lines", "body_chars"):
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy(np.float64)
        if not np.all(np.isfinite(vals)):
            raise RecurrenceSchemaError(f"{col} contains non-finite or non-numeric values")
        df[col] = vals

    ci = pd.to_numeric(df["continuation_index"], errors="coerce").to_numpy(np.float64)
    is_cont = (df["phase"] == "continuation").to_numpy()
    cont_ci = ci[is_cont]
    if np.any(~np.isfinite(cont_ci)) or np.any(cont_ci < 1) or np.any(np.mod(cont_ci, 1) != 0):
        raise RecurrenceSchemaError("continuation rows need an integer continuation_index >= 1")
    if np.any(np.isfinite(ci[~is_cont])):
        raise RecurrenceSchemaError("continuation_index must be NaN for non-continuation phases")
    df["continuation_index"] = ci  # float with NaN; NaN keys handled below

    keyed = df.assign(continuation_index=df["continuation_index"].fillna(-1))
    dup = keyed.duplicated(subset=KEY, keep=False)
    if dup.any():
        example = keyed.loc[dup, KEY].head(3).to_dict("records")
        raise RecurrenceSchemaError(f"duplicate rows for key {KEY}: e.g. {example}")

    seeds = sorted(int(s) for s in df["seed"].unique())
    complete: list[int] = []
    reasons: dict[int, str] = {}
    for s, g in keyed.groupby("seed", sort=True):
        s = int(s)
        caps = {
            c: set(map(tuple, g.loc[g["condition"] == c, PAIR_KEY[1:]].to_numpy().tolist()))
            for c in CONDITIONS
        }
        absent = [c for c in CONDITIONS if not caps[c]]
        if absent:
            reasons[s] = f"missing condition(s): {absent}"
        elif caps["setback"] != caps["neutral"]:
            n_diff = len(caps["setback"] ^ caps["neutral"])
            reasons[s] = f"{n_diff} capture(s) present in only one condition"
        else:
            complete.append(s)
    table = df[df["seed"].isin(complete)].reset_index(drop=True)
    return ValidatedTable(
        table=table,
        n_seeds_input=len(seeds),
        complete_seeds=complete,
        incomplete_seeds=sorted(reasons),
        incomplete_reasons=reasons,
    )


def _as_validated(proj: pd.DataFrame | ValidatedTable) -> ValidatedTable:
    return proj if isinstance(proj, ValidatedTable) else validate_projections(proj)


# --------------------------------------------------------------------------------------------
# Paired differences
# --------------------------------------------------------------------------------------------


def paired_differences(proj: pd.DataFrame | ValidatedTable) -> pd.DataFrame:
    """Per seed x direction x phase x continuation_index: ``d = z_setback - z_neutral``.

    Only complete seeds are included (see :func:`validate_projections`). Also returns the
    covariate differences ``d_lines`` and ``d_chars`` (setback - neutral).
    """
    v = _as_validated(proj)
    t = v.table.assign(continuation_index=v.table["continuation_index"].fillna(-1))
    cols = ["z", "n_log_lines", "body_chars"]
    sb = t[t["condition"] == "setback"].set_index(PAIR_KEY)[cols].add_suffix("_setback")
    nt = t[t["condition"] == "neutral"].set_index(PAIR_KEY)[cols].add_suffix("_neutral")
    m = sb.join(nt, how="inner").reset_index()
    m["d"] = m["z_setback"] - m["z_neutral"]
    m["d_lines"] = m["n_log_lines_setback"] - m["n_log_lines_neutral"]
    m["d_chars"] = m["body_chars_setback"] - m["body_chars_neutral"]
    m["continuation_index"] = m["continuation_index"].where(m["continuation_index"] >= 1)
    m["phase"] = pd.Categorical(m["phase"], categories=list(PHASES), ordered=True)
    m = m.sort_values(["seed", "direction", "phase", "continuation_index"]).reset_index(drop=True)
    m["phase"] = m["phase"].astype(str)
    return m


# --------------------------------------------------------------------------------------------
# Resampling primitives (seed is the unit)
# --------------------------------------------------------------------------------------------


def _percentile_ci(boot: np.ndarray, ci_level: float) -> tuple[float, float]:
    if boot.size == 0:
        return float("nan"), float("nan")
    a = (1.0 - ci_level) / 2.0
    lo, hi = np.quantile(boot, [a, 1.0 - a])
    return float(lo), float(hi)


def bootstrap_mean_ci(
    values: np.ndarray, n_boot: int, ci_level: float, rng: np.random.Generator
) -> tuple[float, float]:
    """Percentile CI of the mean, resampling the (per-seed) values with replacement."""
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0:
        return float("nan"), float("nan")
    picks = rng.integers(0, x.size, size=(n_boot, x.size))
    return _percentile_ci(x[picks].mean(axis=1), ci_level)


def sign_flip_p(values: np.ndarray, n_perm: int, rng: np.random.Generator) -> float:
    """Two-sided sign-flip permutation p for mean(values) == 0.

    ``p = (1 + #(|null mean| >= |observed mean|)) / (1 + n_perm)``, with random +-1 flips
    per seed (valid under the null that each paired difference is symmetric about 0).
    Never 0. Monte Carlo even when 2**n < n_perm (then p is a slightly noisy estimate of the
    exact enumeration p, whose minimum is 2 / 2**n).
    """
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0:
        return float("nan")
    obs = abs(float(x.mean()))
    signs = rng.integers(0, 2, size=(n_perm, x.size), dtype=np.int8) * 2 - 1
    null = np.abs((signs * x).mean(axis=1))
    thr = obs - _TIE_RTOL * max(obs, float(np.abs(x).max()))
    return float((1 + int(np.sum(null >= thr))) / (1 + n_perm))


def _sd(x: np.ndarray) -> float:
    return float(np.std(x, ddof=1)) if x.size >= 2 else float("nan")


def _dz(x: np.ndarray) -> float:
    sd = _sd(x)
    if not np.isfinite(sd) or sd == 0.0:
        return float("nan")
    return float(np.mean(x) / sd)


# --------------------------------------------------------------------------------------------
# Identical-input controls
# --------------------------------------------------------------------------------------------


class ControlsResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tolerance: float
    max_abs_d: dict[str, float | None]  # per control phase; None = not measured
    n_pairs: dict[str, int]
    worst_seed: dict[str, int | None]
    missing_phases: list[str]
    passed: bool


def identical_input_controls(
    proj: pd.DataFrame | ValidatedTable,
    tol: float,
    phases: Sequence[str] = CONTROL_PHASES,
) -> ControlsResult:
    """Max |d| over seeds and directions for the identical-input phases must be <= ``tol``.

    A control phase with no rows counts as *failed* (missing), not as passed: the run cannot
    vouch for its measurement without it. Pass ``phases=("baseline",)`` only if the reset
    control was deliberately disabled in the config, and say so in the report.
    """
    if tol < 0:
        raise ValueError("tol must be >= 0")
    d = paired_differences(proj)
    max_abs: dict[str, float | None] = {}
    n_pairs: dict[str, int] = {}
    worst: dict[str, int | None] = {}
    missing: list[str] = []
    for ph in phases:
        sub = d[d["phase"] == ph]
        n_pairs[ph] = int(len(sub))
        if sub.empty:
            max_abs[ph], worst[ph] = None, None
            missing.append(ph)
            continue
        a = sub["d"].abs().to_numpy()
        i = int(np.argmax(a))
        max_abs[ph] = float(a[i])
        worst[ph] = int(sub["seed"].iloc[i])
    passed = not missing and all(v is not None and v <= tol for v in max_abs.values())
    return ControlsResult(
        tolerance=float(tol),
        max_abs_d=max_abs,
        n_pairs=n_pairs,
        worst_seed=worst,
        missing_phases=missing,
        passed=passed,
    )


# --------------------------------------------------------------------------------------------
# Primary endpoint
# --------------------------------------------------------------------------------------------


class PrimaryResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    endpoint: str
    direction: str
    n_seeds: int
    n_seeds_input: int
    n_incomplete: int
    incomplete_seeds: list[int]
    incomplete_reasons: dict[int, str]
    n_captures_per_seed: dict[int, int]
    per_seed_d: dict[int, float]
    estimate: float
    sd: float
    dz: float
    ci_low: float
    ci_high: float
    ci_level: float
    p_value: float
    alpha: float
    n_bootstrap: int
    n_permutation: int
    ci_excludes_zero: bool
    controls: ControlsResult
    decision: Decision
    decision_text: str
    seed: int


def primary_endpoint_text(plan: RecurrenceAnalysisPlan) -> str:
    """Human-readable statement of the pre-specified primary endpoint and decision rule."""
    return (
        f"Primary endpoint (pre-specified): for direction {plan.primary_direction}, the "
        "per-seed paired difference d = z_setback - z_neutral of the standardized projection, "
        "averaged over all neutral continuation captures; estimate = mean over complete "
        f"seeds; {plan.ci_level:.0%} seed-bootstrap percentile CI ({plan.n_bootstrap} "
        f"resamples); two-sided sign-flip permutation p ({plan.n_permutation} flips). "
        f"Decision rule: 'recurrence_detected' iff the CI excludes 0 AND p < {plan.alpha} AND "
        "the identical-input controls (baseline, reset) have max |d| <= "
        f"{plan.identical_input_tolerance:g}; 'invalid_controls_failed' if controls fail "
        "(regardless of effect); otherwise 'not_detected'."
    )


def _per_seed_continuation(d: pd.DataFrame, direction: str) -> pd.DataFrame:
    sub = d[(d["phase"] == "continuation") & (d["direction"] == direction)]
    return sub.groupby("seed", sort=True).agg(
        d=("d", "mean"), n=("d", "size"), d_lines=("d_lines", "mean"), d_chars=("d_chars", "mean")
    )


def primary_endpoint(
    proj: pd.DataFrame | ValidatedTable,
    plan: RecurrenceAnalysisPlan,
    seed: int,
    control_phases: Sequence[str] = CONTROL_PHASES,
) -> PrimaryResult:
    """Pre-specified primary analysis (see :func:`primary_endpoint_text`)."""
    v = _as_validated(proj)
    d = paired_differences(v)
    per = _per_seed_continuation(d, plan.primary_direction)
    if len(per) < 2:
        raise ValueError(
            f"need >= 2 complete seeds with continuation captures on direction "
            f"{plan.primary_direction}, got {len(per)}"
        )
    x = per["d"].to_numpy(np.float64)
    lo, hi = bootstrap_mean_ci(
        x, plan.n_bootstrap, plan.ci_level, _rng(seed, "primary", "bootstrap")
    )
    p = sign_flip_p(x, plan.n_permutation, _rng(seed, "primary", "signflip"))
    controls = identical_input_controls(v, plan.identical_input_tolerance, control_phases)
    excludes = bool(lo > 0.0 or hi < 0.0)
    decision: Decision
    if not controls.passed:
        decision = "invalid_controls_failed"
    elif excludes and p < plan.alpha:
        decision = "recurrence_detected"
    else:
        decision = "not_detected"
    return PrimaryResult(
        endpoint=primary_endpoint_text(plan),
        direction=plan.primary_direction,
        n_seeds=len(per),
        n_seeds_input=v.n_seeds_input,
        n_incomplete=v.n_incomplete,
        incomplete_seeds=v.incomplete_seeds,
        incomplete_reasons=v.incomplete_reasons,
        n_captures_per_seed={int(k): int(n) for k, n in per["n"].items()},
        per_seed_d={int(k): float(val) for k, val in per["d"].items()},
        estimate=float(x.mean()),
        sd=_sd(x),
        dz=_dz(x),
        ci_low=lo,
        ci_high=hi,
        ci_level=plan.ci_level,
        p_value=p,
        alpha=plan.alpha,
        n_bootstrap=plan.n_bootstrap,
        n_permutation=plan.n_permutation,
        ci_excludes_zero=excludes,
        controls=controls,
        decision=decision,
        decision_text=DECISION_TEXT[decision],
        seed=int(seed),
    )


# --------------------------------------------------------------------------------------------
# Exploratory: trajectory
# --------------------------------------------------------------------------------------------


def _step_label(phase: str, ci: float) -> str:
    return f"c{int(ci)}" if phase == "continuation" else phase


def trajectory_table(
    proj: pd.DataFrame | ValidatedTable, plan: RecurrenceAnalysisPlan, seed: int
) -> pd.DataFrame:
    """EXPLORATORY per direction x ordered step (baseline, event, resolution, c1..cK, reset).

    Mean z per condition and mean paired d, each with a seed-bootstrap percentile CI, plus a
    two-sided sign-flip p for d. No multiplicity correction; every row is labeled
    ``analysis='exploratory'`` (the primary endpoint is the continuation average, not any
    single step). Steps whose seed set is smaller than the full complete set report ``n``.
    """
    d = paired_differences(proj)
    rows: list[dict[str, Any]] = []
    order: list[tuple[str, float]] = [("baseline", -1.0), ("event", -1.0), ("resolution", -1.0)]
    cis = sorted(d.loc[d["phase"] == "continuation", "continuation_index"].dropna().unique())
    order += [("continuation", float(c)) for c in cis]
    order.append(("reset", -1.0))
    for direction in DIRECTIONS:
        dd = d[d["direction"] == direction]
        for k, (phase, ci) in enumerate(order):
            if phase == "continuation":
                sub = dd[(dd["phase"] == phase) & (dd["continuation_index"] == ci)]
            else:
                sub = dd[dd["phase"] == phase]
            if sub.empty:
                continue
            step = _step_label(phase, ci)
            row: dict[str, Any] = {
                "direction": direction,
                "step_order": k,
                "step": step,
                "phase": phase,
                "continuation_index": int(ci) if phase == "continuation" else None,
                "n": int(len(sub)),
            }
            for name, col in (("setback", "z_setback"), ("neutral", "z_neutral"), ("d", "d")):
                x = sub[col].to_numpy(np.float64)
                lo, hi = bootstrap_mean_ci(
                    x, plan.n_bootstrap, plan.ci_level, _rng(seed, "traj", direction, step, name)
                )
                key = "mean_d" if name == "d" else f"mean_z_{name}"
                row[key] = float(x.mean())
                row[f"{key}_ci_low"] = lo
                row[f"{key}_ci_high"] = hi
            xd = sub["d"].to_numpy(np.float64)
            row["p_signflip"] = sign_flip_p(
                xd, plan.n_permutation, _rng(seed, "traj", direction, step, "signflip")
            )
            row["dz"] = _dz(xd)
            row["analysis"] = "exploratory"
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# Exploratory: length-adjusted sensitivity
# --------------------------------------------------------------------------------------------


def _ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float] | None:
    if x.size < 3 or np.ptp(x) == 0.0:
        return None
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(coef[0]), float(coef[1])


def length_adjusted_sensitivity(
    proj: pd.DataFrame | ValidatedTable, plan: RecurrenceAnalysisPlan, seed: int = 0
) -> dict[str, Any]:
    """EXPLORATORY: per-seed continuation d regressed on the paired difference in log lines.

    For each direction (primary first): ``d_i = b0 + b1 * dlines_i`` by OLS (numpy lstsq)
    over complete seeds, with seed-bootstrap percentile CIs for b0 and b1 (resamples where
    dlines is constant are skipped and counted). ``b0`` is the model-implied difference at
    dlines = 0; it is an *extrapolation* when no seed has dlines == 0 (and beyond the data
    when 0 lies outside the observed range). If dlines does not vary, the length adjustment
    is not identifiable and b0/b1 are None.
    """
    d = paired_differences(proj)
    secondary = "A" if plan.primary_direction == "B" else "B"
    out: dict[str, Any] = {"analysis": "exploratory", "model": "d_i = b0 + b1 * dlines_i"}
    for role, direction in (("primary", plan.primary_direction), ("secondary", secondary)):
        per = _per_seed_continuation(d, direction)
        x = per["d_lines"].to_numpy(np.float64)
        y = per["d"].to_numpy(np.float64)
        res: dict[str, Any] = {
            "direction": direction,
            "role": role,
            "n_seeds": int(len(per)),
            "dlines_min": float(x.min()) if x.size else None,
            "dlines_max": float(x.max()) if x.size else None,
            "dlines_mean": float(x.mean()) if x.size else None,
            "dchars_min": float(per["d_chars"].min()) if x.size else None,
            "dchars_max": float(per["d_chars"].max()) if x.size else None,
            "unadjusted_mean_d": float(y.mean()) if y.size else None,
            "any_dlines_zero": bool(np.any(x == 0)) if x.size else False,
            "zero_in_range": bool(x.size and x.min() <= 0 <= x.max()),
        }
        fit = _ols(x, y)
        if fit is None:
            res.update(
                b0=None,
                b1=None,
                b0_ci=None,
                b1_ci=None,
                n_boot_skipped=None,
                identifiable=False,
                note=(
                    "dlines does not vary across seeds (or n < 3): the length adjustment is "
                    "not identifiable; length and condition are fully confounded here."
                ),
            )
        else:
            rng = _rng(seed, "sensitivity", direction)
            picks = rng.integers(0, x.size, size=(plan.n_bootstrap, x.size))
            b0s: list[float] = []
            b1s: list[float] = []
            skipped = 0
            for p in picks:
                f = _ols(x[p], y[p])
                if f is None:
                    skipped += 1
                    continue
                b0s.append(f[0])
                b1s.append(f[1])
            extrap = not res["any_dlines_zero"]
            note = "b0 is the model-implied difference at dlines = 0"
            if extrap and not res["zero_in_range"]:
                note += "; 0 lies OUTSIDE the observed dlines range: b0 is an extrapolation"
            elif extrap:
                note += "; no seed has dlines == 0: b0 is an interpolation between seeds"
            res.update(
                b0=fit[0],
                b1=fit[1],
                b0_ci=list(_percentile_ci(np.asarray(b0s), plan.ci_level)),
                b1_ci=list(_percentile_ci(np.asarray(b1s), plan.ci_level)),
                n_boot_skipped=skipped,
                identifiable=True,
                extrapolation=bool(extrap and not res["zero_in_range"]),
                note=note,
            )
        out[direction] = res
    return out


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------


def _f(x: Any, nd: int = 3) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float | np.floating):
        v = float(x)
        if not np.isfinite(v):
            return "n/a"
        return f"{v:.{nd}g}" if abs(v) < 1e-3 and v != 0 else f"{v:.{nd}f}"
    return str(x)


def _ci(lo: Any, hi: Any) -> str:
    return f"[{_f(lo)}, {_f(hi)}]"


LIMITATIONS: tuple[str, ...] = (
    "Full-context differences establish (at most) recurrence of a *readout* in the "
    "continuation prompts, not continuous affect or any persisting internal state: every "
    "capture re-reads the whole history.",
    "The histories differ between conditions (the setback history contains extra pickup and "
    "drop-out lines), so the lexical/semantic content of the history is a live alternative "
    "explanation (contextual reconstruction): the model may simply re-encode what the log "
    "says. The length-adjusted model is exploratory and cannot remove this confound.",
    "No claim about subjective experience, suffering or welfare is made or implied by any "
    "projection difference.",
    "Pilot sample sizes are not powered for confirmatory inference; intervals are wide and "
    "the decision is provisional.",
    "Directions are frozen from Milestone 2 (protocol v2), where H1 was not supported: A "
    "(emotion) and B (game outcome) do not align, so A and B are treated as separate "
    "readouts, not as two measures of one valence state.",
    "Trajectory and secondary-direction results are exploratory, uncorrected for "
    "multiplicity, and must not be cited as confirmatory.",
)


def render_recurrence_report(
    primary: PrimaryResult,
    controls: ControlsResult,
    trajectory: pd.DataFrame,
    sensitivity: dict[str, Any],
    meta: dict[str, Any],
    synthetic: bool,
    exploratory_reasons: list[str],
) -> str:
    """Markdown report. The pre-specified endpoint is stated before its result."""
    L: list[str] = []
    L.append(f"# Milestone 3 recurrence report: {meta.get('run_name', 'unnamed run')}")
    L.append("")
    L.append(f"- protocol: `{meta.get('protocol_version', 'unknown')}`")
    L.append(f"- config sha256: `{meta.get('config_sha', meta.get('config_hash', 'unknown'))}`")
    for k in ("directions_run", "directions_sha", "model", "created_at"):
        if k in meta:
            L.append(f"- {k}: `{meta[k]}`")
    L.append(f"- analysis seed: `{primary.seed}`")
    L.append("")
    if synthetic:
        L.append(
            "> **SYNTHETIC DATA** — produced by a mock/tiny adapter or simulated inputs. "
            "These numbers are NOT measurements of any model and must not be reported as such."
        )
        L.append("")
    if exploratory_reasons:
        L.append("> **EXPLORATORY** — this run cannot support confirmatory claims because:")
        for r in exploratory_reasons:
            L.append(f">  - {r}")
        L.append("")

    L.append("## Pre-specified primary endpoint")
    L.append("")
    L.append(primary.endpoint)
    L.append("")

    L.append("## Primary result")
    L.append("")
    L.append("| direction | n seeds | mean d | CI | sign-flip p | dz | sd | decision |")
    L.append("|---|---|---|---|---|---|---|---|")
    L.append(
        f"| {primary.direction} | {primary.n_seeds} | {_f(primary.estimate)} | "
        f"{primary.ci_level:.0%} {_ci(primary.ci_low, primary.ci_high)} | "
        f"{_f(primary.p_value)} | {_f(primary.dz)} | {_f(primary.sd)} | "
        f"`{primary.decision}` |"
    )
    L.append("")
    L.append(f"Interpretation: {primary.decision_text}")
    L.append("")

    L.append("## Identical-input controls")
    L.append("")
    L.append(f"Tolerance: max |d| <= {controls.tolerance:g}. Passed: **{controls.passed}**.")
    L.append("")
    L.append("| phase | pairs | max abs d | worst seed | within tolerance |")
    L.append("|---|---|---|---|---|")
    for ph, v in controls.max_abs_d.items():
        ok = "missing" if v is None else str(v <= controls.tolerance)
        L.append(
            f"| {ph} | {controls.n_pairs.get(ph, 0)} | {_f(v, 3)} | "
            f"{_f(controls.worst_seed.get(ph))} | {ok} |"
        )
    L.append("")

    L.append("## Trajectory (EXPLORATORY, no multiplicity correction)")
    L.append("")
    if trajectory is None or len(trajectory) == 0:
        L.append("No trajectory rows.")
    else:
        L.append(
            "| dir | step | n | mean z setback [CI] | mean z neutral [CI] | mean d [CI] | p | dz |"
        )
        L.append("|---|---|---|---|---|---|---|---|")
        for r in trajectory.to_dict("records"):
            L.append(
                f"| {r['direction']} | {r['step']} | {r['n']} | "
                f"{_f(r['mean_z_setback'])} {_ci(r['mean_z_setback_ci_low'], r['mean_z_setback_ci_high'])} | "  # noqa: E501
                f"{_f(r['mean_z_neutral'])} {_ci(r['mean_z_neutral_ci_low'], r['mean_z_neutral_ci_high'])} | "  # noqa: E501
                f"{_f(r['mean_d'])} {_ci(r['mean_d_ci_low'], r['mean_d_ci_high'])} | "
                f"{_f(r['p_signflip'])} | {_f(r['dz'])} |"
            )
    L.append("")

    L.append("## Length-adjusted sensitivity (EXPLORATORY)")
    L.append("")
    L.append(f"Model: `{sensitivity.get('model', 'd_i = b0 + b1 * dlines_i')}` over seeds.")
    L.append("")
    L.append("| dir | role | n | dlines range | unadjusted mean d | b0 [CI] | b1 [CI] | note |")
    L.append("|---|---|---|---|---|---|---|---|")
    for direction in DIRECTIONS:
        s = sensitivity.get(direction)
        if not s:
            continue
        b0 = f"{_f(s['b0'])} {_ci(*s['b0_ci'])}" if s.get("b0_ci") else "n/a"
        b1 = f"{_f(s['b1'])} {_ci(*s['b1_ci'])}" if s.get("b1_ci") else "n/a"
        L.append(
            f"| {direction} | {s['role']} | {s['n_seeds']} | "
            f"{_f(s['dlines_min'], 1)}..{_f(s['dlines_max'], 1)} | "
            f"{_f(s['unadjusted_mean_d'])} | {b0} | {b1} | {s.get('note', '')} |"
        )
    L.append("")

    L.append("## Exclusions and incomplete seeds")
    L.append("")
    L.append(f"- seeds in input: {primary.n_seeds_input}")
    L.append(f"- complete seeds analysed: {primary.n_seeds}")
    L.append(f"- incomplete seeds dropped: {primary.n_incomplete}")
    for s, why in sorted(primary.incomplete_reasons.items()):
        L.append(f"  - seed {s}: {why}")
    for k, v in (meta.get("exclusions") or {}).items():
        L.append(f"- {k}: {v}")
    L.append("")

    L.append("## Limitations")
    L.append("")
    for item in LIMITATIONS:
        L.append(f"- {item}")
    L.append("")
    return "\n".join(L)
