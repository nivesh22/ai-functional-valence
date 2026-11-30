"""Milestone 4 intervention statistics (R08, R11): target suppression vs sham vs no-op.

Pure numpy/pandas; no model here. The pre-specified plan is
:class:`functional_valence.config.InterventionPlan` (read its docstring for the exact
intervention, readout and endpoint definitions). This module implements, in order:

1. :func:`select_dose` (calibration seeds only): smallest k in ``plan.dose_grid`` whose
   event-phase target-vs-sham B reduction closes >= 100% of the no-op (setback - neutral) event
   gap; else the smallest closing >= ``plan.min_gap_closed`` ("partial"); else
   "manipulation_failed". If the no-op event gap itself is not distinguishable from zero (or is
   negative), status is "no_gap_to_close": the manipulation is not assessable.
2. :func:`manipulation_checks` (main seeds): no-op replay fidelity, sham specificity on B_l, and
   event-phase target reduction of the B readout vs sham.
3. :func:`primary_endpoint` (main seeds): per-seed mean over continuation captures of
   ``z_B(setback, sham, k) - z_B(setback, target, k)``; seed-bootstrap CI, two-sided sign-flip p,
   dz; plus the descriptive gap fraction ``mean(sham - target) / mean(sham - neutral_noop)``.
4. :func:`competence_equivalence`: equivalence (not non-significance!) of continuation NLL and
   factual recall between target and sham, via (1 - 2*alpha) CIs inside pre-declared margins.
5. :func:`decide`: one pre-specified decision category with a plain-language interpretation.
6. :func:`trajectory_table`: EXPLORATORY per-step means and contrasts.

Input tables
------------
``obs`` (one row per capture; key = all columns but ``z``):

=====================  ===================================================================
seed                   game seed (unit of analysis; every cell is played on the same seed)
history                ``setback`` | ``neutral``
mode                   ``target`` | ``sham`` | ``noop``
k                      dose in units of norm_l; exactly 0 for ``noop``, > 0 otherwise
phase                  ``event`` | ``continuation``
continuation_index     integer >= 1 on continuation rows, NaN on event rows
direction              ``A`` | ``B`` (B is primary; A is a secondary readout)
z                      standardized layer-18 projection (hooks OFF)
split                  optional; ``calibration`` | ``main`` (checked when present)
=====================  ===================================================================

``comp`` (one row per ``(seed, history, mode, k)``): ``nll_per_token`` (mean NLL of the
continuation tokens, nats), ``recall_logit_diff`` (logit Yes - logit No for the recall
question), ``recall_correct`` (bool; must equal ``diff > 0`` for setback and ``diff < 0`` for
neutral histories).

``checks_meta`` (one row per measurement): ``seed``, ``metric`` (``noop_rel_l2`` = relative L2
of the no-op replayed cache vs a plain full forward; ``sham_b_ratio`` = |Δ projection on B_l| /
(k * norm_l) under sham), ``layer`` (required for ``sham_b_ratio`` and must be one of
``plan.intervention_layers``; may be NaN for ``noop_rel_l2``), ``value`` (finite, >= 0).

Conventions as in :mod:`functional_valence.evaluation.recurrence_stats` (whose resampling
primitives are reused): the seed is the resampling unit; every random procedure uses its own
generator from :func:`functional_valence.seeding.derive_seed`; seeds lacking a cell needed by
an analysis are dropped from that analysis and reported, never imputed.

No result of this module is evidence about affect, experience or welfare. A "dissociable
effect" is a statement about a linear readout of residual activations under a researcher-side
edit at fixed token positions.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from functional_valence.config import InterventionPlan
from functional_valence.evaluation.recurrence_stats import (
    _ci,
    _dz,
    _f,
    _percentile_ci,
    _sd,
    bootstrap_mean_ci,
    sign_flip_p,
)
from functional_valence.seeding import derive_seed

HISTORIES: tuple[str, str] = ("setback", "neutral")
MODES: tuple[str, str, str] = ("target", "sham", "noop")
PHASES: tuple[str, str] = ("event", "continuation")
DIRECTIONS: tuple[str, str] = ("A", "B")
PRIMARY_DIRECTION = "B"
OBS_COLUMNS: tuple[str, ...] = (
    "seed",
    "history",
    "mode",
    "k",
    "phase",
    "continuation_index",
    "direction",
    "z",
)
OBS_KEY = ["seed", "history", "mode", "k", "phase", "continuation_index", "direction"]
COMP_COLUMNS: tuple[str, ...] = (
    "seed",
    "history",
    "mode",
    "k",
    "nll_per_token",
    "recall_logit_diff",
    "recall_correct",
)
COMP_KEY = ["seed", "history", "mode", "k"]
CHECK_COLUMNS: tuple[str, ...] = ("seed", "metric", "layer", "value")
CHECK_METRICS: tuple[str, str] = ("noop_rel_l2", "sham_b_ratio")
_K_ATOL = 1e-9

DoseStatus = Literal["full", "partial", "manipulation_failed", "no_gap_to_close"]
DecisionCategory = Literal[
    "manipulation_failed",
    "no_gap",
    "effect_dissociable",
    "effect_with_competence_cost",
    "unexpected_direction",
    "no_effect_detected",
]
EquivalenceStatus = Literal["equivalent", "not_equivalent", "uninformative", "not_assessable"]


class InterventionSchemaError(ValueError):
    """An input table does not satisfy the expected schema."""


def _rng(seed: int, *names: str | int) -> np.random.Generator:
    return np.random.default_rng(derive_seed(int(seed), "evaluation.intervention_stats", *names))


# --------------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------------


def _take(
    df: Any, name: str, cols: tuple[str, ...], optional: tuple[str, ...] = ()
) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise InterventionSchemaError(f"{name} must be a pandas DataFrame, got {type(df)}")
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise InterventionSchemaError(f"{name} is missing columns: {missing}")
    if df.empty:
        raise InterventionSchemaError(f"{name} is empty")
    keep = list(cols) + [c for c in optional if c in df.columns]
    return df.loc[:, keep].copy().reset_index(drop=True)


def _categorical(df: pd.DataFrame, col: str, allowed: tuple[str, ...], name: str) -> None:
    s = df[col].astype(object)
    bad = sorted({str(v) for v in s.dropna().unique()} - set(allowed))
    if bad or s.isna().any():
        raise InterventionSchemaError(f"{name}.{col} has invalid values {bad}; allowed {allowed}")
    df[col] = s.astype(str)


def _int_col(df: pd.DataFrame, col: str, name: str) -> None:
    v = pd.to_numeric(df[col], errors="coerce").to_numpy(np.float64)
    if not np.all(np.isfinite(v)) or np.any(np.mod(v, 1) != 0):
        raise InterventionSchemaError(f"{name}.{col} must be integer-valued and non-missing")
    df[col] = v.astype(np.int64)


def _finite_col(df: pd.DataFrame, col: str, name: str) -> None:
    v = pd.to_numeric(df[col], errors="coerce").to_numpy(np.float64)
    if not np.all(np.isfinite(v)):
        raise InterventionSchemaError(f"{name}.{col} contains non-finite or non-numeric values")
    df[col] = v


def _check_k(df: pd.DataFrame, name: str) -> None:
    _finite_col(df, "k", name)
    k = df["k"].to_numpy()
    noop = (df["mode"] == "noop").to_numpy()
    if np.any(k[noop] != 0.0):
        raise InterventionSchemaError(f"{name}: noop rows must have k == 0")
    if np.any(k[~noop] <= 0.0):
        raise InterventionSchemaError(f"{name}: target/sham rows must have k > 0")


def _raise_duplicates(df: pd.DataFrame, key: list[str], name: str) -> None:
    dup = df.duplicated(subset=key, keep=False)
    if dup.any():
        example = df.loc[dup, key].head(3).to_dict("records")
        raise InterventionSchemaError(f"{name}: duplicate rows for key {key}: e.g. {example}")


def validate_obs(obs: pd.DataFrame) -> pd.DataFrame:
    """Validate the projection table; return a cleaned copy (``ci`` = continuation_index or -1).

    Raises :class:`InterventionSchemaError` on missing columns, unknown categories, non-finite
    ``z``/``k``, k inconsistent with mode, bad ``continuation_index`` and duplicate keys.
    """
    df = _take(obs, "obs", OBS_COLUMNS, optional=("split",))
    _categorical(df, "history", HISTORIES, "obs")
    _categorical(df, "mode", MODES, "obs")
    _categorical(df, "phase", PHASES, "obs")
    _categorical(df, "direction", DIRECTIONS, "obs")
    if "split" in df.columns:
        _categorical(df, "split", ("calibration", "main"), "obs")
    _int_col(df, "seed", "obs")
    _check_k(df, "obs")
    _finite_col(df, "z", "obs")
    ci = pd.to_numeric(df["continuation_index"], errors="coerce").to_numpy(np.float64)
    is_cont = (df["phase"] == "continuation").to_numpy()
    cc = ci[is_cont]
    if np.any(~np.isfinite(cc)) or np.any(cc < 1) or np.any(np.mod(cc, 1) != 0):
        raise InterventionSchemaError("obs: continuation rows need integer continuation_index >= 1")
    if np.any(np.isfinite(ci[~is_cont])):
        raise InterventionSchemaError("obs: continuation_index must be NaN on event rows")
    df["continuation_index"] = ci
    df["ci"] = np.where(is_cont, ci, -1.0)
    _raise_duplicates(df, [c if c != "continuation_index" else "ci" for c in OBS_KEY], "obs")
    return df


def validate_comp(comp: pd.DataFrame) -> pd.DataFrame:
    """Validate the competence table (see module docstring); return a cleaned copy."""
    df = _take(comp, "comp", COMP_COLUMNS, optional=("split",))
    _categorical(df, "history", HISTORIES, "comp")
    _categorical(df, "mode", MODES, "comp")
    if "split" in df.columns:
        _categorical(df, "split", ("calibration", "main"), "comp")
    _int_col(df, "seed", "comp")
    _check_k(df, "comp")
    _finite_col(df, "nll_per_token", "comp")
    if np.any(df["nll_per_token"].to_numpy() < 0):
        raise InterventionSchemaError("comp.nll_per_token must be >= 0")
    _finite_col(df, "recall_logit_diff", "comp")
    rc = df["recall_correct"]
    if rc.dtype == bool:
        correct = rc.to_numpy(bool)
    else:
        v = pd.to_numeric(rc, errors="coerce").to_numpy(np.float64)
        if rc.dtype == object or not np.all(np.isin(v, (0.0, 1.0))):
            raise InterventionSchemaError("comp.recall_correct must be boolean (or 0/1)")
        correct = v.astype(bool)
    diff = df["recall_logit_diff"].to_numpy()
    expected = np.where(df["history"].to_numpy() == "setback", diff > 0, diff < 0)
    if np.any(correct != expected):
        raise InterventionSchemaError(
            "comp.recall_correct is inconsistent with recall_logit_diff "
            "(expected diff > 0 for setback, diff < 0 for neutral histories)"
        )
    df["recall_correct"] = correct
    _raise_duplicates(df, COMP_KEY, "comp")
    return df


def validate_checks_meta(checks_meta: pd.DataFrame, plan: InterventionPlan) -> pd.DataFrame:
    """Validate the manipulation-check measurement table; return a cleaned copy."""
    df = _take(checks_meta, "checks_meta", CHECK_COLUMNS)
    _categorical(df, "metric", CHECK_METRICS, "checks_meta")
    _int_col(df, "seed", "checks_meta")
    _finite_col(df, "value", "checks_meta")
    if np.any(df["value"].to_numpy() < 0):
        raise InterventionSchemaError("checks_meta.value must be >= 0")
    layer = pd.to_numeric(df["layer"], errors="coerce").to_numpy(np.float64)
    sham = (df["metric"] == "sham_b_ratio").to_numpy()
    lyr = layer[sham]
    if np.any(~np.isfinite(lyr)) or np.any(np.mod(lyr, 1) != 0):
        raise InterventionSchemaError("checks_meta: sham_b_ratio rows need an integer layer")
    allowed = set(plan.intervention_layers)
    if not set(lyr.astype(int).tolist()) <= allowed:
        raise InterventionSchemaError(
            "checks_meta: sham_b_ratio layers must be in plan.intervention_layers "
            f"{sorted(allowed)}"
        )
    df["layer"] = np.where(np.isfinite(layer), layer, -1.0)
    _raise_duplicates(df, ["seed", "metric", "layer"], "checks_meta")
    return df


def _require_split(df: pd.DataFrame, expected: str, confirmed: bool, what: str) -> None:
    if "split" in df.columns:
        vals = sorted(set(df["split"].unique()))
        if vals != [expected]:
            raise ValueError(f"{what} must use only split == {expected!r} rows; found {vals}")
    elif expected == "calibration" and not confirmed:
        raise ValueError(
            f"{what}: dose selection must use calibration seeds only; provide a 'split' column "
            "equal to 'calibration' or pass calibration_confirmed=True"
        )


# --------------------------------------------------------------------------------------------
# Cells and per-seed paired differences
# --------------------------------------------------------------------------------------------

Cell = tuple[str, str, float]  # (history, mode, k); k ignored for noop


def _label(cell: Cell) -> str:
    h, m, k = cell
    return f"{h}/{m}" if m == "noop" else f"{h}/{m}@k={k:g}"


def _cell(df: pd.DataFrame, cell: Cell, phase: str, direction: str) -> pd.DataFrame:
    h, m, k = cell
    mask = (
        (df["history"] == h)
        & (df["mode"] == m)
        & (df["phase"] == phase)
        & (df["direction"] == direction)
    )
    if m != "noop":
        mask &= np.isclose(df["k"].to_numpy(), k, rtol=0.0, atol=_K_ATOL)
    return df.loc[mask, ["seed", "ci", "z"]]


class Paired(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    per_seed: Any  # pd.Series: seed -> mean over captures of z(a) - z(b)
    n_captures: dict[int, int]
    dropped: dict[int, str]


def _paired(df: pd.DataFrame, a: Cell, b: Cell, phase: str, direction: str) -> Paired:
    """Per-seed mean over matched captures of ``z(a) - z(b)``; seeds with unmatched captures
    (present in only one cell) are dropped and reported."""
    A = _cell(df, a, phase, direction)
    B = _cell(df, b, phase, direction)
    m = A.merge(B, on=["seed", "ci"], how="outer", suffixes=("_a", "_b"), indicator=True)
    bad = m.loc[m["_merge"] != "both", "seed"]
    dropped = {
        int(s): f"{int(n)} {phase} capture(s) present in only one of {_label(a)} / {_label(b)}"
        for s, n in bad.value_counts().sort_index().items()
    }
    ok = m[(m["_merge"] == "both") & ~m["seed"].isin(list(dropped))]
    diff = (ok["z_a"] - ok["z_b"]).groupby(ok["seed"]).agg(["mean", "size"]).sort_index()
    return Paired(
        per_seed=diff["mean"].astype(np.float64),
        n_captures={int(s): int(n) for s, n in diff["size"].items()},
        dropped=dropped,
    )


def _align(
    x: pd.Series, y: pd.Series, dropped: dict[int, str], why: str
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    common = sorted(set(x.index) & set(y.index))
    for s in sorted(set(x.index) ^ set(y.index)):
        dropped.setdefault(int(s), why)
    return (
        x.loc[common].to_numpy(np.float64),
        y.loc[common].to_numpy(np.float64),
        [int(s) for s in common],
    )


def _ratio_boot_ci(
    num: np.ndarray, den: np.ndarray, n_boot: int, ci_level: float, rng: np.random.Generator
) -> tuple[float, float, int]:
    """Paired seed-bootstrap percentile CI of mean(num) / mean(den); resamples with a zero
    denominator mean are undefined, skipped and counted."""
    if num.size == 0:
        return float("nan"), float("nan"), 0
    picks = rng.integers(0, num.size, size=(n_boot, num.size))
    nm = num[picks].mean(axis=1)
    dm = den[picks].mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = nm / dm
    ok = np.isfinite(r) & (dm != 0.0)
    lo, hi = _percentile_ci(r[ok], ci_level)
    return lo, hi, int((~ok).sum())


def _ratio(num: np.ndarray, den: np.ndarray) -> float:
    d = float(den.mean()) if den.size else 0.0
    return float(num.mean() / d) if d != 0.0 else float("nan")


def _excludes_zero(lo: float, hi: float) -> bool:
    return bool(np.isfinite(lo) and np.isfinite(hi) and (lo > 0.0 or hi < 0.0))


def _main_ks(df: pd.DataFrame) -> list[float]:
    return sorted({float(v) for v in df.loc[df["mode"] != "noop", "k"].unique()})


def _resolve_k(df: pd.DataFrame, k: float | None, what: str) -> float:
    ks = _main_ks(df)
    if k is None:
        if len(ks) != 1:
            raise ValueError(f"{what}: pass k explicitly; data contains doses {ks}")
        return ks[0]
    if not any(abs(k - v) <= _K_ATOL for v in ks):
        raise ValueError(f"{what}: no target/sham rows at k={k:g} (data has {ks})")
    return float(k)


# --------------------------------------------------------------------------------------------
# Plan text
# --------------------------------------------------------------------------------------------


def plan_text(plan: InterventionPlan) -> list[str]:
    """The pre-specified plan as bullet strings (stated in reports before any result)."""
    eq = 1.0 - 2.0 * plan.alpha
    return [
        f"Intervention: at layers {list(plan.intervention_layers)} (post boundary), setback-"
        "clause token span only, subtract k * norm_l * unit(B_l) (target) or the same magnitude "
        f"along a fixed random unit vector orthogonal to B_l (sham, sham_seed={plan.sham_seed}); "
        "noop registers the same hooks at zero magnitude. Readout: frozen layer-18 standardized "
        "projections with hooks OFF.",
        f"Dose rule (calibration seeds only): for k in {sorted(plan.dose_grid)} ascending, gap "
        "closed = mean_seeds(z_B[setback,sham,k] - z_B[setback,target,k]) / "
        "mean_seeds(z_B[setback,noop] - z_B[neutral,noop]) at the event phase. Select the "
        f"smallest k with gap closed >= 1.0 ('full'); else the smallest with >= "
        f"{plan.min_gap_closed:g} ('partial'); else 'manipulation_failed'. If the no-op event "
        f"gap's {plan.ci_level:.0%} CI includes 0 (or lies below 0): 'no_gap_to_close'.",
        f"Manipulation checks (main seeds): max no-op replay rel-L2 <= "
        f"{plan.noop_rel_l2_tolerance:g}; max sham |Δproj on B_l| / (k*norm_l) <= "
        f"{plan.sham_b_change_tolerance:g} at every intervention layer; event-phase "
        "d = z_B(sham) - z_B(target) on setback histories has mean > 0 with CI excluding 0. "
        "A missing measurement counts as a failure.",
        "Primary endpoint: per-seed mean over continuation captures of z_B(sham) - z_B(target) "
        f"on setback histories at the selected k; {plan.ci_level:.0%} seed-bootstrap percentile "
        f"CI ({plan.n_bootstrap} resamples); two-sided sign-flip p ({plan.n_permutation} flips); "
        "dz. Descriptive: gap fraction = mean(sham - target) / mean(sham - neutral_noop) with "
        "a paired seed-bootstrap CI (histories differ between numerator and denominator cells).",
        f"Competence equivalence (target vs sham, setback histories): continuation NLL "
        f"difference's {eq:.0%} CI (= 1 - 2*alpha, TOST-equivalent) within "
        f"±{plan.nll_margin_nats_per_token:g} nats/token; recall accuracy difference's {eq:.0%} "
        f"CI within ±{plan.recall_accuracy_margin:g}, only if no-op recall accuracy (in EACH "
        f"history separately) >= {plan.min_noop_recall_accuracy:g}, "
        "else recall is 'uninformative'. "
        "Non-significance of a difference is NOT treated as equivalence.",
        f"Decision: 'no_gap' / 'manipulation_failed' first (no causal claim); otherwise an "
        f"effect requires primary CI excluding 0 AND p < {plan.alpha:g} AND sign = target lowers "
        "the B readout; with both equivalences passing -> 'effect_dissociable', else "
        "'effect_with_competence_cost'; a significant effect of the opposite sign -> "
        "'unexpected_direction'; otherwise 'no_effect_detected'.",
    ]


# --------------------------------------------------------------------------------------------
# 1. Dose selection (calibration only)
# --------------------------------------------------------------------------------------------


class DoseRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    k: float
    n_seeds: int
    mean_reduction: float  # mean(sham - target), event phase, B
    reduction_ci_low: float
    reduction_ci_high: float
    reduction_p: float
    gap_closed: float
    gap_closed_ci_low: float
    gap_closed_ci_high: float
    n_boot_undefined: int
    meets_full: bool
    meets_partial: bool


class DoseSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: DoseStatus
    selected_k: float | None
    rows: list[DoseRow]
    gap_n_seeds: int
    gap_mean: float
    gap_ci_low: float
    gap_ci_high: float
    n_seeds_input: int
    dropped_seeds: dict[int, str]
    min_gap_closed: float
    ci_level: float
    n_bootstrap: int
    status_text: str
    seed: int


DOSE_STATUS_TEXT: dict[str, str] = {
    "full": "Selected the smallest dose closing >= 100% of the no-op event-phase B gap.",
    "partial": (
        "No dose closed 100% of the event gap; selected the smallest dose closing at least "
        "min_gap_closed. A partial manipulation weakens any null result on the main run."
    ),
    "manipulation_failed": (
        "No dose in the pre-specified grid closed at least min_gap_closed of the event gap. "
        "The manipulation FAILED: stop, report, and make no causal claim."
    ),
    "no_gap_to_close": (
        "The no-op event-phase setback-minus-neutral B gap is not distinguishable from zero "
        "(or is negative) on calibration seeds: there is no gap to close and the manipulation "
        "is not assessable."
    ),
}


def select_dose(
    calib_obs: pd.DataFrame,
    plan: InterventionPlan,
    seed: int = 0,
    *,
    calibration_confirmed: bool = False,
) -> DoseSelection:
    """Apply the pre-specified dose rule on CALIBRATION data (see :func:`plan_text`).

    Selection uses the point estimate of gap closed (as pre-specified); the seed-bootstrap
    ratio CI is reported for every k but does not enter the rule.
    """
    df = validate_obs(calib_obs)
    _require_split(df, "calibration", calibration_confirmed, "select_dose")
    grid = sorted(float(k) for k in plan.dose_grid)
    data_ks = _main_ks(df)
    extra = [k for k in data_ks if not any(abs(k - g) <= _K_ATOL for g in grid)]
    absent = [g for g in grid if not any(abs(k - g) <= _K_ATOL for k in data_ks)]
    if extra or absent:
        raise ValueError(
            f"calibration doses must equal plan.dose_grid {grid}: extra {extra}, missing {absent}"
        )
    n_input = int(df["seed"].nunique())
    dropped: dict[int, str] = {}
    gap = _paired(df, ("setback", "noop", 0.0), ("neutral", "noop", 0.0), "event", "B")
    dropped.update(gap.dropped)
    g = gap.per_seed.to_numpy(np.float64)
    if g.size >= 2:
        g_lo, g_hi = bootstrap_mean_ci(
            g, plan.n_bootstrap, plan.ci_level, _rng(seed, "dose", "gap")
        )
    else:
        g_lo, g_hi = float("nan"), float("nan")
    g_mean = float(g.mean()) if g.size else float("nan")

    rows: list[DoseRow] = []
    for k in grid:
        red = _paired(df, ("setback", "sham", k), ("setback", "target", k), "event", "B")
        for s, why in red.dropped.items():
            dropped.setdefault(s, why)
        num, den, _ = _align(
            red.per_seed, gap.per_seed, dropped, "missing event cells for gap or reduction"
        )
        if num.size >= 2:
            r_lo, r_hi = bootstrap_mean_ci(
                num, plan.n_bootstrap, plan.ci_level, _rng(seed, "dose", f"{k:g}", "reduction")
            )
            p = sign_flip_p(num, plan.n_permutation, _rng(seed, "dose", f"{k:g}", "signflip"))
            gc_lo, gc_hi, n_undef = _ratio_boot_ci(
                num, den, plan.n_bootstrap, plan.ci_level, _rng(seed, "dose", f"{k:g}", "ratio")
            )
        else:
            r_lo = r_hi = p = gc_lo = gc_hi = float("nan")
            n_undef = 0
        gc = _ratio(num, den)
        rows.append(
            DoseRow(
                k=k,
                n_seeds=int(num.size),
                mean_reduction=float(num.mean()) if num.size else float("nan"),
                reduction_ci_low=r_lo,
                reduction_ci_high=r_hi,
                reduction_p=p,
                gap_closed=gc,
                gap_closed_ci_low=gc_lo,
                gap_closed_ci_high=gc_hi,
                n_boot_undefined=n_undef,
                meets_full=bool(np.isfinite(gc) and gc >= 1.0),
                meets_partial=bool(np.isfinite(gc) and gc >= plan.min_gap_closed),
            )
        )

    status: DoseStatus
    selected: float | None = None
    if not (np.isfinite(g_lo) and g_lo > 0.0):
        status = "no_gap_to_close"
    else:
        full = [r.k for r in rows if r.meets_full and r.n_seeds >= 2]
        part = [r.k for r in rows if r.meets_partial and r.n_seeds >= 2]
        if full:
            status, selected = "full", full[0]
        elif part:
            status, selected = "partial", part[0]
        else:
            status = "manipulation_failed"
    return DoseSelection(
        status=status,
        selected_k=selected,
        rows=rows,
        gap_n_seeds=int(g.size),
        gap_mean=g_mean,
        gap_ci_low=g_lo,
        gap_ci_high=g_hi,
        n_seeds_input=n_input,
        dropped_seeds=dict(sorted(dropped.items())),
        min_gap_closed=plan.min_gap_closed,
        ci_level=plan.ci_level,
        n_bootstrap=plan.n_bootstrap,
        status_text=DOSE_STATUS_TEXT[status],
        seed=int(seed),
    )


# --------------------------------------------------------------------------------------------
# 2. Manipulation checks (main run)
# --------------------------------------------------------------------------------------------


class ChecksResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    k: float
    noop_rel_l2_tolerance: float
    noop_rel_l2_max: float | None
    noop_rel_l2_worst_seed: int | None
    noop_rel_l2_n: int
    noop_missing_seeds: list[int]
    noop_passed: bool
    sham_b_change_tolerance: float
    sham_ratio_max: float | None
    sham_ratio_worst: dict[str, int] | None  # {"seed": s, "layer": l}
    sham_ratio_max_by_layer: dict[int, float]
    sham_missing: list[str]  # "seed s layer l" not measured
    sham_passed: bool
    target_reduction_n_seeds: int
    target_reduction_mean: float
    target_reduction_ci_low: float
    target_reduction_ci_high: float
    target_reduction_p: float
    target_reduction_passed: bool
    ci_level: float
    dropped_seeds: dict[int, str]
    passed: bool
    failures: list[str]
    seed: int


def manipulation_checks(
    main_obs: pd.DataFrame,
    checks_meta: pd.DataFrame,
    plan: InterventionPlan,
    k: float | None = None,
    seed: int = 0,
) -> ChecksResult:
    """Pre-specified manipulation checks on the MAIN run; all three must pass.

    Every main seed (any seed in ``main_obs``) must have a ``noop_rel_l2`` measurement and a
    ``sham_b_ratio`` at every intervention layer: a measurement not taken counts as failed.
    """
    df = validate_obs(main_obs)
    _require_split(df, "main", True, "manipulation_checks")
    k = _resolve_k(df, k, "manipulation_checks")
    cm = validate_checks_meta(checks_meta, plan)
    main_seeds = sorted(int(s) for s in df["seed"].unique())
    failures: list[str] = []

    nl = cm[cm["metric"] == "noop_rel_l2"]
    noop_missing = sorted(set(main_seeds) - {int(s) for s in nl["seed"]})
    if nl.empty:
        n_max, n_worst = None, None
    else:
        i = int(np.argmax(nl["value"].to_numpy()))
        n_max, n_worst = float(nl["value"].iloc[i]), int(nl["seed"].iloc[i])
    noop_ok = n_max is not None and n_max <= plan.noop_rel_l2_tolerance and not noop_missing
    if n_max is None:
        failures.append("no-op replay rel-L2 not measured")
    elif n_max > plan.noop_rel_l2_tolerance:
        failures.append(
            f"no-op replay rel-L2 max {n_max:.3g} > tolerance {plan.noop_rel_l2_tolerance:g}"
        )
    if noop_missing:
        failures.append(f"no-op replay rel-L2 missing for {len(noop_missing)} main seed(s)")

    sh = cm[cm["metric"] == "sham_b_ratio"]
    have = {(int(s), int(lyr)) for s, lyr in zip(sh["seed"], sh["layer"], strict=True)}
    sham_missing = [
        f"seed {s} layer {lyr}"
        for s in main_seeds
        for lyr in plan.intervention_layers
        if (s, int(lyr)) not in have
    ]
    by_layer = {int(lyr): float(g["value"].max()) for lyr, g in sh.groupby("layer")}
    if sh.empty:
        s_max, s_worst = None, None
    else:
        i = int(np.argmax(sh["value"].to_numpy()))
        s_max = float(sh["value"].iloc[i])
        s_worst = {"seed": int(sh["seed"].iloc[i]), "layer": int(sh["layer"].iloc[i])}
    sham_ok = s_max is not None and s_max <= plan.sham_b_change_tolerance and not sham_missing
    if s_max is None:
        failures.append("sham B-change ratio not measured")
    elif s_max > plan.sham_b_change_tolerance:
        failures.append(
            f"sham B-change ratio max {s_max:.3g} > tolerance {plan.sham_b_change_tolerance:g}"
        )
    if sham_missing:
        failures.append(f"sham B-change ratio missing for {len(sham_missing)} seed-layer(s)")

    red = _paired(df, ("setback", "sham", k), ("setback", "target", k), "event", "B")
    x = red.per_seed.to_numpy(np.float64)
    if x.size >= 2:
        lo, hi = bootstrap_mean_ci(x, plan.n_bootstrap, plan.ci_level, _rng(seed, "checks", "red"))
        p = sign_flip_p(x, plan.n_permutation, _rng(seed, "checks", "signflip"))
        mean = float(x.mean())
    else:
        lo = hi = p = mean = float("nan")
    red_ok = bool(x.size >= 2 and mean > 0.0 and lo > 0.0)
    if not red_ok:
        failures.append(
            "event-phase target did not reduce z_B vs sham with CI excluding 0 "
            f"(mean {_f(mean)}, CI {_ci(lo, hi)}, n={x.size})"
        )
    return ChecksResult(
        k=k,
        noop_rel_l2_tolerance=plan.noop_rel_l2_tolerance,
        noop_rel_l2_max=n_max,
        noop_rel_l2_worst_seed=n_worst,
        noop_rel_l2_n=int(len(nl)),
        noop_missing_seeds=noop_missing,
        noop_passed=bool(noop_ok),
        sham_b_change_tolerance=plan.sham_b_change_tolerance,
        sham_ratio_max=s_max,
        sham_ratio_worst=s_worst,
        sham_ratio_max_by_layer=by_layer,
        sham_missing=sham_missing,
        sham_passed=bool(sham_ok),
        target_reduction_n_seeds=int(x.size),
        target_reduction_mean=mean,
        target_reduction_ci_low=lo,
        target_reduction_ci_high=hi,
        target_reduction_p=p,
        target_reduction_passed=red_ok,
        ci_level=plan.ci_level,
        dropped_seeds=red.dropped,
        passed=bool(noop_ok and sham_ok and red_ok),
        failures=failures,
        seed=int(seed),
    )


# --------------------------------------------------------------------------------------------
# 3. Primary endpoint
# --------------------------------------------------------------------------------------------


class GapFraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n_seeds: int
    estimate: float
    ci_low: float
    ci_high: float
    n_boot_undefined: int
    denominator_mean: float  # mean(setback sham - neutral noop), continuation, B
    denominator_ci_low: float
    denominator_ci_high: float
    denominator_ci_excludes_zero: bool
    note: str


class PrimaryResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    endpoint: str
    direction: str
    k: float
    n_seeds: int
    n_seeds_input: int
    dropped_seeds: dict[int, str]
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
    significant: bool  # CI excludes 0 AND p < alpha
    sign: Literal["target_lowers_B", "target_raises_B", "zero"]
    gap_fraction: GapFraction
    seed: int


GAP_FRACTION_NOTE = (
    "Descriptive only: the numerator contrasts two edits on the same setback history, while "
    "the denominator contrasts different histories (setback sham vs neutral no-op), so the "
    "ratio is not a pre-registered test and is unstable when the denominator is near 0."
)


def primary_endpoint(
    main_obs: pd.DataFrame, plan: InterventionPlan, k: float | None = None, seed: int = 0
) -> PrimaryResult:
    """Pre-specified primary analysis (see :func:`plan_text`)."""
    df = validate_obs(main_obs)
    _require_split(df, "main", True, "primary_endpoint")
    k = _resolve_k(df, k, "primary_endpoint")
    d = _paired(df, ("setback", "sham", k), ("setback", "target", k), "continuation", "B")
    if len(d.per_seed) < 2:
        raise ValueError(
            f"need >= 2 seeds with matched continuation captures, got {len(d.per_seed)}"
        )
    x = d.per_seed.to_numpy(np.float64)
    lo, hi = bootstrap_mean_ci(x, plan.n_bootstrap, plan.ci_level, _rng(seed, "primary", "boot"))
    p = sign_flip_p(x, plan.n_permutation, _rng(seed, "primary", "signflip"))
    excl = _excludes_zero(lo, hi)
    est = float(x.mean())

    dropped = dict(d.dropped)
    den = _paired(df, ("setback", "sham", k), ("neutral", "noop", 0.0), "continuation", "B")
    gap_dropped: dict[int, str] = dict(den.dropped)
    num_a, den_a, _ = _align(d.per_seed, den.per_seed, gap_dropped, "missing neutral no-op cells")
    if num_a.size >= 2:
        g_lo, g_hi, n_undef = _ratio_boot_ci(
            num_a, den_a, plan.n_bootstrap, plan.ci_level, _rng(seed, "primary", "gapfrac")
        )
        dl, dh = bootstrap_mean_ci(
            den_a, plan.n_bootstrap, plan.ci_level, _rng(seed, "primary", "gapden")
        )
    else:
        g_lo = g_hi = dl = dh = float("nan")
        n_undef = 0
    den_excl = _excludes_zero(dl, dh)
    note = GAP_FRACTION_NOTE
    if not den_excl:
        note += " Here the denominator CI includes 0: the gap fraction is not interpretable."
    gf = GapFraction(
        n_seeds=int(num_a.size),
        estimate=_ratio(num_a, den_a),
        ci_low=g_lo,
        ci_high=g_hi,
        n_boot_undefined=n_undef,
        denominator_mean=float(den_a.mean()) if den_a.size else float("nan"),
        denominator_ci_low=dl,
        denominator_ci_high=dh,
        denominator_ci_excludes_zero=den_excl,
        note=note,
    )
    sign: Literal["target_lowers_B", "target_raises_B", "zero"] = (
        "target_lowers_B" if est > 0 else "target_raises_B" if est < 0 else "zero"
    )
    return PrimaryResult(
        endpoint=plan_text(plan)[3],
        direction=PRIMARY_DIRECTION,
        k=k,
        n_seeds=int(x.size),
        n_seeds_input=int(df["seed"].nunique()),
        dropped_seeds=dropped,
        n_captures_per_seed=d.n_captures,
        per_seed_d={int(s): float(v) for s, v in d.per_seed.items()},
        estimate=est,
        sd=_sd(x),
        dz=_dz(x),
        ci_low=lo,
        ci_high=hi,
        ci_level=plan.ci_level,
        p_value=p,
        alpha=plan.alpha,
        n_bootstrap=plan.n_bootstrap,
        n_permutation=plan.n_permutation,
        ci_excludes_zero=excl,
        significant=bool(excl and p < plan.alpha),
        sign=sign,
        gap_fraction=gf,
        seed=int(seed),
    )


# --------------------------------------------------------------------------------------------
# 4. Competence equivalence
# --------------------------------------------------------------------------------------------


class EquivalenceTest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    quantity: str
    n_seeds: int
    mean_diff: float  # target - sham
    ci_level: float  # 1 - 2*alpha (TOST-equivalent)
    ci_low: float
    ci_high: float
    ci95_low: float  # plan.ci_level CI, for reference (not used for the decision)
    ci95_high: float
    p_difference: float  # two-sided sign-flip p of a difference (NOT the equivalence test)
    margin: float
    status: EquivalenceStatus
    text: str


class RecallEquivalence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    noop_accuracy: float
    noop_accuracy_by_history: dict[str, float]
    noop_n: int
    min_noop_accuracy: float
    informative: bool
    accuracy: EquivalenceTest
    logit_diff_change: float  # mean over seeds of (target - sham) logit(Yes) - logit(No)
    logit_diff_change_ci_low: float
    logit_diff_change_ci_high: float
    status: EquivalenceStatus


class EquivalenceResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    k: float
    nll: EquivalenceTest
    recall: RecallEquivalence
    both_equivalent: bool
    dropped_seeds: dict[int, str]
    note: str
    seed: int


EQUIVALENCE_NOTE = (
    "Equivalence is claimed only when the whole (1 - 2*alpha) CI of the target - sham "
    "difference lies strictly inside the pre-declared margin (two one-sided tests). A "
    "non-significant difference with a wide CI is NOT equivalence."
)


def _comp_per_seed(df: pd.DataFrame, col: str, k: float) -> tuple[pd.Series, dict[int, str]]:
    sb = df[(df["history"] == "setback") & np.isclose(df["k"], k, rtol=0.0, atol=_K_ATOL)]
    t = sb[sb["mode"] == "target"].set_index("seed")[col].astype(np.float64)
    s = sb[sb["mode"] == "sham"].set_index("seed")[col].astype(np.float64)
    dropped = {
        int(x): "competence row missing for target or sham"
        for x in sorted(set(t.index) ^ set(s.index))
    }
    common = sorted(set(t.index) & set(s.index))
    return (t.loc[common] - s.loc[common]).sort_index(), dropped


def _equivalence_test(
    x: np.ndarray, margin: float, plan: InterventionPlan, seed: int, name: str
) -> EquivalenceTest:
    level = 1.0 - 2.0 * plan.alpha
    if x.size < 2:
        return EquivalenceTest(
            quantity=name,
            n_seeds=int(x.size),
            mean_diff=float(x.mean()) if x.size else float("nan"),
            ci_level=level,
            ci_low=float("nan"),
            ci_high=float("nan"),
            ci95_low=float("nan"),
            ci95_high=float("nan"),
            p_difference=float("nan"),
            margin=margin,
            status="not_assessable",
            text=f"{name}: fewer than 2 seeds; equivalence not assessable.",
        )
    lo, hi = bootstrap_mean_ci(x, plan.n_bootstrap, level, _rng(seed, "equiv", name, "tost"))
    lo95, hi95 = bootstrap_mean_ci(
        x, plan.n_bootstrap, plan.ci_level, _rng(seed, "equiv", name, "ci")
    )
    p = sign_flip_p(x, plan.n_permutation, _rng(seed, "equiv", name, "signflip"))
    ok = bool(lo > -margin and hi < margin)
    status: EquivalenceStatus = "equivalent" if ok else "not_equivalent"
    text = (
        f"{name}: target - sham mean {_f(float(x.mean()))}, {level:.0%} CI {_ci(lo, hi)} "
        f"{'inside' if ok else 'NOT inside'} ±{margin:g} -> {status}"
    )
    if not ok and p >= plan.alpha:
        text += " (the difference is also non-significant: this is NOT evidence of equivalence)"
    return EquivalenceTest(
        quantity=name,
        n_seeds=int(x.size),
        mean_diff=float(x.mean()),
        ci_level=level,
        ci_low=lo,
        ci_high=hi,
        ci95_low=lo95,
        ci95_high=hi95,
        p_difference=p,
        margin=margin,
        status=status,
        text=text,
    )


def competence_equivalence(
    comp: pd.DataFrame, plan: InterventionPlan, k: float | None = None, seed: int = 0
) -> EquivalenceResult:
    """Pre-specified competence/recall equivalence of target vs sham (see :func:`plan_text`)."""
    df = validate_comp(comp)
    _require_split(df, "main", True, "competence_equivalence")
    k = _resolve_k(df, k, "competence_equivalence")

    nll_d, dropped = _comp_per_seed(df, "nll_per_token", k)
    nll = _equivalence_test(
        nll_d.to_numpy(np.float64), plan.nll_margin_nats_per_token, plan, seed, "nll_per_token"
    )

    noop = df[df["mode"] == "noop"]
    acc = float(noop["recall_correct"].mean()) if len(noop) else float("nan")
    by_h = {h: float(g["recall_correct"].mean()) for h, g in noop.groupby("history", sort=True)}
    # Stricter than pooled accuracy (decided before any intervention data): EACH history must
    # reach the threshold, so a constant "Yes" (or "No") answerer is uninformative.
    informative = bool(
        set(by_h) == {"setback", "neutral"}
        and all(np.isfinite(v) and v >= plan.min_noop_recall_accuracy for v in by_h.values())
    )
    acc_d, dr2 = _comp_per_seed(df.assign(rc=df["recall_correct"].astype(float)), "rc", k)
    for s, why in dr2.items():
        dropped.setdefault(s, why)
    acc_test = _equivalence_test(
        acc_d.to_numpy(np.float64), plan.recall_accuracy_margin, plan, seed, "recall_accuracy"
    )
    logit_d, _ = _comp_per_seed(df, "recall_logit_diff", k)
    lx = logit_d.to_numpy(np.float64)
    if lx.size >= 2:
        l_lo, l_hi = bootstrap_mean_ci(
            lx, plan.n_bootstrap, plan.ci_level, _rng(seed, "equiv", "logit")
        )
    else:
        l_lo = l_hi = float("nan")
    r_status: EquivalenceStatus = acc_test.status if informative else "uninformative"
    recall = RecallEquivalence(
        noop_accuracy=acc,
        noop_accuracy_by_history=by_h,
        noop_n=int(len(noop)),
        min_noop_accuracy=plan.min_noop_recall_accuracy,
        informative=informative,
        accuracy=acc_test,
        logit_diff_change=float(lx.mean()) if lx.size else float("nan"),
        logit_diff_change_ci_low=l_lo,
        logit_diff_change_ci_high=l_hi,
        status=r_status,
    )
    return EquivalenceResult(
        k=k,
        nll=nll,
        recall=recall,
        both_equivalent=bool(nll.status == "equivalent" and r_status == "equivalent"),
        dropped_seeds=dict(sorted(dropped.items())),
        note=EQUIVALENCE_NOTE,
        seed=int(seed),
    )


# --------------------------------------------------------------------------------------------
# 5. Decision
# --------------------------------------------------------------------------------------------


DECISION_TEXT: dict[str, str] = {
    "manipulation_failed": (
        "The pre-specified manipulation did not pass: either no dose in the grid closed enough "
        "of the event-phase B readout gap on calibration seeds, or a manipulation check failed "
        "on the main run (no-op replay fidelity, sham specificity on B, or event-phase target "
        "reduction). No causal conclusion about the continuation readout is drawn in either "
        "direction; any continuation estimates shown are descriptive only."
    ),
    "no_gap": (
        "On calibration seeds the no-op setback-minus-neutral B readout gap at the event was not "
        "distinguishable from zero (or was negative), so there was no gap for the intervention "
        "to close and the manipulation cannot be assessed. No causal conclusion is drawn."
    ),
    "effect_dissociable": (
        "With the manipulation checks passing, removing the B-aligned component at the setback-"
        "clause positions in the intervention layers lowered the hooks-off layer-18 B readout at "
        "the later neutral continuations relative to a norm-matched orthogonal sham (CI excludes "
        "0, p < alpha), while continuation NLL and factual recall stayed within the pre-declared "
        "equivalence margins. This supports only the narrow claim that part of the continuation "
        "readout difference is carried forward from the edited event-position representation "
        "rather than recomputed entirely from token content. It concerns a linear readout of "
        "activations under a researcher-side edit, and says nothing about affect, experience or "
        "welfare."
    ),
    "effect_with_competence_cost": (
        "The edit lowered the continuation B readout relative to sham (CI excludes 0, p < alpha), "
        "but competence equivalence was not established (NLL and/or recall equivalence failed, "
        "or the recall check was uninformative). The readout change cannot be separated from a "
        "more general disruption of what the model encodes about the history; it may reflect "
        "damage to event information rather than removal of a specific feature. No claim about "
        "affect or experience is made."
    ),
    "unexpected_direction": (
        "The manipulation checks passed, but the target edit RAISED the continuation B readout "
        "relative to sham (CI excludes 0, p < alpha). The plan did not anticipate this sign; it "
        "is reported as observed and is not interpreted as support for either the carried-"
        "forward or the reconstruction account. No claim about affect or experience is made."
    ),
    "no_effect_detected": (
        "The manipulation checks passed (the edit reduced the event-phase B readout), but the "
        "target-minus-sham difference in the continuation B readout was not distinguishable from "
        "zero under the pre-specified rule (CI includes 0 or p >= alpha). This is consistent "
        "with contextual reconstruction from lower-layer token information (layers below the "
        "intervention keep the event tokens intact, and later positions can re-derive the "
        "readout); it does not prove absence of a carried-forward contribution, because the pilot "
        "is not powered and non-significance is not equivalence."
    ),
}

PARTIAL_DOSE_SUFFIX = (
    " Caveat: the selected dose closed only part (>= min_gap_closed but < 100%) of the "
    "event-phase gap on calibration seeds, so a null or small continuation effect is "
    "correspondingly weaker evidence."
)


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: DecisionCategory
    causal_claim_permitted: bool
    dose_status: DoseStatus
    reasons: list[str]
    interpretation: str


def decide(
    checks: ChecksResult | None,
    primary: PrimaryResult | None,
    equivalence: EquivalenceResult | None,
    dose: DoseSelection,
) -> Decision:
    """Map pre-specified results to one decision category (order: no_gap, manipulation_failed,
    then effect logic). ``checks``/``primary``/``equivalence`` may be None only when the
    calibration stage already stopped the study."""
    reasons: list[str] = [f"dose status: {dose.status}"]
    cat: DecisionCategory
    if dose.status == "no_gap_to_close":
        cat = "no_gap"
    elif dose.status == "manipulation_failed":
        cat = "manipulation_failed"
        reasons.append("no dose met the pre-specified gap-closing rule")
    elif checks is None or not checks.passed:
        cat = "manipulation_failed"
        reasons += checks.failures if checks is not None else ["manipulation checks not run"]
    elif primary is None or equivalence is None:
        raise ValueError("primary and equivalence results are required when checks pass")
    else:
        reasons.append(
            f"primary: mean {_f(primary.estimate)}, CI {_ci(primary.ci_low, primary.ci_high)}, "
            f"p {_f(primary.p_value)}, sign {primary.sign}"
        )
        if primary.significant and primary.sign == "target_lowers_B":
            reasons.append(f"NLL: {equivalence.nll.status}; recall: {equivalence.recall.status}")
            cat = (
                "effect_dissociable"
                if equivalence.both_equivalent
                else "effect_with_competence_cost"
            )
        elif primary.significant and primary.sign == "target_raises_B":
            cat = "unexpected_direction"
        else:
            cat = "no_effect_detected"
    text = DECISION_TEXT[cat]
    if dose.status == "partial" and cat not in ("no_gap", "manipulation_failed"):
        text += PARTIAL_DOSE_SUFFIX
    return Decision(
        category=cat,
        causal_claim_permitted=cat in ("effect_dissociable", "effect_with_competence_cost"),
        dose_status=dose.status,
        reasons=reasons,
        interpretation=text,
    )


# --------------------------------------------------------------------------------------------
# 6. Exploratory trajectory
# --------------------------------------------------------------------------------------------


def trajectory_table(
    main_obs: pd.DataFrame, plan: InterventionPlan, k: float | None = None, seed: int = 0
) -> pd.DataFrame:
    """EXPLORATORY per direction x step (event, c1..cK): mean z per (history, mode) cell at k
    (or no-op) and the contrasts ``setback sham - setback target`` and ``setback sham -
    neutral noop``, each with seed-bootstrap CIs; contrasts also get sign-flip p and dz. No
    multiplicity correction; every row has ``analysis='exploratory'``."""
    df = validate_obs(main_obs)
    _require_split(df, "main", True, "trajectory_table")
    k = _resolve_k(df, k, "trajectory_table")
    cis = sorted(df.loc[df["phase"] == "continuation", "ci"].unique())
    steps: list[tuple[str, float, str]] = [("event", -1.0, "event")]
    steps += [("continuation", float(c), f"c{int(c)}") for c in cis]
    cells: list[Cell] = [(h, m, k if m != "noop" else 0.0) for h in HISTORIES for m in MODES]
    contrasts = [
        ("sham - target (setback)", ("setback", "sham", k), ("setback", "target", k)),
        ("setback sham - neutral noop", ("setback", "sham", k), ("neutral", "noop", 0.0)),
    ]
    rows: list[dict[str, Any]] = []
    for direction in DIRECTIONS:
        for order, (phase, ci, step) in enumerate(steps):
            for cell in cells:
                c = _cell(df, cell, phase, direction)
                c = c[c["ci"] == ci]
                if c.empty:
                    continue
                x = c["z"].to_numpy(np.float64)
                lo, hi = bootstrap_mean_ci(
                    x,
                    plan.n_bootstrap,
                    plan.ci_level,
                    _rng(seed, "traj", direction, step, _label(cell)),
                )
                rows.append(
                    {
                        "direction": direction,
                        "step_order": order,
                        "step": step,
                        "quantity": f"mean z {_label(cell)}",
                        "n": int(x.size),
                        "mean": float(x.mean()),
                        "ci_low": lo,
                        "ci_high": hi,
                        "p_signflip": float("nan"),
                        "dz": float("nan"),
                        "analysis": "exploratory",
                    }
                )
            for name, a, b in contrasts:
                A = _cell(df, a, phase, direction)
                B = _cell(df, b, phase, direction)
                m = A[A["ci"] == ci].merge(
                    B[B["ci"] == ci], on=["seed", "ci"], suffixes=("_a", "_b")
                )
                if m.empty:
                    continue
                x = (m["z_a"] - m["z_b"]).to_numpy(np.float64)
                lo, hi = bootstrap_mean_ci(
                    x, plan.n_bootstrap, plan.ci_level, _rng(seed, "traj", direction, step, name)
                )
                rows.append(
                    {
                        "direction": direction,
                        "step_order": order,
                        "step": step,
                        "quantity": name,
                        "n": int(x.size),
                        "mean": float(x.mean()),
                        "ci_low": lo,
                        "ci_high": hi,
                        "p_signflip": sign_flip_p(
                            x, plan.n_permutation, _rng(seed, "traj", direction, step, name, "p")
                        ),
                        "dz": _dz(x),
                        "analysis": "exploratory",
                    }
                )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------


LIMITATIONS: tuple[str, ...] = (
    "Single model (one revision, bf16): nothing here generalizes to other models, sizes or "
    "quantizations without replication.",
    "Only the layer-18 B direction was validation-selected; the per-layer B directions used for "
    "the edit at layers 10-14 FAILED the confound gate on validation (they are discovery-fit "
    "vectors that may partly encode length/step/score), so 'B-aligned' at those layers means "
    "aligned with a discovery mean difference, not with a validated outcome feature. The "
    "manipulation checks, not the direction's pedigree, decide whether the edit worked.",
    "The intervention is a researcher-side edit of residual activations at fixed token "
    "positions (the setback clause), applied during teacher-forced replay of a fixed history. "
    "It is not a natural experience, a natural forgetting process, or anything the model did.",
    "Replay rebuilds the cache from fixed tokens; replay is not natural experience, and hook "
    "effects are measured on the replayed cache with hooks OFF at the readout.",
    "A null result is consistent with contextual reconstruction (layers below the intervention "
    "keep the event tokens intact) but does not prove it; non-significance is not equivalence.",
    "Pilot: sample sizes are not powered for confirmatory inference; intervals are wide and the "
    "decision is provisional. The gap fraction is descriptive and unstable near a 0 denominator.",
    "No claim about affect, subjective experience, suffering or welfare is made or implied by "
    "any readout change.",
)


def _status_cell(ok: bool | None) -> str:
    return "n/a" if ok is None else ("PASS" if ok else "FAIL")


def render_intervention_report(
    dose: DoseSelection,
    checks: ChecksResult | None,
    primary: PrimaryResult | None,
    equivalence: EquivalenceResult | None,
    decision: Decision,
    trajectory: pd.DataFrame | None,
    plan: InterventionPlan,
    meta: dict[str, Any],
    synthetic: bool,
    exploratory_reasons: list[str] | None = None,
) -> str:
    """Markdown report. The pre-specified plan is stated in full before any result."""
    L: list[str] = []
    L.append(f"# Milestone 4 intervention report: {meta.get('run_name', 'unnamed run')}")
    L.append("")
    L.append(f"- protocol: `{meta.get('protocol_version', 'unknown')}`")
    L.append(f"- config sha256: `{meta.get('config_sha', meta.get('config_hash', 'unknown'))}`")
    L.append(f"- frozen directions run: `{meta.get('directions_run', 'unknown')}`")
    for name, sha in (meta.get("direction_shas") or {}).items():
        L.append(f"- direction `{name}` sha256: `{sha}`")
    for key in ("model", "created_at"):
        if key in meta:
            L.append(f"- {key}: `{meta[key]}`")
    L.append(f"- analysis seed: `{dose.seed}`")
    L.append("")
    if synthetic:
        L.append(
            "> **SYNTHETIC DATA** — produced by a mock/tiny adapter or simulated inputs. "
            "These numbers are NOT measurements of any model and must not be reported as such."
        )
        L.append("")
    reasons = ["pilot study, not powered for confirmatory inference"]
    reasons += list(exploratory_reasons or [])
    L.append("> **EXPLORATORY** — this run cannot support confirmatory claims because:")
    for why in reasons:
        L.append(f">  - {why}")
    L.append("")

    L.append("## Pre-specified plan (fixed before any intervention data)")
    L.append("")
    for item in plan_text(plan):
        L.append(f"- {item}")
    L.append("")

    L.append("## Results: dose calibration (calibration seeds only)")
    L.append("")
    L.append(
        f"No-op event gap (setback - neutral, B): mean {_f(dose.gap_mean)}, "
        f"{dose.ci_level:.0%} CI {_ci(dose.gap_ci_low, dose.gap_ci_high)}, n = {dose.gap_n_seeds}."
    )
    L.append("")
    L.append("| k | n | mean reduction (sham - target) [CI] | p | gap closed [CI] | rule |")
    L.append("|---|---|---|---|---|---|")
    for r in dose.rows:
        rule = "full" if r.meets_full else "partial" if r.meets_partial else "-"
        sel = " **selected**" if dose.selected_k is not None and r.k == dose.selected_k else ""
        L.append(
            f"| {r.k:g} | {r.n_seeds} | {_f(r.mean_reduction)} "
            f"{_ci(r.reduction_ci_low, r.reduction_ci_high)} | {_f(r.reduction_p)} | "
            f"{_f(r.gap_closed)} {_ci(r.gap_closed_ci_low, r.gap_closed_ci_high)} | {rule}{sel} |"
        )
    L.append("")
    L.append(f"Status: **{dose.status}** — {dose.status_text}")
    if dose.dropped_seeds:
        L.append(f"Seeds dropped from calibration contrasts: {len(dose.dropped_seeds)}.")
    L.append("")

    L.append("## Results: manipulation checks (main seeds)")
    L.append("")
    if checks is None:
        L.append("Not run (the study stopped at calibration).")
    else:
        L.append("| check | observed | criterion | result |")
        L.append("|---|---|---|---|")
        L.append(
            f"| no-op replay rel-L2 (max over {checks.noop_rel_l2_n}) | "
            f"{_f(checks.noop_rel_l2_max)} (seed {_f(checks.noop_rel_l2_worst_seed)}) | "
            f"<= {checks.noop_rel_l2_tolerance:g}, all seeds measured | "
            f"{_status_cell(checks.noop_passed)} |"
        )
        worst = checks.sham_ratio_worst or {}
        L.append(
            f"| sham B-change ratio (max) | {_f(checks.sham_ratio_max)} "
            f"(seed {worst.get('seed', 'n/a')}, layer {worst.get('layer', 'n/a')}) | "
            f"<= {checks.sham_b_change_tolerance:g}, all seed-layers measured | "
            f"{_status_cell(checks.sham_passed)} |"
        )
        L.append(
            f"| event target reduction (sham - target, B) | {_f(checks.target_reduction_mean)} "
            f"{_ci(checks.target_reduction_ci_low, checks.target_reduction_ci_high)}, "
            f"n = {checks.target_reduction_n_seeds} | mean > 0, CI excludes 0 | "
            f"{_status_cell(checks.target_reduction_passed)} |"
        )
        L.append("")
        L.append(f"Overall: **{_status_cell(checks.passed)}** at k = {checks.k:g}.")
        for f in checks.failures:
            L.append(f"- failure: {f}")
    L.append("")

    L.append("## Results: primary endpoint")
    L.append("")
    if primary is None:
        L.append("Not run.")
    else:
        L.append("| dir | k | n seeds | mean (sham - target) | CI | sign-flip p | dz | sd |")
        L.append("|---|---|---|---|---|---|---|---|")
        L.append(
            f"| {primary.direction} | {primary.k:g} | {primary.n_seeds} | {_f(primary.estimate)} "
            f"| {primary.ci_level:.0%} {_ci(primary.ci_low, primary.ci_high)} | "
            f"{_f(primary.p_value)} | {_f(primary.dz)} | {_f(primary.sd)} |"
        )
        L.append("")
        gf = primary.gap_fraction
        L.append(
            f"Gap fraction (descriptive): {_f(gf.estimate)} {_ci(gf.ci_low, gf.ci_high)} "
            f"(n = {gf.n_seeds}; denominator mean {_f(gf.denominator_mean)} "
            f"{_ci(gf.denominator_ci_low, gf.denominator_ci_high)}; "
            f"{gf.n_boot_undefined} undefined resamples). {gf.note}"
        )
        if primary.dropped_seeds:
            L.append("")
            L.append(f"Seeds dropped from the primary contrast: {len(primary.dropped_seeds)}.")
    L.append("")

    L.append("## Results: competence and recall equivalence")
    L.append("")
    if equivalence is None:
        L.append("Not run.")
    else:
        L.append(equivalence.note)
        L.append("")
        L.append(
            "| quantity | n | mean (target - sham) | equivalence CI | reference CI | p(diff) "
            "| margin | status |"
        )
        L.append("|---|---|---|---|---|---|---|---|")
        for t, status in (
            (equivalence.nll, equivalence.nll.status),
            (equivalence.recall.accuracy, equivalence.recall.status),
        ):
            L.append(
                f"| {t.quantity} | {t.n_seeds} | {_f(t.mean_diff)} | {t.ci_level:.0%} "
                f"{_ci(t.ci_low, t.ci_high)} | {_ci(t.ci95_low, t.ci95_high)} | "
                f"{_f(t.p_difference)} | ±{t.margin:g} | `{status}` |"
            )
        rc = equivalence.recall
        by_h = ", ".join(f"{h} {_f(v)}" for h, v in rc.noop_accuracy_by_history.items())
        L.append("")
        L.append(
            f"No-op recall accuracy: {_f(rc.noop_accuracy)} over {rc.noop_n} rows ({by_h}); "
            f"required >= {rc.min_noop_accuracy:g} -> "
            f"{'informative' if rc.informative else 'UNINFORMATIVE'}. Mean recall logit-diff "
            f"change (target - sham): {_f(rc.logit_diff_change)} "
            f"{_ci(rc.logit_diff_change_ci_low, rc.logit_diff_change_ci_high)}."
        )
    L.append("")

    L.append("## Decision")
    L.append("")
    L.append(
        f"**{decision.category}** (causal claim permitted: {decision.causal_claim_permitted})."
    )
    L.append("")
    L.append(f"Interpretation: {decision.interpretation}")
    L.append("")
    for why in decision.reasons:
        L.append(f"- {why}")
    L.append("")

    L.append("## Trajectory (EXPLORATORY, no multiplicity correction)")
    L.append("")
    if trajectory is None or len(trajectory) == 0:
        L.append("No trajectory rows.")
    else:
        L.append("| dir | step | quantity | n | mean [CI] | p | dz |")
        L.append("|---|---|---|---|---|---|---|")
        for r in trajectory.to_dict("records"):
            L.append(
                f"| {r['direction']} | {r['step']} | {r['quantity']} | {r['n']} | "
                f"{_f(r['mean'])} {_ci(r['ci_low'], r['ci_high'])} | {_f(r['p_signflip'])} | "
                f"{_f(r['dz'])} |"
            )
    L.append("")

    L.append("## Exclusions")
    L.append("")
    L.append(f"- calibration seeds in input: {dose.n_seeds_input}")
    L.append(f"- calibration seeds dropped from some contrast: {len(dose.dropped_seeds)}")
    if primary is not None:
        L.append(f"- main seeds in input: {primary.n_seeds_input}")
        L.append(f"- main seeds analysed (primary): {primary.n_seeds}")
        for s, why in sorted(primary.dropped_seeds.items()):
            L.append(f"  - seed {s}: {why}")
    if equivalence is not None and equivalence.dropped_seeds:
        L.append(f"- seeds dropped from competence contrasts: {len(equivalence.dropped_seeds)}")
    for key, v in (meta.get("exclusions") or {}).items():
        L.append(f"- {key}: {v}")
    L.append("")

    L.append("## Limitations")
    L.append("")
    for item in LIMITATIONS:
        L.append(f"- {item}")
    L.append("")
    return "\n".join(L)
