"""Discrimination metrics, cluster bootstrap and null distributions for direction validation (R06).

Conventions
-----------
* AUROC treats the *negative / setback* class as the positive class of the ROC analysis, so
  AUROC > 0.5 means "higher projection on negative items", matching the
  negative-minus-positive sign convention of :mod:`functional_valence.probing.directions`.
* Every random procedure takes an integer ``seed`` and builds its own
  ``np.random.Generator`` from :func:`functional_valence.seeding.derive_seed`; results are
  deterministic given the seed and inputs.
* Bootstrap resampling units are *groups* (emotion templates, game seeds), never items, because
  items within a template / game episode are not independent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from functional_valence.seeding import derive_seed

ShuffleScheme = Literal["auto", "pairs", "within_group", "global"]


class MissingClassError(ValueError):
    """A metric needs both classes but one is absent."""


def _rng(seed: int, *names: str | int) -> np.random.Generator:
    return np.random.default_rng(derive_seed(int(seed), "probing.metrics", *names))


def _check_labels(is_negative: np.ndarray, n: int) -> np.ndarray:
    y = np.asarray(is_negative)
    if y.dtype != np.bool_:
        raise TypeError(f"is_negative must be boolean, got {y.dtype}")
    if y.shape != (n,):
        raise ValueError(f"is_negative must have shape ({n},), got {y.shape}")
    return y


def _check_scores(scores: np.ndarray) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 1:
        raise ValueError(f"scores must be 1-D, got shape {s.shape}")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores contain non-finite values")
    return s


def _check_X(X: np.ndarray, name: str = "X") -> np.ndarray:
    X = np.asarray(X)
    if X.ndim != 2 or not np.issubdtype(X.dtype, np.floating):
        raise ValueError(f"{name} must be a 2-D float array, got {X.dtype} {X.shape}")
    X = X.astype(np.float64, copy=False)
    if not np.all(np.isfinite(X)):
        raise ValueError(f"{name} contains non-finite values")
    return X


# --------------------------------------------------------------------------------------------
# AUROC
# --------------------------------------------------------------------------------------------


def auroc(scores: np.ndarray, is_negative: np.ndarray) -> float:
    """ROC AUC with the negative / setback class as the ROC positive class (sklearn)."""
    s = _check_scores(scores)
    y = _check_labels(is_negative, s.shape[0])
    if y.all() or not y.any():
        raise MissingClassError("AUROC needs both classes; one is missing")
    return float(roc_auc_score(y.astype(np.int8), s))


def _auroc_columns(S: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Rank-based (Mann-Whitney) AUROC per column of ``S`` [n, k]; ties count 1/2.

    Numerically equal to sklearn's ``roc_auc_score``; used inside resampling loops.
    """
    n_pos = int(y.sum())
    n_neg = y.shape[0] - n_pos
    R = rankdata(S, axis=0)
    return (R[y].sum(axis=0) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _auroc_fast(s: np.ndarray, y: np.ndarray) -> float:
    return float(_auroc_columns(s[:, None], y)[0])


# --------------------------------------------------------------------------------------------
# Cluster bootstrap
# --------------------------------------------------------------------------------------------


class BootstrapCI(NamedTuple):
    low: float
    high: float
    boot: np.ndarray  # statistic per *valid* resample, length n_boot - n_skipped
    n_skipped: int  # resamples dropped because one class was absent


def _group_index(groups: np.ndarray, n: int) -> list[np.ndarray]:
    g = np.asarray(groups)
    if g.shape != (n,):
        raise ValueError(f"groups must have shape ({n},), got {g.shape}")
    _, inv = np.unique(g.astype(str), return_inverse=True)
    order = np.argsort(inv, kind="stable")
    counts = np.bincount(inv)
    return np.split(order, np.cumsum(counts)[:-1])


def _percentile_ci(boot: np.ndarray, ci_level: float) -> tuple[float, float]:
    if not 0.0 < ci_level < 1.0:
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level}")
    if boot.size == 0:
        return float("nan"), float("nan")
    alpha = (1.0 - ci_level) / 2.0
    lo, hi = np.quantile(boot, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def cluster_bootstrap_ci(
    scores: np.ndarray,
    is_negative: np.ndarray,
    groups: np.ndarray,
    n_boot: int,
    ci_level: float,
    seed: int,
) -> BootstrapCI:
    """Percentile CI of AUROC, resampling *groups* with replacement.

    Resamples that contain only one class are skipped and counted in ``n_skipped`` (they are
    not silently replaced). Unpacks as ``low, high, boot, n_skipped``.
    """
    s = _check_scores(scores)
    y = _check_labels(is_negative, s.shape[0])
    if y.all() or not y.any():
        raise MissingClassError("bootstrap AUROC needs both classes; one is missing")
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    idx_by_group = _group_index(groups, s.shape[0])
    rng = _rng(seed, "cluster_bootstrap_auroc")
    n_groups = len(idx_by_group)
    out: list[float] = []
    skipped = 0
    for _ in range(n_boot):
        pick = rng.integers(0, n_groups, size=n_groups)
        idx = np.concatenate([idx_by_group[i] for i in pick])
        yb = y[idx]
        if yb.all() or not yb.any():
            skipped += 1
            continue
        out.append(_auroc_fast(s[idx], yb))
    boot = np.asarray(out, dtype=np.float64)
    lo, hi = _percentile_ci(boot, ci_level)
    return BootstrapCI(lo, hi, boot, skipped)


def cluster_bootstrap_mean_ci(
    values: np.ndarray, groups: np.ndarray, n_boot: int, ci_level: float, seed: int
) -> BootstrapCI:
    """Percentile CI of the mean of ``values``, resampling groups with replacement."""
    v = _check_scores(values)
    if v.size == 0:
        raise ValueError("cannot bootstrap the mean of an empty array")
    idx_by_group = _group_index(groups, v.shape[0])
    rng = _rng(seed, "cluster_bootstrap_mean")
    n_groups = len(idx_by_group)
    sums = np.array([v[i].sum() for i in idx_by_group])
    sizes = np.array([i.size for i in idx_by_group], dtype=np.float64)
    picks = rng.integers(0, n_groups, size=(n_boot, n_groups))
    boot = sums[picks].sum(axis=1) / sizes[picks].sum(axis=1)
    lo, hi = _percentile_ci(boot, ci_level)
    return BootstrapCI(lo, hi, boot, 0)


# --------------------------------------------------------------------------------------------
# Null distributions
# --------------------------------------------------------------------------------------------


def _random_unit_vectors(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    R = rng.standard_normal((n, d))
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    return R


@dataclass(frozen=True)
class RandomDirectionNull:
    auroc: np.ndarray  # raw AUROC of each random direction (sign as drawn)
    abs_dev: np.ndarray  # |auroc - 0.5|
    best_sign: np.ndarray  # max(auroc, 1 - auroc): what the gate compares against

    def quantile(self, q: float) -> float:
        """Quantile of the sign-free ``best_sign`` distribution (conservative)."""
        return float(np.quantile(self.best_sign, q))


def random_direction_null(
    X: np.ndarray, is_negative: np.ndarray, n: int, seed: int
) -> RandomDirectionNull:
    """AUROC of ``n`` random isotropic-Gaussian unit directions on ``(X, is_negative)``.

    Random directions have no defined sign, so the gate uses ``max(auc, 1 - auc)`` (random
    directions get the better of either sign: conservative). The raw and ``|auc - 0.5|``
    distributions are returned too.
    """
    X = _check_X(X)
    y = _check_labels(is_negative, X.shape[0])
    if y.all() or not y.any():
        raise MissingClassError("random-direction null needs both classes")
    R = _random_unit_vectors(n, X.shape[1], _rng(seed, "random_direction_null"))
    aucs = _auroc_columns(X @ R.T, y)
    return RandomDirectionNull(
        auroc=aucs, abs_dev=np.abs(aucs - 0.5), best_sign=np.maximum(aucs, 1.0 - aucs)
    )


def _resolve_scheme(
    scheme: ShuffleScheme, pair_ids: np.ndarray | None, groups: np.ndarray | None
) -> Literal["pairs", "within_group", "global"]:
    if scheme == "auto":
        if pair_ids is not None:
            return "pairs"
        return "within_group" if groups is not None else "global"
    if scheme == "pairs" and pair_ids is None:
        raise ValueError("scheme='pairs' requires pair_ids")
    if scheme == "within_group" and groups is None:
        raise ValueError("scheme='within_group' requires groups")
    return scheme


def _shuffled_labels(
    y: np.ndarray,
    n: int,
    rng: np.random.Generator,
    scheme: Literal["pairs", "within_group", "global"],
    pair_ids: np.ndarray | None,
    groups: np.ndarray | None,
) -> np.ndarray:
    """``n`` relabelings of ``y`` as a bool matrix [n, len(y)]."""
    m = y.shape[0]
    out = np.empty((n, m), dtype=np.bool_)
    if scheme == "pairs":
        assert pair_ids is not None
        p = np.asarray(pair_ids).astype(str)
        if p.shape != (m,):
            raise ValueError(f"pair_ids must have shape ({m},)")
        _, inv = np.unique(p, return_inverse=True)
        counts = np.bincount(inv)
        mixed = np.bincount(inv, weights=y.astype(float))
        if np.any(counts != 2) or np.any(mixed != 1):
            raise ValueError("pair shuffle needs exactly one negative and one positive per pair")
        flips = rng.random((n, counts.size)) < 0.5  # flip each pair with prob 0.5
        out[:] = y[None, :] ^ flips[:, inv]
        return out
    if scheme == "within_group":
        assert groups is not None
        blocks = _group_index(groups, m)
        for k in range(n):
            row = y.copy()
            for b in blocks:
                row[b] = y[b][rng.permutation(b.size)]
            out[k] = row
        return out
    for k in range(n):
        out[k] = y[rng.permutation(m)]
    return out


def _mean_diff_rows(X: np.ndarray, L: np.ndarray) -> np.ndarray:
    """Mean-difference vector for each label row of ``L`` [n, m] -> [n, d]."""
    Lf = L.astype(np.float64)
    n_neg = Lf.sum(axis=1, keepdims=True)
    n_pos = L.shape[1] - n_neg
    if np.any(n_neg == 0) or np.any(n_pos == 0):
        raise MissingClassError("a shuffled labeling has an empty class")
    W = Lf / n_neg - (1.0 - Lf) / n_pos
    return W @ X


@dataclass(frozen=True)
class ShuffleNull:
    values: np.ndarray
    scheme: str


def label_shuffle_null(
    X_disc: np.ndarray,
    neg_disc: np.ndarray,
    groups_disc: np.ndarray | None,
    X_eval: np.ndarray,
    neg_eval: np.ndarray,
    n: int,
    seed: int,
    pair_ids: np.ndarray | None = None,
    scheme: ShuffleScheme = "auto",
) -> ShuffleNull:
    """AUROC on the eval set of mean-difference directions refit on shuffled discovery labels.

    Scheme ``auto``: if ``pair_ids`` is given, flip the labels of each pair with probability
    0.5 (preserves pair structure and class counts); else permute labels within each discovery
    group (preserves per-group label counts); with no groups, permute globally. Eval labels are
    never shuffled. The refit direction keeps the orientation implied by its shuffled labels,
    so the raw AUROC is the null statistic.
    """
    Xd = _check_X(X_disc, "X_disc")
    yd = _check_labels(neg_disc, Xd.shape[0])
    Xe = _check_X(X_eval, "X_eval")
    ye = _check_labels(neg_eval, Xe.shape[0])
    if Xd.shape[1] != Xe.shape[1]:
        raise ValueError("X_disc and X_eval have different dimensions")
    if ye.all() or not ye.any():
        raise MissingClassError("eval set needs both classes")
    resolved = _resolve_scheme(scheme, pair_ids, groups_disc)
    rng = _rng(seed, "label_shuffle_null", resolved)
    L = _shuffled_labels(yd, n, rng, resolved, pair_ids, groups_disc)
    D = _mean_diff_rows(Xd, L)
    return ShuffleNull(values=_auroc_columns(Xe @ D.T, ye), scheme=resolved)


@dataclass(frozen=True)
class PermutationNull:
    values: np.ndarray  # AUROC of the FIXED direction under each eval-label relabeling
    scheme: str


def eval_permutation_null(
    scores: np.ndarray,
    is_negative: np.ndarray,
    n: int,
    seed: int,
    pair_ids: np.ndarray | None = None,
    groups: np.ndarray | None = None,
) -> PermutationNull:
    """Permutation null of AUROC for a FIXED direction: eval labels are relabeled, scores kept.

    Protocol v2 direction null. ``scores`` are the eval-item projections onto the already
    fitted direction (nothing is refit). Relabeling scheme: if ``pair_ids`` is given, each pair
    has its two labels swapped with probability 0.5 (every pair must hold exactly one negative
    and one positive, else ``ValueError``); else labels are permuted within each of ``groups``;
    else globally. All schemes preserve class counts. The statistic is the AUROC with the
    direction's own sign (no best-of-both-signs), so the one-sided p-value
    :func:`permutation_p_value` tests "projection is higher on negative items".
    """
    s = _check_scores(scores)
    y = _check_labels(is_negative, s.shape[0])
    if y.all() or not y.any():
        raise MissingClassError("eval permutation null needs both classes")
    if n < 1:
        raise ValueError("n must be >= 1")
    resolved = _resolve_scheme("auto", pair_ids, groups)
    rng = _rng(seed, "eval_permutation_null", resolved)
    L = _shuffled_labels(y, n, rng, resolved, pair_ids, groups)
    n_pos = int(y.sum())
    n_neg = y.shape[0] - n_pos
    if np.any(L.sum(axis=1) != n_pos):  # pragma: no cover - all schemes preserve counts
        raise AssertionError("relabeling changed class counts")
    R = rankdata(s)  # ranks computed once: the direction (and hence the scores) is fixed
    values = (L.astype(np.float64) @ R - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return PermutationNull(values=values, scheme=resolved)


# --------------------------------------------------------------------------------------------
# Cosine
# --------------------------------------------------------------------------------------------


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two vectors (float64). Raises on zero norm or non-finite input."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("cosine inputs contain non-finite values")
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        raise ValueError("cosine undefined for zero-norm vector")
    return float(np.clip(a @ b / (na * nb), -1.0, 1.0))


def cosine_null_random(b: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Signed cosines between ``n`` random isotropic unit vectors and ``b``."""
    b = np.asarray(b, dtype=np.float64).ravel()
    nb = np.linalg.norm(b)
    if not np.isfinite(nb) or nb < 1e-12:
        raise ValueError("b must be finite with non-zero norm")
    R = _random_unit_vectors(n, b.shape[0], _rng(seed, "cosine_null_random"))
    return R @ (b / nb)


def cosine_null_shuffle(
    XA: np.ndarray,
    negA: np.ndarray,
    XB: np.ndarray,
    negB: np.ndarray,
    n: int,
    seed: int,
    pairsA: np.ndarray | None = None,
    groupsA: np.ndarray | None = None,
    groupsB: np.ndarray | None = None,
) -> ShuffleNull:
    """Signed cosines between A and B refit after shuffling labels in BOTH discovery sets.

    A uses pair flips if ``pairsA`` is given, else within-group (``groupsA``) or global
    permutation; B uses within-group (``groupsB``) or global permutation. This null keeps the
    covariance structure of the real activations, so it is stricter than the random-vector null.
    """
    XA = _check_X(XA, "XA")
    XB = _check_X(XB, "XB")
    yA = _check_labels(negA, XA.shape[0])
    yB = _check_labels(negB, XB.shape[0])
    if XA.shape[1] != XB.shape[1]:
        raise ValueError("XA and XB have different dimensions")
    sA = _resolve_scheme("auto", pairsA, groupsA)
    sB = _resolve_scheme("auto", None, groupsB)
    DA = _mean_diff_rows(
        XA, _shuffled_labels(yA, n, _rng(seed, "cos_shuffle_A"), sA, pairsA, groupsA)
    )
    DB = _mean_diff_rows(
        XB, _shuffled_labels(yB, n, _rng(seed, "cos_shuffle_B"), sB, None, groupsB)
    )
    nA = np.linalg.norm(DA, axis=1)
    nB = np.linalg.norm(DB, axis=1)
    if np.any(nA < 1e-12) or np.any(nB < 1e-12):
        raise MissingClassError("a shuffled mean difference has zero norm")
    vals = np.einsum("ij,ij->i", DA, DB) / (nA * nB)
    return ShuffleNull(values=np.clip(vals, -1.0, 1.0), scheme=f"A:{sA},B:{sB}")


# --------------------------------------------------------------------------------------------
# Helpers for gates
# --------------------------------------------------------------------------------------------


def null_p_value(observed: float, null: np.ndarray) -> float:
    """One-sided permutation p-value ``(1 + #(null >= observed)) / (1 + n)``."""
    null = np.asarray(null, dtype=np.float64)
    return float((1 + int(np.sum(null >= observed))) / (1 + null.size))


def permutation_p_value(observed: float, null: PermutationNull | np.ndarray) -> float:
    """One-sided p ``(1 + #(null >= observed)) / (1 + n)``; same formula as :func:`null_p_value`.

    Never 0: the observed labeling counts as one permutation.
    """
    values = null.values if isinstance(null, PermutationNull) else null
    return null_p_value(observed, values)


def feature_baseline_auroc(feature: np.ndarray, is_negative: np.ndarray) -> float:
    """AUROC of a single nuisance feature (e.g. text length, step index) alone.

    Confound check: a direction is uninteresting if a trivial feature discriminates equally
    well. Returned with the ROC convention of :func:`auroc`; compare ``max(a, 1 - a)``.
    """
    return auroc(np.asarray(feature, dtype=np.float64), is_negative)
