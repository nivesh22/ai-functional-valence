from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from functional_valence.probing import metrics as M

D = 24


def _planted(seed: int, n_groups: int = 12, per_group: int = 6, shift: float = 2.5):
    rng = np.random.default_rng(seed)
    u = rng.standard_normal(D)
    u /= np.linalg.norm(u)
    groups = np.repeat([f"g{i}" for i in range(n_groups)], per_group)
    neg = np.tile(np.arange(per_group) % 2 == 0, n_groups)
    X = rng.standard_normal((groups.size, D))
    X[neg] += shift * u
    return X, neg, groups, u


def test_auroc_orientation_and_missing_class():
    s = np.array([0.1, 0.2, 0.8, 0.9])
    neg = np.array([False, False, True, True])
    assert M.auroc(s, neg) == 1.0
    assert M.auroc(-s, neg) == 0.0
    with pytest.raises(M.MissingClassError):
        M.auroc(s, np.ones(4, bool))


def test_fast_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(1)
    S = np.round(rng.standard_normal((50, 5)), 1)
    y = rng.random(50) < 0.4
    fast = M._auroc_columns(S, y)
    ref = [roc_auc_score(y, S[:, k]) for k in range(5)]
    np.testing.assert_allclose(fast, ref)


def test_cluster_bootstrap_covers_truth():
    delta = 1.0
    truth = norm.cdf(delta / np.sqrt(2))
    covered = 0
    for s in range(20):
        rng = np.random.default_rng(100 + s)
        groups = np.repeat(np.arange(30), 6)
        neg = np.tile(np.arange(6) % 2 == 0, 30)
        scores = rng.standard_normal(groups.size) + delta * neg
        lo, hi, boot, skipped = M.cluster_bootstrap_ci(scores, neg, groups, 200, 0.95, seed=s)
        assert skipped == 0 and boot.size == 200
        covered += lo <= truth <= hi
    assert covered >= 16


def test_cluster_bootstrap_counts_single_class_resamples():
    # 3 groups; one group holds every negative -> some resamples lack negatives.
    groups = np.array(["a"] * 4 + ["b"] * 4 + ["c"] * 4)
    neg = np.array([True] * 4 + [False] * 8)
    scores = np.arange(12, dtype=float)
    r = M.cluster_bootstrap_ci(scores, neg, groups, 300, 0.95, seed=0)
    assert r.n_skipped > 0
    assert r.boot.size + r.n_skipped == 300


def test_bootstrap_deterministic():
    X, neg, groups, u = _planted(0)
    s = X @ u
    a = M.cluster_bootstrap_ci(s, neg, groups, 200, 0.95, seed=5)
    b = M.cluster_bootstrap_ci(s, neg, groups, 200, 0.95, seed=5)
    c = M.cluster_bootstrap_ci(s, neg, groups, 200, 0.95, seed=6)
    np.testing.assert_array_equal(a.boot, b.boot)
    assert not np.array_equal(a.boot, c.boot)


def test_bootstrap_mean_ci():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(40), 5)
    v = rng.standard_normal(200) + 3.0
    r = M.cluster_bootstrap_mean_ci(v, groups, 300, 0.95, seed=1)
    assert r.low < 3.0 < r.high


def test_random_direction_null_properties():
    X, neg, groups, u = _planted(0)
    r1 = M.random_direction_null(X, neg, 200, seed=3)
    r2 = M.random_direction_null(X, neg, 200, seed=3)
    np.testing.assert_array_equal(r1.auroc, r2.auroc)
    np.testing.assert_allclose(r1.best_sign, np.maximum(r1.auroc, 1 - r1.auroc))
    np.testing.assert_allclose(r1.abs_dev, np.abs(r1.auroc - 0.5))
    assert (r1.best_sign >= 0.5).all()
    assert M.auroc(X @ u, neg) > r1.quantile(0.95)


def test_label_shuffle_null_schemes_and_determinism():
    X, neg, groups, u = _planted(0)
    Xe, nege, _, _ = _planted(1)
    # use the same planted u for eval
    rng = np.random.default_rng(9)
    Xe = rng.standard_normal(Xe.shape)
    Xe[nege] += 2.5 * u
    a = M.label_shuffle_null(X, neg, groups, Xe, nege, 200, seed=2)
    b = M.label_shuffle_null(X, neg, groups, Xe, nege, 200, seed=2)
    assert a.scheme == "within_group"
    np.testing.assert_array_equal(a.values, b.values)
    g = M.label_shuffle_null(X, neg, None, Xe, nege, 200, seed=2)
    assert g.scheme == "global"
    obs = M.auroc(Xe @ _unit(X, neg), nege)
    assert obs > np.quantile(a.values, 0.95)
    assert abs(np.median(a.values) - 0.5) < 0.15


def _unit(X, neg):
    d = X[neg].mean(0) - X[~neg].mean(0)
    return d / np.linalg.norm(d)


def test_label_shuffle_pairs_preserve_structure():
    rng = np.random.default_rng(0)
    n_pairs = 20
    pair = np.repeat([f"p{i}" for i in range(n_pairs)], 2)
    neg = np.tile([True, False], n_pairs)
    L = M._shuffled_labels(neg, 50, rng, "pairs", pair, None)
    # every pair still has exactly one negative
    assert (L.reshape(50, n_pairs, 2).sum(axis=2) == 1).all()
    X = rng.standard_normal((2 * n_pairs, D))
    r = M.label_shuffle_null(X, neg, None, X, neg, 100, seed=0, pair_ids=pair)
    assert r.scheme == "pairs"
    with pytest.raises(ValueError):
        M.label_shuffle_null(X, neg, None, X, neg, 10, seed=0, pair_ids=np.arange(2 * n_pairs))


def test_cosine_and_nulls():
    a = np.array([1.0, 0.0, 0.0])
    assert M.cosine(a, a) == pytest.approx(1.0)
    assert M.cosine(a, -a) == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        M.cosine(a, np.zeros(3))
    b = np.random.default_rng(0).standard_normal(64)
    n1 = M.cosine_null_random(b, 200, seed=1)
    n2 = M.cosine_null_random(b, 200, seed=1)
    np.testing.assert_array_equal(n1, n2)
    assert abs(n1.mean()) < 0.05 and n1.std() < 0.2

    XA, negA, gA, u = _planted(0)
    XB, negB, gB, _ = _planted(1)
    s1 = M.cosine_null_shuffle(XA, negA, XB, negB, 200, seed=4, groupsA=gA, groupsB=gB)
    s2 = M.cosine_null_shuffle(XA, negA, XB, negB, 200, seed=4, groupsA=gA, groupsB=gB)
    np.testing.assert_array_equal(s1.values, s2.values)
    assert np.all(np.abs(s1.values) <= 1.0)


def test_p_value_and_feature_baseline():
    null = np.array([0.1, 0.2, 0.3, 0.9])
    assert M.null_p_value(0.95, null) == pytest.approx(1 / 5)
    assert M.null_p_value(0.25, null) == pytest.approx(3 / 5)
    length = np.array([10, 11, 30, 31])
    neg = np.array([False, False, True, True])
    assert M.feature_baseline_auroc(length, neg) == 1.0
