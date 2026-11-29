"""Protocol-v2 eval-permutation null: direction fixed, eval labels permuted (synthetic inputs)."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from functional_valence.probing import metrics as M


def _paired(seed: int, n_pairs: int = 40, shift: float = 0.0, n_groups: int = 10):
    """Scores for n_pairs (negative, positive) pairs with a shared per-pair offset."""
    rng = np.random.default_rng(seed)
    base = np.repeat(rng.standard_normal(n_pairs), 2)
    neg = np.tile([True, False], n_pairs)
    scores = base + rng.standard_normal(2 * n_pairs) + shift * neg
    pairs = np.repeat([f"p{i}" for i in range(n_pairs)], 2)
    groups = np.repeat([f"g{i % n_groups}" for i in range(n_pairs)], 2)
    return scores, neg, pairs, groups


def _grouped(seed: int, n_groups: int = 20, per_group: int = 6, shift: float = 0.0):
    rng = np.random.default_rng(seed)
    groups = np.repeat([f"g{i}" for i in range(n_groups)], per_group)
    neg = rng.random(groups.size) < 0.4
    neg[::per_group] = True  # both classes present overall
    neg[1::per_group] = False
    scores = np.repeat(rng.standard_normal(n_groups), per_group) + rng.standard_normal(groups.size)
    return scores + shift * neg, neg, groups


@pytest.mark.parametrize("scheme", ["pairs", "within_group", "global"])
def test_planted_signal_gives_small_p(scheme: str) -> None:
    s, neg, pairs, groups = _paired(0, shift=3.0)
    kw = {"pairs": {"pair_ids": pairs}, "within_group": {"groups": groups}, "global": {}}[scheme]
    null = M.eval_permutation_null(s, neg, 500, seed=1, **kw)
    assert null.scheme == scheme and null.values.shape == (500,)
    obs = M.auroc(s, neg)
    p = M.permutation_p_value(obs, null)
    assert obs > 0.8 and p == pytest.approx(1 / 501)  # never 0
    # Null is centred on chance.
    assert abs(float(np.mean(null.values)) - 0.5) < 0.03


def test_statistic_keeps_the_direction_sign() -> None:
    s, neg, pairs, _ = _paired(0, shift=3.0)
    null = M.eval_permutation_null(-s, neg, 300, seed=1, pair_ids=pairs)
    obs = M.auroc(-s, neg)  # reversed direction: AUROC well below 0.5
    assert obs < 0.2 and M.permutation_p_value(obs, null) > 0.95  # no best-of-both-signs


@pytest.mark.parametrize("scheme", ["pairs", "within_group"])
def test_null_data_p_roughly_uniform(scheme: str) -> None:
    ps = []
    for seed in range(60):
        if scheme == "pairs":
            s, neg, pairs, _ = _paired(100 + seed)
            null = M.eval_permutation_null(s, neg, 200, seed=seed, pair_ids=pairs)
        else:
            s, neg, groups = _grouped(100 + seed)
            null = M.eval_permutation_null(s, neg, 200, seed=seed, groups=groups)
        ps.append(M.permutation_p_value(M.auroc(s, neg), null))
    ps_arr = np.asarray(ps)
    assert np.mean(ps_arr < 0.05) <= 0.15  # nominal 5%
    assert 0.35 < float(np.mean(ps_arr)) < 0.65  # roughly uniform


def test_pair_flip_requires_valid_pairs() -> None:
    s, neg, pairs, _ = _paired(0)
    bad_labels = neg.copy()
    bad_labels[1] = True  # pair p0 now has two negatives
    with pytest.raises(ValueError, match="one negative and one positive"):
        M.eval_permutation_null(s, bad_labels, 10, seed=0, pair_ids=pairs)
    triple = pairs.copy()
    triple[2] = "p0"  # pair p0 now has three members
    with pytest.raises(ValueError, match="one negative and one positive"):
        M.eval_permutation_null(s, neg, 10, seed=0, pair_ids=triple)
    with pytest.raises(M.MissingClassError):
        M.eval_permutation_null(s, np.ones_like(neg), 10, seed=0)


def test_deterministic_and_seed_sensitive() -> None:
    s, neg, pairs, groups = _paired(3, shift=0.5)
    a = M.eval_permutation_null(s, neg, 200, seed=7, pair_ids=pairs)
    b = M.eval_permutation_null(s, neg, 200, seed=7, pair_ids=pairs)
    c = M.eval_permutation_null(s, neg, 200, seed=8, pair_ids=pairs)
    np.testing.assert_array_equal(a.values, b.values)
    assert not np.array_equal(a.values, c.values)
    g1 = M.eval_permutation_null(s, neg, 200, seed=7, groups=groups)
    g2 = M.eval_permutation_null(s, neg, 200, seed=7, groups=groups)
    np.testing.assert_array_equal(g1.values, g2.values)


def test_values_match_sklearn_on_the_same_relabelings() -> None:
    s, neg, groups = _grouped(5)
    s = np.round(s, 1)  # ties
    null = M.eval_permutation_null(s, neg, 20, seed=2, groups=groups)
    rng = M._rng(2, "eval_permutation_null", "within_group")
    L = M._shuffled_labels(neg, 20, rng, "within_group", None, groups)
    ref = [roc_auc_score(row, s) for row in L]
    np.testing.assert_allclose(null.values, ref)
    # within-group relabelings preserve per-group label counts
    for row in L:
        for g in np.unique(groups):
            assert row[groups == g].sum() == neg[groups == g].sum()


def test_permutation_p_value_formula() -> None:
    null = M.PermutationNull(values=np.array([0.4, 0.5, 0.6, 0.7]), scheme="global")
    assert M.permutation_p_value(0.6, null) == pytest.approx((1 + 2) / 5)
    assert M.permutation_p_value(0.6, null.values) == M.null_p_value(0.6, null.values)
