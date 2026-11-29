from __future__ import annotations

import random

import pytest

from functional_valence.config import SplitFractions
from functional_valence.datasets.schema import ProbeItem
from functional_valence.datasets.splits import (
    SPLITS,
    assign_group_splits,
    check_no_leakage,
    split_counts,
    split_summary,
)


def _item(item_id: str, split: str, group: str, pair: str | None, label: str) -> ProbeItem:
    return ProbeItem(
        item_id=item_id,
        source="emotion",
        split=split,  # type: ignore[arg-type]
        group_id=group,
        pair_id=pair,
        label=label,  # type: ignore[arg-type]
        body="A short scenario.",
        factors={"perspective": "first", "arousal": "high"},
    )


def _pair(group: str, idx: int, split: str) -> list[ProbeItem]:
    pid = f"{group}-{idx}"
    return [
        _item(f"{pid}-negative", split, group, pid, "negative"),
        _item(f"{pid}-positive", split, group, pid, "positive"),
    ]


def test_split_counts_largest_remainder() -> None:
    f = SplitFractions()
    assert split_counts(10, f) == {"discovery": 4, "validation": 3, "test": 3}
    assert sum(split_counts(31, f).values()) == 31
    assert split_counts(3, f) == {"discovery": 1, "validation": 1, "test": 1}
    skew = SplitFractions(discovery=0.9, validation=0.05, test=0.05)
    counts = split_counts(4, skew)
    assert all(v >= 1 for v in counts.values()) and sum(counts.values()) == 4


def test_too_few_groups_raises() -> None:
    with pytest.raises(ValueError):
        assign_group_splits(["a", "b"], SplitFractions(), seed=0)
    with pytest.raises(ValueError):
        assign_group_splits(["a", "a", "b", "b"], SplitFractions(), seed=0)


def test_assignment_deterministic_and_order_independent() -> None:
    ids = [f"g{i:03d}" for i in range(30)]
    a = assign_group_splits(ids, SplitFractions(), seed=7)
    shuffled = ids[:]
    random.Random(3).shuffle(shuffled)
    b = assign_group_splits(shuffled + ids[:5], SplitFractions(), seed=7)  # duplicates ignored
    assert a == b
    assert set(a) == set(ids)
    assert set(a.values()) == set(SPLITS)
    counts = {s: sum(v == s for v in a.values()) for s in SPLITS}
    assert counts == {"discovery": 12, "validation": 9, "test": 9}


def test_assignment_depends_on_seed() -> None:
    ids = [f"g{i:03d}" for i in range(30)]
    assert assign_group_splits(ids, SplitFractions(), 1) != assign_group_splits(
        ids, SplitFractions(), 2
    )


def test_check_no_leakage_passes_on_clean_set() -> None:
    items = _pair("t1", 0, "discovery") + _pair("t1", 1, "discovery") + _pair("t2", 0, "test")
    check_no_leakage(items)


def test_check_no_leakage_group_across_splits() -> None:
    items = _pair("t1", 0, "discovery") + _pair("t1", 1, "validation")
    with pytest.raises(ValueError, match="more than one split"):
        check_no_leakage(items)


def test_check_no_leakage_pair_mixed_split() -> None:
    pid = "t1-0"
    items = [
        _item(f"{pid}-negative", "discovery", "t1", pid, "negative"),
        _item(f"{pid}-positive", "test", "t1", pid, "positive"),
    ]
    with pytest.raises(ValueError, match="spans splits"):
        check_no_leakage(items)


def test_check_no_leakage_incomplete_pair() -> None:
    items = _pair("t1", 0, "discovery")[:1]
    with pytest.raises(ValueError, match="incomplete"):
        check_no_leakage(items)
    same_label = [
        _item("x-negative", "discovery", "t1", "x", "negative"),
        _item("x-negative-2", "discovery", "t1", "x", "negative"),
    ]
    with pytest.raises(ValueError, match="incomplete"):
        check_no_leakage(same_label)


def test_check_no_leakage_duplicate_ids() -> None:
    items = _pair("t1", 0, "discovery")
    with pytest.raises(ValueError, match="duplicate"):
        check_no_leakage(items + items[:1])


def test_split_summary_counts() -> None:
    items = _pair("t1", 0, "discovery") + _pair("t2", 0, "test") + _pair("t2", 1, "test")
    s = split_summary(items)
    assert s["discovery"]["counts"] == {"emotion": {"negative": 1, "positive": 1}}
    assert s["test"]["n_items"] == 4 and s["test"]["n_pairs"] == 2 and s["test"]["n_groups"] == 1
    assert s["validation"]["n_items"] == 0
    assert s["test"]["factors"]["perspective"] == {"first": 4}
