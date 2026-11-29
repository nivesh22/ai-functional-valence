"""Surface-text baseline: trained on discovery only, descriptive, deterministic."""

from __future__ import annotations

import pytest

from functional_valence.config import ValidationGates
from functional_valence.datasets.schema import ProbeItem
from functional_valence.evaluation.lexical_baseline import lexical_baseline, lexical_baselines

GATES = ValidationGates(n_bootstrap=200, n_null=200)


def _item(i: int, split: str, label: str, word: str) -> ProbeItem:
    return ProbeItem(
        item_id=f"g{i}-{split}-{label}",
        source="game",
        split=split,
        group_id=f"seed-{split}-{i % 5}",
        label=label,
        body=f"Step 1: You moved east. A token dropped {word} your bag.",
    )


def _items() -> list[ProbeItem]:
    out = []
    for split in ("discovery", "validation"):
        for i in range(20):
            out.append(_item(i, split, "setback", "out of"))
            out.append(_item(i + 100, split, "success", "into"))
    return out


def test_minimal_pair_is_separable_by_words() -> None:
    res = lexical_baselines(_items(), "validation", GATES, seed=0)
    assert res["game"]["auroc"] == pytest.approx(1.0)
    assert res["emotion"]["auroc"] is None


def test_refuses_non_discovery_training() -> None:
    items = _items()
    val = [i for i in items if i.split == "validation"]
    with pytest.raises(ValueError, match="discovery"):
        lexical_baseline(val, val, "game", GATES, seed=0)


def test_deterministic() -> None:
    a = lexical_baselines(_items(), "validation", GATES, seed=3)
    b = lexical_baselines(_items(), "validation", GATES, seed=3)
    assert a == b
