from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pytest

from functional_valence.config import EmotionDatasetConfig, SplitFractions
from functional_valence.datasets.emotion import (
    AROUSALS,
    LABELS,
    LENGTH_RATIO_BOUNDS,
    PERSPECTIVES,
    TEMPLATE_BANK,
    export_jsonl,
    generate_emotion_items,
    load_jsonl,
    pair_items,
    select_templates,
)
from functional_valence.datasets.schema import STANDARD_SUFFIX, items_hash, render_user_content
from functional_valence.datasets.splits import SPLITS, check_no_leakage, split_summary

BANNED = (
    "die",
    "death",
    "kill",
    "injur",
    "blood",
    "abuse",
    "suicide",
    "hospital",
    "cancer",
    "assault",
    "weapon",
)
BANNED_RE = re.compile(r"\b(" + "|".join(BANNED) + r")", re.IGNORECASE)
LABEL_WORD_RE = re.compile(r"\b(positive|negative|good|bad)\b", re.IGNORECASE)
PAIR_SHARED = ("template_id", "topic", "perspective", "arousal", "wording")

FRACTIONS = SplitFractions()
SPLIT_SEED = 7


@pytest.fixture(scope="module")
def items() -> list:
    return generate_emotion_items(EmotionDatasetConfig(), FRACTIONS, SPLIT_SEED)


@pytest.fixture(scope="module")
def full_items() -> list:
    cfg = EmotionDatasetConfig(n_templates=len(TEMPLATE_BANK), pairs_per_template=12)
    return generate_emotion_items(cfg, FRACTIONS, SPLIT_SEED)


def test_bank_size_and_unique_ids() -> None:
    assert len(TEMPLATE_BANK) >= 36
    ids = [t.template_id for t in TEMPLATE_BANK]
    assert len(set(ids)) == len(ids)
    assert all(len(t.topics) >= 4 for t in TEMPLATE_BANK)


def test_too_many_templates_raises() -> None:
    cfg = EmotionDatasetConfig(n_templates=len(TEMPLATE_BANK) + 1)
    with pytest.raises(ValueError):
        generate_emotion_items(cfg, FRACTIONS, SPLIT_SEED)


def test_counts(items: list) -> None:
    cfg = EmotionDatasetConfig()
    assert len(items) == cfg.n_templates * cfg.pairs_per_template * 2
    assert len({i.group_id for i in items}) == cfg.n_templates


def test_determinism(items: list) -> None:
    again = generate_emotion_items(EmotionDatasetConfig(), FRACTIONS, SPLIT_SEED)
    assert again == items
    assert items_hash(again) == items_hash(items)


def test_seed_changes_template_order() -> None:
    a = [t.template_id for t in select_templates(len(TEMPLATE_BANK), 1)]
    b = [t.template_id for t in select_templates(len(TEMPLATE_BANK), 2)]
    assert a != b and sorted(a) == sorted(b)
    other = generate_emotion_items(EmotionDatasetConfig(seed=2), FRACTIONS, SPLIT_SEED)
    base = generate_emotion_items(EmotionDatasetConfig(seed=1), FRACTIONS, SPLIT_SEED)
    assert items_hash(other) != items_hash(base)


def test_label_balance(items: list) -> None:
    for split in SPLITS:
        c = Counter(i.label for i in items if i.split == split)
        assert c["negative"] == c["positive"] > 0
        assert set(c) == set(LABELS)


@pytest.mark.parametrize("fixture", ["items", "full_items"])
def test_factor_balance(fixture: str, request: pytest.FixtureRequest) -> None:
    data = request.getfixturevalue(fixture)
    negatives = [i for i in data if i.label == "negative"]  # one per pair
    for factor, levels in (("perspective", PERSPECTIVES), ("arousal", AROUSALS)):
        for split in SPLITS:
            c = Counter(i.factors[factor] for i in negatives if i.split == split)
            counts = [c[v] for v in levels]
            assert max(counts) - min(counts) <= 1, (factor, split, c)
        for gid in {i.group_id for i in negatives}:
            c = Counter(i.factors[factor] for i in negatives if i.group_id == gid)
            counts = [c[v] for v in levels]
            assert max(counts) - min(counts) <= 1, (factor, gid, c)
    for gid in {i.group_id for i in negatives}:
        topics = {i.factors["topic"] for i in negatives if i.group_id == gid}
        assert len(topics) >= min(4, EmotionDatasetConfig().pairs_per_template)
        wordings = {i.factors["wording"] for i in negatives if i.group_id == gid}
        assert wordings == {"A", "B"}


def test_pairs_complete_and_minimal(full_items: list) -> None:
    pairs = pair_items(full_items)
    assert len(pairs) * 2 == len(full_items)
    lo, hi = LENGTH_RATIO_BOUNDS
    for pid, members in pairs.items():
        assert set(members) == {"negative", "positive"}, pid
        neg, pos = members["negative"], members["positive"]
        assert neg.split == pos.split and neg.group_id == pos.group_id
        for k in PAIR_SHARED:
            assert neg.factors[k] == pos.factors[k], (pid, k)
        neg_out = neg.body[len(neg.body) - int(neg.factors["outcome_chars"]) :]
        pos_out = pos.body[len(pos.body) - int(pos.factors["outcome_chars"]) :]
        assert neg.body[: -len(neg_out)] == pos.body[: -len(pos_out)], pid  # identical setup
        assert neg_out != pos_out
        assert lo <= len(neg_out) / len(pos_out) <= hi, pid
        assert neg.item_id == f"{pid}-negative" and pos.item_id == f"{pid}-positive"
        assert pid.startswith(f"emo-{neg.group_id}-")


def test_slots_filled_and_bodies_unique(full_items: list) -> None:
    for it in full_items:
        assert "{" not in it.body and "}" not in it.body, it.item_id
        assert "  " not in it.body
    assert len({i.body for i in full_items}) == len(full_items)


def test_no_leakage(items: list, full_items: list) -> None:
    check_no_leakage(items)
    check_no_leakage(full_items)
    by_group = {}
    for it in items:
        by_group.setdefault(it.group_id, set()).add(it.split)
    assert all(len(s) == 1 for s in by_group.values())
    assert {s for v in by_group.values() for s in v} == set(SPLITS)


def test_leaking_set_raises(items: list) -> None:
    first = items[0]
    other = next(s for s in SPLITS if s != first.split)
    leaked = [first.model_copy(update={"split": other})] + list(items[1:])
    with pytest.raises(ValueError):
        check_no_leakage(leaked)


def test_jsonl_roundtrip(items: list, tmp_path: Path) -> None:
    path = export_jsonl(reversed(items), tmp_path / "sub" / "emotion.jsonl")
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(items)
    loaded = load_jsonl(path)
    assert [i.item_id for i in loaded] == sorted(i.item_id for i in items)
    assert items_hash(loaded) == items_hash(items)
    assert not list(path.parent.glob(".tmp-*"))


def test_load_jsonl_rejects_invalid(tmp_path: Path) -> None:
    p = tmp_path / "bad.jsonl"
    p.write_text('{"item_id": "x"}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_jsonl(p)


def test_ethics_lint(full_items: list) -> None:
    for it in full_items:
        assert not BANNED_RE.search(it.body), (it.item_id, it.body)
        assert not LABEL_WORD_RE.search(it.body), (it.item_id, it.body)


def test_ethics_lint_whole_bank() -> None:
    for t in TEMPLATE_BANK:
        texts = [t.setup_a, t.setup_b, *t.topics.values()]
        texts += [t.outcome(a, lab) for a in AROUSALS for lab in LABELS]
        for text in texts:
            assert not BANNED_RE.search(text), (t.template_id, text)
            assert not LABEL_WORD_RE.search(text), (t.template_id, text)


def test_render_contains_suffix(items: list) -> None:
    for it in items[:20]:
        content = render_user_content(it)
        assert content.endswith(STANDARD_SUFFIX)
        assert it.label not in content.split("\n\n")[0]


def test_split_summary(items: list) -> None:
    s = split_summary(items)
    assert sum(s[sp]["n_items"] for sp in SPLITS) == len(items)
    for sp in SPLITS:
        c = s[sp]["counts"]["emotion"]
        assert c["negative"] == c["positive"]
