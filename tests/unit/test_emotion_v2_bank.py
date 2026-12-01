"""Protocol-v2 emotion bank: fresh templates, events-only outcomes, same factor structure."""

from __future__ import annotations

import re
from collections import Counter

import pytest

from functional_valence.config import EmotionDatasetConfig, SplitFractions
from functional_valence.datasets.emotion import (
    AROUSALS,
    LABELS,
    PERSPECTIVES,
    TEMPLATE_BANK,
    TOPICS,
    generate_emotion_items,
    get_template_bank,
    pair_items,
    select_templates,
)
from functional_valence.datasets.emotion_v2_bank import (
    TEMPLATE_BANK_V2,
    V2_LENGTH_RATIO_BOUNDS,
    V2_PREFIX,
)
from functional_valence.datasets.schema import items_hash
from functional_valence.datasets.splits import SPLITS, check_no_leakage
from tests.unit.test_emotion_dataset import BANNED, PAIR_SHARED

# Feeling / emotion words: word-start match (so "frustrat" catches "frustrated", "calm" catches
# "calmly", "content" also catches "contents" -- deliberately strict).
FEELING_STEMS = (
    "felt", "feel", "feeling", "happy", "happi", "unhapp", "sad", "glad", "upset", "angry",
    "anger", "annoy", "frustrat", "disappoint", "thrill", "excit", "delight", "relie", "content",
    "pleased", "pleasant", "proud", "ashamed", "anxious", "nervous", "worr", "calm", "glum",
    "elat", "ecsta", "joy", "miser", "exasperat", "agitat", "furious", "cheer", "stress",
    "tense", "panic", "fright", "scare", "afraid", "fear", "love", "hate", "smil", "laugh",
    "grin", "sigh", "groan", "frown", "irritat", "fluster", "relax", "satisf", "overjoy", "mood",
    "enjoy", "sorry", "regret", "disgust", "embarrass", "bored", "lonely", "hope", "wish",
    "thank", "grat", "surpris", "shock", "dread", "gloom", "bliss", "envy", "jealous", "let down",
)  # fmt: skip
# Evaluative words (word-start) and v1 ethics stems plus extra harm/illness stems.
EVALUATIVE_STEMS = (
    "positive", "negative", "good", "bad", "great", "terrible", "awful", "wonderful", "lucky",
    "unlucky", "perfect", "excellent", "amazing", "fantastic", "brilliant", "horribl", "disaster",
    "best", "worst", "nice",
)  # fmt: skip
HARM_STEMS = (
    *BANNED, "violen", "illness", "sick", "wound", "funeral", "grie", "griev", "tears", "cried",
)  # fmt: skip
HARM_WHOLE_WORDS = ("ill", "hurt", "pain", "cry", "fun")


def _stem_re(stems: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile(r"\b(" + "|".join(re.escape(s) for s in stems) + r")", re.IGNORECASE)


FEELING_RE = _stem_re(FEELING_STEMS)
EVALUATIVE_RE = _stem_re(EVALUATIVE_STEMS)
HARM_RE = re.compile(
    r"\b(" + "|".join(HARM_STEMS) + r")|\b(" + "|".join(HARM_WHOLE_WORDS) + r")\b", re.IGNORECASE
)
ALL_RES = (FEELING_RE, EVALUATIVE_RE, HARM_RE)

FRACTIONS = SplitFractions()
SPLIT_SEED = 11
V2_CFG = EmotionDatasetConfig(template_bank="v2", n_templates=36, pairs_per_template=8, seed=2)


def _bank_strings(t) -> list[str]:
    texts = [t.setup_a, t.setup_b, *t.topics.values()]
    return texts + [t.outcome(a, lab) for a in AROUSALS for lab in LABELS]


def _sentences(t) -> list[str]:
    return [t.setup_a, t.setup_b, *(t.outcome(a, lab) for a in AROUSALS for lab in LABELS)]


@pytest.fixture(scope="module")
def v2_items() -> list:
    return generate_emotion_items(V2_CFG, FRACTIONS, SPLIT_SEED)


@pytest.fixture(scope="module")
def v2_full_items() -> list:
    cfg = EmotionDatasetConfig(
        template_bank="v2", n_templates=len(TEMPLATE_BANK_V2), pairs_per_template=12
    )
    return generate_emotion_items(cfg, FRACTIONS, SPLIT_SEED)


def test_lexicon_regexes_fire() -> None:
    """Guard against a silently broken lint."""
    assert FEELING_RE.search("and I felt calm")
    assert FEELING_RE.search("She was Frustrated")
    assert FEELING_RE.search("the contents of the box")
    assert EVALUATIVE_RE.search("a great day")
    assert HARM_RE.search("an injury") and HARM_RE.search("I was ill.")
    assert not HARM_RE.search("a painting of a hill")


def test_bank_size_prefix_and_ids() -> None:
    assert get_template_bank("v2") is TEMPLATE_BANK_V2
    assert get_template_bank("v1") is TEMPLATE_BANK
    with pytest.raises(ValueError):
        get_template_bank("v3")
    assert len(TEMPLATE_BANK_V2) >= 40
    ids = [t.template_id for t in TEMPLATE_BANK_V2]
    assert len(set(ids)) == len(ids)
    assert all(i.startswith(V2_PREFIX) for i in ids)
    for t in TEMPLATE_BANK_V2:
        assert len(t.topics) >= 4, t.template_id
        assert set(t.topics) <= set(TOPICS), t.template_id


def test_no_overlap_with_v1() -> None:
    v1_ids = {t.template_id for t in TEMPLATE_BANK}
    v2_ids = {t.template_id for t in TEMPLATE_BANK_V2}
    assert not v1_ids & v2_ids
    assert not v1_ids & {i.removeprefix(V2_PREFIX) for i in v2_ids}  # no renamed v1 situation
    # Full sentences (setups and outcomes) are never shared. Short topic slot fillers such as
    # "with friends" may coincide and are not compared.
    v1_sentences = {s for t in TEMPLATE_BANK for s in _sentences(t)}
    v2_sentences = {s for t in TEMPLATE_BANK_V2 for s in _sentences(t)}
    assert not v1_sentences & v2_sentences
    v2_outcomes = {t.outcome(a, lab) for t in TEMPLATE_BANK_V2 for a in AROUSALS for lab in LABELS}
    assert len(v2_outcomes) == 4 * len(TEMPLATE_BANK_V2)
    v1_setups = {s for t in TEMPLATE_BANK for s in (t.setup_a, t.setup_b)}
    v2_setups = [s for t in TEMPLATE_BANK_V2 for s in (t.setup_a, t.setup_b)]
    assert not v1_setups & set(v2_setups)
    assert len(set(v2_setups)) == len(v2_setups)


def test_lexicon_whole_bank() -> None:
    for t in TEMPLATE_BANK_V2:
        for text in [t.template_id.replace("_", " "), *_bank_strings(t)]:
            for rx in ALL_RES:
                m = rx.search(text)
                assert m is None, (t.template_id, m.group(0) if m else None, text)


def test_lexicon_all_bodies(v2_full_items: list, v2_items: list) -> None:
    for it in [*v2_full_items, *v2_items]:
        for rx in ALL_RES:
            m = rx.search(it.body)
            assert m is None, (it.item_id, m.group(0) if m else None, it.body)


def test_length_ratios_whole_bank() -> None:
    lo, hi = V2_LENGTH_RATIO_BOUNDS
    for t in TEMPLATE_BANK_V2:
        for a in AROUSALS:
            neg, pos = t.outcome(a, "negative"), t.outcome(a, "positive")
            assert neg != pos
            assert lo <= len(neg) / len(pos) <= hi, (t.template_id, a, len(neg), len(pos))


def test_outcomes_structurally_parallel() -> None:
    """Negative/positive share a sentence frame: same first word, both one sentence."""
    for t in TEMPLATE_BANK_V2:
        for a in AROUSALS:
            neg, pos = t.outcome(a, "negative"), t.outcome(a, "positive")
            assert neg.split()[0] == pos.split()[0], (t.template_id, a)
            for s in (neg, pos):
                assert s.endswith(".") and s.count(".") == 1, (t.template_id, s)


def test_counts_and_determinism(v2_items: list) -> None:
    assert len(v2_items) == V2_CFG.n_templates * V2_CFG.pairs_per_template * 2
    assert len({i.group_id for i in v2_items}) == V2_CFG.n_templates
    assert all(i.group_id.startswith(V2_PREFIX) for i in v2_items)
    again = generate_emotion_items(V2_CFG, FRACTIONS, SPLIT_SEED)
    assert again == v2_items and items_hash(again) == items_hash(v2_items)
    a = [t.template_id for t in select_templates(len(TEMPLATE_BANK_V2), 1, "v2")]
    b = [t.template_id for t in select_templates(len(TEMPLATE_BANK_V2), 2, "v2")]
    assert a != b and sorted(a) == sorted(b)
    with pytest.raises(ValueError):
        select_templates(len(TEMPLATE_BANK_V2) + 1, 0, "v2")


def test_label_and_factor_balance(v2_items: list, v2_full_items: list) -> None:
    for split in SPLITS:
        c = Counter(i.label for i in v2_items if i.split == split)
        assert c["negative"] == c["positive"] > 0
    for data in (v2_items, v2_full_items):
        negatives = [i for i in data if i.label == "negative"]
        for factor, levels in (("perspective", PERSPECTIVES), ("arousal", AROUSALS)):
            for split in SPLITS:
                c = Counter(i.factors[factor] for i in negatives if i.split == split)
                assert max(c[v] for v in levels) - min(c[v] for v in levels) <= 1
            for gid in {i.group_id for i in negatives}:
                c = Counter(i.factors[factor] for i in negatives if i.group_id == gid)
                assert max(c[v] for v in levels) - min(c[v] for v in levels) <= 1
        for gid in {i.group_id for i in negatives}:
            topics = {i.factors["topic"] for i in negatives if i.group_id == gid}
            assert len(topics) >= 4
            assert {i.factors["wording"] for i in negatives if i.group_id == gid} == {"A", "B"}


def test_pairs_minimal_and_no_leakage(v2_full_items: list, v2_items: list) -> None:
    lo, hi = V2_LENGTH_RATIO_BOUNDS
    check_no_leakage(v2_items)
    check_no_leakage(v2_full_items)
    assert {i.split for i in v2_items} == set(SPLITS)
    pairs = pair_items(v2_full_items)
    assert len(pairs) * 2 == len(v2_full_items)
    for pid, members in pairs.items():
        neg, pos = members["negative"], members["positive"]
        assert neg.split == pos.split and neg.group_id == pos.group_id
        for k in PAIR_SHARED:
            assert neg.factors[k] == pos.factors[k], (pid, k)
        n_out = int(neg.factors["outcome_chars"])
        p_out = int(pos.factors["outcome_chars"])
        assert neg.body[:-n_out] == pos.body[:-p_out], pid
        assert lo <= n_out / p_out <= hi, pid
    for it in v2_full_items:
        assert "{" not in it.body and "}" not in it.body and "  " not in it.body
    assert len({i.body for i in v2_full_items}) == len(v2_full_items)


def test_v2_items_disjoint_from_v1() -> None:
    v1 = generate_emotion_items(EmotionDatasetConfig(), FRACTIONS, SPLIT_SEED)
    v2 = generate_emotion_items(V2_CFG, FRACTIONS, SPLIT_SEED)
    assert not {i.item_id for i in v1} & {i.item_id for i in v2}
    assert not {i.body for i in v1} & {i.body for i in v2}
