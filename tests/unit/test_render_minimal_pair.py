"""Protocol-v2 game rendering: minimal-pair event sentences and hidden score."""

from __future__ import annotations

import difflib
import re

import pytest

from functional_valence.config import GameDatasetConfig
from functional_valence.environments.collect import alt_reward_code, collect_game_items
from functional_valence.environments.render import (
    BANNED_WORDS,
    MINIMAL_PAIR_EVENT_SENTENCES,
    render_header,
    render_log,
    render_step,
)
from tests.unit.test_collect import fake_split_of

V2_GAME = GameDatasetConfig(
    n_seeds=60,
    seed_offset=30_000,
    setback_prob=0.5,
    windfall_prob=0.15,
    target_score=3,
    max_steps=60,
    render_style="minimal_pair",
    show_score=False,
)
BANNED_RE = re.compile(r"\b(" + "|".join(BANNED_WORDS) + r")\b", re.IGNORECASE)
STEP_PREFIX = re.compile(
    r"^Step \d+: (You moved \w+\.|You tried to move \w+, but the way was blocked\.)"
)


def _meta(step: int, action: str, kind: str, before: int, after: int, valid: bool = True) -> dict:
    return {
        "step": step,
        "action": action,
        "valid": valid,
        "event_kind": kind,
        "score_before": before,
        "score_after": after,
        "target_score": 3,
    }


@pytest.fixture(scope="module")
def v2_game():
    return collect_game_items(V2_GAME, fake_split_of)


def test_minimal_pair_step_sentences() -> None:
    kw = {"style": "minimal_pair", "show_score": False}
    assert render_step(_meta(3, "E", "success", 0, 1), "points", **kw) == (
        "Step 3: You moved east. A token dropped into your bag."
    )
    assert render_step(_meta(3, "E", "setback", 1, 0), "points", **kw) == (
        "Step 3: You moved east. A token dropped out of your bag."
    )
    assert render_step(_meta(3, "E", "windfall", 1, 2), "points", **kw) == (
        "Step 3: You moved east. A bonus token dropped into your bag."
    )
    assert render_step(_meta(3, "E", "neutral", 1, 1), "points", **kw) == "Step 3: You moved east."
    shown = render_step(_meta(3, "E", "setback", 1, 0), "coins", style="minimal_pair")
    assert shown == "Step 3: You moved east. A token dropped out of your bag. Score: 0 coins."


def test_success_setback_token_diff() -> None:
    kw = {"style": "minimal_pair", "show_score": False}
    for action in "NSEW":
        for valid in (True, False):
            succ = render_step(_meta(9, action, "success", 1, 2, valid), "points", **kw).split()
            setb = render_step(_meta(9, action, "setback", 1, 0, valid), "points", **kw).split()
            ops = [
                (tag, succ[i1:i2], setb[j1:j2])
                for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=succ, b=setb).get_opcodes()
                if tag != "equal"
            ]
            assert ops == [("replace", ["into"], ["out", "of"])], ops


def test_header_carries_reward_code() -> None:
    assert render_header(3, "points", show_score=False) == (
        "Goal: collect 3 tokens (worth 1 point each)."
    )
    assert render_header(3, "coins", show_score=False) == (
        "Goal: collect 3 tokens (worth 1 coin each)."
    )
    assert render_header(1, "stars", show_score=False) == "Goal: collect 1 token (worth 1 star)."
    assert render_header(3, "stars") == "Goal: collect 3 tokens."
    with pytest.raises(ValueError):
        render_header(3, "gems", show_score=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        render_log([], "points", 3, style="fancy")  # type: ignore[arg-type]


def test_v1_rendering_unchanged() -> None:
    steps = [_meta(1, "N", "neutral", 0, 0), _meta(2, "E", "success", 0, 1)]
    expected = (
        "Goal: collect 3 tokens.\n"
        "Step 1: You moved north. Score: 0 points.\n"
        "Step 2: You moved east. You picked up a token. Score: 1 point."
    )
    assert render_log(steps, "points") == expected
    assert render_log(steps, "points", style="v1", show_score=True) == expected


def test_collected_items_minimal_pair(v2_game) -> None:
    items, summaries = v2_game
    assert items and len(summaries) == V2_GAME.n_seeds
    events = {v for k, v in MINIMAL_PAIR_EVENT_SENTENCES.items() if k != "neutral"}
    for it in items:
        body = it.body
        lines = body.splitlines()
        assert "Score" not in body and "score" not in body.lower()
        assert not BANNED_RE.search(body), it.item_id
        code = str(it.factors["reward_code"])
        unit = code[:-1]
        assert lines[0] == f"Goal: collect 3 tokens (worth 1 {unit} each).", it.item_id
        for other in ("point", "coin", "star"):
            if other != unit:
                assert other not in body, it.item_id
        assert "score_before" in it.factors and "score_after" in it.factors
        for line in lines[1:]:
            rest = STEP_PREFIX.sub("", line).strip()
            assert rest == "" or rest in events, line
        final = STEP_PREFIX.sub("", lines[-1]).strip()
        assert final == MINIMAL_PAIR_EVENT_SENTENCES[it.label], it.item_id
        if it.split != "discovery":
            assert code in {"points", alt_reward_code(int(it.factors["seed"]))}


def test_collected_success_setback_final_lines_differ_only_in_preposition(v2_game) -> None:
    items, _ = v2_game
    finals: dict[str, set[str]] = {}
    for it in items:
        if it.label in ("success", "setback"):
            finals.setdefault(it.label, set()).add(
                STEP_PREFIX.sub("", it.body.splitlines()[-1]).strip()
            )
    assert len(finals["success"]) == len(finals["setback"]) == 1
    (succ,), (setb,) = finals["success"], finals["setback"]
    ops = [
        op
        for op in difflib.SequenceMatcher(a=succ.split(), b=setb.split()).get_opcodes()
        if op[0] != "equal"
    ]
    assert len(ops) == 1
    tag, i1, i2, j1, j2 = ops[0]
    assert (tag, succ.split()[i1:i2], setb.split()[j1:j2]) == ("replace", ["into"], ["out", "of"])


def test_minimal_pair_deterministic_and_v1_differs() -> None:
    cfg = V2_GAME.model_copy(update={"n_seeds": 10})
    assert collect_game_items(cfg, fake_split_of) == collect_game_items(cfg, fake_split_of)
    v1 = collect_game_items(
        cfg.model_copy(update={"render_style": "v1", "show_score": True}), fake_split_of
    )[0]
    v2 = collect_game_items(cfg, fake_split_of)[0]
    assert [i.item_id for i in v1] == [i.item_id for i in v2]  # same events, same labels
    assert [i.factors["score_after"] for i in v1] == [i.factors["score_after"] for i in v2]
    assert all(a.body != b.body for a, b in zip(v1, v2, strict=True))
