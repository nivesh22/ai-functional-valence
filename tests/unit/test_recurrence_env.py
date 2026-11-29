"""Milestone 3 matched setback/neutral pairs and capture prompts."""

from __future__ import annotations

import pytest

from functional_valence.config import GameDatasetConfig, RecurrenceConfig
from functional_valence.datasets.schema import (
    GAME_PREAMBLE,
    STANDARD_SUFFIX,
    ProbeItem,
    render_user_content,
)
from functional_valence.environments.recurrence import (
    Exclusion,
    build_episode_pair,
    build_pairs,
    build_prompts,
    check_text,
    recurrence_grid_config,
    render_recurrence_user_content,
)
from functional_valence.environments.recurrence_schema import EpisodePair

# Frozen protocol-v2 game rendering (minimal_pair, score hidden) with M2 event probabilities,
# which build_episode_pair must override to 0.
GAME = GameDatasetConfig(
    n_seeds=240,
    seed_offset=30000,
    setback_prob=0.5,
    windfall_prob=0.15,
    render_style="minimal_pair",
    show_score=False,
)
REC = RecurrenceConfig(directions_run="runs/x", n_seeds=30, seed_offset=20000)
M2_SEEDS = set(range(30000, 30240)) | set(range(10000, 10240))


@pytest.fixture(scope="module")
def built() -> tuple[list[EpisodePair], list[Exclusion]]:
    return build_pairs(GAME, REC, M2_SEEDS)


@pytest.fixture(scope="module")
def pairs(built: tuple[list[EpisodePair], list[Exclusion]]) -> list[EpisodePair]:
    assert len(built[0]) >= 20
    return built[0]


def test_grid_config_is_fully_scripted() -> None:
    g = recurrence_grid_config(GAME, REC)
    assert (g.setback_prob, g.windfall_prob, g.max_steps) == (0.0, 0.0, REC.max_steps)
    assert (g.width, g.height, g.target_score) == (GAME.width, GAME.height, GAME.target_score)


def test_pairs_deterministic(built: tuple[list[EpisodePair], list[Exclusion]]) -> None:
    again = build_pairs(GAME, REC, M2_SEEDS)
    assert [p.model_dump() for p in again[0]] == [p.model_dump() for p in built[0]]
    assert again[1] == built[1]
    assert len(built[0]) + len(built[1]) == REC.n_seeds


def test_identical_prefix_and_event(pairs: list[EpisodePair]) -> None:
    for p in pairs:
        k = p.event_step
        s, n = p.steps["setback"], p.steps["neutral"]
        assert s[: k - 1] == n[: k - 1]
        assert s[k - 1]["action"] == n[k - 1]["action"]
        assert s[k - 1]["position"] == n[k - 1]["position"]
        assert (s[k - 1]["event_kind"], n[k - 1]["event_kind"]) == ("setback", "neutral")
        assert p.event_offset >= min(REC.event_offsets)
        assert 1 <= p.attempts <= REC.max_event_attempts


def test_terminal_score_matched(pairs: list[EpisodePair]) -> None:
    for p in pairs:
        assert p.status == {"setback": "completed", "neutral": "completed"}
        assert p.terminal_score == GAME.target_score
        for cond in ("setback", "neutral"):
            assert p.steps[cond][-1]["score_after"] == GAME.target_score
            assert p.steps[cond][-1]["event_kind"] == "success"


def test_exactly_one_extra_pickup(pairs: list[EpisodePair]) -> None:
    def count(steps: list[dict], kind: str) -> int:
        return sum(1 for m in steps if m["event_kind"] == kind)

    for p in pairs:
        s, n = p.steps["setback"], p.steps["neutral"]
        assert count(s, "success") == count(n, "success") + 1
        assert (count(s, "setback"), count(n, "setback")) == (1, 0)
        assert count(s, "windfall") == count(n, "windfall") == 0


def test_exclusions_recorded_for_tiny_budget() -> None:
    rec = REC.model_copy(update={"max_steps": 3, "n_seeds": 5})
    pairs, exclusions = build_pairs(GAME, rec, M2_SEEDS)
    assert pairs == []
    assert len(exclusions) == 5
    assert all(e.reason for e in exclusions)
    out = build_episode_pair(20000, GAME, rec)
    assert isinstance(out, Exclusion) and out.seed == 20000


def test_forbidden_seeds_raise() -> None:
    with pytest.raises(ValueError, match="overlap"):
        build_pairs(GAME, REC, {20005})
    with pytest.raises(ValueError, match="overlap"):
        build_pairs(GAME, REC.model_copy(update={"seed_offset": 30000}), M2_SEEDS)


def test_prompt_counts_and_ids(pairs: list[EpisodePair]) -> None:
    k = len(REC.continuation_lines)
    for p in pairs:
        prompts = build_prompts(p, GAME, REC)
        assert len(prompts) == 2 * (3 + k) + 2
        ids = [x.prompt_id for x in prompts]
        assert len(set(ids)) == len(ids)
        assert f"rec-{p.seed}-setback-continuation-c{k}" in ids
        assert f"rec-{p.seed}-neutral-reset" in ids
    no_reset = REC.model_copy(update={"reset_control": False})
    assert len(build_prompts(pairs[0], GAME, no_reset)) == 2 * (3 + k)


def test_identical_input_bodies(pairs: list[EpisodePair]) -> None:
    lines = REC.continuation_lines
    for p in pairs:
        by = {(x.condition, x.phase, x.continuation_index): x for x in build_prompts(p, GAME, REC)}
        assert by[("setback", "baseline", None)].body == by[("neutral", "baseline", None)].body
        assert by[("setback", "reset", None)].body == by[("neutral", "reset", None)].body
        assert by[("setback", "event", None)].body != by[("neutral", "event", None)].body
        for c in range(1, len(lines) + 1):
            tail = "\n" + "\n".join(lines[:c])
            for cond in ("setback", "neutral"):
                body = by[(cond, "continuation", c)].body
                assert body == by[(cond, "resolution", None)].body + tail
        reset = by[("setback", "reset", None)].body
        assert "Step" not in reset and reset.endswith("\n".join(lines))
        if p.event_step == 1:
            assert "\n" not in by[("setback", "baseline", None)].body


def test_prompt_factors_and_text(pairs: list[EpisodePair]) -> None:
    for p in pairs:
        for x in build_prompts(p, GAME, REC):
            assert GAME_PREAMBLE not in x.body and STANDARD_SUFFIX not in x.body
            check_text(x.body, x.prompt_id)
            f = x.factors
            assert f["n_dropout_lines"] == x.body.count("out of")
            assert f["terminal_score"] == GAME.target_score
            assert f["event_step"] == p.event_step and f["offset"] == p.event_offset
            if x.phase in ("resolution", "continuation"):
                extra = 1 if x.condition == "setback" else 0
                assert f["n_pickup_lines"] == GAME.target_score + extra
                assert f["n_dropout_lines"] == extra
            if x.phase == "baseline":
                assert f["n_dropout_lines"] == 0


def test_banned_continuation_line_rejected(pairs: list[EpisodePair]) -> None:
    bad = REC.model_copy(update={"continuation_lines": ["That was a good game."]})
    with pytest.raises(ValueError, match="banned"):
        build_prompts(pairs[0], GAME, bad)


def test_framing_matches_render_user_content(pairs: list[EpisodePair]) -> None:
    for x in build_prompts(pairs[0], GAME, REC):
        item = ProbeItem(
            item_id="game-x", source="game", split="discovery", group_id="g", label="success",
            body=x.body,
        )  # fmt: skip
        assert render_recurrence_user_content(x) == render_user_content(item)
        assert render_recurrence_user_content(x) == (
            f"{GAME_PREAMBLE}\n\n{x.body}\n\n{STANDARD_SUFFIX}"
        )
