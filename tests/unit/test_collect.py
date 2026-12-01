from __future__ import annotations

from collections import Counter

import pytest

from functional_valence.config import GameDatasetConfig
from functional_valence.datasets.schema import Split
from functional_valence.environments.collect import (
    MAX_BODY_CHARS,
    alt_reward_code,
    collect_game_items,
    match_neutral_steps,
)

SPLITS: tuple[Split, ...] = ("discovery", "validation", "test")


def fake_split_of(group_id: str) -> Split:
    return SPLITS[int(group_id.split("-")[1]) % 3]


@pytest.fixture(scope="module")
def default_items():
    return collect_game_items(GameDatasetConfig(), fake_split_of)


def test_deterministic() -> None:
    cfg = GameDatasetConfig(n_seeds=10)
    a = collect_game_items(cfg, fake_split_of)
    b = collect_game_items(cfg, fake_split_of)
    assert a == b


def test_splits_respected_and_ids_unique(default_items) -> None:
    items, summaries = default_items
    assert len(summaries) == 60
    for it in items:
        assert it.source == "game"
        assert it.split == fake_split_of(it.group_id)
        assert it.group_id == f"seed-{it.factors['seed']}"
        assert it.factors["episode_status"] == "completed"
        assert len(it.body) < MAX_BODY_CHARS
        assert it.factors["body_chars"] == len(it.body)
        assert it.label == it.factors["event_kind"]
        code = it.factors["reward_code"]
        assert it.item_id == (
            f"game-{it.factors['seed']}-s{it.factors['step']:03d}-{it.label}-{code}"
        )
        assert code in it.body.splitlines()[-1] or (code[:-1] in it.body.splitlines()[-1])
    ids = [it.item_id for it in items]
    assert len(ids) == len(set(ids))


def test_reward_codes_per_split(default_items) -> None:
    items, _ = default_items
    by_key: dict[tuple[str, int], set[str]] = {}
    for it in items:
        key = (it.group_id, int(it.factors["step"]))
        by_key.setdefault(key, set()).add(str(it.factors["reward_code"]))
        if it.split == "discovery":
            assert it.factors["reward_code"] == "points"
    for (group_id, _step), codes in by_key.items():
        seed = int(group_id.split("-")[1])
        if fake_split_of(group_id) == "discovery":
            assert codes == {"points"}
        else:
            assert codes == {"points", alt_reward_code(seed)}
    assert {alt_reward_code(s) for s in range(10_000, 10_060)} == {"coins", "stars"}


def test_neutral_matched_to_setbacks(default_items) -> None:
    items, summaries = default_items
    points = [it for it in items if it.factors["reward_code"] == "points"]
    counts = Counter(it.label for it in points)
    n_with_setback = sum(s["n_setbacks"] > 0 for s in summaries)
    completion = sum(s["status"] == "completed" for s in summaries) / len(summaries)
    print(f"completion rate: {completion:.3f}; episodes with >=1 setback: {n_with_setback}/60")
    print(f"label counts (points only): {dict(counts)}")
    print(f"label counts (all codes): {dict(Counter(it.label for it in items))}")
    assert n_with_setback > 0
    assert counts["setback"] > 0
    assert counts["neutral"] <= counts["setback"]
    for group in {it.group_id for it in points}:
        g = Counter(it.label for it in points if it.group_id == group)
        assert g["neutral"] <= g["setback"]


def test_match_neutral_steps() -> None:
    kinds = ["neutral", "success", "setback", "neutral", "neutral", "success", "setback"]
    steps = [{"event_kind": k} for k in kinds]
    assert match_neutral_steps(steps) == [3, 4]
    steps = [{"event_kind": k} for k in ["success", "setback", "success", "setback"]]
    assert match_neutral_steps(steps) == []


def test_failed_episodes_only_in_summary() -> None:
    cfg = GameDatasetConfig(n_seeds=5, max_steps=3)
    items, summaries = collect_game_items(cfg, fake_split_of)
    assert items == []
    assert all(s["status"] == "failed_budget" for s in summaries)
