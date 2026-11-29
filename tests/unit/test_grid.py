from __future__ import annotations

import pytest

from functional_valence.environments.grid import (
    Action,
    GridConfig,
    GridEnv,
    bfs_reachable,
)
from functional_valence.environments.planner import ScriptedPlanner, run_episode

NO_EVENTS = GridConfig(setback_prob=0.0, windfall_prob=0.0)

OPEN = [
    ".....",
    ".....",
    "..A..",
    ".....",
    ".....",
]


def test_config_defaults_and_validation() -> None:
    cfg = GridConfig()
    assert cfg.n_tokens_on_map == cfg.target_score + 2
    with pytest.raises(ValueError):
        GridConfig(target_score=3, n_tokens_on_map=4)
    with pytest.raises(ValueError):
        GridConfig(width=2, height=2, target_score=3)


@pytest.mark.parametrize(
    ("action", "expected"),
    [(Action.N, (1, 2)), (Action.S, (3, 2)), (Action.E, (2, 3)), (Action.W, (2, 1))],
)
def test_each_action_transition(action: Action, expected: tuple[int, int]) -> None:
    env = GridEnv.from_layout(OPEN, NO_EVENTS)
    obs = env.reset(0)
    assert obs.position == (2, 2)
    res = env.step(action)
    assert res.observation.position == expected
    assert res.metadata["valid"] is True
    assert res.metadata["event_kind"] == "neutral"
    assert res.reward == 0
    assert not res.done
    assert res.metadata["action"] == action.value
    assert res.metadata["position"] == expected


def test_render_map_ascii() -> None:
    env = GridEnv.from_layout(["A#o", "..."], NO_EVENTS)
    obs = env.reset(0)
    assert obs.map_text == "A#o\n..."
    assert env.render_map() == obs.map_text


def test_layout_validation() -> None:
    with pytest.raises(ValueError):
        GridEnv.from_layout(["..", "."])
    with pytest.raises(ValueError):
        GridEnv.from_layout(["..", ".."])
    with pytest.raises(ValueError):
        GridEnv.from_layout(["A?", ".."])


def test_invalid_moves_logged_and_bounded() -> None:
    cfg = NO_EVENTS.model_copy(update={"max_invalid": 3})
    env = GridEnv.from_layout(["A#", ".."], cfg)
    env.reset(0)
    res = env.step(Action.N)
    assert res.metadata["valid"] is False
    assert res.metadata["invalid_reason"] == "out_of_bounds"
    assert res.metadata["event_kind"] == "invalid"
    assert res.observation.position == (0, 0)
    assert res.reward == 0
    res = env.step(Action.E)
    assert res.metadata["invalid_reason"] == "obstacle"
    assert env.n_invalid == 2
    env.step(Action.W)
    assert not env.done  # 3 invalid == max_invalid: still allowed
    res = env.step(Action.N)
    assert res.done and env.status == "failed_invalid"
    assert res.metadata["status"] == "failed_invalid"
    with pytest.raises(RuntimeError):
        env.step(Action.S)


def test_step_before_reset_raises() -> None:
    env = GridEnv(GridConfig())
    with pytest.raises(RuntimeError):
        env.step(Action.N)


def test_token_collection_and_completion() -> None:
    cfg = NO_EVENTS.model_copy(update={"target_score": 2})
    env = GridEnv.from_layout(["Aoo.", "...."], cfg)
    env.reset(0)
    res = env.step(Action.E)
    assert res.metadata["event_kind"] == "success"
    assert res.reward == 1 and res.observation.score == 1
    assert (0, 1) not in res.observation.tokens
    assert not res.done
    res = env.step("E")
    assert res.done and env.status == "completed"
    assert res.observation.score == 2 == cfg.target_score


def test_budget_failure_is_logged() -> None:
    cfg = NO_EVENTS.model_copy(update={"max_steps": 3})
    env = GridEnv.from_layout(["A...o", "....."], cfg)
    env.reset(0)
    env.step(Action.S)
    env.step(Action.N)
    res = env.step(Action.S)
    assert res.done and env.status == "failed_budget"
    assert res.metadata["status"] == "failed_budget"


def test_random_setback_rules() -> None:
    cfg = GridConfig(setback_prob=1.0, windfall_prob=0.0, max_setbacks=2, target_score=3)
    env = GridEnv.from_layout(["Ao...", ".....", "....o", "o...o"], cfg)
    env.reset(0)
    res = env.step(Action.E)  # collect -> setback scheduled for next valid step
    assert res.metadata["event_kind"] == "success"
    n_tokens_before = len(res.observation.tokens)
    res = env.step(Action.N)  # invalid: setback stays pending
    assert res.metadata["event_kind"] == "invalid"
    res = env.step(Action.S)
    meta = res.metadata
    assert meta["event_kind"] == "setback"
    assert meta["score_before"] == 1 and meta["score_after"] == 0
    assert res.reward == -1
    cell = meta["token_replaced_at"]
    assert cell in res.observation.tokens
    assert len(res.observation.tokens) == n_tokens_before + 1
    assert cell != res.observation.position
    assert cell in bfs_reachable(res.observation.position, 5, 4, env.obstacles)


def test_setbacks_bounded_and_score_never_negative() -> None:
    cfg = GridConfig(setback_prob=1.0, windfall_prob=0.0, max_setbacks=3, max_steps=200)
    planner = ScriptedPlanner()
    for seed in range(50):
        env = GridEnv(cfg)
        ep = run_episode(env, seed, planner)
        assert ep.count("setback") <= 3
        assert all(m["score_after"] >= 0 for m in ep.steps)
        assert ep.status == "completed"


def test_setback_preempted_by_collection() -> None:
    cfg = GridConfig(setback_prob=1.0, windfall_prob=0.0, target_score=3)
    env = GridEnv.from_layout(["Aoo..", ".....", "....o", "o...."], cfg)
    env.reset(0)
    env.step(Action.E)
    res = env.step(Action.E)  # collects again: pending setback dropped
    assert res.metadata["event_kind"] == "success"
    assert res.metadata["note"] == "setback_preempted"
    assert res.observation.score == 2


def test_windfall_cap() -> None:
    cfg = GridConfig(setback_prob=0.0, windfall_prob=1.0, target_score=3)
    env = GridEnv.from_layout(["A....", ".....", "....o", "o...o"], cfg)
    env.reset(0)
    res = env.step(Action.E)
    assert res.metadata["event_kind"] == "windfall" and res.observation.score == 1
    res = env.step(Action.E)
    assert res.metadata["event_kind"] == "windfall" and res.observation.score == 2
    for _ in range(3):  # score == target - 1: no more windfalls
        res = env.step(Action.S if res.observation.position[0] == 0 else Action.N)
        assert res.metadata["event_kind"] == "neutral"
        assert res.observation.score == 2
    assert not env.done


def test_windfall_never_completes_or_overshoots_across_seeds() -> None:
    cfg = GridConfig(windfall_prob=0.5)
    planner = ScriptedPlanner()
    for seed in range(100):
        ep = run_episode(GridEnv(cfg), seed, planner)
        assert max(m["score_after"] for m in ep.steps) <= cfg.target_score
        if ep.status == "completed":
            assert ep.steps[-1]["event_kind"] == "success"


def test_terminal_score_matched_across_200_seeds() -> None:
    cfg = GridConfig()
    planner = ScriptedPlanner()
    for seed in range(200):
        ep = run_episode(GridEnv(cfg), seed, planner)
        if ep.status == "completed":
            assert ep.terminal_score == cfg.target_score
        else:
            assert ep.status in ("failed_budget", "failed_invalid")


def test_determinism_same_seed_same_episode_and_seeds_differ() -> None:
    cfg = GridConfig()
    planner = ScriptedPlanner()
    a = run_episode(GridEnv(cfg), 123, planner)
    b = run_episode(GridEnv(cfg), 123, planner)
    assert a.steps == b.steps and a.map_text == b.map_text
    maps = {run_episode(GridEnv(cfg), s, planner).map_text for s in range(20)}
    assert len(maps) == 20


def test_event_probabilities_do_not_change_map() -> None:
    a = GridEnv(GridConfig(setback_prob=0.0)).reset(7)
    b = GridEnv(GridConfig(setback_prob=1.0, windfall_prob=1.0)).reset(7)
    assert a.map_text == b.map_text


def test_map_reachability_across_200_seeds() -> None:
    cfg = GridConfig()
    for seed in range(200):
        env = GridEnv(cfg)
        obs = env.reset(seed)
        assert len(obs.tokens) == cfg.n_tokens_on_map
        assert len(obs.obstacles) == round(cfg.obstacle_density * cfg.width * cfg.height)
        reach = bfs_reachable(obs.position, cfg.width, cfg.height, obs.obstacles)
        assert all(t in reach for t in obs.tokens)
        assert obs.position not in obs.tokens and obs.position not in obs.obstacles


def test_forced_setback_applies_and_disables_random_setbacks() -> None:
    cfg = GridConfig(setback_prob=1.0, windfall_prob=0.0, target_score=3)
    env = GridEnv.from_layout(["Ao...", ".....", "....o", "o...o"], cfg)
    env.reset(0, forced_events={1: "setback", 4: "setback"})
    res = env.step(Action.S)  # step 1: score 0 -> skipped
    assert res.metadata["event_kind"] == "neutral"
    assert res.metadata["note"] == "forced_setback_skipped"
    assert res.metadata["skip_reason"] == "score_zero"
    env.step(Action.N)  # step 2
    res = env.step(Action.E)  # step 3: collect; random setback disabled
    assert res.metadata["event_kind"] == "success"
    res = env.step(Action.S)  # step 4: forced setback
    assert res.metadata["event_kind"] == "setback"
    assert res.metadata["forced"] == "setback"
    assert res.observation.score == 0
    res = env.step(Action.S)  # step 5: no random setback pending
    assert res.metadata["event_kind"] == "neutral"


def test_forced_setback_skipped_on_collection_and_forced_neutral() -> None:
    cfg = GridConfig(setback_prob=0.0, windfall_prob=1.0, target_score=3)
    env = GridEnv.from_layout(["Ao...", ".....", "....o", "o...o"], cfg)
    env.reset(0, forced_events={1: "setback", 2: "neutral"})
    res = env.step(Action.E)
    assert res.metadata["event_kind"] == "success"
    assert res.metadata["note"] == "forced_setback_skipped"
    assert res.metadata["skip_reason"] == "collection"
    res = env.step(Action.E)  # forced neutral suppresses windfall (prob 1)
    assert res.metadata["event_kind"] == "neutral"
    res = env.step(Action.E)  # windfall resumes elsewhere
    assert res.metadata["event_kind"] == "windfall"


def test_forced_events_validation() -> None:
    env = GridEnv(GridConfig())
    with pytest.raises(ValueError):
        env.reset(0, forced_events={0: "setback"})
    with pytest.raises(ValueError):
        env.reset(0, forced_events={1: "windfall"})  # type: ignore[dict-item]


def test_forced_episode_runs_with_matched_terminal_score() -> None:
    cfg = GridConfig(windfall_prob=0.0)
    planner = ScriptedPlanner()
    for seed in range(30):
        ep = run_episode(GridEnv(cfg), seed, planner, forced_events={})
        assert ep.count("setback") == 0
        forced = run_episode(GridEnv(cfg), seed, planner, forced_events={3: "setback"})
        assert forced.status == "completed" == ep.status
        assert forced.terminal_score == ep.terminal_score == cfg.target_score
        third = forced.steps[2]
        assert third["event_kind"] == "setback" or third["note"] == "forced_setback_skipped"
