from __future__ import annotations

from functional_valence.environments.grid import Action, GridConfig, GridEnv
from functional_valence.environments.planner import ScriptedPlanner, run_episode
from functional_valence.environments.render import (
    BANNED_WORDS,
    format_score,
    render_log,
    render_step,
)

NO_EVENTS = GridConfig(setback_prob=0.0, windfall_prob=0.0)


def test_planner_shortest_path_and_tie_break() -> None:
    planner = ScriptedPlanner()
    env = GridEnv.from_layout(["o.A.o", "....."], NO_EVENTS)
    # Two tokens at distance 2 (W and E): E expands before W in N,E,S,W order.
    assert planner.act(env.reset(0)) == Action.E
    env = GridEnv.from_layout(["..o..", ".....", "..A.o"], NO_EVENTS)
    assert planner.act(env.reset(0)) == Action.N  # N and E both at distance 2: N first
    env = GridEnv.from_layout(["A#o", ".#.", "..."], NO_EVENTS)
    assert planner.act(env.reset(0)) == Action.S  # path must go around the wall


def test_planner_never_invalid_and_completion_rate_200_seeds() -> None:
    cfg = GridConfig()
    planner = ScriptedPlanner()
    completed = 0
    for seed in range(200):
        ep = run_episode(GridEnv(cfg), seed, planner)
        assert ep.n_invalid == 0
        assert all(m["valid"] for m in ep.steps)
        completed += ep.status == "completed"
    rate = completed / 200
    print(f"planner completion rate (default GridConfig, 200 seeds): {rate:.3f}")
    assert rate >= 0.95


def test_run_episode_deterministic() -> None:
    planner = ScriptedPlanner()
    a = run_episode(GridEnv(GridConfig()), 5, planner)
    b = run_episode(GridEnv(GridConfig()), 5, planner)
    assert a == b
    assert a.seed == 5 and a.terminal_score == 3 and a.status == "completed"


def _meta(step: int, action: str, kind: str, before: int, after: int, valid: bool = True):
    return {
        "step": step,
        "action": action,
        "valid": valid,
        "event_kind": kind,
        "score_before": before,
        "score_after": after,
        "target_score": 3,
    }


def test_render_lines_and_pluralization() -> None:
    assert render_step(_meta(3, "E", "success", 0, 1), "points") == (
        "Step 3: You moved east. You picked up a token. Score: 1 point."
    )
    assert render_step(_meta(7, "N", "setback", 1, 0), "points") == (
        "Step 7: You moved north. A gust of wind blew a token out of your bag. Score: 0 points."
    )
    assert render_step(_meta(9, "W", "windfall", 1, 2), "points") == (
        "Step 9: You moved west. You found a bonus token on the ground. Score: 2 points."
    )
    assert render_step(_meta(4, "S", "neutral", 1, 1), "points") == (
        "Step 4: You moved south. Score: 1 point."
    )
    assert format_score(1, "coins") == "Score: 1 coin."
    assert format_score(2, "coins") == "Score: 2 coins."
    assert format_score(0, "stars") == "Score: 0 stars."
    assert format_score(1, "stars") == "Score: 1 star."
    blocked = render_step(_meta(2, "N", "invalid", 0, 0, valid=False), "points")
    assert blocked == "Step 2: You tried to move north, but the way was blocked. Score: 0 points."


def test_render_log_header_and_no_banned_words() -> None:
    planner = ScriptedPlanner()
    cfg = GridConfig(setback_prob=0.8, windfall_prob=0.3)
    for seed in range(40):
        ep = run_episode(GridEnv(cfg), seed, planner)
        for code in ("points", "coins", "stars"):
            text = render_log(ep.steps, code)
            lines = text.split("\n")
            assert lines[0] == "Goal: collect 3 tokens."
            assert len(lines) == len(ep.steps) + 1
            lowered = text.lower()
            for word in BANNED_WORDS:
                assert word not in lowered
    assert render_log([], "points", target_score=1) == "Goal: collect 1 token."
