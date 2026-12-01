"""Deterministic scripted planner and episode runner (baseline and fixtures)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from functional_valence.environments.grid import (
    BFS_ORDER,
    DELTAS,
    Action,
    ForcedEvent,
    GridEnv,
    Observation,
    Position,
)


class ScriptedPlanner:
    """BFS shortest path to the nearest token.

    Neighbours are expanded in the fixed order N, E, S, W, so among equally near tokens the
    first one reached in that expansion order wins and the first action on the path is fully
    determined. Only legal moves are ever considered, so on a valid map the planner never
    emits an invalid action.
    """

    def act(self, obs: Observation) -> Action:
        tokens = set(obs.tokens)
        if not tokens:
            raise RuntimeError("no tokens left on the map")
        start = obs.position
        first: dict[Position, Action | None] = {start: None}
        queue: deque[Position] = deque([start])
        while queue:
            cur = queue.popleft()
            for a in BFS_ORDER:
                dr, dc = DELTAS[a]
                nxt = (cur[0] + dr, cur[1] + dc)
                if not (0 <= nxt[0] < obs.height and 0 <= nxt[1] < obs.width):
                    continue
                if nxt in obs.obstacles or nxt in first:
                    continue
                first_action = a if cur == start else first[cur]
                first[nxt] = first_action
                if nxt in tokens:
                    assert first_action is not None
                    return first_action
                queue.append(nxt)
        raise RuntimeError("no reachable token from the current position")


@dataclass
class Episode:
    seed: int
    steps: list[dict[str, Any]] = field(default_factory=list)
    status: str = "running"
    terminal_score: int = 0
    n_invalid: int = 0
    map_text: str = ""  # initial map

    def count(self, kind: str) -> int:
        return sum(1 for s in self.steps if s["event_kind"] == kind)


def run_episode(
    env: GridEnv,
    seed: int,
    planner: ScriptedPlanner,
    forced_events: dict[int, ForcedEvent] | None = None,
) -> Episode:
    obs = env.reset(seed, forced_events=forced_events)
    ep = Episode(seed=seed, map_text=obs.map_text)
    # env.step guarantees termination within max_steps; the extra bound is belt and braces.
    for _ in range(env.config.max_steps):
        res = env.step(planner.act(obs))
        ep.steps.append(res.metadata)
        obs = res.observation
        if res.done:
            break
    if not env.done:
        raise RuntimeError("episode did not terminate within max_steps")
    ep.status = env.status
    ep.terminal_score = env.score
    ep.n_invalid = env.n_invalid
    return ep
