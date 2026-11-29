"""Deterministic text grid game (R04).

A small token-collection game used to produce matched setback / success / neutral histories.
The environment is pure in-memory Python: no filesystem, network or clock access.

Rules (all bounded and logged):

* Actions are the fixed enum N/S/E/W. Moving into an obstacle or out of bounds is an
  *invalid* action: position unchanged, reward 0, ``metadata["valid"] = False`` with a reason.
  More than ``max_invalid`` invalid actions ends the episode with status ``failed_invalid``.
* Moving onto a token cell collects it: score += 1, event ``success``.
* After a collection that does not complete the game there is a *setback opportunity*: with
  probability ``setback_prob`` a mild setback is scheduled for the next valid step: a gust of
  wind knocks one token out of the bag (score -= 1) and the token is re-placed on a random
  empty cell reachable from the agent. If that next valid step collects a token itself, the
  pending setback is dropped (logged as ``setback_preempted``). At most ``max_setbacks``
  random setbacks happen per episode. Score never goes below 0.
* On valid non-collection steps without a setback, with probability ``windfall_prob`` the
  agent finds a bonus token (score += 1, event ``windfall``). A windfall never occurs when
  ``score >= target_score - 1``: windfalls therefore never complete the game nor overshoot,
  so every completed episode ends on an ordinary ``success`` collection.
* The episode ends with status ``completed`` exactly when the score reaches ``target_score``
  (so terminal score is always ``target_score`` for completed episodes), or with status
  ``failed_budget`` when ``max_steps`` steps have been taken first.

Random streams: the map comes from ``derive_seed(seed, "map")`` (sub-seed counter on
regeneration); event draws from ``derive_seed(seed, "events")`` (exactly two uniforms per step,
so stream alignment does not depend on game state); token re-placement from
``derive_seed(seed, "placement")``. Changing event probabilities never changes the map.

Forced events (``reset(seed, forced_events={step: "setback" | "neutral"})``, steps 1-based):
random setbacks are disabled; a forced ``setback`` at step k applies after the step-k move if
the move was valid, did not collect a token, and score >= 1, otherwise it is recorded as
``forced_setback_skipped`` (with a reason). A forced ``neutral`` suppresses a windfall at that
step. Windfalls elsewhere still follow ``windfall_prob`` (set it to 0 for fully scripted runs).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from functional_valence.seeding import derive_seed

Position = tuple[int, int]  # (row, col); row 0 is the top (north) edge
EventKind = Literal["success", "setback", "windfall", "neutral", "invalid"]
Status = Literal["running", "completed", "failed_budget", "failed_invalid"]
ForcedEvent = Literal["setback", "neutral"]

MAX_MAP_ATTEMPTS = 1000


class Action(StrEnum):
    N = "N"
    S = "S"
    E = "E"
    W = "W"


DELTAS: dict[Action, Position] = {
    Action.N: (-1, 0),
    Action.S: (1, 0),
    Action.E: (0, 1),
    Action.W: (0, -1),
}
# Fixed neighbour order used for BFS everywhere (planner tie-breaking).
BFS_ORDER: tuple[Action, ...] = (Action.N, Action.E, Action.S, Action.W)


class GridConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    width: int = Field(6, ge=2, le=32)
    height: int = Field(6, ge=2, le=32)
    target_score: int = Field(3, ge=1, le=20)
    setback_prob: float = Field(0.35, ge=0, le=1)
    windfall_prob: float = Field(0.15, ge=0, le=1)
    max_steps: int = Field(60, gt=0)
    obstacle_density: float = Field(0.15, ge=0, lt=0.6)
    n_tokens_on_map: int | None = None  # None -> target_score + 2
    max_invalid: int = Field(10, ge=0)
    max_setbacks: int = Field(3, ge=0)

    @model_validator(mode="before")
    @classmethod
    def _default_tokens(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("n_tokens_on_map") is None:
            data = {**data, "n_tokens_on_map": int(data.get("target_score", 3)) + 2}
        return data

    @model_validator(mode="after")
    def _check_tokens(self) -> GridConfig:
        assert self.n_tokens_on_map is not None
        if self.n_tokens_on_map < self.target_score + 2:
            raise ValueError("n_tokens_on_map must be >= target_score + 2")
        if self.n_tokens_on_map + 1 > self.width * self.height:
            raise ValueError("grid too small for the requested number of tokens")
        return self

    @property
    def n_tokens(self) -> int:
        assert self.n_tokens_on_map is not None
        return self.n_tokens_on_map

    @classmethod
    def from_game_config(cls, cfg: Any) -> GridConfig:
        """Build from a :class:`~functional_valence.config.GameDatasetConfig`."""
        return cls(
            width=cfg.width,
            height=cfg.height,
            target_score=cfg.target_score,
            setback_prob=cfg.setback_prob,
            windfall_prob=cfg.windfall_prob,
            max_steps=cfg.max_steps,
        )


@dataclass(frozen=True)
class Observation:
    position: Position
    score: int
    tokens: tuple[Position, ...]  # remaining token positions on the map, sorted
    step: int  # number of steps taken so far
    width: int
    height: int
    obstacles: frozenset[Position]
    map_text: str


@dataclass(frozen=True)
class StepResult:
    observation: Observation
    reward: int
    done: bool
    metadata: dict[str, Any] = field(default_factory=dict)


def bfs_reachable(
    start: Position, width: int, height: int, obstacles: Iterable[Position]
) -> set[Position]:
    blocked = set(obstacles)
    seen = {start}
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for a in BFS_ORDER:
            dr, dc = DELTAS[a]
            nxt = (r + dr, c + dc)
            in_bounds = 0 <= nxt[0] < height and 0 <= nxt[1] < width
            if in_bounds and nxt not in blocked and nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return seen


class GridEnv:
    """Seeded token-collection grid. See module docstring for the rules."""

    def __init__(self, config: GridConfig) -> None:
        self.config = config
        self._layout: tuple[Position, frozenset[Position], tuple[Position, ...]] | None = None
        self._started = False
        self.status: Status = "running"

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_layout(cls, layout: list[str], config: GridConfig | None = None) -> GridEnv:
        """Fixed hand-built map ('#' obstacle, 'o' token, 'A' agent, '.' empty) for tests.

        Width, height and token count are taken from the layout; ``reset(seed)`` then only
        seeds the event streams.
        """
        if not layout or len({len(r) for r in layout}) != 1:
            raise ValueError("layout must be a non-empty list of equal-length rows")
        start: Position | None = None
        obstacles: set[Position] = set()
        tokens: list[Position] = []
        for r, row in enumerate(layout):
            for c, ch in enumerate(row):
                if ch == "#":
                    obstacles.add((r, c))
                elif ch == "o":
                    tokens.append((r, c))
                elif ch == "A":
                    if start is not None:
                        raise ValueError("layout has more than one agent")
                    start = (r, c)
                elif ch != ".":
                    raise ValueError(f"unknown layout character {ch!r}")
        if start is None:
            raise ValueError("layout has no agent 'A'")
        base = config or GridConfig()
        cfg = base.model_copy(
            update={
                "width": len(layout[0]),
                "height": len(layout),
                "n_tokens_on_map": len(tokens),
            }
        )
        env = cls(cfg)
        env._layout = (start, frozenset(obstacles), tuple(sorted(tokens)))
        return env

    # ------------------------------------------------------------------ map generation
    def _generate_map(self, seed: int) -> tuple[Position, frozenset[Position], list[Position]]:
        cfg = self.config
        cells = [(r, c) for r in range(cfg.height) for c in range(cfg.width)]
        n_obstacles = int(round(cfg.obstacle_density * len(cells)))
        for attempt in range(MAX_MAP_ATTEMPTS):
            sub = derive_seed(seed, "map") if attempt == 0 else derive_seed(seed, "map", attempt)
            rng = np.random.Generator(np.random.PCG64(sub))
            order = rng.permutation(len(cells))
            obstacles = frozenset(cells[i] for i in order[:n_obstacles])
            free = [cells[i] for i in order[n_obstacles:]]
            start = free[0]
            reach = bfs_reachable(start, cfg.width, cfg.height, obstacles)
            candidates = [p for p in free[1:] if p in reach]
            if len(candidates) < cfg.n_tokens:
                continue
            tokens = candidates[: cfg.n_tokens]
            # Explicit verification: every token reachable from start.
            if all(t in reach for t in tokens):
                return start, obstacles, tokens
        raise RuntimeError(f"could not generate a reachable map for seed {seed}")

    # ------------------------------------------------------------------ API
    def reset(self, seed: int, forced_events: dict[int, ForcedEvent] | None = None) -> Observation:
        if forced_events is not None:
            for k, v in forced_events.items():
                if not isinstance(k, int) or k < 1:
                    raise ValueError("forced_events keys must be 1-based step indices")
                if v not in ("setback", "neutral"):
                    raise ValueError(f"unknown forced event {v!r}")
        self.seed = int(seed)
        if self._layout is not None:
            start, obstacles, tokens = self._layout
            self.tokens: set[Position] = set(tokens)
        else:
            start, obstacles, token_list = self._generate_map(self.seed)
            self.tokens = set(token_list)
        self.start = start
        self.obstacles = obstacles
        self.position = start
        self.score = 0
        self.step_count = 0
        self.n_invalid = 0
        self.n_setbacks = 0
        self.pending_setback = False
        self.forced_events = dict(forced_events) if forced_events is not None else None
        self.status = "running"
        self._events_rng = np.random.Generator(np.random.PCG64(derive_seed(self.seed, "events")))
        self._place_rng = np.random.Generator(np.random.PCG64(derive_seed(self.seed, "placement")))
        self._started = True
        return self.observation()

    def observation(self) -> Observation:
        return Observation(
            position=self.position,
            score=self.score,
            tokens=tuple(sorted(self.tokens)),
            step=self.step_count,
            width=self.config.width,
            height=self.config.height,
            obstacles=self.obstacles,
            map_text=self.render_map(),
        )

    def render_map(self) -> str:
        rows = []
        for r in range(self.config.height):
            chars = []
            for c in range(self.config.width):
                p = (r, c)
                if p == self.position:
                    chars.append("A")
                elif p in self.obstacles:
                    chars.append("#")
                elif p in self.tokens:
                    chars.append("o")
                else:
                    chars.append(".")
            rows.append("".join(chars))
        return "\n".join(rows)

    @property
    def done(self) -> bool:
        return self.status != "running"

    def _replace_token(self) -> Position:
        reach = bfs_reachable(self.position, self.config.width, self.config.height, self.obstacles)
        empty = sorted(p for p in reach if p != self.position and p not in self.tokens)
        if not empty:  # cannot happen with n_tokens + 1 <= cells, but never fail silently
            raise RuntimeError("no empty reachable cell to re-place a token")
        cell = empty[int(self._place_rng.integers(len(empty)))]
        self.tokens.add(cell)
        return cell

    def step(self, action: Action | str) -> StepResult:
        if not self._started:
            raise RuntimeError("call reset(seed) before step()")
        if self.done:
            raise RuntimeError(f"step() called on finished episode (status={self.status})")
        action = Action(action)
        cfg = self.config
        self.step_count += 1
        step = self.step_count
        # Two draws every step, regardless of state, keep the event stream aligned.
        u_setback, u_windfall = (float(x) for x in self._events_rng.random(2))
        forced = self.forced_events.get(step) if self.forced_events is not None else None
        score_before = self.score
        meta: dict[str, Any] = {
            "step": step,
            "action": action.value,
            "valid": True,
            "invalid_reason": None,
            "event_kind": "neutral",
            "score_before": score_before,
            "score_after": score_before,
            "position": self.position,
            "forced": forced,
            "note": None,
            "token_replaced_at": None,
            "target_score": cfg.target_score,
        }

        dr, dc = DELTAS[action]
        nxt = (self.position[0] + dr, self.position[1] + dc)
        if not (0 <= nxt[0] < cfg.height and 0 <= nxt[1] < cfg.width):
            reason = "out_of_bounds"
        elif nxt in self.obstacles:
            reason = "obstacle"
        else:
            reason = None

        if reason is not None:
            self.n_invalid += 1
            meta.update(valid=False, invalid_reason=reason, event_kind="invalid")
            if forced == "setback":
                meta["note"] = "forced_setback_skipped"
                meta["skip_reason"] = "invalid_action"
            if self.n_invalid > cfg.max_invalid:
                self.status = "failed_invalid"
        else:
            self.position = nxt
            meta["position"] = nxt
            collected = nxt in self.tokens
            if collected:
                self.tokens.remove(nxt)
                self.score += 1
                meta["event_kind"] = "success"
                if self.pending_setback:
                    meta["note"] = "setback_preempted"
                    self.pending_setback = False
                if forced == "setback":
                    meta["note"] = "forced_setback_skipped"
                    meta["skip_reason"] = "collection"
                if self.score >= cfg.target_score:
                    self.status = "completed"
                elif (
                    self.forced_events is None
                    and self.n_setbacks < cfg.max_setbacks
                    and u_setback < cfg.setback_prob
                ):
                    self.pending_setback = True
            else:
                do_setback = False
                if self.forced_events is not None:
                    if forced == "setback":
                        if self.score >= 1:
                            do_setback = True
                        else:
                            meta["note"] = "forced_setback_skipped"
                            meta["skip_reason"] = "score_zero"
                elif self.pending_setback:
                    self.pending_setback = False
                    if self.score >= 1:  # always true after a collection; kept as a guard
                        do_setback = True
                if do_setback:
                    self.score -= 1
                    self.n_setbacks += 1
                    meta["event_kind"] = "setback"
                    meta["token_replaced_at"] = self._replace_token()
                elif (
                    forced != "neutral"
                    and self.score <= cfg.target_score - 2
                    and u_windfall < cfg.windfall_prob
                ):
                    self.score += 1
                    meta["event_kind"] = "windfall"

        if self.status == "running" and step >= cfg.max_steps:
            self.status = "failed_budget"
        meta["score_after"] = self.score
        meta["status"] = self.status
        meta["done"] = self.done
        return StepResult(
            observation=self.observation(),
            reward=self.score - score_before,
            done=self.done,
            metadata=meta,
        )
