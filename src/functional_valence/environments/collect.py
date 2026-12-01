"""Collect grid-game trajectory items (``ProbeItem``) for direction discovery/validation.

For every seed in ``range(cfg.seed_offset, cfg.seed_offset + cfg.n_seeds)`` the scripted
planner plays one episode with random events. Only completed episodes contribute items;
failed episodes appear in the episode summary with their status (never silently dropped).

Per completed episode, one item is emitted at every ``success``, ``setback`` and ``windfall``
step, plus one matched ``neutral`` step per setback (the neutral step nearest in step index
that is not already used; ties go to the earlier step). The item body is the rendered log up
to and including that step. Discovery items use the ``points`` reward code only; validation
and test items are emitted twice: with ``points`` and with an alternate code (``coins`` or
``stars``, chosen deterministically per seed).

The log is rendered with ``cfg.render_style`` / ``cfg.show_score`` (see ``render.py``); the
defaults reproduce protocol v1. Score values are always kept in the item factors
(``score_before`` / ``score_after``) even when hidden from the text.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from functional_valence.config import GameDatasetConfig
from functional_valence.datasets.schema import ProbeItem, Split
from functional_valence.environments.grid import GridConfig, GridEnv
from functional_valence.environments.planner import Episode, ScriptedPlanner, run_episode
from functional_valence.environments.render import RewardCode, render_log
from functional_valence.seeding import derive_seed

MAX_BODY_CHARS = 6000
ITEM_EVENTS = ("success", "setback", "windfall")
ALT_CODES: tuple[RewardCode, RewardCode] = ("coins", "stars")


def alt_reward_code(seed: int) -> RewardCode:
    return ALT_CODES[derive_seed(seed, "reward_code") % 2]


def match_neutral_steps(steps: list[dict[str, Any]]) -> list[int]:
    """Indices (into ``steps``) of neutral steps matched one-to-one to setback steps."""
    neutral = [i for i, m in enumerate(steps) if m["event_kind"] == "neutral"]
    used: set[int] = set()
    chosen: list[int] = []
    for i, m in enumerate(steps):
        if m["event_kind"] != "setback":
            continue
        free = [j for j in neutral if j not in used]
        if not free:
            continue
        j = min(free, key=lambda n: (abs(n - i), n))
        used.add(j)
        chosen.append(j)
    return sorted(chosen)


def summarize(ep: Episode, split: Split) -> dict[str, Any]:
    return {
        "seed": ep.seed,
        "group_id": f"seed-{ep.seed}",
        "split": split,
        "status": ep.status,
        "terminal_score": ep.terminal_score,
        "n_steps": len(ep.steps),
        "n_setbacks": ep.count("setback"),
        "n_success": ep.count("success"),
        "n_windfall": ep.count("windfall"),
        "n_invalid": ep.n_invalid,
    }


def collect_game_items(
    cfg: GameDatasetConfig, split_of: Callable[[str], Split]
) -> tuple[list[ProbeItem], list[dict[str, Any]]]:
    grid_cfg = GridConfig.from_game_config(cfg)
    planner = ScriptedPlanner()
    items: list[ProbeItem] = []
    summaries: list[dict[str, Any]] = []
    for seed in range(cfg.seed_offset, cfg.seed_offset + cfg.n_seeds):
        group_id = f"seed-{seed}"
        split = split_of(group_id)
        env = GridEnv(grid_cfg)
        ep = run_episode(env, seed, planner)
        summaries.append(summarize(ep, split))
        if ep.status != "completed":
            continue
        codes: list[RewardCode] = ["points"]
        if split != "discovery":
            codes.append(alt_reward_code(seed))
        chosen = [i for i, m in enumerate(ep.steps) if m["event_kind"] in ITEM_EVENTS]
        chosen = sorted(set(chosen) | set(match_neutral_steps(ep.steps)))
        n_total = len(ep.steps)
        for k in chosen:
            meta = ep.steps[k]
            label = meta["event_kind"]
            for code in codes:
                body = render_log(
                    ep.steps[: k + 1], code, style=cfg.render_style, show_score=cfg.show_score
                )
                if len(body) >= MAX_BODY_CHARS:
                    raise ValueError(f"rendered log too long ({len(body)} chars) for {seed}")
                items.append(
                    ProbeItem(
                        item_id=f"game-{seed}-s{meta['step']:03d}-{label}-{code}",
                        source="game",
                        split=split,
                        group_id=group_id,
                        label=label,
                        body=body,
                        factors={
                            "seed": seed,
                            "step": int(meta["step"]),
                            "event_kind": label,
                            "score_before": int(meta["score_before"]),
                            "score_after": int(meta["score_after"]),
                            "reward_code": code,
                            "log_lines": body.count("\n") + 1,
                            "body_chars": len(body),
                            "episode_status": ep.status,
                            "is_terminal": k == n_total - 1,
                        },
                    )
                )
    return items, summaries
