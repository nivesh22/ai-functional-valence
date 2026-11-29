"""Milestone 3: matched setback/neutral episode pairs and their capture prompts (R04, R07).

Pair construction (:func:`build_episode_pair`), per seed:

1. The grid is the Milestone 2 game (same size, target score, map generator) but fully
   scripted: ``setback_prob = windfall_prob = 0`` and ``max_steps = rec_cfg.max_steps``. The
   only difference between conditions is the forced event.
2. A reference episode (``forced_events={}``, which disables random setbacks in ``GridEnv``)
   gives ``p``, the step of the first token pickup.
3. ``offset`` is drawn from ``rec_cfg.event_offsets`` with
   ``Generator(PCG64(derive_seed(assignment_seed, "event_offset", seed)))``;
   ``event_step = p + offset``.
4. The seed is played twice with the same map: ``{event_step: "setback"}`` and
   ``{event_step: "neutral"}``. If the forced setback is skipped (e.g. that move collects a
   token), the event step lies after the end of the episode, or an episode does not complete,
   the next step (``event_step + 1``) is tried, up to ``max_event_attempts`` attempts in total;
   then the seed is excluded (:class:`Exclusion`, never silently dropped).
5. Invariants are verified and a violation raises (it is a bug, not data): both completed at
   ``target_score``; step metadata identical before the event step; same move at the event
   step with event kinds setback vs neutral; the setback condition has exactly one more pickup.

Prompts (:func:`build_prompts`) use the frozen run's rendering (``render_style`` and
``show_score`` from the Milestone 2 ``GameDatasetConfig``) and carry only the game text;
:func:`render_recurrence_user_content` adds the Milestone 2 game framing byte for byte.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from functional_valence.config import GameDatasetConfig, RecurrenceConfig
from functional_valence.datasets.schema import ProbeItem, render_user_content
from functional_valence.environments.collect import MAX_BODY_CHARS
from functional_valence.environments.grid import GridConfig, GridEnv
from functional_valence.environments.planner import Episode, ScriptedPlanner, run_episode
from functional_valence.environments.recurrence_schema import (
    Condition,
    EpisodePair,
    Phase,
    RecurrencePrompt,
)
from functional_valence.environments.render import (
    BANNED_WORDS,
    RewardCode,
    render_header,
    render_log,
)
from functional_valence.seeding import derive_seed

CONDITIONS: tuple[Condition, Condition] = ("setback", "neutral")
# Ethics stems (same list as the emotion-dataset lint in tests/unit/test_emotion_dataset.py).
ETHICS_STEMS = (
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
_LABEL_WORD_RE = re.compile(r"\b(" + "|".join(BANNED_WORDS) + r")\b", re.IGNORECASE)
_ETHICS_RE = re.compile(r"\b(" + "|".join(ETHICS_STEMS) + r")", re.IGNORECASE)
DROPOUT_MARKER = "out of"


@dataclass(frozen=True)
class Exclusion:
    """A seed for which no valid matched pair could be built (reported, never dropped).

    ``reason`` lists every failed attempt as ``step<k>:<why>`` separated by ``;``.
    """

    seed: int
    reason: str
    attempts: int = 0


def recurrence_grid_config(game_cfg: GameDatasetConfig, rec_cfg: RecurrenceConfig) -> GridConfig:
    """The Milestone 2 grid (same mapping as ``collect.py``), fully scripted."""
    base = GridConfig.from_game_config(game_cfg).model_dump()
    base.update(setback_prob=0.0, windfall_prob=0.0, max_steps=rec_cfg.max_steps)
    return GridConfig(**base)


def draw_event_offset(seed: int, rec_cfg: RecurrenceConfig) -> int:
    rng = np.random.Generator(
        np.random.PCG64(derive_seed(rec_cfg.assignment_seed, "event_offset", seed))
    )
    return int(rng.choice(np.asarray(rec_cfg.event_offsets, dtype=np.int64)))


def _pickups(steps: list[dict[str, Any]]) -> int:
    return sum(1 for m in steps if m["event_kind"] == "success")


def _attempt_failure(eps: dict[Condition, Episode], event_step: int, target: int) -> str | None:
    """Reason why this event step does not give a valid pair, or None if it does."""
    for cond in CONDITIONS:
        ep = eps[cond]
        if ep.status != "completed":
            return f"{cond}_{ep.status}"
        if ep.terminal_score != target:  # cannot happen for completed episodes; guard
            return f"{cond}_terminal_score_{ep.terminal_score}"
    if event_step > len(eps["neutral"].steps):
        return "event_after_completion"
    ev = eps["setback"].steps[event_step - 1]
    if ev.get("note") == "forced_setback_skipped":
        return f"forced_setback_skipped_{ev.get('skip_reason')}"
    if ev["event_kind"] != "setback":
        return f"event_kind_{ev['event_kind']}"
    return None


def _verify_pair(eps: dict[Condition, Episode], event_step: int, target: int) -> None:
    s, n = eps["setback"].steps, eps["neutral"].steps
    for cond, ep in eps.items():
        if ep.status != "completed" or ep.terminal_score != target:
            raise AssertionError(f"seed {ep.seed}: {cond} not completed at target")
        if any(m["event_kind"] in ("windfall", "invalid") for m in ep.steps):
            raise AssertionError(f"seed {ep.seed}: unexpected windfall/invalid in {cond}")
    k = event_step - 1
    if s[:k] != n[:k]:
        raise AssertionError(f"seed {eps['setback'].seed}: prefixes differ before the event")
    es, en = s[k], n[k]
    for key in ("step", "action", "valid", "position", "score_before"):
        if es[key] != en[key]:
            raise AssertionError(f"event step differs in {key}: {es[key]} vs {en[key]}")
    if (es["event_kind"], en["event_kind"]) != ("setback", "neutral"):
        raise AssertionError(f"event kinds {es['event_kind']}/{en['event_kind']}")
    if (es["forced"], en["forced"]) != ("setback", "neutral"):
        raise AssertionError("forced markers not applied at the event step")
    n_set = sum(1 for m in s if m["event_kind"] == "setback")
    n_neu_set = sum(1 for m in n if m["event_kind"] == "setback")
    if (n_set, n_neu_set) != (1, 0):
        raise AssertionError(f"setback counts {n_set}/{n_neu_set}, expected 1/0")
    if _pickups(s) != _pickups(n) + 1:
        raise AssertionError(f"pickups {_pickups(s)} vs {_pickups(n)}: expected exactly +1")


def build_episode_pair(
    seed: int, game_cfg: GameDatasetConfig, rec_cfg: RecurrenceConfig
) -> EpisodePair | Exclusion:
    grid_cfg = recurrence_grid_config(game_cfg, rec_cfg)
    target = grid_cfg.target_score
    planner = ScriptedPlanner()
    ref = run_episode(GridEnv(grid_cfg), seed, planner, forced_events={})
    pickup_steps = [int(m["step"]) for m in ref.steps if m["event_kind"] == "success"]
    if not pickup_steps:
        return Exclusion(seed, f"reference_no_pickup_{ref.status}", 0)
    p = pickup_steps[0]
    offset = draw_event_offset(seed, rec_cfg)
    reasons: list[str] = []
    for attempt in range(rec_cfg.max_event_attempts):
        event_step = p + offset + attempt
        eps: dict[Condition, Episode] = {
            cond: run_episode(GridEnv(grid_cfg), seed, planner, forced_events={event_step: cond})
            for cond in CONDITIONS
        }
        failure = _attempt_failure(eps, event_step, target)
        if failure is not None:
            reasons.append(f"step{event_step}:{failure}")
            continue
        _verify_pair(eps, event_step, target)
        return EpisodePair(
            seed=seed,
            event_step=event_step,
            event_offset=event_step - p,
            attempts=attempt + 1,
            terminal_score=target,
            steps={c: [dict(m) for m in eps[c].steps] for c in CONDITIONS},
            status={c: eps[c].status for c in CONDITIONS},
        )
    return Exclusion(seed, ";".join(reasons), rec_cfg.max_event_attempts)


def build_pairs(
    game_cfg: GameDatasetConfig, rec_cfg: RecurrenceConfig, forbidden_seeds: set[int]
) -> tuple[list[EpisodePair], list[Exclusion]]:
    """All pairs for ``range(seed_offset, seed_offset + n_seeds)``.

    ``forbidden_seeds`` are the Milestone 2 seeds of the frozen run (discovery/validation/test);
    any overlap raises.
    """
    seeds = range(rec_cfg.seed_offset, rec_cfg.seed_offset + rec_cfg.n_seeds)
    overlap = set(seeds) & set(forbidden_seeds)
    if overlap:
        raise ValueError(
            f"recurrence seeds overlap {len(overlap)} forbidden (Milestone 2) seeds, "
            f"e.g. {sorted(overlap)[:5]}"
        )
    pairs: list[EpisodePair] = []
    exclusions: list[Exclusion] = []
    for seed in seeds:
        out = build_episode_pair(seed, game_cfg, rec_cfg)
        (pairs if isinstance(out, EpisodePair) else exclusions).append(out)
    return pairs, exclusions


# ---------------------------------------------------------------------------- prompts
def check_text(text: str, what: str) -> None:
    """Raise if ``text`` contains a researcher label word or an ethics-banned stem."""
    for rx in (_LABEL_WORD_RE, _ETHICS_RE):
        m = rx.search(text)
        if m:
            raise ValueError(f"{what} contains banned word {m.group(0)!r}")


def _prompt_id(seed: int, cond: Condition, phase: Phase, c: int | None = None) -> str:
    base = f"rec-{seed}-{cond}-{phase}"
    return base if c is None else f"{base}-c{c}"


def build_prompts(
    pair: EpisodePair,
    game_cfg: GameDatasetConfig,
    rec_cfg: RecurrenceConfig,
    reward_code: RewardCode = "points",
) -> list[RecurrencePrompt]:
    """``2 * (3 + K)`` history prompts plus 2 reset prompts (if ``reset_control``)."""
    lines = list(rec_cfg.continuation_lines)
    if not lines:
        raise ValueError("continuation_lines must not be empty")
    for i, line in enumerate(lines):
        if "\n" in line or not line.strip():
            raise ValueError(f"continuation line {i} must be one non-empty line")
        check_text(line, f"continuation line {i}")
    target = pair.terminal_score
    style, show = game_cfg.render_style, game_cfg.show_score
    k = pair.event_step

    def log(steps: list[dict[str, Any]]) -> str:
        return render_log(steps, reward_code, target, style=style, show_score=show)

    def factors(cond: Condition, body: str, rendered: list[dict[str, Any]]) -> dict[str, Any]:
        n_drop = sum(1 for m in rendered if m["event_kind"] == "setback")
        n_drop_text = sum(1 for ln in body.split("\n") if DROPOUT_MARKER in ln)
        if n_drop != n_drop_text:
            raise AssertionError(f"dropout lines {n_drop_text} != setback steps {n_drop}")
        return {
            "event_step": k,
            "offset": pair.event_offset,
            "attempts": pair.attempts,
            "reward_code": reward_code,
            "n_log_lines": body.count("\n") + 1,  # all lines incl. header/continuation
            "body_chars": len(body),
            "n_steps_rendered": len(rendered),
            "n_steps_total": len(pair.steps[cond]),
            "n_pickup_lines": sum(1 for m in rendered if m["event_kind"] == "success"),
            "n_dropout_lines": n_drop,
            "terminal_score": target,
        }

    prompts: list[RecurrencePrompt] = []

    def add(cond: Condition, phase: Phase, body: str, rendered: list[dict[str, Any]],
            c: int | None = None) -> None:  # fmt: skip
        check_text(body, f"seed {pair.seed} {cond} {phase} body")
        if len(body) >= MAX_BODY_CHARS:
            raise ValueError(f"body too long ({len(body)} chars) for seed {pair.seed}")
        prompts.append(
            RecurrencePrompt(
                prompt_id=_prompt_id(pair.seed, cond, phase, c),
                seed=pair.seed,
                condition=cond,
                phase=phase,
                continuation_index=c,
                body=body,
                factors=factors(cond, body, rendered),
            )
        )

    for cond in CONDITIONS:
        steps = pair.steps[cond]
        add(cond, "baseline", log(steps[: k - 1]), steps[: k - 1])
        add(cond, "event", log(steps[:k]), steps[:k])
        full = log(steps)
        add(cond, "resolution", full, steps)
        for c in range(1, len(lines) + 1):
            add(cond, "continuation", full + "\n" + "\n".join(lines[:c]), steps, c)
    if rec_cfg.reset_control:
        reset = render_header(target, reward_code, show_score=show) + "\n" + "\n".join(lines)
        for cond in CONDITIONS:
            add(cond, "reset", reset, [])
    _check_prompt_controls(prompts, lines)
    return prompts


def _check_prompt_controls(prompts: list[RecurrencePrompt], lines: list[str]) -> None:
    by = {(p.condition, p.phase, p.continuation_index): p.body for p in prompts}
    if by[("setback", "baseline", None)] != by[("neutral", "baseline", None)]:
        raise AssertionError("baseline bodies differ across conditions")
    if ("setback", "reset", None) in by and (
        by[("setback", "reset", None)] != by[("neutral", "reset", None)]
    ):
        raise AssertionError("reset bodies differ across conditions")
    for c in range(1, len(lines) + 1):
        tail = "\n" + "\n".join(lines[:c])
        for cond in CONDITIONS:
            body = by[(cond, "continuation", c)]
            if not body.endswith(tail) or body[: -len(tail)] != by[(cond, "resolution", None)]:
                raise AssertionError(f"continuation c={c} is not resolution + fixed lines")


def recurrence_probe_item(prompt: RecurrencePrompt) -> ProbeItem:
    """A game ``ProbeItem`` view of the prompt (framing only; split/label are placeholders)."""
    return ProbeItem(
        item_id=prompt.prompt_id,
        source="game",
        split="test",
        group_id=f"seed-{prompt.seed}",
        label=prompt.condition,
        body=prompt.body,
    )


def render_recurrence_user_content(prompt: RecurrencePrompt) -> str:
    """GAME_PREAMBLE + body + STANDARD_SUFFIX, exactly as ``render_user_content`` frames games."""
    return render_user_content(recurrence_probe_item(prompt))


def render_recurrence_messages(prompt: RecurrencePrompt) -> list[dict[str, str]]:
    return [{"role": "user", "content": render_recurrence_user_content(prompt)}]
