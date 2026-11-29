"""Second-person, mildly worded text rendering of game logs.

The rendered text never contains researcher label words ("setback", "success", "good",
"bad"); :data:`BANNED_WORDS` is checked in tests.

Two render styles (``GameDatasetConfig.render_style``):

* ``"v1"`` (protocol v1, the default): distinct event sentences (:data:`EVENT_SENTENCES`) and a
  ``Score: N <unit>.`` fragment on every step line.
* ``"minimal_pair"`` (protocol v2): every token event uses one sentence frame
  (:data:`MINIMAL_PAIR_EVENT_SENTENCES`), so a success line and a setback line at the same step
  and move differ only in "into" vs "out of"; a windfall adds "bonus". Neutral steps carry
  just the move sentence.

``show_score=False`` omits every ``Score: ...`` fragment. The reward code then has no per-step
surface form, so it is carried by the header instead ("Goal: collect 3 tokens (worth 1 point
each)."), which keeps the alternate-reward-code generalization test meaningful. With
``show_score=True`` the header is the v1 header. Score values are still recorded in item
factors by the collector (``score_before`` / ``score_after``) for confound baselines.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

RewardCode = Literal["points", "coins", "stars"]
RenderStyle = Literal["v1", "minimal_pair"]
REWARD_CODES: tuple[RewardCode, ...] = ("points", "coins", "stars")
RENDER_STYLES: tuple[RenderStyle, ...] = ("v1", "minimal_pair")
_SINGULAR: dict[str, str] = {"points": "point", "coins": "coin", "stars": "star"}
BANNED_WORDS = ("setback", "success", "good", "bad")

DIRECTION_WORDS = {"N": "north", "S": "south", "E": "east", "W": "west"}

EVENT_SENTENCES = {
    "success": "You picked up a token.",
    "setback": "A gust of wind blew a token out of your bag.",
    "windfall": "You found a bonus token on the ground.",
    "neutral": "",
}

MINIMAL_PAIR_EVENT_SENTENCES = {
    "success": "A token dropped into your bag.",
    "setback": "A token dropped out of your bag.",
    "windfall": "A bonus token dropped into your bag.",
    "neutral": "",
}

_EVENTS_BY_STYLE: dict[str, dict[str, str]] = {
    "v1": EVENT_SENTENCES,
    "minimal_pair": MINIMAL_PAIR_EVENT_SENTENCES,
}


def _unit(reward_code: RewardCode, n: int) -> str:
    if reward_code not in _SINGULAR:
        raise ValueError(f"unknown reward_code {reward_code!r}")
    return _SINGULAR[reward_code] if n == 1 else reward_code


def format_score(score: int, reward_code: RewardCode) -> str:
    return f"Score: {score} {_unit(reward_code, score)}."


def _events(style: RenderStyle) -> dict[str, str]:
    if style not in _EVENTS_BY_STYLE:
        raise ValueError(f"unknown render style {style!r}")
    return _EVENTS_BY_STYLE[style]


def render_step(
    meta: dict[str, Any],
    reward_code: RewardCode,
    *,
    style: RenderStyle = "v1",
    show_score: bool = True,
) -> str:
    direction = DIRECTION_WORDS[meta["action"]]
    if not meta["valid"]:
        move = f"You tried to move {direction}, but the way was blocked."
    else:
        move = f"You moved {direction}."
    parts = [f"Step {meta['step']}:", move]
    event = _events(style).get(meta["event_kind"], "")
    if event:
        parts.append(event)
    if show_score:
        parts.append(format_score(int(meta["score_after"]), reward_code))
    else:
        _unit(reward_code, 0)  # still validate the code
    return " ".join(parts)


def render_header(target_score: int, reward_code: RewardCode, *, show_score: bool = True) -> str:
    noun = "token" if target_score == 1 else "tokens"
    if show_score:
        return f"Goal: collect {target_score} {noun}."
    each = "" if target_score == 1 else " each"
    return f"Goal: collect {target_score} {noun} (worth 1 {_unit(reward_code, 1)}{each})."


def render_log(
    steps: Sequence[dict[str, Any]],
    reward_code: RewardCode = "points",
    target_score: int | None = None,
    *,
    style: RenderStyle = "v1",
    show_score: bool = True,
) -> str:
    """One header line ("Goal: collect N tokens.") plus one line per step.

    ``target_score`` defaults to the value recorded in the step metadata. ``style="v1"`` with
    ``show_score=True`` (the defaults) reproduces the protocol-v1 rendering byte for byte.
    """
    _events(style)
    lines = []
    if target_score is None and steps:
        target_score = steps[0].get("target_score")
    if target_score is not None:
        lines.append(render_header(int(target_score), reward_code, show_score=show_score))
    lines.extend(render_step(m, reward_code, style=style, show_score=show_score) for m in steps)
    return "\n".join(lines)
