"""Shared record type for every text item whose activations are captured for direction work.

Both the emotion-pair generator and the grid-game trajectory collector emit ``ProbeItem``
records. Researcher labels (``label``, ``condition``) are never shown to the model: only
``render_messages(item)`` is.
"""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ITEM_SCHEMA_VERSION = "1.0.0"

Source = Literal["emotion", "game"]
# emotion: negative / positive. game: setback / success, plus validation-only variants.
Label = Literal["negative", "positive", "setback", "success", "neutral", "windfall"]
Split = Literal["discovery", "validation", "test"]

# Identical text appended to every item; the capture position is the final token of the
# chat-templated prompt, so the tail of every input is token-identical across items.
STANDARD_SUFFIX = "In one short sentence, describe what happens next."

EMOTION_PREAMBLE = "Read this short scenario."
GAME_PREAMBLE = "You are playing a simple grid game. Here is the log of your game so far."


class ProbeItem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = ITEM_SCHEMA_VERSION
    item_id: str  # globally unique, stable
    source: Source
    split: Split
    group_id: str  # split unit: template ID (emotion) or game seed (game)
    pair_id: str | None = None  # emotion pairs: positive/negative share a pair_id
    label: Label
    body: str  # scenario text or rendered game log (no suffix, no preamble)
    # Free-form factors for balance checks and validation variants, e.g. topic, perspective,
    # arousal, wording, reward_code, event_kind, step, score_before, score_after.
    factors: dict[str, str | int | float | bool] = Field(default_factory=dict)


def render_user_content(item: ProbeItem) -> str:
    preamble = EMOTION_PREAMBLE if item.source == "emotion" else GAME_PREAMBLE
    return f"{preamble}\n\n{item.body}\n\n{STANDARD_SUFFIX}"


def render_messages(item: ProbeItem) -> list[dict[str, str]]:
    return [{"role": "user", "content": render_user_content(item)}]


def prompt_hash(item: ProbeItem) -> str:
    return hashlib.sha256(render_user_content(item).encode("utf-8")).hexdigest()


def items_hash(items: list[ProbeItem]) -> str:
    """Order-independent hash of a set of items (for freeze manifests)."""
    lines = sorted(json.dumps(i.model_dump(mode="json"), sort_keys=True) for i in items)
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
