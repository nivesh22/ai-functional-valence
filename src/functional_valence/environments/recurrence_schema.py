"""Milestone 3 record types: matched setback/neutral episode pairs and their capture prompts.

Phases (measured at the final token of the chat-templated prompt, same preamble and
STANDARD_SUFFIX as Milestone 2, so frozen directions apply unchanged):

- ``baseline``: log up to and including the step before the event. Token-identical across
  conditions by construction (identical-input control).
- ``event``: log through the event step (forced setback vs forced neutral).
- ``resolution``: log through the step where the terminal score is reached.
- ``continuation``: full log + the first ``c`` fixed continuation lines, c = 1..K. The appended
  text is identical across conditions; only the history differs.
- ``reset``: header + continuation lines only, no history. Identical across conditions
  (full-reset negative control: no historical effect is possible).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Condition = Literal["setback", "neutral"]
Phase = Literal["baseline", "event", "resolution", "continuation", "reset"]


class EpisodePair(BaseModel):
    """One seed played under both conditions with matched terminal score."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int
    event_step: int  # 1-based step at which the forced event applies in both conditions
    event_offset: int
    attempts: int
    terminal_score: int
    steps: dict[Condition, list[dict[str, object]]]  # GridEnv step metadata per condition
    status: dict[Condition, str]


class RecurrencePrompt(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    prompt_id: str  # f"rec-{seed}-{condition}-{phase}[-c{c}]"
    seed: int
    condition: Condition
    phase: Phase
    continuation_index: int | None = None  # 1..K for phase == continuation
    body: str  # rendered game text (no preamble/suffix); render via datasets.schema rules
    factors: dict[str, str | int | float | bool] = Field(default_factory=dict)
