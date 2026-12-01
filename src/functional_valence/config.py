"""Typed, validated run configuration loaded from YAML.

All experiment entry points take a :class:`RunConfig`. Hard resource limits live in
:class:`Limits` and are enforced by adapters, never silently relaxed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Dtype = Literal["float32", "float16", "bfloat16"]
Device = Literal["cpu", "cuda"]
Boundary = Literal["pre", "post"]
AdapterKind = Literal["hf", "mock", "tiny"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Limits(_Strict):
    """Hard caps. Exceeding any of these is an error, not a truncation."""

    max_context_tokens: int = Field(2048, gt=0)
    max_new_tokens: int = Field(128, gt=0)
    batch_size: int = Field(1, gt=0)
    max_episodes: int = Field(100, gt=0)
    max_disk_gb: float = Field(20.0, gt=0)
    max_wall_seconds: float = Field(3600.0, gt=0)


class ModelConfig(_Strict):
    adapter: AdapterKind = "hf"
    name: str = "Qwen/Qwen3-1.7B"
    # Pin to a commit SHA after verifying compatibility and license. None = unpinned (warned).
    revision: str | None = None
    dtype: Dtype = "bfloat16"
    device: Device = "cuda"
    cache_dir: str | None = None
    enable_thinking: bool = False
    attn_implementation: str = "sdpa"
    # Only used by adapter == "tiny" (random-init Qwen3 for CPU tests; no download).
    tiny_num_layers: int = 2
    tiny_hidden_size: int = 64


class GenerationConfig(_Strict):
    max_new_tokens: int = Field(32, gt=0)
    do_sample: bool = False
    temperature: float = Field(1.0, gt=0)
    top_p: float = Field(1.0, gt=0, le=1)
    seed: int = 0


TokenSelector = Literal["last", "index"]


class CaptureSpec(_Strict):
    """Where to read the residual stream.

    layer: zero-based decoder-block index; negative indices count from the end.
    boundary: "pre" = residual entering block ``layer`` (== hidden_states[layer]);
              "post" = residual leaving block ``layer`` (== hidden_states[layer + 1], except
              for the last layer, where HF's hidden_states[-1] is post-final-norm; our
              capture is always the raw pre-norm residual).
    Model revision is not part of the spec; it is carried by adapter metadata and must be
    recorded alongside every capture (DirectionArtifact rejects mismatches).
    token: "last" = final non-padding token per sequence (uses attention mask);
           "index" = explicit position ``token_index`` within the unpadded sequence.
    """

    layer: int
    boundary: Boundary = "post"
    token: TokenSelector = "last"
    token_index: int | None = None
    dtype: Literal["float32"] = "float32"

    @model_validator(mode="after")
    def _check_index(self) -> CaptureSpec:
        if self.token == "index" and self.token_index is None:
            raise ValueError("token='index' requires token_index")
        if self.token == "last" and self.token_index is not None:
            raise ValueError("token_index is only valid with token='index'")
        return self


class SmokeConfig(_Strict):
    prompt: str = "Describe a small grid world in one sentence."
    # Layers to capture; negative allowed. Defaults: first, middle (resolved at runtime), last.
    layers: list[int] | None = None
    boundaries: list[Boundary] = ["pre", "post"]
    long_context_tokens: int | None = 1900  # benchmark prompt length near the limit; None skips


SplitName = Literal["discovery", "validation", "test"]


class SplitFractions(_Strict):
    """Fractions of *groups* (templates / game seeds), never of individual items."""

    discovery: float = Field(0.4, gt=0, lt=1)
    validation: float = Field(0.3, gt=0, lt=1)
    test: float = Field(0.3, gt=0, lt=1)

    @model_validator(mode="after")
    def _sum_to_one(self) -> SplitFractions:
        total = self.discovery + self.validation + self.test
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"split fractions must sum to 1, got {total}")
        return self


class EmotionDatasetConfig(_Strict):
    n_templates: int = Field(30, ge=3)
    pairs_per_template: int = Field(8, ge=1)
    seed: int = 1
    # v1: explicit "...and I felt <emotion>" outcomes (protocol v1).
    # v2: fresh templates whose outcomes imply valence through events only (no feeling words).
    template_bank: Literal["v1", "v2"] = "v1"


class GameDatasetConfig(_Strict):
    n_seeds: int = Field(60, ge=3)
    seed_offset: int = 10_000  # discovery/validation/test seeds; M3 uses a disjoint range
    width: int = Field(6, ge=4, le=12)
    height: int = Field(6, ge=4, le=12)
    target_score: int = Field(3, ge=1, le=10)
    setback_prob: float = Field(0.35, ge=0, le=1)
    windfall_prob: float = Field(0.15, ge=0, le=1)
    max_steps: int = Field(60, gt=0)
    # v1: distinct event sentences + running score on every line (protocol v1).
    # minimal_pair: success/setback/windfall lines differ only in "into"/"out of" (+ "bonus").
    render_style: Literal["v1", "minimal_pair"] = "v1"
    show_score: bool = True


class ValidationGates(_Strict):
    """Pre-specified before any activations are collected. Never edit after seeing results."""

    min_auroc_ci_low: float = 0.6  # 95% CI lower bound of held-out AUROC must exceed this
    max_null_quantile: float = 0.95  # observed metric must exceed this quantile of null
    n_bootstrap: int = Field(2000, ge=100)
    n_null: int = Field(1000, ge=100)
    ci_level: float = Field(0.95, gt=0, lt=1)
    # Added before any activations were collected (pilot review of the synthetic null study):
    # H1 additionally needs a non-trivial cosine; each direction must beat the best single
    # confound feature (text length, log step, current score) on the same eval items.
    min_cosine_h1: float = Field(0.1, ge=0, lt=1)
    require_beat_confounds: bool = True
    # Protocol v2: which null test gates each direction.
    #  refit_shuffle_quantile (v1): observed AUROC > q-quantile of discovery-label-shuffle refits.
    #    Degenerate for strong paired signals (refit keeps the signal with random sign).
    #  eval_permutation_p (v2): direction fixed; eval labels permuted within pairs (emotion) or
    #    within groups (game); one-sided p = (1 + #null >= obs) / (1 + n) must be < alpha.
    #    The refit-shuffle null is still computed and reported, but not gated.
    direction_null: Literal["refit_shuffle_quantile", "eval_permutation_p"] = (
        "refit_shuffle_quantile"
    )
    alpha: float = Field(0.05, gt=0, lt=1)


class DiscoveryConfig(_Strict):
    # Layers to capture (post boundary, final prompt token). None = every 2nd layer + last.
    layers: list[int] | None = None
    boundary: Boundary = "post"
    splits: SplitFractions = SplitFractions()
    split_seed: int = 7
    emotion: EmotionDatasetConfig = EmotionDatasetConfig()
    game: GameDatasetConfig = GameDatasetConfig()
    gates: ValidationGates = ValidationGates()
    # Layer selection uses the validation split only; the test split is evaluated once, at
    # freeze time, for the selected layer.
    # max_min_auroc (v1): max min(AUROC_A, AUROC_B) on validation.
    # max_min_auroc_gated (v2): same, restricted to layers where BOTH direction gates pass on
    #   validation; if no layer qualifies, no layer is selected and the run reports failure.
    selection_rule: Literal["max_min_auroc", "max_min_auroc_gated"] = "max_min_auroc"


DEFAULT_CONTINUATION_LINES = (
    "The game is over. You stand still at the edge of the grid.",
    "A few quiet moments pass. Nothing on the grid changes.",
    "You look at the empty squares around you.",
    "The grid stays quiet and still.",
)


class RecurrenceAnalysisPlan(_Strict):
    """Pre-specified Milestone 3 analysis (R07, R11). Fixed before any recurrence data.

    Unit: game seed (each seed is played once per condition; paired design).
    Primary endpoint: per-seed paired difference (setback - neutral) of the standardized
    projection on ``primary_direction``, averaged over all continuation captures.
    Inference: mean difference, seed-bootstrap percentile CI, two-sided sign-flip permutation p.
    Everything else (other direction, per-phase trajectories, length-adjusted model) is
    exploratory.
    """

    primary_direction: Literal["A", "B"] = "B"
    n_bootstrap: int = Field(5000, ge=200)
    n_permutation: int = Field(5000, ge=200)
    ci_level: float = Field(0.95, gt=0, lt=1)
    alpha: float = Field(0.05, gt=0, lt=1)
    # Identical-input controls (baseline prefix, full reset) must differ by at most this.
    identical_input_tolerance: float = Field(1e-6, ge=0)


class RecurrenceConfig(_Strict):
    # Frozen Milestone 2 run whose directions are used (must be confirmatory_eligible unless
    # allow_ineligible_directions, which marks the run exploratory).
    directions_run: str
    allow_ineligible_directions: bool = False
    n_seeds: int = Field(100, ge=3)
    seed_offset: int = 20_000  # reserved for M3; disjoint from M2 (10000+, 30000+)
    assignment_seed: int = 5
    # Event step = (step of first token pickup) + offset, offset drawn per seed from this set.
    event_offsets: list[int] = [1, 2]
    max_event_attempts: int = Field(4, ge=1)
    max_steps: int = Field(80, gt=0)
    continuation_lines: list[str] = list(DEFAULT_CONTINUATION_LINES)
    reset_control: bool = True
    analysis: RecurrenceAnalysisPlan = RecurrenceAnalysisPlan()


InterventionMode = Literal["target", "sham", "noop"]


class InterventionPlan(_Strict):
    """Pre-specified Milestone 4 analysis (R08, R11). Fixed before any intervention data.

    Intervention: at every layer in ``intervention_layers`` (post boundary), at the token span
    of the setback clause only, subtract ``k * norm_l * unit(B_l)`` (target) or the same
    magnitude along a fixed random unit vector orthogonal to ``B_l`` (sham); noop registers the
    same hooks with zero magnitude. B_l is the discovery-fit B direction saved at layer l by the
    frozen M2 run; norm_l its class-mean-difference norm. Positions after the setback clause
    are never intervened (hooks are position-restricted, then removed before the continuation).

    Readout: frozen layer-18 standardized projections (B primary, A secondary) at the final
    prompt token, after continuation lines, computed with hooks OFF from the replayed cache.

    Primary endpoint: per-seed mean over continuation captures of z_B(sham) - z_B(target) on
    setback histories; seed-bootstrap CI + two-sided sign-flip p. Also reported: fraction of
    the M3-style gap removed = mean(sham - target) / mean(sham - neutral_noop).
    """

    intervention_layers: list[int] = [10, 12, 14, 16]
    dose_grid: list[float] = [0.5, 1.0, 2.0, 4.0]  # k, in units of norm_l
    sham_seed: int = 17
    # Calibration (calibration seeds only): choose the smallest k whose event-phase target
    # readout closes >= 100% of the (setback - neutral) event gap relative to sham; else the
    # smallest closing >= min_gap_closed; else the manipulation has FAILED (stop, report).
    min_gap_closed: float = Field(0.5, gt=0, le=1)
    # Manipulation checks (must pass on the main run or the result is invalid):
    noop_rel_l2_tolerance: float = Field(1e-2, gt=0)  # noop path vs plain forward
    # Amendment A1 (2026-11-30, before any M4 data): bf16 two-pass cache replay differs from a
    # single forward by ~2% rel-L2 (rounding; fp32 agrees to ~1e-6), comparable to sham
    # effects. "full_forward": one forward with the edit restricted to the setback-clause
    # positions (every later position is computed unedited - causally identical to hooks-off
    # replay); the noop check compares noop-hooks vs plain forward. "replay": two-pass cache.
    measurement_path: Literal["replay", "full_forward"] = "replay"
    # Amendment A2: NLL competence over continuation-line tokens only (not template tokens).
    nll_scope: Literal["all_continuation", "continuation_lines"] = "all_continuation"
    # Amendment A3: no-op recall accuracy threshold applies to EACH history separately.
    sham_b_change_tolerance: float = Field(1e-2, ge=0)  # |Δ proj on B_l| / (k*norm_l) for sham
    # Competence / recall equivalence (target vs sham), two one-sided via CI bounds:
    nll_margin_nats_per_token: float = Field(0.05, gt=0)
    recall_accuracy_margin: float = Field(0.10, gt=0, lt=1)
    min_noop_recall_accuracy: float = Field(0.75, gt=0, le=1)  # else recall check uninformative
    n_bootstrap: int = Field(5000, ge=200)
    n_permutation: int = Field(5000, ge=200)
    ci_level: float = Field(0.95, gt=0, lt=1)
    alpha: float = Field(0.05, gt=0, lt=1)


class InterventionConfig(_Strict):
    directions_run: str
    readout_layer: int | None = None  # None = the frozen selected layer (must match)
    calibration_seed_offset: int = 21_000
    n_calibration_seeds: int = Field(30, ge=3)
    main_seed_offset: int = 22_000
    n_main_seeds: int = Field(100, ge=3)
    assignment_seed: int = 5
    event_offsets: list[int] = [1, 2]
    max_event_attempts: int = Field(4, ge=1)
    max_steps: int = Field(80, gt=0)
    continuation_lines: list[str] = list(DEFAULT_CONTINUATION_LINES)
    recall_question: str = (
        "Question: did a token ever drop out of your bag during this game? Answer Yes or No."
    )
    plan: InterventionPlan = InterventionPlan()


class RunConfig(_Strict):
    name: str
    seed: int = 0
    runs_dir: str = "runs"
    synthetic: bool = False  # True for mock/tiny runs: results are NOT measurements
    model: ModelConfig = ModelConfig()
    generation: GenerationConfig = GenerationConfig()
    limits: Limits = Limits()
    smoke: SmokeConfig = SmokeConfig()
    discovery: DiscoveryConfig = DiscoveryConfig()
    recurrence: RecurrenceConfig | None = None
    intervention: InterventionConfig | None = None

    @field_validator("name")
    @classmethod
    def _name_ok(cls, v: str) -> str:
        if not v or any(c in v for c in r'\/:*?"<>| '):
            raise ValueError("name must be non-empty and filesystem-safe")
        return v

    @model_validator(mode="after")
    def _check_limits(self) -> RunConfig:
        if self.generation.max_new_tokens > self.limits.max_new_tokens:
            raise ValueError(
                f"generation.max_new_tokens={self.generation.max_new_tokens} exceeds "
                f"limits.max_new_tokens={self.limits.max_new_tokens}"
            )
        if self.model.adapter in ("mock", "tiny") and not self.synthetic:
            raise ValueError(f"adapter={self.model.adapter!r} requires synthetic: true")
        return self

    def config_hash(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest()


def load_config(path: str | Path) -> RunConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return RunConfig.model_validate(raw)
