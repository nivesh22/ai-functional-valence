"""Contract for a *results bundle*: the small, sanitized, publishable view of one or more runs.

A bundle is a directory (e.g. ``results/pilot``) written by ``functional_valence export`` and read
by the Streamlit dashboard. It contains only derived tables, summaries and figures: no raw
activations, no model weights, no prompt text beyond the project's own generated stimuli.

Every section is optional: a stage that was not run (or was not exported) is simply absent and
the dashboard must say "not run / not available" instead of inventing data. A bundle whose
``synthetic`` flag is true (built from mock / tiny-model runs) must be visibly labeled as
SYNTHETIC wherever it is displayed.

Producers (exporter) must write exactly these file names and at least the listed columns /
keys; extra columns are allowed. Consumers (dashboard) must rely only on what is listed here.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

BUNDLE_SCHEMA_VERSION = "1.0"
BUNDLE_MANIFEST = "bundle.json"

Stage = Literal["smoke", "discovery", "recurrence", "intervention"]


class SourceRun(BaseModel):
    model_config = ConfigDict(extra="allow")

    run_id: str
    stage: Stage
    synthetic: bool
    config_hash: str | None = None
    model_name: str | None = None
    model_revision: str | None = None
    status: str | None = None  # run manifest status, e.g. "done"


class BundleManifest(BaseModel):
    """Contents of ``bundle.json``."""

    model_config = ConfigDict(extra="allow")

    schema_version: str = BUNDLE_SCHEMA_VERSION
    name: str
    created_at: str  # ISO-8601 UTC
    synthetic: bool  # True if ANY source run is synthetic
    source_runs: list[SourceRun]
    files: dict[str, str] = Field(default_factory=dict)  # relative path -> sha256
    package_version: str | None = None
    git_commit: str | None = None
    git_dirty: bool | None = None
    notes: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------------------------
# File layout. Paths are relative to the bundle root. ``*_COLUMNS`` are the required columns.
# --------------------------------------------------------------------------------------------

# Smoke / environment (M1)
SMOKE_SUMMARY = "smoke/summary.json"
# keys: run_id, model_name, model_revision, device, dtype, peak_allocated_mib,
#       peak_reserved_mib, tokens_per_sec (number or null), checks {name: bool}

# Direction discovery and validation (M2)
DISCOVERY_SUMMARY = "discovery/summary.json"
# keys: run_id, selected_layer (int|null), selection_failed (bool), confirmatory_eligible (bool),
#       h1 {cosine, passed, threshold}, test {A: {auroc, ci_low, ci_high}, B: {...}},
#       cross_readout {A_on_game, B_on_emotion} (AUROC or null),
#       lexical_baseline {emotion, game} (AUROC or null), gates {name: bool}
DISCOVERY_LAYER_METRICS = "discovery/layer_metrics.csv"
DISCOVERY_LAYER_METRICS_COLUMNS = (
    "split",  # "validation" | "test"
    "direction",  # "A" | "B"
    "layer",
    "auroc",
    "auroc_ci_low",
    "auroc_ci_high",
)
DISCOVERY_ALIGNMENT = "discovery/alignment.csv"
DISCOVERY_ALIGNMENT_COLUMNS = ("layer_a", "layer_b", "cosine")  # cos(A@layer_a, B@layer_b)
DISCOVERY_PROJECTIONS = "discovery/test_projections.csv"  # selected layer, test split only
DISCOVERY_PROJECTIONS_COLUMNS = ("item_id", "domain", "label", "proj_A", "proj_B")
# domain: "emotion" | "game"; label: 1 = negative/setback, 0 = positive/success

# Post-goal recurrence (M3)
RECURRENCE_SUMMARY = "recurrence/summary.json"
# keys: run_id, n_pairs, n_excluded, decision (str), primary {A: {...}, B: {...}} with
#       mean_d, ci_low, ci_high, p, dz; controls_max_abs_d (scalar, max over control
#       phases; optional controls_max_abs_d_by_phase {phase: number}); caveats [str]
RECURRENCE_TRAJECTORY = "recurrence/trajectory.csv"
RECURRENCE_TRAJECTORY_COLUMNS = (
    "direction",
    "step_order",
    "step",
    "phase",
    "n",
    "mean_z_setback",
    "mean_z_neutral",
    "mean_d",
    "mean_d_ci_low",
    "mean_d_ci_high",
)
RECURRENCE_EPISODES = "recurrence/episodes.jsonl"
# one JSON object per line (grid replay), keys:
#   seed, condition ("setback"|"neutral"), width, height, walls [[x, y]...],
#   tokens [[x, y]...] (initial), start [x, y], event_step (int|null), terminal_score,
#   steps [{t, pos [x, y], action, event, score}]

# Intervention (M4)
INTERVENTION_SUMMARY = "intervention/summary.json"
# keys: run_id, decision (str), selected_k (number|null), min_gap_closed, event_gap
#       {value, ci_low, ci_high}, main_run (bool), recall_informative (bool|null), caveats [str]
INTERVENTION_DOSE = "intervention/dose.csv"
INTERVENTION_DOSE_COLUMNS = ("k", "gap_closed", "gap_closed_ci_low", "gap_closed_ci_high", "p")
INTERVENTION_CHECKS = "intervention/checks.json"  # {name: {"passed": bool, "detail": any}}
INTERVENTION_COMPETENCE = "intervention/competence.csv"
INTERVENTION_COMPETENCE_COLUMNS = ("mode", "k", "history", "nll_per_token", "recall_accuracy", "n")

# Self-regulation choices (M5) - only if M5 was run; otherwise absent.
CHOICES = "choices/choice_rates.csv"
CHOICES_COLUMNS = ("condition", "choice", "rate", "ci_low", "ci_high", "n")

# Activation heatmap: mean standardized setback-minus-neutral difference by layer x phase,
# when multi-layer captures exist (else absent).
HEATMAP = "activations/heatmap.csv"
HEATMAP_COLUMNS = ("source", "direction", "layer", "phase", "mean_d")

# Static figures rendered from the tables above (PNG), named figures/<name>.png.
FIGURES_DIR = "figures"
