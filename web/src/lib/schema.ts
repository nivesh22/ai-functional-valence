// Mirror of src/functional_valence/reporting/bundle_schema.py (the data contract).
// Consumers rely only on the file names, columns and keys declared there; extra columns/keys
// are allowed and ignored unless explicitly used as optional extras.

export const BUNDLE_SCHEMA_VERSION = "1.0";
export const SUPPORTED_MAJOR = 1;
export const BUNDLE_MANIFEST = "bundle.json";

export const STAGES = ["smoke", "discovery", "recurrence", "intervention"] as const;
export type Stage = (typeof STAGES)[number];

export interface SourceRun {
  run_id: string;
  stage: Stage;
  synthetic: boolean;
  config_hash: string | null;
  model_name: string | null;
  model_revision: string | null;
  status: string | null;
  [extra: string]: unknown;
}

export interface BundleManifest {
  schema_version: string;
  name: string;
  created_at: string;
  synthetic: boolean;
  source_runs: SourceRun[];
  files: Record<string, string>;
  package_version: string | null;
  git_commit: string | null;
  git_dirty: boolean | null;
  notes: string[];
  [extra: string]: unknown;
}

// File layout (relative to the bundle root)
export const SMOKE_SUMMARY = "smoke/summary.json";
export const DISCOVERY_SUMMARY = "discovery/summary.json";
export const DISCOVERY_LAYER_METRICS = "discovery/layer_metrics.csv";
export const DISCOVERY_LAYER_METRICS_COLUMNS = [
  "split",
  "direction",
  "layer",
  "auroc",
  "auroc_ci_low",
  "auroc_ci_high",
] as const;
export const DISCOVERY_ALIGNMENT = "discovery/alignment.csv";
export const DISCOVERY_ALIGNMENT_COLUMNS = ["layer_a", "layer_b", "cosine"] as const;
export const DISCOVERY_PROJECTIONS = "discovery/test_projections.csv";
export const DISCOVERY_PROJECTIONS_COLUMNS = ["item_id", "domain", "label", "proj_A", "proj_B"] as const;
export const RECURRENCE_SUMMARY = "recurrence/summary.json";
export const RECURRENCE_TRAJECTORY = "recurrence/trajectory.csv";
export const RECURRENCE_TRAJECTORY_COLUMNS = [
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
] as const;
export const RECURRENCE_EPISODES = "recurrence/episodes.jsonl";
export const INTERVENTION_SUMMARY = "intervention/summary.json";
export const INTERVENTION_DOSE = "intervention/dose.csv";
export const INTERVENTION_DOSE_COLUMNS = ["k", "gap_closed", "gap_closed_ci_low", "gap_closed_ci_high", "p"] as const;
export const INTERVENTION_CHECKS = "intervention/checks.json";
export const INTERVENTION_COMPETENCE = "intervention/competence.csv";
export const INTERVENTION_COMPETENCE_COLUMNS = [
  "mode",
  "k",
  "history",
  "nll_per_token",
  "recall_accuracy",
  "n",
] as const;
export const CHOICES = "choices/choice_rates.csv";
export const CHOICES_COLUMNS = ["condition", "choice", "rate", "ci_low", "ci_high", "n"] as const;
export const HEATMAP = "activations/heatmap.csv";
export const HEATMAP_COLUMNS = ["source", "direction", "layer", "phase", "mean_d"] as const;
export const FIGURES_DIR = "figures";

// ---- typed rows (only contract columns, converted) -------------------------------------

export interface LayerMetricRow {
  split: string;
  direction: string;
  layer: number | null;
  auroc: number | null;
  auroc_ci_low: number | null;
  auroc_ci_high: number | null;
}
export interface AlignmentRow {
  layer_a: number | null;
  layer_b: number | null;
  cosine: number | null;
}
export interface ProjectionRow {
  item_id: string;
  domain: string;
  label: number | null;
  proj_A: number | null;
  proj_B: number | null;
}
export interface TrajectoryRow {
  direction: string;
  step_order: number | null;
  step: string;
  phase: string;
  n: number | null;
  mean_z_setback: number | null;
  mean_z_neutral: number | null;
  mean_d: number | null;
  mean_d_ci_low: number | null;
  mean_d_ci_high: number | null;
}
export interface DoseRow {
  k: number | null;
  gap_closed: number | null;
  gap_closed_ci_low: number | null;
  gap_closed_ci_high: number | null;
  p: number | null;
}
export interface CompetenceRow {
  mode: string;
  k: number | null;
  history: string;
  nll_per_token: number | null;
  recall_accuracy: number | null;
  n: number | null;
}
export interface ChoiceRow {
  condition: string;
  choice: string;
  rate: number | null;
  ci_low: number | null;
  ci_high: number | null;
  n: number | null;
}
export interface HeatmapRow {
  source: string;
  direction: string;
  layer: number | null;
  phase: string;
  mean_d: number | null;
}

export interface EpisodeStep {
  t?: number;
  pos: [number, number];
  action?: string | null;
  event?: string | null;
  score?: number | null;
  /** optional extra: full token list after this step (overrides the derived list) */
  tokens?: [number, number][];
  /** optional extra: where a knocked-out token was re-placed */
  token_replaced_at?: [number, number] | null;
  [extra: string]: unknown;
}

export interface Episode {
  seed: number | string;
  condition: string;
  width: number;
  height: number;
  walls?: [number, number][];
  tokens?: [number, number][];
  start: [number, number];
  event_step?: number | null;
  terminal_score?: number | null;
  steps?: EpisodeStep[];
  [extra: string]: unknown;
}

export type JsonObject = Record<string, unknown>;
