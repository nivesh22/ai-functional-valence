// Tolerant bundle loading (port of reporting/load.py:load_bundle).
// A missing section is null ("not run / not available"); a malformed section is null plus a
// warning, so one bad table never hides the rest. Nothing is ever invented.

import {
  BundleError,
  UnsupportedSchemaVersion,
  decodeUtf8,
  isObject,
  num,
  parseCsv,
  parseJson,
  parseJsonObject,
  parseJsonl,
  requireColumns,
} from "./parse";
import * as S from "./schema";
import type {
  AlignmentRow,
  BundleManifest,
  ChoiceRow,
  CompetenceRow,
  DoseRow,
  Episode,
  HeatmapRow,
  JsonObject,
  LayerMetricRow,
  ProjectionRow,
  SourceRun,
  TrajectoryRow,
} from "./schema";
import { resolveBundlePath } from "./verify";

/** Abstract file access, so the same loader runs in the browser (fetch) and in tests (fs). */
export interface FileSource {
  /** Every file actually present in the bundle ('/'-separated), if known; null = unknown. */
  listing(): string[] | null;
  /** Raw bytes of a safe relative path, or null if absent. */
  get(rel: string): Promise<Uint8Array | null>;
}

export interface Bundle {
  manifest: BundleManifest;
  smoke: JsonObject | null;
  discovery: JsonObject | null;
  layerMetrics: LayerMetricRow[] | null;
  alignment: AlignmentRow[] | null;
  projections: ProjectionRow[] | null;
  recurrence: JsonObject | null;
  trajectory: TrajectoryRow[] | null;
  episodes: Episode[] | null;
  intervention: JsonObject | null;
  dose: DoseRow[] | null;
  interventionChecks: JsonObject | null;
  competence: CompetenceRow[] | null;
  choices: ChoiceRow[] | null;
  heatmap: HeatmapRow[] | null;
  /** figures/<name>.png present in the bundle */
  figures: string[];
  /** every file present (for downloads), including bundle.json */
  files: string[];
  warnings: string[];
}

const str = (v: unknown): string | null => (typeof v === "string" ? v : null);

function validateManifest(raw: unknown): BundleManifest {
  if (!isObject(raw)) throw new BundleError("bundle.json must contain a JSON object");
  const version = String(raw.schema_version ?? S.BUNDLE_SCHEMA_VERSION);
  const major = Number.parseInt(version.split(".")[0] ?? "", 10);
  if (!/^\d+/.test(version) || Number.isNaN(major)) {
    throw new UnsupportedSchemaVersion(`unparseable schema_version '${version}'`);
  }
  if (major !== S.SUPPORTED_MAJOR) {
    throw new UnsupportedSchemaVersion(
      `bundle schema_version '${version}' is not supported by this dashboard ` +
        `(expects major version ${S.SUPPORTED_MAJOR}, i.e. ${S.BUNDLE_SCHEMA_VERSION})`,
    );
  }
  const problems: string[] = [];
  if (typeof raw.name !== "string") problems.push("name must be a string");
  if (typeof raw.created_at !== "string") problems.push("created_at must be a string");
  if (typeof raw.synthetic !== "boolean") problems.push("synthetic must be a boolean");
  if (!Array.isArray(raw.source_runs)) problems.push("source_runs must be a list");
  const files = raw.files ?? {};
  if (!isObject(files) || Object.values(files).some((v) => typeof v !== "string")) {
    problems.push("files must map relative paths to sha256 strings");
  }
  const runs: SourceRun[] = [];
  if (Array.isArray(raw.source_runs)) {
    raw.source_runs.forEach((r, i) => {
      if (!isObject(r)) {
        problems.push(`source_runs[${i}] must be an object`);
        return;
      }
      if (typeof r.run_id !== "string") problems.push(`source_runs[${i}].run_id must be a string`);
      if (!S.STAGES.includes(r.stage as S.Stage)) {
        problems.push(`source_runs[${i}].stage must be one of ${S.STAGES.join("/")}`);
      }
      if (typeof r.synthetic !== "boolean") problems.push(`source_runs[${i}].synthetic must be a boolean`);
      runs.push({
        ...r,
        run_id: String(r.run_id),
        stage: r.stage as S.Stage,
        synthetic: r.synthetic === true,
        config_hash: str(r.config_hash),
        model_name: str(r.model_name),
        model_revision: str(r.model_revision),
        status: str(r.status),
      });
    });
  }
  const notes = raw.notes ?? [];
  if (!Array.isArray(notes) || notes.some((n) => typeof n !== "string")) {
    problems.push("notes must be a list of strings");
  }
  if (problems.length) {
    throw new BundleError(`bundle.json does not match the bundle schema: ${problems.join("; ")}`);
  }
  return {
    ...raw,
    schema_version: version,
    name: raw.name as string,
    created_at: raw.created_at as string,
    synthetic: raw.synthetic as boolean,
    source_runs: runs,
    files: files as Record<string, string>,
    package_version: str(raw.package_version),
    git_commit: str(raw.git_commit),
    git_dirty: typeof raw.git_dirty === "boolean" ? raw.git_dirty : null,
    notes: notes as string[],
  };
}

export function parseManifest(bytes: Uint8Array): BundleManifest {
  let raw: unknown;
  try {
    raw = parseJson(decodeUtf8(bytes));
  } catch (e) {
    throw new BundleError(`bundle.json is not valid JSON: ${(e as Error).message}`);
  }
  return validateManifest(raw);
}

// ---- table converters --------------------------------------------------------------------

type Conv<T> = (r: Record<string, string>) => T;
const s = (r: Record<string, string>, k: string): string => r[k] ?? "";

const convLayerMetrics: Conv<LayerMetricRow> = (r) => ({
  split: s(r, "split"),
  direction: s(r, "direction"),
  layer: num(r.layer),
  auroc: num(r.auroc),
  auroc_ci_low: num(r.auroc_ci_low),
  auroc_ci_high: num(r.auroc_ci_high),
});
const convAlignment: Conv<AlignmentRow> = (r) => ({
  layer_a: num(r.layer_a),
  layer_b: num(r.layer_b),
  cosine: num(r.cosine),
});
const convProjections: Conv<ProjectionRow> = (r) => ({
  item_id: s(r, "item_id"),
  domain: s(r, "domain"),
  label: num(r.label),
  proj_A: num(r.proj_A),
  proj_B: num(r.proj_B),
});
const convTrajectory: Conv<TrajectoryRow> = (r) => ({
  direction: s(r, "direction"),
  step_order: num(r.step_order),
  step: s(r, "step"),
  phase: s(r, "phase"),
  n: num(r.n),
  mean_z_setback: num(r.mean_z_setback),
  mean_z_neutral: num(r.mean_z_neutral),
  mean_d: num(r.mean_d),
  mean_d_ci_low: num(r.mean_d_ci_low),
  mean_d_ci_high: num(r.mean_d_ci_high),
});
const convDose: Conv<DoseRow> = (r) => ({
  k: num(r.k),
  gap_closed: num(r.gap_closed),
  gap_closed_ci_low: num(r.gap_closed_ci_low),
  gap_closed_ci_high: num(r.gap_closed_ci_high),
  p: num(r.p),
});
const convCompetence: Conv<CompetenceRow> = (r) => ({
  mode: s(r, "mode"),
  k: num(r.k),
  history: s(r, "history"),
  nll_per_token: num(r.nll_per_token),
  recall_accuracy: num(r.recall_accuracy),
  n: num(r.n),
});
const convChoices: Conv<ChoiceRow> = (r) => ({
  condition: s(r, "condition"),
  choice: s(r, "choice"),
  rate: num(r.rate),
  ci_low: num(r.ci_low),
  ci_high: num(r.ci_high),
  n: num(r.n),
});
const convHeatmap: Conv<HeatmapRow> = (r) => ({
  source: s(r, "source"),
  direction: s(r, "direction"),
  layer: num(r.layer),
  phase: s(r, "phase"),
  mean_d: num(r.mean_d),
});

export function parseTable<T>(bytes: Uint8Array, rel: string, cols: readonly string[], conv: Conv<T>): T[] {
  const table = parseCsv(decodeUtf8(bytes));
  requireColumns(table, cols, rel);
  return table.rows.map(conv);
}

function isPair(v: unknown): v is [number, number] {
  return Array.isArray(v) && v.length >= 2 && typeof v[0] === "number" && typeof v[1] === "number";
}

/** Episodes need at least seed, condition, width, height, start for replay. */
export function validateEpisodes(objs: Record<string, unknown>[], rel: string): Episode[] {
  objs.forEach((o, i) => {
    const missing = ["seed", "condition", "width", "height", "start"].filter((k) => !(k in o));
    if (missing.length) throw new BundleError(`${rel}:${i + 1}: missing keys [${missing.join(", ")}]`);
    if (!isPair(o.start)) throw new BundleError(`${rel}:${i + 1}: start must be [x, y]`);
    if (typeof o.width !== "number" || typeof o.height !== "number") {
      throw new BundleError(`${rel}:${i + 1}: width/height must be numbers`);
    }
    if (o.steps !== undefined && o.steps !== null) {
      if (!Array.isArray(o.steps)) throw new BundleError(`${rel}:${i + 1}: steps must be a list`);
      o.steps.forEach((st, j) => {
        if (!isObject(st) || !isPair(st.pos)) {
          throw new BundleError(`${rel}:${i + 1}: steps[${j}].pos must be [x, y]`);
        }
      });
    }
  });
  return objs as unknown as Episode[];
}

// ---- loader -----------------------------------------------------------------------------

export async function loadBundle(source: FileSource): Promise<Bundle> {
  const listing = source.listing();
  const has = (rel: string) => listing === null || listing.includes(rel);
  const manifestBytes = await source.get(S.BUNDLE_MANIFEST);
  if (manifestBytes === null) throw new BundleError("bundle.json not found: not a results bundle");
  const manifest = parseManifest(manifestBytes);

  const warnings: string[] = [];
  async function section<T>(rel: string, parse: (b: Uint8Array) => T): Promise<T | null> {
    if (!has(rel)) return null;
    let bytes: Uint8Array | null;
    try {
      bytes = await source.get(rel);
    } catch (e) {
      warnings.push(`${rel}: could not load (${(e as Error).message})`);
      return null;
    }
    if (bytes === null) return null;
    try {
      return parse(bytes);
    } catch (e) {
      warnings.push(`${rel}: could not load (${(e as Error).message})`);
      return null;
    }
  }
  const obj = (rel: string) => section(rel, (b) => parseJsonObject(decodeUtf8(b), rel));
  const tab = <T,>(rel: string, cols: readonly string[], conv: Conv<T>) =>
    section(rel, (b) => parseTable(b, rel, cols, conv));

  const [
    smoke,
    discovery,
    layerMetrics,
    alignment,
    projections,
    recurrence,
    trajectory,
    episodes,
    intervention,
    dose,
    interventionChecks,
    competence,
    choices,
    heatmap,
  ] = await Promise.all([
    obj(S.SMOKE_SUMMARY),
    obj(S.DISCOVERY_SUMMARY),
    tab(S.DISCOVERY_LAYER_METRICS, S.DISCOVERY_LAYER_METRICS_COLUMNS, convLayerMetrics),
    tab(S.DISCOVERY_ALIGNMENT, S.DISCOVERY_ALIGNMENT_COLUMNS, convAlignment),
    tab(S.DISCOVERY_PROJECTIONS, S.DISCOVERY_PROJECTIONS_COLUMNS, convProjections),
    obj(S.RECURRENCE_SUMMARY),
    tab(S.RECURRENCE_TRAJECTORY, S.RECURRENCE_TRAJECTORY_COLUMNS, convTrajectory),
    section(S.RECURRENCE_EPISODES, (b) =>
      validateEpisodes(parseJsonl(decodeUtf8(b), S.RECURRENCE_EPISODES), S.RECURRENCE_EPISODES),
    ),
    obj(S.INTERVENTION_SUMMARY),
    tab(S.INTERVENTION_DOSE, S.INTERVENTION_DOSE_COLUMNS, convDose),
    obj(S.INTERVENTION_CHECKS),
    tab(S.INTERVENTION_COMPETENCE, S.INTERVENTION_COMPETENCE_COLUMNS, convCompetence),
    tab(S.CHOICES, S.CHOICES_COLUMNS, convChoices),
    tab(S.HEATMAP, S.HEATMAP_COLUMNS, convHeatmap),
  ]);

  const present = new Set<string>(listing ?? []);
  for (const k of Object.keys(manifest.files)) {
    const safe = resolveBundlePath(k);
    if (safe !== null && (listing === null || listing.includes(safe))) present.add(safe);
  }
  present.add(S.BUNDLE_MANIFEST);
  const files = [...present].sort();
  const figRe = new RegExp(`^${S.FIGURES_DIR}/[^/]+\\.png$`, "i");
  const figures = files.filter((f) => figRe.test(f));

  return {
    manifest,
    smoke,
    discovery,
    layerMetrics,
    alignment,
    projections,
    recurrence,
    trajectory,
    episodes,
    intervention,
    dose,
    interventionChecks,
    competence,
    choices,
    heatmap,
    figures,
    files,
    warnings,
  };
}
