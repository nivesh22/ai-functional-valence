// Every number the story shows, read from the bundle (never hard-coded). A value that is
// missing or malformed is null, and the story then renders its sentence without the number.

import type { Bundle } from "./bundle";
import { isObject } from "./parse";
import { controlsMaxAbsD } from "./status";

type Obj = Record<string, unknown>;
const o = (v: unknown): Obj => (isObject(v) ? v : {});
const n = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);
const s = (v: unknown): string | null => (typeof v === "string" && v ? v : null);

export interface Ci {
  value: number;
  lo: number | null;
  hi: number | null;
}

export interface StoryNumbers {
  model: string | null;
  createdAt: string | null;
  numLayers: number | null;
  hiddenSize: number | null;
  selectedLayer: number | null;
  /** cos(A, B) at the selected layer, test split */
  cosAB: number | null;
  /** angle in degrees implied by cos(A, B) */
  angleDeg: number | null;
  /** label-shuffle |cos| null 95th percentile */
  shuffleNullQ95: number | null;
  randomNullQ95: number | null;
  h1Threshold: number | null;
  h1Passed: boolean | null;
  testA: Ci | null;
  testB: Ci | null;
  lexicalEmotion: number | null;
  lexicalGame: number | null;
  crossAOnGame: number | null;
  crossBOnEmotion: number | null;
  gateCiLow: number | null;
  discoveryGates: [string, boolean][];
  h1Checks: { name: string; observed: number | null; threshold: number | null; passed: boolean | null }[];
  primaryDir: string;
  /** primary recurrence effect (B) */
  primary: (Ci & { p: number | null; dz: number | null }) | null;
  secondaryA: (Ci & { p: number | null }) | null;
  nPairs: number | null;
  nExcluded: number | null;
  nAssigned: number | null;
  exclusionReasons: string[];
  controlsMaxAbsD: number | null;
  controlsTolerance: number | null;
  recurrenceDecision: string | null;
  lengthMatched: (Ci & { n: number | null; p: number | null }) | null;
  /** intervention */
  doses: { k: number; gap: number; lo: number | null; hi: number | null }[];
  maxGapClosed: number | null;
  maxGapK: number | null;
  minGapClosed: number | null;
  eventGap: Ci | null;
  interventionLayers: number[];
  mainRun: boolean | null;
  causalClaimPermitted: boolean | null;
  interventionDecision: string | null;
  nllMin: number | null;
  nllMax: number | null;
  shamMaxRatio: number | null;
  noopRelL2Max: number | null;
  weightsUnchanged: boolean | null;
  amendments: string[];
  setbackNeedle: string | null;
  calibrationSeeds: number | null;
  /** v1 directions run kept on record (from the seed-disjointness provenance) */
  v1RunId: string | null;
  runIds: { stage: string; runId: string }[];
  choicesRun: boolean;
}

function ci(v: unknown, key: string): Ci | null {
  const d = o(v);
  const value = n(d[key]);
  return value === null ? null : { value, lo: n(d.ci_low), hi: n(d.ci_high) };
}

export function storyNumbers(b: Bundle): StoryNumbers {
  const sm = o(b.smoke);
  const d = o(b.discovery);
  const h1 = o(d.h1);
  const checks = Array.isArray(h1.checks) ? h1.checks.filter(isObject) : [];
  const checkBy = (name: string) => checks.find((c) => c.name === name);
  const cos = n(h1.cosine);
  const lex = o(d.lexical_baseline);
  const cr = o(d.cross_readout);
  const r = o(b.recurrence);
  const primaryDir = s(r.primary_direction) ?? "B";
  const primRaw = o(o(r.primary)[primaryDir]);
  const prim = ci(primRaw, "mean_d");
  const aRaw = o(o(r.primary).A);
  const aCi = primaryDir === "A" ? null : ci(aRaw, "mean_d");
  const lm = o(r.length_matched);
  const lmCi = ci(lm, "mean_d");
  const iv = o(b.intervention);
  const plan = o(iv.plan);
  const doses = (b.dose ?? [])
    .filter((r) => r.k !== null && r.gap_closed !== null)
    .map((r) => ({ k: r.k as number, gap: r.gap_closed as number, lo: r.gap_closed_ci_low, hi: r.gap_closed_ci_high }))
    .sort((a, b) => a.k - b.k);
  const best = doses.length ? doses.reduce((a, c) => (c.gap > a.gap ? c : a)) : null;
  const nlls = (b.competence ?? []).map((c) => c.nll_per_token).filter((v): v is number => v !== null && Number.isFinite(v));
  const ck = o(b.interventionChecks);
  const shamDetail = o(o(ck.calibration_sham_b_ratio_max).detail);
  const noopDetail = o(o(ck.calibration_noop_rel_l2_max).detail);
  const span = o(o(ck.span_located_every_setback_prompt_calibration).detail);
  const sources = o(o(ck.seeds_disjoint).detail).sources;
  const v1 = Array.isArray(sources) ? sources.filter(isObject).find((x) => x.role === "other_m2_run") : undefined;
  const wu = o(ck.weights_unchanged);
  const excl = Array.isArray(r.exclusions) ? r.exclusions.filter(isObject) : [];
  const reasons = [
    ...new Set(
      excl.flatMap((e) =>
        String(e.reason ?? "")
          .split(";")
          .map((x) => x.split(":")[1] ?? "")
          .filter(Boolean),
      ),
    ),
  ];
  const ivLayers = Array.isArray(plan.intervention_layers) ? plan.intervention_layers.filter((x): x is number => typeof x === "number") : [];
  const calib = o(iv.exclusions);
  return {
    model: b.manifest.source_runs.find((x) => x.model_name)?.model_name ?? s(sm.model_name),
    createdAt: b.manifest.created_at || null,
    numLayers: n(sm.num_layers),
    hiddenSize: n(sm.hidden_size),
    selectedLayer: n(d.selected_layer),
    cosAB: cos,
    angleDeg: cos === null || Math.abs(cos) > 1 ? null : (Math.acos(cos) * 180) / Math.PI,
    shuffleNullQ95: n(checkBy("cosine_shuffle_null")?.threshold),
    randomNullQ95: n(checkBy("cosine_random_null")?.threshold),
    h1Threshold: n(h1.threshold),
    h1Passed: typeof h1.passed === "boolean" ? h1.passed : null,
    testA: ci(o(d.test).A, "auroc"),
    testB: ci(o(d.test).B, "auroc"),
    lexicalEmotion: n(lex.emotion),
    lexicalGame: n(lex.game),
    crossAOnGame: n(cr.A_on_game),
    crossBOnEmotion: n(cr.B_on_emotion),
    gateCiLow: n(o(d.gate_thresholds).min_auroc_ci_low),
    discoveryGates: Object.entries(o(d.gates)).map(([k, v]) => [k, v === true]),
    h1Checks: checks.map((c) => ({
      name: String(c.name ?? ""),
      observed: n(c.observed),
      threshold: n(c.threshold),
      passed: typeof c.passed === "boolean" ? c.passed : null,
    })),
    primaryDir,
    primary: prim ? { ...prim, p: n(primRaw.p), dz: n(primRaw.dz) } : null,
    secondaryA: aCi ? { ...aCi, p: n(aRaw.p) } : null,
    nPairs: n(r.n_pairs),
    nExcluded: n(r.n_excluded),
    nAssigned: n(r.n_seeds_assigned),
    exclusionReasons: reasons,
    controlsMaxAbsD: controlsMaxAbsD(r.controls_max_abs_d),
    controlsTolerance: n(r.controls_tolerance),
    recurrenceDecision: s(r.decision),
    lengthMatched: lmCi ? { ...lmCi, n: n(lm.n_seeds_matched), p: n(lm.p) } : null,
    doses,
    maxGapClosed: best?.gap ?? null,
    maxGapK: best?.k ?? null,
    minGapClosed: n(iv.min_gap_closed),
    eventGap: ci(iv.event_gap, "value"),
    interventionLayers: ivLayers,
    mainRun: typeof iv.main_run === "boolean" ? iv.main_run : null,
    causalClaimPermitted: typeof iv.causal_claim_permitted === "boolean" ? iv.causal_claim_permitted : null,
    interventionDecision: s(iv.decision),
    nllMin: nlls.length ? Math.min(...nlls) : null,
    nllMax: nlls.length ? Math.max(...nlls) : null,
    shamMaxRatio: n(shamDetail.max),
    noopRelL2Max: n(noopDetail.max),
    weightsUnchanged: typeof wu.passed === "boolean" ? wu.passed : null,
    amendments: Array.isArray(iv.amendments) ? iv.amendments.map(String) : [],
    setbackNeedle: s(span.needle),
    calibrationSeeds: n(calib["calibration matched pairs built"]),
    v1RunId: v1 ? s(v1.run_id) : null,
    runIds: b.manifest.source_runs.map((x) => ({ stage: x.stage, runId: x.run_id })),
    choicesRun: b.choices !== null,
  };
}

// ---- formatting (plain-English display) ------------------------------------------------------

export const fixed = (v: number | null, d = 2): string | null => (v === null ? null : v.toFixed(d));
export const signed = (v: number | null, d = 2): string | null => (v === null ? null : `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(d)}`);
export const pct = (v: number | null, d = 0): string | null => (v === null ? null : `${(v * 100).toFixed(d)}%`);
export const deg = (v: number | null): string | null => (v === null ? null : `${Math.round(v)}°`);
export const int = (v: number | null): string | null => (v === null ? null : String(Math.round(v)));
export const thousands = (v: number | null): string | null => (v === null ? null : Math.round(v).toLocaleString("en-US"));

/** "1.2 × 10⁻¹⁵" style for tiny numbers. */
export function sci(v: number | null, digits = 1): string | null {
  if (v === null) return null;
  if (v === 0) return "0";
  const e = Math.floor(Math.log10(Math.abs(v)));
  const m = v / 10 ** e;
  const sup = String(e)
    .split("")
    .map((c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[Number(c)] ?? (c === "-" ? "⁻" : c))
    .join("");
  return `${m.toFixed(digits)} × 10${sup}`;
}

export function monthYear(iso: string | null): string | null {
  if (!iso) return null;
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return null;
  return d.toLocaleDateString("en-GB", { month: "long", year: "numeric", timeZone: "UTC" });
}

/** "Qwen/Qwen3-1.7B" -> "Qwen3-1.7B" */
export const shortModel = (m: string | null): string | null => (m ? (m.split("/").pop() ?? m) : null);
