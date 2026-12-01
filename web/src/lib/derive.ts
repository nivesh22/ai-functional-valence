// Pure reshaping of bundle tables for charts (no colours, no DOM).

import type { AlignmentRow, CompetenceRow, HeatmapRow, LayerMetricRow, TrajectoryRow } from "./schema";

const uniq = <T,>(xs: T[]) => [...new Set(xs)];
const numSort = (a: number, b: number) => a - b;

export function directionsOf(rows: { direction: string }[]): string[] {
  return uniq(rows.map((r) => r.direction)).sort();
}

export interface Pt {
  x: number;
  y: number | null;
  lo: number | null;
  hi: number | null;
}

/** AUROC by layer for one direction and split, sorted by layer. */
export function aurocSeries(rows: LayerMetricRow[], direction: string, split: string): Pt[] {
  return rows
    .filter((r) => r.direction === direction && r.split === split && r.layer !== null)
    .map((r) => ({ x: r.layer as number, y: r.auroc, lo: r.auroc_ci_low, hi: r.auroc_ci_high }))
    .sort((a, b) => a.x - b.x);
}

export interface Matrix {
  rows: string[];
  cols: string[];
  cells: { row: string; col: string; value: number | null }[];
  maxAbs: number;
}

/** Pivot alignment rows: rows = layer_a, cols = layer_b (numeric order). */
export function alignmentMatrix(rows: AlignmentRow[]): Matrix {
  const ok = rows.filter((r) => r.layer_a !== null && r.layer_b !== null);
  const ra = uniq(ok.map((r) => r.layer_a as number)).sort(numSort);
  const cb = uniq(ok.map((r) => r.layer_b as number)).sort(numSort);
  const vals = ok.map((r) => r.cosine).filter((v): v is number => v !== null);
  return {
    rows: ra.map(String),
    cols: cb.map(String),
    cells: ok.map((r) => ({ row: String(r.layer_a), col: String(r.layer_b), value: r.cosine })),
    maxAbs: vals.length ? Math.max(...vals.map(Math.abs)) : 0,
  };
}

export interface StepInfo {
  order: number;
  step: string;
  phase: string;
}

/** Step axis of the recurrence trajectory (unique step_order, sorted). */
export function trajectorySteps(rows: TrajectoryRow[]): StepInfo[] {
  const seen = new Map<number, StepInfo>();
  for (const r of rows) {
    if (r.step_order === null || seen.has(r.step_order)) continue;
    seen.set(r.step_order, { order: r.step_order, step: r.step, phase: r.phase });
  }
  return [...seen.values()].sort((a, b) => a.order - b.order);
}

export function trajectorySeries(rows: TrajectoryRow[], direction: string): (Pt & { n: number | null; phase: string; step: string })[] {
  return rows
    .filter((r) => r.direction === direction && r.step_order !== null)
    .map((r) => ({
      x: r.step_order as number,
      y: r.mean_d,
      lo: r.mean_d_ci_low,
      hi: r.mean_d_ci_high,
      n: r.n,
      phase: r.phase,
      step: r.step,
    }))
    .sort((a, b) => a.x - b.x);
}

export const kLabel = (k: number | null) => (k === null ? "—" : String(k));

/** Competence: groups = "mode · history" (sorted), categories = k labels (numeric order, "—" first). */
export function competenceShape(rows: CompetenceRow[]): { groups: string[]; categories: string[] } {
  const groups = uniq(rows.map((r) => `${r.mode} · ${r.history}`)).sort();
  const ks = uniq(rows.map((r) => r.k));
  const categories = [
    ...(ks.includes(null) ? ["—"] : []),
    ...ks.filter((k): k is number => k !== null).sort(numSort).map(String),
  ];
  return { groups, categories };
}

export interface HeatPanel {
  source: string;
  direction: string;
  matrix: Matrix;
}

/** Activation heatmap panels per (source, direction); rows = layer, cols = phase (first-seen order). */
export function heatmapPanels(rows: HeatmapRow[]): { panels: HeatPanel[]; maxAbs: number } {
  const phases = uniq(rows.map((r) => r.phase));
  const keys = uniq(rows.map((r) => `${r.source}\u0000${r.direction}`)).sort();
  const vals = rows.map((r) => r.mean_d).filter((v): v is number => v !== null && Number.isFinite(v));
  const panels = keys.map((k) => {
    const [source = "", direction = ""] = k.split("\u0000");
    const sub = rows.filter((r) => r.source === source && r.direction === direction && r.layer !== null);
    const layers = uniq(sub.map((r) => r.layer as number)).sort(numSort);
    const cols = phases.filter((p) => sub.some((r) => r.phase === p));
    return {
      source,
      direction,
      matrix: {
        rows: layers.map(String),
        cols,
        cells: sub.map((r) => ({ row: String(r.layer), col: r.phase, value: r.mean_d })),
        maxAbs: 0,
      },
    };
  });
  const maxAbs = vals.length ? Math.max(...vals.map(Math.abs)) : 0;
  return { panels, maxAbs: maxAbs > 0 ? maxAbs : 1 };
}
