// Grid-replay state (port of reporting/charts.py:replay_state).
//
// Frame 0 is the initial board (agent at `start`); frame t >= 1 is the board after the t-th
// entry of `steps`. x = column, y = row (row 0 at the top). Remaining tokens are the initial
// tokens minus cells stepped on with event "success". A setback knocks a token out and
// re-places it somewhere; the re-placement cell is not part of the schema, so it is shown
// only when a step carries the optional `tokens` list, which then overrides (and resets the
// "unplaced" count).

import type { Episode } from "./schema";

export type Cell = [number, number];

export interface ReplayState {
  t: number;
  nSteps: number;
  pos: Cell;
  tokens: Cell[];
  unplacedTokens: number;
  event: string | null;
  action: string | null;
  score: number;
  /** positions visited from start to frame t (inclusive) */
  path: Cell[];
  /** optional extra: re-placement cell recorded on the current step */
  replacedAt: Cell | null;
}

export function stepCount(ep: Episode): number {
  return Array.isArray(ep.steps) ? ep.steps.length : 0;
}

export function clampFrame(t: number, nSteps: number): number {
  if (!Number.isFinite(t)) return 0;
  return Math.max(0, Math.min(Math.trunc(t), nSteps));
}

const cell = (p: readonly unknown[]): Cell => [Number(p[0]), Number(p[1])];
const same = (a: Cell, b: Cell) => a[0] === b[0] && a[1] === b[1];

export function replayState(ep: Episode, frame: number): ReplayState {
  const steps = Array.isArray(ep.steps) ? ep.steps : [];
  const t = clampFrame(frame, steps.length);
  let pos = cell(ep.start);
  let tokens: Cell[] = (ep.tokens ?? []).map(cell);
  let unplaced = 0;
  const path: Cell[] = [pos];
  for (const s of steps.slice(0, t)) {
    pos = cell(s.pos);
    path.push(pos);
    if (s.event === "success") {
      const i = tokens.findIndex((tk) => same(tk, pos));
      if (i >= 0) tokens.splice(i, 1);
    } else if (s.event === "setback") {
      unplaced += 1;
    }
    if (Array.isArray(s.tokens)) {
      tokens = s.tokens.map(cell);
      unplaced = 0;
    }
  }
  const cur = t >= 1 ? steps[t - 1] : undefined;
  const rep = cur?.token_replaced_at;
  return {
    t,
    nSteps: steps.length,
    pos,
    tokens,
    unplacedTokens: unplaced,
    event: cur?.event ?? null,
    action: cur?.action ?? null,
    score: typeof cur?.score === "number" ? cur.score : 0,
    path,
    replacedAt: Array.isArray(rep) ? cell(rep) : null,
  };
}

/** Episodes grouped by seed, then by condition (first occurrence wins). */
export function episodesBySeed(eps: Episode[]): Map<string, Map<string, Episode>> {
  const out = new Map<string, Map<string, Episode>>();
  for (const e of eps) {
    const key = String(e.seed);
    let m = out.get(key);
    if (!m) {
      m = new Map();
      out.set(key, m);
    }
    if (!m.has(String(e.condition))) m.set(String(e.condition), e);
  }
  return out;
}

export function sortedSeeds(bySeed: Map<string, Map<string, Episode>>): string[] {
  return [...bySeed.keys()].sort((a, b) => {
    const na = Number(a);
    const nb = Number(b);
    return Number.isFinite(na) && Number.isFinite(nb) ? na - nb : a.localeCompare(b);
  });
}
