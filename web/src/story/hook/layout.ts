// Camera framing for the hook. Pure functions of the hero box and the timeline's camera
// progress (split, final), so the composition adapts to any viewport without changing state(t).
import { FIG_H, GOAL, lerp, project, type S2 } from "./timeline";

export interface Box {
  w: number;
  h: number;
  /** top of the hero copy block (px from the top of the hero) */
  copyTop: number;
}

export interface Cam {
  cx: number;
  cy: number;
  sc: number;
}

export const toPx = (c: Cam, p: S2) => ({ x: c.cx + p.X * c.sc, y: c.cy + p.Y * c.sc });

const goalFeet = project({ x: GOAL[0], y: GOAL[1], h: 0 });

/** scene-space bounding box of one board, including a figure standing on the back rows and the counter */
const BOARD = { x0: -3.35, x1: 3.35, y0: -3.7, y1: 0.3 };
const BW = BOARD.x1 - BOARD.x0;
const BH = BOARD.y1 - BOARD.y0;

export function metrics(box: Box) {
  const mobile = box.w < 640;
  const mx = Math.max(16, box.w * 0.05);
  const top = mobile ? 64 : 72; // room for the skip button
  const bottom = mobile ? 92 : 104; // room for the caption
  return { mobile, mx, top, bottom };
}

function single(box: Box): Cam {
  const m = metrics(box);
  const sc = Math.min((box.w - 2 * m.mx) / BW, (box.h - m.top - m.bottom) / BH, 128);
  const cy = m.top + (box.h - m.top - m.bottom - BH * sc) / 2 - BOARD.y0 * sc;
  return { cx: box.w / 2, cy, sc };
}

function split(box: Box, which: 0 | 1): Cam {
  const m = metrics(box);
  const gap = m.mobile ? 14 : 40;
  const labels = m.mobile ? 40 : 52;
  const sc = Math.min((box.w - 2 * m.mx - gap) / (2 * BW), (box.h - m.top - m.bottom - labels) / BH, 96);
  const cy = m.top + (box.h - m.top - m.bottom - labels - BH * sc) / 2 - BOARD.y0 * sc;
  const off = (BW * sc) / 2 + gap / 2;
  return { cx: box.w / 2 + (which === 0 ? -off : off), cy, sc };
}

/** final composition: the twins stand side by side above the hero copy */
export function finalFrame(box: Box) {
  const m = metrics(box);
  const top = m.mobile ? 28 : 40;
  const label = m.mobile ? 40 : 50;
  const bottom = Math.max(top + 140, box.copyTop - (m.mobile ? 8 : 20));
  // the figure plus its number column (about 1.25 figure heights) must fit between top and the labels
  const figPx = Math.max(44, Math.min(m.mobile ? 92 : 124, (bottom - label - top) / 2.3));
  const feetY = bottom - label;
  const sep = Math.min(box.w * 0.42, Math.max(figPx * 2.3, m.mobile ? 120 : 220));
  return { figPx, feetY, sep };
}

function final(box: Box, which: 0 | 1): Cam {
  const f = finalFrame(box);
  const sc = f.figPx / (FIG_H * goalFeet.k);
  const x = box.w / 2 + (which === 0 ? -f.sep / 2 : f.sep / 2);
  return { cx: x - goalFeet.X * sc, cy: f.feetY - goalFeet.Y * sc, sc };
}

const mix = (a: Cam, b: Cam, u: number): Cam => ({ cx: lerp(a.cx, b.cx, u), cy: lerp(a.cy, b.cy, u), sc: lerp(a.sc, b.sc, u) });

export function cameraFor(box: Box, which: 0 | 1, s: number, f: number): Cam {
  // run B has no "single" phase: it slides in from the right as run A moves left
  const b = split(box, 1);
  const a = which === 0 ? mix(single(box), split(box, 0), s) : { ...b, cx: b.cx + (1 - s) * box.w * 0.3 };
  return f > 0 ? mix(a, final(box, which), f) : a;
}

/** where each run's label sits: under its board while split, under the figure at the end */
export function labelAnchor(box: Box, cam: Cam, figureFeet: S2, follow: number) {
  const m = metrics(box);
  const board = toPx(cam, { X: 0, Y: BOARD.y1 + 0.1 });
  const under = toPx(cam, figureFeet);
  return { x: lerp(board.x, under.x, follow), y: lerp(board.y + (m.mobile ? 12 : 16), under.y + (m.mobile ? 20 : 26), follow) };
}

/** score counter: just above the back-right corner of the board */
export const COUNTER_AT: S2 = { X: 2.45, Y: -3.28 };
