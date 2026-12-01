// The opening hook ("Twins: same ending") as a deterministic timeline.
//
// Everything on screen is a pure function of the time t in seconds: `state(t)`. Nothing is
// accumulated between frames, so any frame can be rendered on its own (screenshots, tests,
// `#/?hook=<seconds>`), and a dropped frame never causes drift.
//
// World model: a 6x6 floor seen by a fixed pinhole camera. World coordinates are
// x (0..6, left to right), y (0..6, back to front, i.e. towards the viewer) and h (height
// above the floor), in grid-cell units. `project` maps them to scene units (one unit = one
// cell width at the front edge of the floor); the component then applies a 2-D camera
// (scale + translate) per run. The stick figure is posed in 3-D and projected, so turning,
// walking in depth and near/far limbs are all real geometry rather than 2-D tricks.
//
// Walk cycle: body travel along a path follows a smooth trapezoid velocity profile. Feet are
// planted at fixed world points spaced along the path, so the stepping cadence is tied to
// distance and planted feet never slide. Legs are solved by two-bone IK from the hip to
// the planted (or swinging) foot; hip height is limited by leg reach, which produces the
// natural bob (low at double support, high when the legs pass). Arms counter-swing with the
// opposite leg.

export const HOOK_END = 13;
export const GRID = 6;

// ---- small math -------------------------------------------------------------------------------

export const clamp01 = (x: number) => (x < 0 ? 0 : x > 1 ? 1 : x);
export const lerp = (a: number, b: number, u: number) => a + (b - a) * u;
/** progress of t through [t0, t1], clamped to 0..1 */
export const span = (t: number, t0: number, t1: number) => clamp01((t - t0) / (t1 - t0));
export const smooth = (u: number) => {
  const x = clamp01(u);
  return x * x * (3 - 2 * x);
};
export const easeInOut = (u: number) => {
  const x = clamp01(u);
  return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
};
export const easeOut = (u: number) => 1 - Math.pow(1 - clamp01(u), 3);
const easeOutBack = (u: number) => {
  const x = clamp01(u);
  const c = 1.6;
  return 1 + (c + 1) * Math.pow(x - 1, 3) + c * Math.pow(x - 1, 2);
};
/** a single smooth bump 0 -> 1 -> 0 over [t0, t1] */
const bump = (t: number, t0: number, t1: number) => (t <= t0 || t >= t1 ? 0 : Math.sin(Math.PI * ((t - t0) / (t1 - t0))));

// ---- camera / projection ----------------------------------------------------------------------

const Z0 = 24; // distance from the camera to the front edge of the floor
const CAM_H = 15; // camera height above the floor (looking horizontally)

export interface V3 {
  x: number;
  y: number;
  h: number;
}
export interface S2 {
  X: number;
  Y: number;
}

/** World point -> scene units. k is the perspective scale at that depth (1 at the front edge). */
export function project(p: V3): S2 & { k: number } {
  const z = Z0 + (GRID - p.y);
  const k = Z0 / z;
  return { X: (p.x - GRID / 2) * k, Y: (CAM_H - p.h) * k - CAM_H, k };
}

// ---- figure proportions (cell units) ----------------------------------------------------------

export const THIGH = 0.29;
export const SHIN = 0.29;
const LEG = THIGH + SHIN;
const TORSO = 0.32;
const NECK = 0.05;
export const HEAD_R = 0.108;
const UPPER_ARM = 0.2;
const FOREARM = 0.19;
const HIP_W = 0.04; // lateral offset of each leg from the centre line
const SHOULDER_W = 0.042;
const STANCE_W = 0.085; // lateral foot offset when standing facing the viewer
const FOOT = 0.075;
/** standing height of the figure (top of the head) */
export const FIG_H = LEG * 0.99 + TORSO + NECK + 2 * HEAD_R;
const STEP = 0.42; // nominal step length
const LIFT = 0.07; // swing-foot clearance

// ---- paths ------------------------------------------------------------------------------------

type Pt = readonly [number, number];

interface Path {
  pts: Pt[];
  cum: number[];
  len: number;
}

function mkPath(pts: Pt[]): Path {
  const cum = [0];
  for (let i = 1; i < pts.length; i++) {
    const a = pts[i - 1] as Pt;
    const b = pts[i] as Pt;
    cum.push((cum[i - 1] as number) + Math.hypot(b[0] - a[0], b[1] - a[1]));
  }
  return { pts, cum, len: cum[cum.length - 1] as number };
}

function segIndex(p: Path, s: number): number {
  for (let i = 0; i < p.pts.length - 2; i++) if (s < (p.cum[i + 1] as number)) return i;
  return p.pts.length - 2;
}

const segAngle = (p: Path, i: number) => {
  const a = p.pts[i] as Pt;
  const b = p.pts[i + 1] as Pt;
  return Math.atan2(b[1] - a[1], b[0] - a[0]);
};

function pathAt(p: Path, s: number): { x: number; y: number } {
  const i = segIndex(p, s);
  const a = p.pts[i] as Pt;
  const b = p.pts[i + 1] as Pt;
  const l = (p.cum[i + 1] as number) - (p.cum[i] as number);
  const u = l > 0 ? (s - (p.cum[i] as number)) / l : 0;
  return { x: lerp(a[0], b[0], u), y: lerp(a[1], b[1], u) };
}

/** shortest-arc angle interpolation */
function lerpAngle(a: number, b: number, u: number): number {
  let d = b - a;
  while (d > Math.PI) d -= 2 * Math.PI;
  while (d < -Math.PI) d += 2 * Math.PI;
  return a + d * u;
}

const CORNER = 0.2; // heading is blended over +-CORNER around each corner

function headingAt(p: Path, s: number): number {
  const i = segIndex(p, s);
  const here = segAngle(p, i);
  const toNext = (p.cum[i + 1] as number) - s;
  if (i < p.pts.length - 2 && toNext < CORNER) return lerpAngle(here, segAngle(p, i + 1), smooth(0.5 * (1 - toNext / CORNER)));
  const fromPrev = s - (p.cum[i] as number);
  if (i > 0 && fromPrev < CORNER) return lerpAngle(segAngle(p, i - 1), here, smooth(0.5 + 0.5 * (fromPrev / CORNER)));
  return here;
}

/** arc length of the point on the path closest to (x, y) */
function sOnPath(p: Path, x: number, y: number): number {
  let best = 0;
  let bestD = Infinity;
  for (let i = 0; i < p.pts.length - 1; i++) {
    const a = p.pts[i] as Pt;
    const b = p.pts[i + 1] as Pt;
    const vx = b[0] - a[0];
    const vy = b[1] - a[1];
    const l2 = vx * vx + vy * vy;
    const u = l2 > 0 ? clamp01(((x - a[0]) * vx + (y - a[1]) * vy) / l2) : 0;
    const d = Math.hypot(a[0] + vx * u - x, a[1] + vy * u - y);
    if (d < bestD) {
      bestD = d;
      best = (p.cum[i] as number) + u * Math.sqrt(l2);
    }
  }
  return best;
}

// ---- walks ------------------------------------------------------------------------------------

interface Step {
  foot: 0 | 1;
  from: number;
  to: number;
  s0: number;
  s1: number;
}

export interface Walk {
  t0: number;
  t1: number;
  ta: number;
  td: number;
  vmax: number;
  path: Path;
  steps: Step[];
  stepLen: number;
}

/** integral of smoothstep from 0 to u */
const I = (u: number) => u * u * u - (u * u * u * u) / 2;

function mkWalk(t0: number, t1: number, pts: Pt[], ta: number, td: number, firstFoot: 0 | 1 = 0): Walk {
  const path = mkPath(pts);
  const T = t1 - t0;
  const vmax = path.len / (ta / 2 + (T - ta - td) + td / 2);
  // Footsteps: m full plant positions x_i = i * l (i = 1..m), then a closing step that brings
  // the trailing foot alongside. The body is between the feet, so step i spans body
  // positions c_{i-1}..c_i with c_i = (x_i + x_{i-1}) / 2.
  const m = Math.max(1, Math.round(path.len / STEP));
  const l = path.len / m;
  const steps: Step[] = [];
  const plant: [number, number] = [0, 0];
  let prevC = 0;
  for (let i = 1; i <= m + 1; i++) {
    const foot = ((i - 1 + firstFoot) % 2) as 0 | 1;
    const to = Math.min(i, m) * l;
    const c = i <= m ? (i - 0.5) * l : m * l;
    steps.push({ foot, from: plant[foot], to, s0: prevC, s1: c });
    plant[foot] = to;
    prevC = c;
  }
  return { t0, t1, ta, td, vmax, path, steps, stepLen: l };
}

/** distance travelled along the walk at time t */
function walkS(w: Walk, t: number): number {
  const tau = Math.min(Math.max(t - w.t0, 0), w.t1 - w.t0);
  const T = w.t1 - w.t0;
  if (tau <= w.ta) return w.vmax * w.ta * I(tau / w.ta);
  if (tau >= T - w.td) return w.path.len - w.vmax * w.td * I((T - tau) / w.td);
  return w.vmax * (w.ta / 2 + (tau - w.ta));
}

/** speed relative to cruise (0..1) */
function walkV(w: Walk, t: number): number {
  const tau = t - w.t0;
  const T = w.t1 - w.t0;
  if (tau <= 0 || tau >= T) return 0;
  if (tau < w.ta) return smooth(tau / w.ta);
  if (tau > T - w.td) return smooth((T - tau) / w.td);
  return 1;
}

/** time at which the walk reaches distance s (s is monotonic in t, so bisection is exact enough) */
function walkT(w: Walk, s: number): number {
  let lo = w.t0;
  let hi = w.t1;
  for (let i = 0; i < 48; i++) {
    const mid = (lo + hi) / 2;
    if (walkS(w, mid) < s) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}

interface FootState {
  x: number;
  y: number;
  h: number;
  th: number;
}

/** world position of each foot at body distance s */
function feetAt(w: Walk, s: number): [FootState, FootState] {
  const out: FootState[] = [];
  for (const f of [0, 1] as const) {
    let along = 0;
    let lift = 0;
    for (const st of w.steps) {
      if (st.foot !== f) continue;
      if (s >= st.s1) {
        along = st.to;
        continue;
      }
      if (s > st.s0) {
        const q = clamp01(((s - st.s0) / (st.s1 - st.s0) - 0.08) / 0.84);
        along = lerp(st.from, st.to, smooth(q));
        lift = LIFT * Math.sin(Math.PI * q) * Math.min(1, (st.to - st.from) / (1.2 * w.stepLen));
      }
      break;
    }
    const p = pathAt(w.path, along);
    const th = headingAt(w.path, along);
    const side = f === 0 ? 1 : -1;
    out.push({ x: p.x - Math.sin(th) * HIP_W * side, y: p.y + Math.cos(th) * HIP_W * side, h: lift, th });
  }
  return out as [FootState, FootState];
}

// ---- runs (one figure each) -------------------------------------------------------------------

type Act = { kind: "walk"; w: Walk } | { kind: "turn"; t0: number; t1: number; dth: number; widen?: boolean };

interface Body {
  x: number;
  y: number;
  th: number;
  v: number;
  feet: [FootState, FootState];
  lean: number;
  dip: number;
}

function idleFeet(x: number, y: number, th: number, w = HIP_W): [FootState, FootState] {
  const r = (side: number): FootState => ({ x: x - Math.sin(th) * w * side, y: y + Math.cos(th) * w * side, h: 0, th });
  return [r(1), r(-1)];
}

interface RunDef {
  start: { x: number; y: number; th: number };
  acts: Act[];
  /** extra knee dips (token pickups) */
  dips: number[];
  /** stronger settle for these walk end times */
  hardStops: number[];
}

function bodyAt(run: RunDef, t: number): Body {
  let x = run.start.x;
  let y = run.start.y;
  let th = run.start.th;
  let lean = 0;
  let dip = 0;
  let stance = HIP_W;
  for (const a of run.acts) {
    if (a.kind === "walk") {
      const w = a.w;
      // anticipation: a small counter-lean and dip just before setting off
      lean -= 0.07 * bump(t, w.t0 - 0.22, w.t0 + 0.1);
      dip += 0.014 * bump(t, w.t0 - 0.22, w.t0 + 0.1);
      if (t < w.t0) break;
      if (t <= w.t1) {
        const s = walkS(w, t);
        const p = pathAt(w.path, s);
        const v = walkV(w, t);
        return finish({ x: p.x, y: p.y, th: headingAt(w.path, s), v, feet: feetAt(w, s), lean: lean + 0.075 * v, dip });
      }
      // settle: the torso carries forward past vertical and recovers (damped)
      const u = t - w.t1;
      const amp = run.hardStops.some((h) => Math.abs(h - w.t1) < 1e-6) ? 0.1 : 0.05;
      if (u < 0.9) lean += amp * Math.exp(-u / 0.16) * Math.sin((u / 0.3) * Math.PI);
      const end = w.path.pts[w.path.pts.length - 1] as Pt;
      x = end[0];
      y = end[1];
      th = segAngle(w.path, w.path.pts.length - 2);
    } else {
      if (t < a.t0) break;
      if (t <= a.t1) {
        const u = easeInOut(span(t, a.t0, a.t1));
        th = th + a.dth * u;
        // a tiny weight shift during the turn; the last turn settles into a relaxed, wider stance
        dip += 0.01 * bump(t, a.t0, a.t1);
        const w = a.widen ? lerp(stance, STANCE_W, u) : stance;
        return finish({ x, y, th, v: 0, feet: idleFeet(x, y, th, w), lean, dip });
      }
      th = th + a.dth;
      if (a.widen) stance = STANCE_W;
    }
  }
  return finish({ x, y, th, v: 0, feet: idleFeet(x, y, th, stance), lean, dip });

  function finish(b: Body): Body {
    for (const tp of run.dips) b.dip += 0.03 * bump(t, tp - 0.08, tp + 0.34);
    return b;
  }
}

// ---- pose -------------------------------------------------------------------------------------

export interface Pose {
  pelvis: V3;
  neck: V3;
  head: V3;
  /** [right, left]: hip, knee, ankle, toe */
  legs: [V3[], V3[]];
  /** [right, left]: shoulder, elbow, hand */
  arms: [V3[], V3[]];
  bag: V3;
  th: number;
  body: { x: number; y: number };
}

const clampS = (x: number) => (x < -1 ? -1 : x > 1 ? 1 : x);
const add = (a: V3, ux: number, uy: number, uh: number, s: number): V3 => ({ x: a.x + ux * s, y: a.y + uy * s, h: a.h + uh * s });

/** two-bone IK in 3-D; the knee bends towards (fx, fy) (the facing direction) */
function ik(A: V3, C: V3, a: number, b: number, fx: number, fy: number): V3 {
  const dx = C.x - A.x;
  const dy = C.y - A.y;
  const dh = C.h - A.h;
  const d = Math.max(1e-6, Math.min(Math.hypot(dx, dy, dh), a + b - 1e-6));
  const n = Math.hypot(dx, dy, dh) || 1;
  const ex = dx / n;
  const ey = dy / n;
  const eh = dh / n;
  const along = (a * a - b * b + d * d) / (2 * d);
  const off = Math.sqrt(Math.max(0, a * a - along * along));
  // the bend direction: facing, made perpendicular to the hip->ankle line
  const dot = fx * ex + fy * ey;
  let px = fx - dot * ex;
  let py = fy - dot * ey;
  let ph = -dot * eh;
  const pn = Math.hypot(px, py, ph) || 1;
  px /= pn;
  py /= pn;
  ph /= pn;
  return { x: A.x + ex * along + px * off, y: A.y + ey * along + py * off, h: A.h + eh * along + ph * off };
}

function poseOf(b: Body): Pose {
  const ux = Math.cos(b.th);
  const uy = Math.sin(b.th);
  const rx = -uy; // right-hand side
  const ry = ux;
  // hip height: standing height, lowered where needed so both legs can reach their feet
  let hipH = LEG * 0.99;
  const hips: V3[] = [];
  for (const side of [1, -1]) {
    const hip = { x: b.x + rx * HIP_W * side, y: b.y + ry * HIP_W * side, h: 0 };
    hips.push(hip);
  }
  b.feet.forEach((f, i) => {
    const hp = hips[i] as V3;
    const d2 = (f.x - hp.x) ** 2 + (f.y - hp.y) ** 2;
    hipH = Math.min(hipH, f.h + Math.sqrt(Math.max(0, (LEG * 0.996) ** 2 - d2)));
  });
  hipH -= b.dip;
  const pelvis: V3 = { x: b.x, y: b.y, h: hipH };
  const lean = b.lean;
  const tx = ux * Math.sin(lean);
  const ty = uy * Math.sin(lean);
  const th = Math.cos(lean);
  const neck = add(pelvis, tx, ty, th, TORSO);
  const headDirLean = lean * 0.6;
  const head = add(neck, ux * Math.sin(headDirLean), uy * Math.sin(headDirLean), Math.cos(headDirLean), NECK + HEAD_R);

  const legs = b.feet.map((f, i) => {
    const hip = { ...(hips[i] as V3), h: hipH };
    const ankle: V3 = { x: f.x, y: f.y, h: f.h };
    const knee = ik(hip, ankle, THIGH, SHIN, ux, uy);
    const toe: V3 = { x: f.x + Math.cos(f.th) * FOOT, y: f.y + Math.sin(f.th) * FOOT, h: f.h * 0.6 };
    return [hip, knee, ankle, toe];
  }) as [V3[], V3[]];

  // arms counter-swing with the opposite leg; the elbow bends more when the arm is forward
  const arms = [1, -1].map((side, i) => {
    const opp = b.feet[1 - i] as FootState;
    const fwd = (opp.x - b.x) * ux + (opp.y - b.y) * uy;
    // about +-18 degrees of upper-arm swing at full stride; the forearm trails a little more when forward
    const alpha = 0.02 + 0.36 * clampS(fwd / STEP);
    const beta = 0.12 + 0.5 * Math.max(0, alpha) + 0.1 * b.v;
    const sh = add(add(neck, tx, ty, th, -0.035), rx, ry, 0, SHOULDER_W * side);
    const out = (0.2 + 0.16 * (1 - b.v)) * side;
    const elbow: V3 = {
      x: sh.x + UPPER_ARM * (Math.sin(alpha) * ux + out * rx),
      y: sh.y + UPPER_ARM * (Math.sin(alpha) * uy + out * ry),
      h: sh.h - UPPER_ARM * Math.cos(alpha),
    };
    const ab = alpha + beta;
    const hand: V3 = {
      x: elbow.x + FOREARM * (Math.sin(ab) * ux + out * 0.6 * rx),
      y: elbow.y + FOREARM * (Math.sin(ab) * uy + out * 0.6 * ry),
      h: elbow.h - FOREARM * Math.cos(ab),
    };
    return [sh, elbow, hand];
  }) as [V3[], V3[]];

  // a small pouch on the right hip, slightly behind
  const bag: V3 = { x: b.x + rx * 0.07 - ux * 0.03, y: b.y + ry * 0.07 - uy * 0.03, h: hipH - 0.045 };
  return { pelvis, neck, head, legs, arms, bag, th: b.th, body: { x: b.x, y: b.y } };
}

// ---- the two runs -----------------------------------------------------------------------------

const ROW = 4.5;
const T1: Pt = [1.5, ROW];
const T2: Pt = [2.5, ROW];
const T3: Pt = [3.5, 3.5];
export const GOAL: Pt = [3.5, 2.5];
const ENTRY: Pt = [-0.6, ROW];
const REACH = 0.24; // the token is picked up this far ahead of the body
const PICK = 0.27; // time for a token to glide into the bag

// Run A (setback). Walk 1 is cut short by the slip: the deceleration starts just after it.
const SLIP_T = 4.98;
const A_STOP: Pt = [4.33, ROW];
const A_W1 = mkWalk(1.3, 5.34, [ENTRY, A_STOP], 0.42, 0.3);
const A_TURN1 = { kind: "turn" as const, t0: 5.74, t1: 5.99, dth: Math.PI };
const A_W2 = mkWalk(6.0, 8.06, [A_STOP, [GOAL[0], ROW], GOAL], 0.28, 0.34, 1);
const A_TURN2 = { kind: "turn" as const, t0: 8.16, t1: 8.46, dth: Math.PI, widen: true };

// Run B (the twin, no setback): the same route without the detour, replayed fast.
const B_W = mkWalk(8.62, 10.4, [ENTRY, [GOAL[0], ROW], GOAL], 0.16, 0.2);
const B_TURN = { kind: "turn" as const, t0: 10.44, t1: 10.72, dth: Math.PI, widen: true };

interface Pickup {
  /** where the token rests before pickup */
  at: V3;
  /** time the figure reaches for it */
  tp: number;
}

const pickupOn = (w: Walk, x: number, y: number, rest: V3): Pickup => ({ at: rest, tp: walkT(w, sOnPath(w.path, x, y) - REACH) });

const TOKEN_R = 0.088;
const tokenRest = (p: Pt): V3 => ({ x: p[0], y: p[1], h: TOKEN_R });

const A_P1 = pickupOn(A_W1, T1[0], T1[1], tokenRest(T1));
const A_P2 = pickupOn(A_W1, T2[0], T2[1], tokenRest(T2));

const RUN_A_BASE: RunDef = { start: { x: ENTRY[0], y: ENTRY[1], th: 0 }, acts: [{ kind: "walk", w: A_W1 }, A_TURN1, { kind: "walk", w: A_W2 }, A_TURN2], dips: [], hardStops: [A_W1.t1] };

// The slip: the token leaves the bag at SLIP_T with the bag's position, pops up slightly and
// backwards, falls under gravity, bounces once (damped), then rolls to rest in the cell behind.
const G = 7.2; // cells / s^2 (about real gravity for a figure this size)
const SLIP_FROM: V3 = poseOf(bodyAt(RUN_A_BASE, SLIP_T)).bag;
const VX0 = -0.55;
const VH0 = 0.55;
const E = 0.34; // restitution of the bounce
const tLand1 = (VH0 + Math.sqrt(VH0 * VH0 + 2 * G * (SLIP_FROM.h - TOKEN_R))) / G;
const vBounce = E * (G * tLand1 - VH0);
const tBounce = (2 * vBounce) / G;
const xLand1 = SLIP_FROM.x + VX0 * tLand1;
const xLand2 = xLand1 + VX0 * 0.7 * tBounce;
const ROLL_V = VX0 * 0.6;
const DROP_REST_X = 3.7; // in the neighbouring cell (column 3), behind the figure
const ROLL_A = (ROLL_V * ROLL_V) / (2 * Math.abs(xLand2 - DROP_REST_X));
const ROLL_T = Math.abs(ROLL_V) / ROLL_A;
const DROP_Y = SLIP_FROM.y;
export const DROP_REST_T = SLIP_T + tLand1 + tBounce + ROLL_T;

const A_PR = pickupOn(A_W2, DROP_REST_X, ROW, { x: DROP_REST_X, y: DROP_Y, h: TOKEN_R });
const A_P3 = pickupOn(A_W2, T3[0], T3[1], tokenRest(T3));

const RUN_A: RunDef = { ...RUN_A_BASE, dips: [A_P1.tp, A_P2.tp, A_PR.tp, A_P3.tp] };

const B_P = [T1, T2, T3].map((p) => pickupOn(B_W, p[0], p[1], tokenRest(p)));
const RUN_B: RunDef = { start: { x: ENTRY[0], y: ENTRY[1], th: 0 }, acts: [{ kind: "walk", w: B_W }, B_TURN], dips: B_P.map((p) => p.tp), hardStops: [] };

/** score changes: [time, delta]; a token counts once it is in the bag */
export const SCORE_EVENTS: [[number, number][], [number, number][]] = [
  [
    [A_P1.tp + PICK, 1],
    [A_P2.tp + PICK, 1],
    [SLIP_T + 0.06, -1],
    [A_PR.tp + PICK, 1],
    [A_P3.tp + PICK, 1],
  ],
  B_P.map((p) => [p.tp + PICK, 1] as [number, number]),
];

/** key beat times, exported for tests and QA */
export const BEATS = {
  slip: SLIP_T,
  stopA: A_W1.t1,
  goalA: A_W2.t1,
  goalB: B_W.t1,
  enterA: A_W1.t0,
  enterB: B_W.t0,
  pickupsA: [A_P1.tp, A_P2.tp, A_PR.tp, A_P3.tp],
  pickupsB: B_P.map((p) => p.tp),
  cruiseA: [A_W1.vmax, A_W2.vmax],
  cruiseB: B_W.vmax,
};

// ---- token drawing ----------------------------------------------------------------------------

export interface TokenDraw {
  p: S2;
  r: number;
  sx: number;
  sy: number;
  o: number;
  /** rolling angle (radians) */
  rot: number;
  warm: boolean;
  shadow: { p: S2; rx: number; ry: number; o: number } | null;
  z: number;
}

export interface GlowDraw {
  p: S2;
  r: number;
  o: number;
  warm: boolean;
}

function shadowFor(p: V3, o: number) {
  const g = project({ x: p.x, y: p.y, h: 0 });
  const lift = clamp01((p.h - TOKEN_R) / 0.6);
  return { p: { X: g.X, Y: g.Y }, rx: TOKEN_R * 1.1 * g.k * (1 - 0.35 * lift), ry: TOKEN_R * 0.36 * g.k * (1 - 0.35 * lift), o: o * (0.16 - 0.1 * lift) };
}

function tokenAt(p: V3, o: number, extra: Partial<TokenDraw> = {}): TokenDraw {
  const s = project(p);
  return { p: { X: s.X, Y: s.Y }, r: TOKEN_R * s.k, sx: 1, sy: 1, o, rot: 0, warm: false, shadow: shadowFor(p, o), z: p.y, ...extra };
}

/** a resting token that pops in at `appear`, hovers gently, and is collected at pk.tp */
function collectible(t: number, pk: Pickup, appear: number, bag: V3, phase: number, out: TokenDraw[], glows: GlowDraw[], warm = false) {
  if (t < appear) return;
  if (t < pk.tp) {
    const pop = easeOutBack(span(t, appear, appear + 0.35));
    const hover = 0.012 * Math.sin((t * 2 * Math.PI) / 1.7 + phase);
    const tok = tokenAt({ ...pk.at, h: pk.at.h + hover }, clamp01(pop * 1.5));
    tok.sx = tok.sy = pop;
    out.push(tok);
    return;
  }
  const u = (t - pk.tp) / PICK;
  if (u < 1) {
    // squash on touch, then glide in an arc into the bag
    const squash = bump(u, 0, 0.32);
    const g = easeInOut(clamp01((u - 0.12) / 0.88));
    const p: V3 = { x: lerp(pk.at.x, bag.x, g), y: lerp(pk.at.y, bag.y, g), h: lerp(pk.at.h, bag.h, g) + 0.22 * Math.sin(Math.PI * g) };
    const tok = tokenAt(p, 1, { sx: (1 + 0.28 * squash) * (1 - 0.35 * g), sy: (1 - 0.3 * squash) * (1 - 0.35 * g), warm });
    tok.shadow = shadowFor(p, 1 - g);
    out.push(tok);
    return;
  }
  // soft glow pulse at the bag as it lands
  const gl = span(t, pk.tp + PICK, pk.tp + PICK + 0.5);
  if (gl > 0 && gl < 1) {
    const s = project(bag);
    glows.push({ p: { X: s.X, Y: s.Y }, r: (0.1 + 0.22 * easeOut(gl)) * s.k, o: 0.55 * (1 - gl) * (1 - gl), warm: false });
  }
}

/** the token that slips out of the bag in run A */
function droppedToken(t: number, out: TokenDraw[], glows: GlowDraw[], bagNow: V3) {
  if (t < SLIP_T || t >= A_PR.tp) {
    if (t >= A_PR.tp) collectible(t, A_PR, -1, bagNow, 0, out, glows, true);
    return;
  }
  const tau = t - SLIP_T;
  let p: V3;
  let rot: number;
  if (tau < tLand1) {
    p = { x: SLIP_FROM.x + VX0 * tau, y: DROP_Y, h: SLIP_FROM.h + VH0 * tau - 0.5 * G * tau * tau };
    rot = (VX0 * tau) / TOKEN_R;
  } else if (tau < tLand1 + tBounce) {
    const b = tau - tLand1;
    p = { x: xLand1 + VX0 * 0.7 * b, y: DROP_Y, h: TOKEN_R + vBounce * b - 0.5 * G * b * b };
    rot = (xLand1 - SLIP_FROM.x + VX0 * 0.7 * b) / TOKEN_R;
  } else {
    const r = Math.min(tau - tLand1 - tBounce, ROLL_T);
    const dx = ROLL_V * r + 0.5 * ROLL_A * r * r; // decelerating roll (ROLL_V < 0, decel > 0)
    p = { x: xLand2 + dx, y: DROP_Y, h: TOKEN_R };
    rot = (p.x - SLIP_FROM.x) / TOKEN_R;
  }
  // squash on each contact with the floor
  const c1 = bump(tau, tLand1 - 0.02, tLand1 + 0.08);
  const c2 = bump(tau, tLand1 + tBounce - 0.02, tLand1 + tBounce + 0.07) * 0.5;
  const sx = 1 + 0.3 * (c1 + c2);
  const sy = 1 - 0.3 * (c1 + c2);
  // a short warm flare as it leaves the bag (one pulse, well under 3 flashes per second)
  const flare = span(t, SLIP_T, SLIP_T + 0.55);
  if (flare < 1) {
    const s = project(SLIP_FROM);
    glows.push({ p: { X: s.X, Y: s.Y }, r: (0.1 + 0.2 * easeOut(flare)) * s.k, o: 0.5 * (1 - flare) * (1 - flare), warm: true });
  }
  out.push(tokenAt(p, 1, { rot, sx, sy, warm: true }));
}

// ---- figure drawing ---------------------------------------------------------------------------

export interface LineDraw {
  pts: S2[];
  /** opacity: far-side limbs are slightly dimmer, for depth */
  o: number;
  z: number;
}

export interface FigureDraw {
  lines: LineDraw[];
  head: { c: S2; r: number; z: number };
  bag: { c: S2; w: number; h: number; z: number; o: number };
  /** projected feet midpoint and head top, for labels and number columns */
  feet: S2;
  headTop: S2;
  /** projected figure height in scene units */
  height: number;
}

const P = (v: V3): S2 => {
  const s = project(v);
  return { X: s.X, Y: s.Y };
};

function drawFigure(pose: Pose, bagCount: number): FigureDraw {
  const near = (v: V3) => clamp01(0.5 + (v.y - pose.body.y) / (2 * HIP_W * 1.6));
  const lines: LineDraw[] = [];
  for (const leg of pose.legs) {
    const mid = leg[1] as V3;
    lines.push({ pts: leg.map(P), o: 0.62 + 0.38 * near(mid), z: mid.y });
  }
  for (const arm of pose.arms) {
    const mid = arm[1] as V3;
    lines.push({ pts: arm.map(P), o: 0.62 + 0.38 * near(mid), z: mid.y });
  }
  lines.push({ pts: [P(pose.pelvis), P(pose.neck)], o: 1, z: pose.body.y });
  const hp = project(pose.head);
  const bp = project(pose.bag);
  const swell = 1 + 0.07 * Math.min(bagCount, 3);
  const feetMid = project({ x: pose.body.x, y: pose.body.y, h: 0 });
  const top = project({ ...pose.head, h: pose.head.h + HEAD_R });
  return {
    lines,
    head: { c: { X: hp.X, Y: hp.Y }, r: HEAD_R * hp.k, z: pose.head.y },
    bag: { c: { X: bp.X, Y: bp.Y }, w: 0.075 * bp.k * swell, h: 0.07 * bp.k * swell, z: pose.bag.y, o: 0.62 + 0.38 * near(pose.bag) },
    feet: { X: feetMid.X, Y: feetMid.Y },
    headTop: { X: top.X, Y: top.Y },
    height: FIG_H * feetMid.k,
  };
}

// ---- number columns ---------------------------------------------------------------------------

export const COLUMN_ROWS = 8;
const FORBIDDEN = ["0.38", "87", "25"]; // never echo a result number, even by chance

function hash(a: number, b: number, c: number): number {
  let h = (a * 374761393 + b * 668265263 + c * 2147483647) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}

/** a deterministic activation-like number: sign, one digit, two decimals */
export function columnValue(run: number, row: number, tick: number): string {
  for (let salt = 0; ; salt++) {
    const u = hash(run * 31 + 7 + salt * 977, row, tick);
    const v = (u - 0.5) * 4.2;
    const s = `${v < 0 ? "−" : "+"}${Math.abs(v).toFixed(2)}`;
    if (!FORBIDDEN.some((f) => s.includes(f))) return s;
  }
}

/** cumulative flicker phase: fast at first, settling, then very slow after the intro */
function flickerPhase(t: number): number {
  const t0 = 10.8;
  if (t < t0) return 0;
  const tt = Math.min(t, HOOK_END) - t0;
  const base = tt + 1.6 * (1 - Math.exp(-tt / 0.8)); // rate 3/s decaying to 1/s
  return base + (t > HOOK_END ? 0.3 * (t - HOOK_END) : 0);
}

// ---- grid ------------------------------------------------------------------------------------

export interface GridLine {
  a: S2;
  b: S2;
}

/** 14 floor lines in draw-on order: alternately rows (front to back) and columns (left to right) */
export const GRID_LINES: GridLine[] = (() => {
  const rows = Array.from({ length: GRID + 1 }, (_, j) => ({ a: P({ x: 0, y: GRID - j, h: 0 }), b: P({ x: GRID, y: GRID - j, h: 0 }) }));
  const cols = Array.from({ length: GRID + 1 }, (_, i) => ({ a: P({ x: i, y: 0, h: 0 }), b: P({ x: i, y: GRID, h: 0 }) }));
  const out: GridLine[] = [];
  for (let i = 0; i <= GRID; i++) out.push(rows[i] as GridLine, cols[i] as GridLine);
  return out;
})();

export const GOAL_QUAD: S2[] = [
  P({ x: GOAL[0] - 0.5, y: GOAL[1] - 0.5, h: 0 }),
  P({ x: GOAL[0] + 0.5, y: GOAL[1] - 0.5, h: 0 }),
  P({ x: GOAL[0] + 0.5, y: GOAL[1] + 0.5, h: 0 }),
  P({ x: GOAL[0] - 0.5, y: GOAL[1] + 0.5, h: 0 }),
];

// ---- state(t) ---------------------------------------------------------------------------------

export interface RunState {
  /** overall opacity of the run (the twin fades in) */
  o: number;
  /** draw-on progress per grid line (0..1) */
  grid: number[];
  gridO: number;
  goal: { o: number; lit: number };
  figure: FigureDraw;
  figureO: number;
  tokens: TokenDraw[];
  glows: GlowDraw[];
  counter: { value: number; warm: number; since: number; o: number };
  /** follow: 0 = centred under the board, 1 = under the figure */
  label: { o: number; underline: number; follow: number };
  column: { rows: string[]; reveal: number[] };
}

export interface HookState {
  t: number;
  runs: [RunState, RunState];
  /** camera progress: single grid -> split -> final composition */
  split: number;
  final: number;
  caption: { text: string; chars: number; cursor: boolean; o: number };
  /** reveal progress of the hero copy blocks, in order: same-line, kicker, h1, dek, support, cta, links */
  copy: number[];
  done: boolean;
}

const CAPTIONS: { text: string; t0: number; cps: number; end: number }[] = [
  { text: "A tiny game: collect three tokens.", t0: 0.25, cps: 36, end: SLIP_T + 0.05 },
  { text: "A token drops out of the bag.", t0: SLIP_T + 0.12, cps: 48, end: A_P3.tp + 0.45 },
  { text: "Goal reached. Final score: 3.", t0: A_W2.t1 + 0.1, cps: 48, end: 9.7 },
];

function captionAt(t: number) {
  for (const c of CAPTIONS) {
    if (t >= c.t0 && t < c.end + 0.35) {
      const chars = Math.min(c.text.length, Math.floor((t - c.t0) * c.cps));
      const typing = chars < c.text.length;
      const doneAt = c.t0 + c.text.length / c.cps;
      return { text: c.text, chars, cursor: typing || t - doneAt < 0.7, o: t > c.end ? 1 - span(t, c.end, c.end + 0.35) : 1 };
    }
  }
  return { text: "", chars: 0, cursor: false, o: 0 };
}

function scoreAt(run: 0 | 1, t: number) {
  let value = 0;
  let last = -10;
  for (const [te, d] of SCORE_EVENTS[run]) {
    if (t >= te) {
      value += d;
      last = te;
    }
  }
  // warm from the slip until the token is back in the bag, then it cools down
  const warm = run === 0 && t >= SLIP_T + 0.06 ? 1 - span(t, A_PR.tp + PICK, A_PR.tp + PICK + 0.6) : 0;
  return { value, warm, since: t - last };
}

const COPY_STARTS = [11.3, 11.75, 11.9, 12.05, 12.2, 12.35, 12.45];

function runState(run: 0 | 1, t: number): RunState {
  const def = run === 0 ? RUN_A : RUN_B;
  const body = bodyAt(def, t);
  const pose = poseOf(body);
  const score = scoreAt(run, t);
  const tokens: TokenDraw[] = [];
  const glows: GlowDraw[] = [];
  const dissolve = 1 - easeInOut(span(t, 10.55, 11.1));
  if (run === 0) {
    collectible(t, A_P1, 1.0, pose.bag, 0, tokens, glows);
    collectible(t, A_P2, 1.08, pose.bag, 1.3, tokens, glows);
    collectible(t, A_P3, 1.16, pose.bag, 2.6, tokens, glows);
    // the second token sits in the bag from its pickup until the slip
    droppedToken(t, tokens, glows, pose.bag);
  } else {
    B_P.forEach((pk, i) => collectible(t, pk, 8.45 + i * 0.06, pose.bag, i * 1.3, tokens, glows));
  }
  for (const tk of tokens) tk.o *= dissolve;
  for (const g of glows) g.o *= dissolve;

  const enter = run === 0 ? A_W1.t0 : B_W.t0;
  const figureO = run === 0 ? easeOut(span(t, enter - 0.25, enter + 0.25)) : 1;
  const o = run === 0 ? 1 : easeOut(span(t, 8.5, 9.0));
  const grid = GRID_LINES.map((_, i) => (run === 0 ? easeInOut(span(t, 0.05 + i * 0.05, 0.6 + i * 0.05)) : 1));
  const goalT = run === 0 ? A_W2.t1 : B_W.t1;
  const goal = { o: (run === 0 ? span(t, 0.9, 1.25) : 1) * dissolve, lit: span(t, goalT - 0.1, goalT + 0.25) };
  const counter = { ...score, o: (run === 0 ? span(t, 0.95, 1.3) : 1) * dissolve };
  const label = { o: easeOut(span(t, 8.75, 9.25)), underline: easeInOut(span(t, 8.95, 9.55)), follow: easeInOut(span(t, 10.5, 10.95)) };

  const ph = flickerPhase(t);
  const rows: string[] = [];
  const reveal: number[] = [];
  for (let r = 0; r < COLUMN_ROWS; r++) {
    // each row ticks on its own offset so the column shimmers rather than blinks
    const tick = Math.floor(ph * (0.8 + 0.35 * hash(run, r, 99)) + hash(run, r, 7) * 3);
    rows.push(columnValue(run, r, tick));
    reveal.push(easeOut(span(t, 10.85 + r * 0.07, 11.25 + r * 0.07)));
  }
  return {
    o,
    grid,
    gridO: dissolve,
    goal,
    figure: drawFigure(pose, Math.max(0, score.value)),
    figureO,
    tokens: tokens.sort((a, b) => a.z - b.z),
    glows,
    counter,
    label,
    column: { rows, reveal },
  };
}

/** The whole hook at time t (seconds). Pure and deterministic. */
export function state(t: number): HookState {
  const tt = Math.max(0, t);
  return {
    t: tt,
    runs: [runState(0, tt), runState(1, tt)],
    split: easeInOut(span(tt, 8.3, 9.15)),
    final: easeInOut(span(tt, 10.6, 11.55)),
    caption: captionAt(tt),
    copy: COPY_STARTS.map((s) => easeOut(span(tt, s, s + 0.55))),
    done: tt >= HOOK_END,
  };
}

/** Plain-text summary of the animation for screen readers. */
export const HOOK_SUMMARY =
  "Animation: on a small 6 by 6 grid, a stick figure collects tokens. One token drops out of its bag, so the score falls from 2 back to 1; the figure turns back, collects it again, collects the third token and reaches the goal with a final score of 3. A twin then plays the same game without the setback and also finishes with 3. The two stand side by side, each with a column of numbers above its head, under the line: Same score. Same ending.";
