// @vitest-environment jsdom
// The opening hook: a deterministic timeline, and a hero that sets up the question without
// giving the answers away.
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Hook } from "../src/story/hook/Hook";
import { cameraFor, finalFrame } from "../src/story/hook/layout";
import { BEATS, columnValue, HOOK_END, SCORE_EVENTS, state } from "../src/story/hook/timeline";

const RESULT_NUMBERS = ["87°", "0.38", "25%"];
const H1 = "Same ending, different journey.";
const DEK = "Two AI game runs finish with the same score, but only one hit a setback on the way. Is there any trace of it left inside the model?";

/** consecutive duplicates removed */
const runs = (xs: number[]) => xs.filter((v, i) => i === 0 || v !== xs[i - 1]);
const sample = (t0: number, t1: number, dt: number) => Array.from({ length: Math.round((t1 - t0) / dt) + 1 }, (_, i) => t0 + i * dt);

describe("state(t) timeline", () => {
  it("is deterministic: the same t always gives the same frame", () => {
    for (const t of [0, 0.6, 2.5, 5.37, 9.6, 12.2, HOOK_END, 20]) {
      expect(JSON.stringify(state(t))).toBe(JSON.stringify(state(t)));
    }
    // and does not depend on what was rendered before
    const a = JSON.stringify(state(7.25));
    state(1);
    state(11);
    expect(JSON.stringify(state(7.25))).toBe(a);
  });

  it("the setback run's score follows the storyboard beats", () => {
    const score = (t: number) => state(t).runs[0].counter.value;
    expect([4, 5.8, 7.5, 9.9].map(score)).toEqual([2, 1, 3, 3]);
    expect(score(1)).toBe(0);
    expect(score(HOOK_END)).toBe(3);
    // 0 -> 1 -> 2 -> (drop) 1 -> 2 -> 3, and nothing else
    expect(runs(sample(0, HOOK_END, 0.01).map(score))).toEqual([0, 1, 2, 1, 2, 3]);
    // the drop is shown in warm orange
    expect(state(5.8).runs[0].counter.warm).toBe(1);
    expect(state(3.9).runs[0].counter.warm).toBe(0);
  });

  it("the twin never drops a token and ends with the same score", () => {
    const vals = sample(0, HOOK_END, 0.01).map((t) => state(t).runs[1].counter.value);
    for (let i = 1; i < vals.length; i++) expect(vals[i]).toBeGreaterThanOrEqual(vals[i - 1] as number);
    expect(runs(vals)).toEqual([0, 1, 2, 3]);
    expect(SCORE_EVENTS[1].every(([, d]) => d > 0)).toBe(true);
    expect(state(HOOK_END).runs[1].counter.value).toBe(state(HOOK_END).runs[0].counter.value);
  });

  it("beats happen in storyboard order", () => {
    expect(BEATS.enterA).toBeGreaterThanOrEqual(1.2);
    expect(BEATS.slip).toBeGreaterThanOrEqual(4.9);
    expect(BEATS.slip).toBeLessThanOrEqual(5.1);
    expect(BEATS.goalA).toBeLessThan(8.4);
    expect(BEATS.enterB).toBeGreaterThanOrEqual(8.4);
    expect(BEATS.goalB).toBeLessThanOrEqual(10.5);
    // camera: single -> split -> final, each monotonic
    const sp = sample(0, HOOK_END, 0.05).map((t) => state(t));
    for (let i = 1; i < sp.length; i++) {
      expect(sp[i]!.split).toBeGreaterThanOrEqual(sp[i - 1]!.split);
      expect(sp[i]!.final).toBeGreaterThanOrEqual(sp[i - 1]!.final);
    }
    expect(state(8).split).toBe(0);
    expect(state(9.9).split).toBe(1);
    expect(state(HOOK_END).final).toBe(1);
    expect(state(HOOK_END).copy.every((c) => c === 1)).toBe(true);
    expect(state(10).copy.every((c) => c === 0)).toBe(true);
  });

  it("planted feet do not slide: while walking, one ankle is always fixed", () => {
    // run A, first walk (scene coordinates are camera independent)
    const ts = sample(1.6, 4.8, 0.004);
    for (let i = 1; i < ts.length; i++) {
      const a = state(ts[i - 1]!).runs[0].figure.lines;
      const b = state(ts[i]!).runs[0].figure.lines;
      const moved = [0, 1].map((leg) => {
        const p = a[leg]!.pts[2]!;
        const q = b[leg]!.pts[2]!;
        return Math.hypot(p.X - q.X, p.Y - q.Y);
      });
      expect(Math.min(...moved)).toBeLessThan(1e-9);
    }
  });

  it("the body travels while the legs step (it is not gliding)", () => {
    const x = (t: number) => state(t).runs[0].figure.feet.X;
    expect(x(4.5)).toBeGreaterThan(x(2)); // walking right
    expect(x(6.4)).toBeLessThan(x(5.6)); // walked back for the dropped token
    expect(x(9)).toBeCloseTo(x(12), 6); // standing still at the goal
  });

  it("number columns flicker deterministically and never echo a result number", () => {
    expect(columnValue(0, 3, 17)).toBe(columnValue(0, 3, 17));
    for (let run = 0; run < 2; run++)
      for (let row = 0; row < 8; row++)
        for (let tick = 0; tick < 400; tick++) {
          const v = columnValue(run, row, tick);
          expect(v).toMatch(/^[+−]\d\.\d\d$/);
          for (const n of RESULT_NUMBERS) expect(v.includes(n)).toBe(false);
        }
    // the flicker is slow after the intro: at most one change per row per second
    const rows = (t: number) => state(t).runs[0].column.rows;
    let changes = 0;
    for (const t of sample(20, 30, 0.05).slice(1)) changes += rows(t).filter((r, i) => r !== rows(t - 0.05)[i]).length;
    expect(changes / 8 / 10).toBeLessThanOrEqual(1);
  });

  it("the final composition keeps the twins above the hero copy on desktop and mobile", () => {
    for (const box of [
      { w: 1440, h: 900, copyTop: 420 },
      { w: 390, h: 844, copyTop: 300 },
    ]) {
      const f = finalFrame(box);
      expect(f.feetY).toBeLessThan(box.copyTop);
      const [a, b] = [cameraFor(box, 0, 1, 1), cameraFor(box, 1, 1, 1)];
      const s = state(HOOK_END);
      const xa = a.cx + s.runs[0].figure.feet.X * a.sc;
      const xb = b.cx + s.runs[1].figure.feet.X * b.sc;
      expect(xa).toBeLessThan(xb); // side by side, setback on the left
      expect(xa).toBeGreaterThan(0);
      expect(xb).toBeLessThan(box.w);
    }
  });
});

// ---- the component ----------------------------------------------------------------------------

function setMotion(reduce: boolean) {
  Object.defineProperty(window, "matchMedia", {
    configurable: true,
    writable: true,
    value: (q: string) => ({ matches: reduce && q.includes("reduce"), media: q, addEventListener() {}, removeEventListener() {} }),
  });
}

const tOf = () => Number(document.querySelector("#question")?.getAttribute("data-hook-t"));

describe("Hook component", () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    window.location.hash = "#/";
    setMotion(false);
  });
  afterEach(() => {
    cleanup();
    vi.useRealTimers();
  });

  it("hero shows the H1 and dek as real text, and no result numbers", () => {
    window.location.hash = "#/?hook=13";
    render(<Hook date="May 2026" />);
    const hero = document.getElementById("question") as HTMLElement;
    expect(screen.getByRole("heading", { level: 1 }).textContent).toBe(H1);
    expect(hero.textContent).toContain(DEK);
    expect(hero.textContent).toContain("Scroll to look inside");
    expect(hero.textContent).toContain("Short on time? Skip to the answers");
    for (const n of RESULT_NUMBERS) expect(hero.textContent).not.toContain(n);
    // the animation is hidden from assistive tech and summarised in text instead
    expect(hero.querySelector(".hook-stage")?.getAttribute("aria-hidden")).toBe("true");
    expect(hero.querySelector(".sr-only")?.textContent).toMatch(/twin/);
  });

  it("#/?hook=<seconds> freezes the animation at that time", () => {
    window.location.hash = "#/?hook=4.2";
    render(<Hook date={null} />);
    expect(tOf()).toBeCloseTo(4.2, 5);
    expect(screen.queryByRole("button", { name: /skip intro/i })).toBeNull();
  });

  it("prefers-reduced-motion renders the final frame statically", () => {
    setMotion(true);
    render(<Hook date={null} />);
    expect(tOf()).toBe(HOOK_END);
    expect(screen.queryByRole("button", { name: /skip intro/i })).toBeNull();
    expect(screen.getByRole("button", { name: /replay/i })).toBeTruthy();
  });

  it("plays from the start, and Skip jumps to the final frame and remembers it for the session", () => {
    render(<Hook date={null} />);
    expect(tOf()).toBeLessThan(1);
    const skip = screen.getByRole("button", { name: /skip intro/i });
    act(() => {
      fireEvent.click(skip);
    });
    expect(tOf()).toBe(HOOK_END);
    expect(screen.queryByRole("button", { name: /skip intro/i })).toBeNull();
    expect(document.activeElement).toBe(screen.getByRole("heading", { level: 1 }));
    expect(window.sessionStorage.getItem("fv-hook-played")).toBe("1");
    cleanup();
    // a return visit in the same session shows the final frame
    render(<Hook date={null} />);
    expect(tOf()).toBeGreaterThanOrEqual(HOOK_END);
    expect(screen.queryByRole("button", { name: /skip intro/i })).toBeNull();
  });

  it("Esc skips the intro, and Replay plays it again", () => {
    render(<Hook date={null} />);
    act(() => {
      fireEvent.keyDown(window, { key: "Escape" });
    });
    expect(tOf()).toBe(HOOK_END);
    act(() => {
      fireEvent.click(screen.getByRole("button", { name: /replay/i }));
    });
    expect(tOf()).toBeLessThan(1);
    expect(screen.getByRole("button", { name: /skip intro/i })).toBeTruthy();
  });
});
