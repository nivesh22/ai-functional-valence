// @vitest-environment jsdom
// The story must read every number from the bundle, never overclaim, and the synthetic banner
// must appear only for synthetic bundles.
import { cleanup, render, screen, within } from "@testing-library/react";
import fs from "node:fs";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { ChartContext } from "../src/charts/common";
import { Explore } from "../src/explore/Explore";
import { loadBundle, type Bundle } from "../src/lib/bundle";
import { storyNumbers } from "../src/lib/story";
import { Story } from "../src/story/Story";
import { PALETTES } from "../src/theme";
import { PILOT, SYNTH, enc, fsSource } from "./helpers";

afterEach(cleanup);
// freeze the opening animation on its final frame so the story renders without a running clock
beforeEach(() => {
  window.location.hash = "#/?hook=13";
});

const readJson = (dir: string, rel: string) => JSON.parse(fs.readFileSync(path.join(dir, ...rel.split("/")), "utf8"));

function renderStory(b: Bundle) {
  return render(
    <ChartContext.Provider value={{ palette: PALETTES.light, synthetic: b.manifest.synthetic }}>
      <Story bundle={b} verify={null} />
    </ChartContext.Provider>,
  );
}

/** Expected summary values computed independently from the raw bundle files. */
function expectedAnswers() {
  const disc = readJson(PILOT, "discovery/summary.json");
  const rec = readJson(PILOT, "recurrence/summary.json");
  const iv = readJson(PILOT, "intervention/summary.json");
  const dose = fs
    .readFileSync(path.join(PILOT, "intervention", "dose.csv"), "utf8")
    .trim()
    .split(/\r?\n/)
    .slice(1)
    .map((l) => Number(l.split(",")[1]));
  return {
    angle: `${Math.round((Math.acos(disc.h1.cosine) * 180) / Math.PI)}°`,
    d: `+${rec.primary[rec.primary_direction].mean_d.toFixed(2)}`,
    gap: `${Math.round(Math.max(...dose) * 100)}%`,
    bar: `${Math.round(iv.min_gap_closed * 100)}%`,
  };
}

describe("story numbers come from the bundle", () => {
  it("the three-answer summary in Findings shows values computed from the pilot bundle files", async () => {
    const b = await loadBundle(fsSource(PILOT));
    renderStory(b);
    const e = expectedAnswers();
    expect(e).toEqual({ angle: "87°", d: "+0.38", gap: "25%", bar: "50%" }); // sanity: the real pilot values
    expect(screen.getByTestId("answer-big-1").textContent).toBe(e.angle);
    expect(screen.getByTestId("answer-big-2").textContent).toBe(e.d);
    expect(screen.getByTestId("answer-big-3").textContent).toBe(`${e.gap} / ${e.bar} needed`);
    // the summary sits inside Findings, under its own anchor
    const answers = document.getElementById("answers") as HTMLElement;
    expect(answers.closest("#findings")).not.toBeNull();
    expect(answers.textContent).toContain("Short on time? The three answers");
    expect(answers.contains(screen.getByTestId("answer-big-1"))).toBe(true);
  });

  it("the opening hero sets up the question and gives no result numbers away", async () => {
    const b = await loadBundle(fsSource(PILOT));
    renderStory(b);
    const hero = document.getElementById("question") as HTMLElement;
    expect(hero.querySelector("h1")?.textContent).toBe("Same ending, different journey.");
    expect(hero.textContent).toContain("Is there any trace of it left inside the model?");
    for (const n of ["87°", "0.38", "25%", "50%"]) expect(hero.textContent).not.toContain(n);
    expect(hero.querySelector('a[href="#/?s=answers"]')).not.toBeNull();
  });

  it("changing the bundle changes the story (nothing is hard-coded)", async () => {
    const rec = readJson(PILOT, "recurrence/summary.json");
    rec.primary.B.mean_d = 0.512;
    rec.n_pairs = 77;
    const dose = "k,gap_closed,gap_closed_ci_low,gap_closed_ci_high,p\n1.0,0.1,0.05,0.15,0.01\n2.0,0.61,0.5,0.7,0.01\n";
    const b = await loadBundle(
      fsSource(PILOT, { "recurrence/summary.json": enc(JSON.stringify(rec)), "intervention/dose.csv": enc(dose) }),
    );
    renderStory(b);
    expect(screen.getByTestId("answer-big-2").textContent).toBe("+0.51");
    expect(screen.getByTestId("answer-big-3").textContent).toBe("61% / 50% needed");
    expect(document.body.textContent).toContain("across 77 matched games");
  });

  it("a missing value drops the number but keeps the sentence", async () => {
    const b = await loadBundle(fsSource(PILOT, { "recurrence/summary.json": null }));
    renderStory(b);
    expect(screen.queryByTestId("answer-big-2")).toBeNull();
    expect(screen.getByText("After the goal is reached, the setback signal is still elevated.")).toBeTruthy();
    expect(document.body.textContent).toContain("Yes, the signal is still there afterwards.");
  });

  it("storyNumbers reads the documented pilot facts", async () => {
    const n = storyNumbers(await loadBundle(fsSource(PILOT)));
    expect(n.selectedLayer).toBe(18);
    expect(n.cosAB).toBeCloseTo(0.0524, 4);
    expect(n.shuffleNullQ95).toBeCloseTo(0.173, 3);
    expect(n.testA?.value).toBeCloseTo(0.989, 3);
    expect(n.testB?.value).toBeCloseTo(0.952, 3);
    expect(n.lexicalEmotion).toBeCloseTo(0.664, 3);
    expect(n.lexicalGame).toBeCloseTo(0.883, 3);
    expect(n.primary?.lo).toBeCloseTo(0.35, 2);
    expect(n.primary?.hi).toBeCloseTo(0.402, 3);
    expect([n.nPairs, n.nExcluded, n.nAssigned]).toEqual([89, 11, 100]);
    expect(n.lengthMatched?.n).toBe(8);
    expect(n.doses.map((d) => d.k)).toEqual([0.5, 1, 2, 4]);
    expect(n.minGapClosed).toBe(0.5);
    expect(n.eventGap?.value).toBeCloseTo(1.486, 3);
    expect(n.nllMin).toBeGreaterThan(3.4);
    expect(n.nllMax).toBeLessThan(3.6);
    expect(n.numLayers).toBe(28);
    expect(n.hiddenSize).toBe(2048);
    expect(n.choicesRun).toBe(false);
  });
});

describe("no overclaiming", () => {
  const FORBIDDEN = /\b(feels|felt|suffer\w*|conscious\w*|sentien\w*|subjective experience|the model (is|was) (sad|upset|frustrated|unhappy))\b/i;

  it("forbidden phrases appear only inside the explicit disclaimers", async () => {
    const b = await loadBundle(fsSource(PILOT));
    const { container } = renderStory(b);
    const disclaimers = container.querySelectorAll("[data-disclaimer]");
    expect(disclaimers.length).toBeGreaterThan(0);
    expect(disclaimers[0]?.textContent).toMatch(/says nothing about whether the model feels anything/);
    const clone = container.cloneNode(true) as HTMLElement;
    clone.querySelectorAll("[data-disclaimer]").forEach((el) => el.remove());
    const text = clone.textContent ?? "";
    const m = text.match(FORBIDDEN);
    expect(m?.[0] ?? null).toBeNull();
  });
});

describe("synthetic banner", () => {
  const index = [
    { dir: "pilot", name: "pilot", synthetic: false, created_at: null, files: [] },
    { dir: "synthetic-demo", name: "synthetic-demo", synthetic: true, created_at: null, files: [] },
  ];
  const renderExplore = (b: Bundle, dir: string) =>
    render(
      <ChartContext.Provider value={{ palette: PALETTES.light, synthetic: b.manifest.synthetic }}>
        <Explore view="overview" bundle={b} dir={dir} index={index} verify={null} error={null} />
      </ChartContext.Provider>,
    );

  it("appears in the appendix for a synthetic bundle", async () => {
    const b = await loadBundle(fsSource(SYNTH));
    renderExplore(b, "synthetic-demo");
    const alert = screen.getByRole("alert");
    expect(within(alert).getByText(/SYNTHETIC/)).toBeTruthy();
  });

  it("does not appear for the pilot bundle, in the appendix or the story", async () => {
    const b = await loadBundle(fsSource(PILOT));
    renderExplore(b, "pilot");
    expect(screen.queryByText(/SYNTHETIC — not a measurement/)).toBeNull();
    cleanup();
    renderStory(b);
    expect(screen.queryByText(/SYNTHETIC/)).toBeNull();
  });
});
