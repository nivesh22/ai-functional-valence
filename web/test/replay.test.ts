import { describe, expect, it } from "vitest";
import { loadBundle } from "../src/lib/bundle";
import { clampFrame, episodesBySeed, replayState, sortedSeeds } from "../src/lib/replay";
import type { Episode } from "../src/lib/schema";
import { PILOT, SYNTH, fsSource } from "./helpers";

const toy: Episode = {
  seed: 1,
  condition: "setback",
  width: 3,
  height: 2,
  start: [0, 0],
  tokens: [
    [1, 0],
    [2, 1],
  ],
  steps: [
    { t: 1, pos: [1, 0], action: "E", event: "success", score: 1 },
    { t: 2, pos: [1, 1], action: "S", event: "setback", score: 0 },
    { t: 3, pos: [2, 1], action: "E", event: "success", score: 1 },
  ],
};

describe("replayState", () => {
  it("frame 0 is the start board", () => {
    const s = replayState(toy, 0);
    expect(s).toMatchObject({ t: 0, nSteps: 3, pos: [0, 0], event: null, action: null, score: 0 });
    expect(s.tokens).toEqual([
      [1, 0],
      [2, 1],
    ]);
    expect(s.path).toEqual([[0, 0]]);
  });

  it("frame t is the board after step t; success removes the token", () => {
    const s = replayState(toy, 1);
    expect(s).toMatchObject({ t: 1, pos: [1, 0], event: "success", action: "E", score: 1 });
    expect(s.tokens).toEqual([[2, 1]]);
  });

  it("a setback without a tokens list counts an unplaced token", () => {
    const s = replayState(toy, 2);
    expect(s.unplacedTokens).toBe(1);
    expect(s.event).toBe("setback");
    expect(replayState(toy, 3).tokens).toEqual([]);
  });

  it("clamps out-of-range and non-integer frames", () => {
    expect(replayState(toy, -5).t).toBe(0);
    expect(replayState(toy, 99).t).toBe(3);
    expect(replayState(toy, 1.9).t).toBe(1);
    expect(clampFrame(Number.NaN, 3)).toBe(0);
    expect(clampFrame(7, 0)).toBe(0);
    expect(replayState({ ...toy, steps: undefined }, 4)).toMatchObject({ t: 0, nSteps: 0, pos: [0, 0] });
  });

  it("a per-step tokens list overrides and resets the unplaced count", () => {
    const ep: Episode = {
      ...toy,
      steps: [
        { pos: [1, 0], event: "setback", score: 0, tokens: [[2, 0]], token_replaced_at: [2, 0] },
      ],
    };
    const s = replayState(ep, 1);
    expect(s.tokens).toEqual([[2, 0]]);
    expect(s.unplacedTokens).toBe(0);
    expect(s.replacedAt).toEqual([2, 0]);
  });
});

describe("replay on the real bundles", () => {
  it("pilot: every seed has a setback and a neutral episode; per-step tokens are honoured", async () => {
    const b = await loadBundle(fsSource(PILOT));
    const bySeed = episodesBySeed(b.episodes ?? []);
    const seeds = sortedSeeds(bySeed);
    expect(seeds).toHaveLength(89);
    expect(seeds[0]).toBe("20000");
    for (const m of bySeed.values()) expect([...m.keys()].sort()).toEqual(["neutral", "setback"]);
    const ep = bySeed.get("20000")?.get("setback");
    if (!ep) throw new Error("missing episode");
    // step 4 is the forced setback; the token is re-placed at [1, 4]
    const s4 = replayState(ep, 4);
    expect(s4.event).toBe("setback");
    expect(s4.replacedAt).toEqual([1, 4]);
    expect(s4.tokens).toContainEqual([1, 4]);
    expect(s4.unplacedTokens).toBe(0);
    const last = replayState(ep, 10_000);
    expect(last.t).toBe(ep.steps?.length);
    expect(last.score).toBe(ep.steps?.at(-1)?.score);
  });

  it("synthetic: steps without tokens fall back to derivation", async () => {
    const b = await loadBundle(fsSource(SYNTH));
    const ep = episodesBySeed(b.episodes ?? []).get("1")?.get("setback");
    if (!ep) throw new Error("missing episode");
    expect(replayState(ep, 3).tokens).not.toContainEqual([3, 1]);
    expect(replayState(ep, 4).unplacedTokens).toBe(1);
  });
});
