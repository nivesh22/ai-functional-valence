import { describe, expect, it } from "vitest";
import { loadBundle } from "../src/lib/bundle";
import {
  M5_NOT_RUN,
  NOT_RUN,
  controlsMaxAbsD,
  fmtCi,
  fmtNum,
  formatG,
  provenanceRows,
  statusRows,
} from "../src/lib/status";
import { PILOT, SYNTH, fsSource } from "./helpers";

describe("number formatting matches the Python dashboard", () => {
  it("formatG follows Python's %.3g", () => {
    expect(formatG(0.9886363636363636)).toBe("0.989");
    expect(formatG(18)).toBe("18");
    expect(formatG(89)).toBe("89");
    expect(formatG(1234)).toBe("1.23e+03");
    expect(formatG(0.0001999600079984003)).toBe("0.0002");
    expect(formatG(0.5)).toBe("0.5");
    expect(formatG(100)).toBe("100");
    expect(formatG(999.9)).toBe("1e+03");
  });
  it("fmtNum handles null, bools, tiny values, strings", () => {
    expect(fmtNum(null)).toBe("n/a");
    expect(fmtNum(undefined)).toBe("n/a");
    expect(fmtNum(true)).toBe("yes");
    expect(fmtNum(false)).toBe("no");
    expect(fmtNum(8.881784197001252e-16)).toBe("8.88e-16");
    expect(fmtNum(0)).toBe("0");
    expect(fmtNum("18")).toBe("18");
    expect(fmtNum("recurrence_detected")).toBe("recurrence_detected");
    expect(fmtNum(Number.NaN)).toBe("n/a");
  });
  it("fmtCi", () => {
    expect(fmtCi({ auroc: 0.95, ci_low: 0.9, ci_high: 0.99 })).toBe("0.95 [0.9, 0.99]");
    expect(fmtCi(null)).toBe("n/a");
    expect(fmtCi({ mean_d: 0.377, ci_low: 0.35, ci_high: 0.402 }, "mean_d")).toBe("0.377 [0.35, 0.402]");
  });
});

describe("statusRows on the real pilot bundle", () => {
  it("summarizes every stage with neutral wording", async () => {
    const rows = statusRows(await loadBundle(fsSource(PILOT)));
    const get = (item: string) => rows.find((r) => r.item === item);
    expect(get("environment checks")?.result).toBe("7/7 passed");
    expect(get("selected layer")?.result).toBe("18");
    expect(get("confirmatory eligible")?.result).toBe("yes");
    expect(get("H1 alignment cos(A, B)")?.result).toBe("0.0524 vs threshold 0.1: not passed");
    expect(get("H1 alignment cos(A, B)")?.tone).toBe("fail");
    expect(get("test AUROC A [95% CI]")?.result).toBe("0.989 [0.972, 1]");
    expect(get("test AUROC B [95% CI]")?.result).toBe("0.952 [0.934, 0.97]");
    expect(get("validation gates")?.result).toBe("6/8 passed (not passed: test_H1, validation_H1)");
    expect(rows.find((r) => r.stage === "M3 recurrence" && r.item === "decision")?.result).toBe("recurrence_detected");
    expect(get("pairs (excluded)")?.result).toBe("89 (11)");
    expect(get("primary mean d, direction B [95% CI]")?.result).toBe("0.377 [0.35, 0.402], p=2.00e-04");
    expect(get("primary mean d, direction A [95% CI]")?.result).toMatch(/^-0.00985 \[-0.0287, 0.0084\], p=0.315$/);
    expect(rows.find((r) => r.stage === "M4 intervention" && r.item === "decision")?.result).toBe("manipulation_failed");
    expect(get("selected k")?.result).toBe("n/a");
    expect(get("main study run")?.result).toBe("no (calibration gate not met)");
    expect(get("reason")?.result).toMatch(/^Main study not run: calibration status 'manipulation_failed'/);
    expect(get("H3 choice study")?.result).toBe(M5_NOT_RUN);
  });

  it("never contains experiential wording", async () => {
    const text = JSON.stringify(statusRows(await loadBundle(fsSource(PILOT))));
    expect(text).not.toMatch(/conscious|suffer|feel(s|ing)?\b|experience/i);
  });

  it("synthetic demo reports choice rates", async () => {
    const rows = statusRows(await loadBundle(fsSource(SYNTH)));
    expect(rows.find((r) => r.item === "H3 choice study")?.result).toBe("choice rates available (12 rows)");
  });
});

describe("statusRows with missing sections", () => {
  it("says not run for every absent stage", async () => {
    const b = await loadBundle(
      fsSource(PILOT, {
        "smoke/summary.json": null,
        "discovery/summary.json": null,
        "recurrence/summary.json": null,
        "intervention/summary.json": null,
      }),
    );
    const rows = statusRows(b);
    expect(rows.map((r) => [r.stage, r.result])).toEqual([
      ["M1 smoke", NOT_RUN],
      ["M2 directions", NOT_RUN],
      ["M3 recurrence", NOT_RUN],
      ["M4 intervention", NOT_RUN],
      ["M5 self-regulation", M5_NOT_RUN],
    ]);
    expect(rows.every((r) => r.tone === "notrun")).toBe(true);
  });

  it("selection failure is reported as such", async () => {
    const b = await loadBundle(fsSource(SYNTH));
    b.discovery = { ...(b.discovery ?? {}), selection_failed: true };
    expect(statusRows(b).find((r) => r.item === "layer selection")?.result).toMatch(/selection failed/);
  });
});

describe("provenance and controls", () => {
  it("lists source runs with model / revision / config hash", async () => {
    const p = provenanceRows(await loadBundle(fsSource(PILOT)));
    expect(p.map((r) => r.stage)).toEqual(["smoke", "discovery", "recurrence", "intervention"]);
    expect(p.every((r) => r.model === "Qwen/Qwen3-1.7B" && r.config_hash?.length === 64)).toBe(true);
  });
  it("controlsMaxAbsD tolerates scalars and per-phase maps", () => {
    expect(controlsMaxAbsD(-0.2)).toBe(0.2);
    expect(controlsMaxAbsD({ baseline: 0.1, reset: -0.3 })).toBe(0.3);
    expect(controlsMaxAbsD(null)).toBeNull();
    expect(controlsMaxAbsD("x")).toBeNull();
  });
});
