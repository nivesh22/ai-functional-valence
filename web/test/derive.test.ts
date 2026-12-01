import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { loadBundle } from "../src/lib/bundle";
import { alignmentMatrix, aurocSeries, competenceShape, heatmapPanels, trajectorySeries, trajectorySteps } from "../src/lib/derive";
import { parseHash, routeHref } from "../src/lib/route";
import { defaultBundle, fileUrl, parseIndex } from "../src/lib/source";
import { sha256Hex } from "../src/lib/verify";
import { PILOT, RESULTS, SYNTH, fsSource, listFiles } from "./helpers";

describe("chart derivations on real bundles", () => {
  it("pilot AUROC: validation across layers, test only at the selected layer", async () => {
    const b = await loadBundle(fsSource(PILOT));
    const val = aurocSeries(b.layerMetrics ?? [], "B", "validation");
    expect(val.map((p) => p.x)).toEqual([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 27]);
    expect(aurocSeries(b.layerMetrics ?? [], "A", "test").map((p) => p.x)).toEqual([18]);
  });

  it("alignment pivots to a square layer matrix", async () => {
    const m = alignmentMatrix((await loadBundle(fsSource(PILOT))).alignment ?? []);
    expect(m.rows).toHaveLength(15);
    expect(m.cols).toEqual(m.rows);
    expect(m.cells).toHaveLength(225);
    expect(m.maxAbs).toBeLessThanOrEqual(1);
  });

  it("trajectory steps are ordered and per-direction", async () => {
    const b = await loadBundle(fsSource(PILOT));
    expect(trajectorySteps(b.trajectory ?? []).map((s) => s.step)).toEqual(["baseline", "event", "resolution", "c1", "c2", "c3", "c4", "reset"]);
    const bSeries = trajectorySeries(b.trajectory ?? [], "B");
    expect(bSeries).toHaveLength(8);
    expect(bSeries[3]?.y).toBeCloseTo(0.482, 3);
  });

  it("competence groups and k categories ('—' = no k)", async () => {
    expect(competenceShape((await loadBundle(fsSource(SYNTH))).competence ?? [])).toEqual({
      groups: ["noop · neutral", "noop · setback", "sham · neutral", "sham · setback", "target · neutral", "target · setback"],
      categories: ["—", "2"],
    });
    expect(competenceShape((await loadBundle(fsSource(PILOT))).competence ?? []).categories).toEqual(["0", "0.5", "1", "2", "4"]);
  });

  it("heatmap panels share one symmetric scale", async () => {
    const { panels, maxAbs } = heatmapPanels((await loadBundle(fsSource(SYNTH))).heatmap ?? []);
    expect(panels.map((p) => `${p.source}/${p.direction}`)).toEqual(["recurrence/A", "recurrence/B"]);
    expect(panels[0]?.matrix.cols).toEqual(["baseline", "event", "continuation"]);
    expect(maxAbs).toBeCloseTo(0.7414);
  });
});

describe("routing and index", () => {
  it("parses hash routes with a bundle parameter", () => {
    expect(parseHash("#/replay?bundle=synthetic-demo")).toEqual({ view: "replay", bundle: "synthetic-demo" });
    expect(parseHash("")).toEqual({ view: "overview", bundle: null });
    expect(parseHash("#/nope")).toEqual({ view: "overview", bundle: null });
    expect(routeHref("downloads", "a b")).toBe("#/downloads?bundle=a%20b");
  });

  it("defaults to the non-synthetic bundle and encodes file URLs", () => {
    const idx = parseIndex({
      bundles: [
        { dir: "synthetic-demo", name: "synthetic-demo", synthetic: true, created_at: null, files: [] },
        { dir: "pilot", name: "pilot", synthetic: false, created_at: null, files: [] },
      ],
    });
    expect(defaultBundle(idx)?.dir).toBe("pilot");
    expect(fileUrl("pilot", "figures/a b.png")).toBe("bundles/pilot/figures/a%20b.png");
  });
});

describe("sync-bundles.mjs", () => {
  it("copies bundles byte-for-byte and lists them in index.json", async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "fv-sync-"));
    const webCopy = path.join(tmp, "web");
    fs.mkdirSync(path.join(webCopy, "scripts"), { recursive: true });
    fs.copyFileSync(path.join(__dirname, "..", "scripts", "sync-bundles.mjs"), path.join(webCopy, "scripts", "sync-bundles.mjs"));
    execFileSync(process.execPath, [path.join(webCopy, "scripts", "sync-bundles.mjs"), RESULTS]);
    const out = path.join(webCopy, "public", "bundles");
    const index = JSON.parse(fs.readFileSync(path.join(out, "index.json"), "utf8"));
    expect(index.bundles.map((b: { dir: string }) => b.dir)).toEqual(["pilot", "synthetic-demo"]);
    expect(index.bundles[1].synthetic).toBe(true);
    for (const b of index.bundles) {
      const src = path.join(RESULTS, b.dir);
      expect(b.files).toEqual(listFiles(src));
      for (const f of b.files) {
        const a = await sha256Hex(new Uint8Array(fs.readFileSync(path.join(src, f))));
        const c = await sha256Hex(new Uint8Array(fs.readFileSync(path.join(out, b.dir, f))));
        expect(c).toBe(a);
      }
    }
    fs.rmSync(tmp, { recursive: true, force: true });
  });
});
