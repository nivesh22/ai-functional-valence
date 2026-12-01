import { describe, expect, it } from "vitest";
import { loadBundle, parseManifest } from "../src/lib/bundle";
import { BundleError, UnsupportedSchemaVersion } from "../src/lib/parse";
import { PILOT, SYNTH, enc, fsSource, readBytes } from "./helpers";

describe("loadBundle on real bundles", () => {
  it("loads every pilot section that exists and nothing that does not", async () => {
    const b = await loadBundle(fsSource(PILOT));
    expect(b.warnings).toEqual([]);
    expect(b.manifest.synthetic).toBe(false);
    expect(b.manifest.name).toBe("pilot");
    expect(b.smoke).not.toBeNull();
    expect(b.discovery?.selected_layer).toBe(18);
    expect(b.layerMetrics?.length).toBeGreaterThan(0);
    expect(b.alignment?.length).toBe(15 * 15);
    expect(b.projections?.every((p) => p.label === 0 || p.label === 1)).toBe(true);
    expect(b.trajectory?.length).toBe(16);
    expect(b.episodes?.length).toBe(178);
    expect(b.dose?.map((d) => d.k)).toEqual([0.5, 1, 2, 4]);
    expect(b.intervention?.main_run).toBe(false);
    expect(b.interventionChecks).not.toBeNull();
    expect(b.competence?.length).toBe(10);
    // not present in the pilot bundle -> null ("not run / not available")
    expect(b.choices).toBeNull();
    expect(b.heatmap).toBeNull();
    expect(b.figures).toContain("figures/discovery_auroc_by_layer.png");
    expect(b.files).toContain("bundle.json");
  });

  it("loads the synthetic demo including choices and heatmap", async () => {
    const b = await loadBundle(fsSource(SYNTH));
    expect(b.warnings).toEqual([]);
    expect(b.manifest.synthetic).toBe(true);
    expect(b.choices?.length).toBe(12);
    expect(b.heatmap?.length).toBe(36);
    expect(b.competence?.find((c) => c.mode === "noop")?.k).toBeNull();
  });
});

describe("tolerant loading", () => {
  it("a missing section is null without a warning", async () => {
    const b = await loadBundle(fsSource(PILOT, { "intervention/dose.csv": null, "recurrence/summary.json": null }));
    expect(b.dose).toBeNull();
    expect(b.recurrence).toBeNull();
    expect(b.warnings).toEqual([]);
    expect(b.trajectory).not.toBeNull();
  });

  it("a malformed section is null with a warning; other sections still load", async () => {
    const b = await loadBundle(
      fsSource(PILOT, {
        "discovery/summary.json": enc("{not json"),
        "discovery/layer_metrics.csv": enc("split,direction,layer\nvalidation,A,0\n"),
        "recurrence/episodes.jsonl": enc('{"seed": 1}\n'),
      }),
    );
    expect(b.discovery).toBeNull();
    expect(b.layerMetrics).toBeNull();
    expect(b.episodes).toBeNull();
    expect(b.warnings).toHaveLength(3);
    expect(b.warnings.join("\n")).toMatch(/discovery\/layer_metrics\.csv: could not load .*missing required columns/);
    expect(b.warnings.join("\n")).toMatch(/recurrence\/episodes\.jsonl: could not load .*missing keys/);
    expect(b.alignment).not.toBeNull();
    expect(b.intervention).not.toBeNull();
  });

  it("an unusable manifest is an error, not an empty bundle", async () => {
    await expect(loadBundle(fsSource(PILOT, { "bundle.json": null }))).rejects.toThrow(BundleError);
    await expect(loadBundle(fsSource(PILOT, { "bundle.json": enc("[]") }))).rejects.toThrow(BundleError);
  });
});

describe("parseManifest", () => {
  const base = JSON.parse(new TextDecoder().decode(readBytes(PILOT, "bundle.json")));

  it("rejects an unsupported schema major version", () => {
    expect(() => parseManifest(enc(JSON.stringify({ ...base, schema_version: "2.0" })))).toThrow(UnsupportedSchemaVersion);
  });

  it("accepts extra keys and a newer minor version", () => {
    const m = parseManifest(enc(JSON.stringify({ ...base, schema_version: "1.7", extra: 1 })));
    expect(m.schema_version).toBe("1.7");
    expect(m.extra).toBe(1);
  });

  it("rejects a manifest missing required fields or with a bad stage", () => {
    const { synthetic: _drop, ...noSynthetic } = base;
    void _drop;
    expect(() => parseManifest(enc(JSON.stringify(noSynthetic)))).toThrow(/synthetic must be a boolean/);
    const badRun = { ...base, source_runs: [{ ...base.source_runs[0], stage: "choices" }] };
    expect(() => parseManifest(enc(JSON.stringify(badRun)))).toThrow(/stage must be one of/);
  });
});
