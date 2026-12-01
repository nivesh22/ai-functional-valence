import { describe, expect, it } from "vitest";
import { parseManifest } from "../src/lib/bundle";
import { resolveBundlePath, sha256Hex, verifyFiles } from "../src/lib/verify";
import { PILOT, SYNTH, enc, fsSource, readBytes } from "./helpers";

describe("sha256Hex", () => {
  it("matches the known digest of 'abc'", async () => {
    expect(await sha256Hex(enc("abc"))).toBe("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  });
});

describe("resolveBundlePath", () => {
  it("accepts normal relative keys", () => {
    expect(resolveBundlePath("discovery/summary.json")).toBe("discovery/summary.json");
    expect(resolveBundlePath("./a/./b.csv")).toBe("a/b.csv");
    expect(resolveBundlePath("a/../b.csv")).toBe("b.csv");
    expect(resolveBundlePath("a\\b.csv")).toBe("a/b.csv");
  });
  it("rejects paths escaping the bundle", () => {
    for (const bad of ["../x.csv", "a/../../x", "/etc/passwd", "C:/x", "c:\\x", "https://evil/x", "", ".", "a/.."]) {
      expect(resolveBundlePath(bad), bad).toBeNull();
    }
  });
});

describe.each([
  ["pilot", PILOT],
  ["synthetic-demo", SYNTH],
])("verifyFiles on the real %s bundle", (_name, dir) => {
  const manifest = parseManifest(readBytes(dir, "bundle.json"));
  const src = fsSource(dir);

  it("verifies every listed file", async () => {
    const r = await verifyFiles(manifest.files, (rel) => src.get(rel));
    expect(r.problems).toEqual([]);
    expect(r.ok).toBe(true);
    expect(r.checked).toBe(Object.keys(manifest.files).length);
    expect(r.checked).toBeGreaterThan(10);
    expect(Object.keys(manifest.files)).not.toContain("bundle.json");
  });

  it("detects a tampered file (one flipped bit)", async () => {
    const rel = "discovery/summary.json";
    const bytes = readBytes(dir, rel).slice();
    bytes[10] = (bytes[10] ?? 0) ^ 0x01;
    const tampered = fsSource(dir, { [rel]: bytes });
    const r = await verifyFiles(manifest.files, (p) => tampered.get(p));
    expect(r.ok).toBe(false);
    expect(r.problems).toHaveLength(1);
    expect(r.problems[0]).toMatch(/^discovery\/summary\.json: sha256 mismatch/);
    expect(r.files.find((f) => f.rel === rel)?.status).toBe("mismatch");
  });

  it("reports a missing file", async () => {
    const gone = fsSource(dir, { "recurrence/episodes.jsonl": null });
    const r = await verifyFiles(manifest.files, (p) => gone.get(p));
    expect(r.problems).toEqual(["recurrence/episodes.jsonl: missing"]);
  });
});

describe("verifyFiles path escapes", () => {
  it("rejects and never fetches an escaping key", async () => {
    const fetched: string[] = [];
    const ok = await sha256Hex(enc("hi"));
    const r = await verifyFiles({ "../secret.txt": "00", "ok.txt": ok }, async (rel) => {
      fetched.push(rel);
      return enc("hi");
    });
    expect(r.problems).toEqual(["../secret.txt: path escapes the bundle directory"]);
    expect(fetched).toEqual(["ok.txt"]);
  });

  it("compares hashes case-insensitively", async () => {
    const h = (await sha256Hex(enc("x"))).toUpperCase();
    const r = await verifyFiles({ "x.txt": h }, async () => enc("x"));
    expect(r.ok).toBe(true);
  });
});
