import { describe, expect, it } from "vitest";
import { BundleError, decodeUtf8, num, parseCsv, parseJsonObject, parseJsonl, requireColumns } from "../src/lib/parse";
import { PILOT, SYNTH, readBytes } from "./helpers";

describe("parseCsv", () => {
  it("handles quotes, escaped quotes, CRLF, BOM and empty cells", () => {
    const t = parseCsv('﻿a,b,c\r\n1,"x, ""y""",\r\n2,"multi\nline",3\r\n\r\n');
    expect(t.columns).toEqual(["a", "b", "c"]);
    expect(t.rows).toEqual([
      { a: "1", b: 'x, "y"', c: "" },
      { a: "2", b: "multi\nline", c: "3" },
    ]);
  });

  it("pads short rows and handles a missing trailing newline", () => {
    expect(parseCsv("a,b\n1").rows).toEqual([{ a: "1", b: "" }]);
  });

  it("rejects an unterminated quote", () => {
    expect(() => parseCsv('a\n"oops')).toThrow(BundleError);
  });

  it("parses the real pilot layer metrics (extra columns allowed)", () => {
    const t = parseCsv(decodeUtf8(readBytes(PILOT, "discovery/layer_metrics.csv")));
    expect(t.columns.slice(0, 6)).toEqual(["split", "direction", "layer", "auroc", "auroc_ci_low", "auroc_ci_high"]);
    expect(t.columns).toContain("gate_passed");
    const test = t.rows.filter((r) => r.split === "test");
    expect(test.map((r) => r.direction).sort()).toEqual(["A", "B"]);
    expect(num(test[0]?.layer)).toBe(18);
  });

  it("parses empty numeric cells as null (synthetic competence k for noop)", () => {
    const t = parseCsv(decodeUtf8(readBytes(SYNTH, "intervention/competence.csv")));
    const noop = t.rows.filter((r) => r.mode === "noop");
    expect(noop).toHaveLength(2);
    expect(noop.map((r) => num(r.k))).toEqual([null, null]);
  });

  it("requireColumns names the missing columns", () => {
    expect(() => requireColumns(parseCsv("a,b\n1,2"), ["a", "z"], "x.csv")).toThrow(
      /x\.csv: missing required columns \[z\]/,
    );
  });
});

describe("num", () => {
  it("converts numbers and null tokens", () => {
    expect(num("1.5")).toBe(1.5);
    expect(num("8.881784197001252e-16")).toBeCloseTo(8.88e-16);
    expect(num("")).toBeNull();
    expect(num("nan")).toBeNull();
    expect(num("NaN")).toBeNull();
    expect(num("abc")).toBeNull();
    expect(num(undefined)).toBeNull();
    expect(num("inf")).toBe(Infinity);
  });
});

describe("JSON / JSONL", () => {
  it("accepts Python's NaN/Infinity tokens as null (but not inside strings)", () => {
    const o = parseJsonObject('{"a": NaN, "b": -Infinity, "c": "NaN stays", "d": [Infinity]}', "x.json");
    expect(o).toEqual({ a: null, b: null, c: "NaN stays", d: [null] });
  });

  it("rejects non-object JSON", () => {
    expect(() => parseJsonObject("[1,2]", "x.json")).toThrow(/expected a JSON object/);
  });

  it("parses the real pilot episodes JSONL", () => {
    const eps = parseJsonl(decodeUtf8(readBytes(PILOT, "recurrence/episodes.jsonl")), "e.jsonl");
    expect(eps).toHaveLength(178);
    expect(new Set(eps.map((e) => e.condition))).toEqual(new Set(["setback", "neutral"]));
  });

  it("reports the line number of a bad line and skips blank lines", () => {
    expect(parseJsonl('{"a":1}\n\n{"b":2}\n', "e.jsonl")).toHaveLength(2);
    expect(() => parseJsonl('{"a":1}\n[1]\n', "e.jsonl")).toThrow(/e\.jsonl:2/);
    expect(() => parseJsonl('{"a":1}\n{bad\n', "e.jsonl")).toThrow(/e\.jsonl:2/);
  });
});
