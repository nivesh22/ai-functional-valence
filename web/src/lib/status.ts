// Plain-language status summaries (port of reporting/load.py status_rows / provenance_rows).
// Neutral wording; an absent section is "not run / not available", never inferred.

import type { Bundle } from "./bundle";
import { isObject } from "./parse";

export const NOT_RUN = "Not run / not available in this bundle";
export const M5_NOT_RUN = "Self-regulation study (M5) not run — gated on intervention calibration";

/** Python's format(f, ".{p}g"). */
export function formatG(f: number, p = 3): string {
  if (Number.isNaN(f)) return "nan";
  if (!Number.isFinite(f)) return f > 0 ? "inf" : "-inf";
  if (f === 0) return Object.is(f, -0) ? "-0" : "0";
  const [mant = "0", expStr = "0"] = f.toExponential(p - 1).split("e");
  const exp = Number.parseInt(expStr, 10);
  if (exp < -4 || exp >= p) {
    const m = mant.includes(".") ? mant.replace(/0+$/, "").replace(/\.$/, "") : mant;
    const sign = exp < 0 ? "-" : "+";
    return `${m}e${sign}${String(Math.abs(exp)).padStart(2, "0")}`;
  }
  const fixed = f.toFixed(Math.max(0, p - 1 - exp));
  return fixed.includes(".") ? fixed.replace(/0+$/, "").replace(/\.$/, "") : fixed;
}

/** Python's format(f, ".{d}e"). */
export function formatE(f: number, d = 2): string {
  const [mant = "0", expStr = "0"] = f.toExponential(d).split("e");
  const exp = Number.parseInt(expStr, 10);
  return `${mant}e${exp < 0 ? "-" : "+"}${String(Math.abs(exp)).padStart(2, "0")}`;
}

export function fmtNum(v: unknown, digits = 3): string {
  if (v === null || v === undefined) return "n/a";
  if (typeof v === "boolean") return v ? "yes" : "no";
  let f: number;
  if (typeof v === "number") f = v;
  else if (typeof v === "string" && v.trim() !== "" && !Number.isNaN(Number(v))) f = Number(v);
  else return typeof v === "object" ? JSON.stringify(v) : String(v);
  if (Number.isNaN(f)) return "n/a";
  return Math.abs(f) >= 1e-3 || f === 0 || !Number.isFinite(f) ? formatG(f, digits) : formatE(f, 2);
}

export function fmtCi(d: unknown, key = "auroc"): string {
  if (!isObject(d) || d[key] === null || d[key] === undefined) return "n/a";
  return `${fmtNum(d[key])} [${fmtNum(d.ci_low)}, ${fmtNum(d.ci_high)}]`;
}

export type Tone = "pass" | "fail" | "info" | "notrun";

export interface StatusRow {
  stage: string;
  item: string;
  result: string;
  tone: Tone;
}

const obj = (v: unknown): Record<string, unknown> => (isObject(v) ? v : {});

function boolMap(v: unknown): [string, boolean][] {
  return Object.entries(obj(v)).map(([k, x]) => [k, Boolean(x)]);
}

/** Reason the intervention main study was / was not run, from the summary (never invented). */
export function interventionReason(iv: Record<string, unknown>): string | null {
  if (typeof iv.reason === "string" && iv.reason) return iv.reason;
  if (Array.isArray(iv.decision_reasons) && iv.decision_reasons.length) {
    return iv.decision_reasons.map(String).join("; ");
  }
  if (typeof iv.dose_status_text === "string" && iv.dose_status_text) return iv.dose_status_text;
  return null;
}

export function statusRows(b: Bundle): StatusRow[] {
  const rows: StatusRow[] = [];
  const add = (stage: string, item: string, result: string, tone: Tone = "info") =>
    rows.push({ stage, item, result, tone });

  const sm = b.smoke;
  if (sm === null) add("M1 smoke", "environment checks", NOT_RUN, "notrun");
  else {
    const checks = boolMap(sm.checks);
    const failed = checks.filter(([, v]) => !v).map(([k]) => k);
    add(
      "M1 smoke",
      "environment checks",
      `${checks.length - failed.length}/${checks.length} passed` +
        (failed.length ? ` (failed: ${failed.join(", ")})` : ""),
      failed.length ? "fail" : "pass",
    );
  }

  const d = b.discovery;
  if (d === null) add("M2 directions", "direction discovery", NOT_RUN, "notrun");
  else {
    if (d.selection_failed) {
      add("M2 directions", "layer selection", "selection failed (no layer met criteria)", "fail");
    } else {
      add("M2 directions", "selected layer", fmtNum(d.selected_layer));
    }
    add(
      "M2 directions",
      "confirmatory eligible",
      fmtNum(d.confirmatory_eligible),
      d.confirmatory_eligible === true ? "pass" : d.confirmatory_eligible === false ? "fail" : "info",
    );
    const h1 = obj(d.h1);
    if (Object.keys(h1).length) {
      const verdict = h1.passed === true ? "passed" : h1.passed === false ? "not passed" : "n/a";
      add(
        "M2 directions",
        "H1 alignment cos(A, B)",
        `${fmtNum(h1.cosine)} vs threshold ${fmtNum(h1.threshold)}: ${verdict}`,
        h1.passed === true ? "pass" : h1.passed === false ? "fail" : "info",
      );
    }
    const test = obj(d.test);
    for (const k of ["A", "B"]) {
      if (k in test) add("M2 directions", `test AUROC ${k} [95% CI]`, fmtCi(test[k]));
    }
    const gates = boolMap(d.gates);
    if (gates.length) {
      const failed = gates.filter(([, v]) => !v).map(([k]) => k);
      add(
        "M2 directions",
        "validation gates",
        `${gates.length - failed.length}/${gates.length} passed` +
          (failed.length ? ` (not passed: ${failed.join(", ")})` : ""),
        failed.length ? "fail" : "pass",
      );
    }
  }

  const r = b.recurrence;
  if (r === null) add("M3 recurrence", "H2 post-goal recurrence", NOT_RUN, "notrun");
  else {
    add("M3 recurrence", "decision", String(r.decision ?? "n/a"));
    add("M3 recurrence", "pairs (excluded)", `${fmtNum(r.n_pairs)} (${fmtNum(r.n_excluded)})`);
    for (const [k, p] of Object.entries(obj(r.primary))) {
      add(
        "M3 recurrence",
        `primary mean d, direction ${k} [95% CI]`,
        `${fmtCi(p, "mean_d")}, p=${fmtNum(obj(p).p)}`,
      );
    }
  }

  const iv = b.intervention;
  if (iv === null) add("M4 intervention", "calibrated suppression", NOT_RUN, "notrun");
  else {
    add("M4 intervention", "decision", String(iv.decision ?? "n/a"));
    add("M4 intervention", "selected k", fmtNum(iv.selected_k));
    add(
      "M4 intervention",
      "main study run",
      iv.main_run ? "yes" : "no (calibration gate not met)",
      iv.main_run ? "pass" : "fail",
    );
    const reason = interventionReason(iv);
    if (reason) add("M4 intervention", "reason", reason);
  }

  if (b.choices === null) add("M5 self-regulation", "H3 choice study", M5_NOT_RUN, "notrun");
  else {
    add("M5 self-regulation", "H3 choice study", `choice rates available (${b.choices.length} rows)`);
  }
  return rows;
}

export interface ProvenanceRow {
  run_id: string;
  stage: string;
  synthetic: boolean;
  model: string | null;
  revision: string | null;
  config_hash: string | null;
  status: string | null;
}

export function provenanceRows(b: Bundle): ProvenanceRow[] {
  return b.manifest.source_runs.map((r) => ({
    run_id: r.run_id,
    stage: r.stage,
    synthetic: r.synthetic,
    model: r.model_name,
    revision: r.model_revision,
    config_hash: r.config_hash,
    status: r.status,
  }));
}

/** controls_max_abs_d may be a scalar or (tolerated) a {phase: number} mapping. */
export function controlsMaxAbsD(v: unknown): number | null {
  if (typeof v === "number" && Number.isFinite(v)) return Math.abs(v);
  if (isObject(v)) {
    const vals = Object.values(v)
      .filter((x): x is number => typeof x === "number" && Number.isFinite(x))
      .map(Math.abs);
    return vals.length ? Math.max(...vals) : null;
  }
  return null;
}
