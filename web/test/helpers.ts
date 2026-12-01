import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import type { FileSource } from "../src/lib/bundle";

const here = path.dirname(fileURLToPath(import.meta.url));
export const RESULTS = path.resolve(here, "..", "..", "results");
export const PILOT = path.join(RESULTS, "pilot");
export const SYNTH = path.join(RESULTS, "synthetic-demo");

export function listFiles(dir: string, prefix = ""): string[] {
  const out: string[] = [];
  for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
    const rel = prefix ? `${prefix}/${ent.name}` : ent.name;
    if (ent.isDirectory()) out.push(...listFiles(path.join(dir, ent.name), rel));
    else if (ent.isFile()) out.push(rel);
  }
  return out.sort();
}

/** FileSource over a bundle directory, with optional per-file overrides (null = absent). */
export function fsSource(dir: string, overrides: Record<string, Uint8Array | null> = {}): FileSource {
  const files = listFiles(dir).filter((f) => overrides[f] !== null);
  for (const [k, v] of Object.entries(overrides)) if (v !== null && !files.includes(k)) files.push(k);
  return {
    listing: () => files,
    async get(rel) {
      if (rel in overrides) return overrides[rel] ?? null;
      const p = path.join(dir, ...rel.split("/"));
      return fs.existsSync(p) ? new Uint8Array(fs.readFileSync(p)) : null;
    },
  };
}

export function readBytes(dir: string, rel: string): Uint8Array {
  return new Uint8Array(fs.readFileSync(path.join(dir, ...rel.split("/"))));
}

export const enc = (s: string) => new TextEncoder().encode(s);
