// Browser-side file access: bundles are static files under ./bundles/<dir>/ (copied verbatim
// by scripts/sync-bundles.mjs). Only files listed in index.json are fetched, so a static
// host's SPA fallback can never be mistaken for a bundle file.

import type { FileSource } from "./bundle";
import { isObject } from "./parse";

export interface BundleIndexEntry {
  dir: string;
  name: string;
  synthetic: boolean | null;
  created_at: string | null;
  files: string[];
  error?: string;
}

export const BUNDLES_BASE = "bundles";

export function parseIndex(raw: unknown): BundleIndexEntry[] {
  if (!isObject(raw) || !Array.isArray(raw.bundles)) throw new Error("index.json: expected {bundles: [...]}");
  return raw.bundles.filter(isObject).map((b) => ({
    dir: String(b.dir),
    name: typeof b.name === "string" ? b.name : String(b.dir),
    synthetic: typeof b.synthetic === "boolean" ? b.synthetic : null,
    created_at: typeof b.created_at === "string" ? b.created_at : null,
    files: Array.isArray(b.files) ? b.files.map(String) : [],
    ...(typeof b.error === "string" ? { error: b.error } : {}),
  }));
}

/** Default bundle: the first non-synthetic one, else the first. */
export function defaultBundle(entries: BundleIndexEntry[]): BundleIndexEntry | undefined {
  return entries.find((e) => e.synthetic === false) ?? entries[0];
}

export function fileUrl(dir: string, rel: string): string {
  return `${BUNDLES_BASE}/${encodeURIComponent(dir)}/${rel.split("/").map(encodeURIComponent).join("/")}`;
}

export async function fetchIndex(): Promise<BundleIndexEntry[]> {
  const res = await fetch(`${BUNDLES_BASE}/index.json`, { cache: "no-cache" });
  if (!res.ok) throw new Error(`could not fetch ${BUNDLES_BASE}/index.json (HTTP ${res.status})`);
  return parseIndex(await res.json());
}

export function httpSource(entry: BundleIndexEntry): FileSource {
  const cache = new Map<string, Promise<Uint8Array | null>>();
  return {
    listing: () => entry.files,
    get(rel: string) {
      if (!entry.files.includes(rel)) return Promise.resolve(null);
      let p = cache.get(rel);
      if (!p) {
        p = fetch(fileUrl(entry.dir, rel), { cache: "no-cache" }).then(async (res) => {
          if (res.status === 404) return null;
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          return new Uint8Array(await res.arrayBuffer());
        });
        cache.set(rel, p);
      }
      return p;
    },
  };
}
