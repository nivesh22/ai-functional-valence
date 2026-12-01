#!/usr/bin/env node
// Copy every results bundle (../results/<name>/ containing bundle.json) byte-for-byte into
// public/bundles/<name>/ and write public/bundles/index.json listing them.
//
// The copy is verbatim (no re-encoding, no line-ending changes) so the sha256 hashes recorded
// in each bundle.json can be verified in the browser. public/bundles/ is generated: it is
// wiped and rebuilt on every run (predev / prebuild).
//
// Usage: node scripts/sync-bundles.mjs [resultsRoot]   (default: ../results, or $FV_RESULTS_ROOT)

import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const webRoot = path.resolve(here, "..");
const resultsRoot = path.resolve(
  process.argv[2] ?? process.env.FV_RESULTS_ROOT ?? path.join(webRoot, "..", "results"),
);
const outRoot = path.join(webRoot, "public", "bundles");
const MANIFEST = "bundle.json";
const NAME_RE = /^[A-Za-z0-9._-]+$/;

/** Recursively list regular files under dir as '/'-separated paths relative to dir. */
function listFiles(dir, prefix = "") {
  const out = [];
  for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
    const rel = prefix ? `${prefix}/${ent.name}` : ent.name;
    const abs = path.join(dir, ent.name);
    if (ent.isDirectory()) out.push(...listFiles(abs, rel));
    else if (ent.isFile()) out.push(rel);
    // symlinks and other entries are skipped on purpose
  }
  return out.sort();
}

function main() {
  fs.rmSync(outRoot, { recursive: true, force: true });
  fs.mkdirSync(outRoot, { recursive: true });

  const bundles = [];
  if (!fs.existsSync(resultsRoot) || !fs.statSync(resultsRoot).isDirectory()) {
    console.warn(`[sync-bundles] results root not found: ${resultsRoot} (no bundles)`);
  } else {
    const dirs = fs
      .readdirSync(resultsRoot, { withFileTypes: true })
      .filter((d) => d.isDirectory() && fs.existsSync(path.join(resultsRoot, d.name, MANIFEST)))
      .map((d) => d.name)
      .sort((a, b) => a.toLowerCase().localeCompare(b.toLowerCase()));

    for (const dir of dirs) {
      if (!NAME_RE.test(dir)) {
        console.warn(`[sync-bundles] skipping bundle with unsafe directory name: ${dir}`);
        continue;
      }
      const src = path.join(resultsRoot, dir);
      const dst = path.join(outRoot, dir);
      const files = listFiles(src);
      for (const rel of files) {
        const target = path.join(dst, ...rel.split("/"));
        fs.mkdirSync(path.dirname(target), { recursive: true });
        fs.copyFileSync(path.join(src, ...rel.split("/")), target);
        const a = fs.readFileSync(path.join(src, ...rel.split("/")));
        const b = fs.readFileSync(target);
        if (!a.equals(b)) throw new Error(`copy of ${dir}/${rel} is not byte-identical`);
      }

      let manifest;
      let error = null;
      try {
        manifest = JSON.parse(fs.readFileSync(path.join(src, MANIFEST), "utf8"));
        if (typeof manifest !== "object" || manifest === null || Array.isArray(manifest)) {
          throw new Error("bundle.json is not a JSON object");
        }
      } catch (e) {
        error = String(e instanceof Error ? e.message : e);
        manifest = null;
      }
      const manifestSha = createHash("sha256")
        .update(fs.readFileSync(path.join(src, MANIFEST)))
        .digest("hex");
      bundles.push({
        dir,
        name: manifest && typeof manifest.name === "string" ? manifest.name : dir,
        synthetic: manifest ? manifest.synthetic === true : null,
        created_at: manifest && typeof manifest.created_at === "string" ? manifest.created_at : null,
        manifest_sha256: manifestSha,
        files,
        ...(error ? { error } : {}),
      });
      console.log(`[sync-bundles] ${dir}: ${files.length} file(s)${error ? ` (manifest error: ${error})` : ""}`);
    }
  }

  const index = { generated_by: "scripts/sync-bundles.mjs", bundles };
  fs.writeFileSync(path.join(outRoot, "index.json"), JSON.stringify(index, null, 2) + "\n");
  console.log(`[sync-bundles] wrote ${path.relative(webRoot, path.join(outRoot, "index.json"))} (${bundles.length} bundle(s))`);
}

main();
