// sha256 verification of bundle files, matching reporting/load.py:verify_bundle:
// - hashes are sha256 hex digests of the raw file bytes
// - keys are '/'-separated paths relative to the bundle root (bundle.json itself is not listed)
// - a path that escapes the bundle directory is rejected (and never fetched)

export type FileStatus = "ok" | "missing" | "mismatch" | "escape";

export interface FileCheck {
  rel: string;
  status: FileStatus;
  expected: string;
  actual?: string;
}

export interface VerifyResult {
  ok: boolean;
  checked: number;
  files: FileCheck[];
  problems: string[];
}

/**
 * Normalize a manifest key to a safe relative path inside the bundle, or null if it escapes
 * (absolute path, drive letter, URL scheme, '..' above the root, or empty).
 * Like Path.resolve, '.' segments are dropped and 'a/../b' resolves to 'b'.
 */
export function resolveBundlePath(rel: string): string | null {
  if (typeof rel !== "string" || rel.length === 0) return null;
  if (rel.includes("\0")) return null;
  const p = rel.replace(/\\/g, "/");
  if (p.startsWith("/")) return null;
  if (p.includes(":")) return null; // drive letter, URL scheme or NTFS stream
  const out: string[] = [];
  for (const seg of p.split("/")) {
    if (seg === "" || seg === ".") continue;
    if (seg === "..") {
      if (out.length === 0) return null;
      out.pop();
      continue;
    }
    out.push(seg);
  }
  if (out.length === 0) return null;
  return out.join("/");
}

export async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const copy = new Uint8Array(bytes); // guarantees a plain ArrayBuffer for subtle.digest
  const digest = await crypto.subtle.digest("SHA-256", copy.buffer);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

/**
 * Verify every manifest entry. ``getBytes`` receives a normalized safe path and returns the
 * raw bytes, or null if the file does not exist.
 */
export async function verifyFiles(
  files: Record<string, string>,
  getBytes: (safeRel: string) => Promise<Uint8Array | null>,
): Promise<VerifyResult> {
  const keys = Object.keys(files).sort();
  const checks: FileCheck[] = [];
  const problems: string[] = [];
  for (const rel of keys) {
    const expected = String(files[rel] ?? "");
    const safe = resolveBundlePath(rel);
    if (safe === null) {
      checks.push({ rel, status: "escape", expected });
      problems.push(`${rel}: path escapes the bundle directory`);
      continue;
    }
    const bytes = await getBytes(safe);
    if (bytes === null) {
      checks.push({ rel, status: "missing", expected });
      problems.push(`${rel}: missing`);
      continue;
    }
    const actual = await sha256Hex(bytes);
    if (actual.toLowerCase() !== expected.toLowerCase()) {
      checks.push({ rel, status: "mismatch", expected, actual });
      problems.push(
        `${rel}: sha256 mismatch (expected ${expected.slice(0, 12)}…, got ${actual.slice(0, 12)}…)`,
      );
      continue;
    }
    checks.push({ rel, status: "ok", expected, actual });
  }
  return { ok: problems.length === 0, checked: keys.length, files: checks, problems };
}
