// Pure parsers for bundle files: CSV (RFC 4180), JSON objects, JSON Lines.
// No DOM, no fetch: unit-tested against the real bundles in ../results.

export class BundleError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "BundleError";
  }
}

export class UnsupportedSchemaVersion extends BundleError {
  constructor(message: string) {
    super(message);
    this.name = "UnsupportedSchemaVersion";
  }
}

export interface CsvTable {
  columns: string[];
  rows: Record<string, string>[];
}

/** Parse CSV text (RFC 4180: quoted fields, "" escapes, CRLF/LF, optional BOM). */
export function parseCsv(text: string): CsvTable {
  if (text.charCodeAt(0) === 0xfeff) text = text.slice(1);
  const records: string[][] = [];
  let field = "";
  let record: string[] = [];
  let inQuotes = false;
  let fieldStarted = false;
  const n = text.length;
  for (let i = 0; i < n; i++) {
    const c = text[i];
    if (inQuotes) {
      if (c === '"') {
        if (text[i + 1] === '"') {
          field += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        field += c;
      }
      continue;
    }
    if (c === '"' && !fieldStarted) {
      inQuotes = true;
      fieldStarted = true;
    } else if (c === ",") {
      record.push(field);
      field = "";
      fieldStarted = false;
    } else if (c === "\n" || c === "\r") {
      if (c === "\r" && text[i + 1] === "\n") i++;
      record.push(field);
      records.push(record);
      record = [];
      field = "";
      fieldStarted = false;
    } else {
      field += c;
      fieldStarted = true;
    }
  }
  if (inQuotes) throw new BundleError("unterminated quoted field");
  if (fieldStarted || record.length > 0) {
    record.push(field);
    records.push(record);
  }
  const nonEmpty = records.filter((r) => !(r.length === 1 && r[0] === ""));
  const header = nonEmpty.shift();
  if (!header) return { columns: [], rows: [] };
  const columns = header.map((h) => h.trim());
  const rows = nonEmpty.map((r) => {
    const row: Record<string, string> = {};
    columns.forEach((col, j) => {
      row[col] = r[j] ?? "";
    });
    return row;
  });
  return { columns, rows };
}

export function requireColumns(table: CsvTable, required: readonly string[], rel: string): void {
  const missing = required.filter((c) => !table.columns.includes(c));
  if (missing.length) {
    throw new BundleError(`${rel}: missing required columns [${missing.join(", ")}]`);
  }
}

const NULL_TOKENS = new Set(["", "nan", "NaN", "NAN", "None", "null", "NA", "N/A", "<NA>"]);

/** CSV cell -> number, or null for empty / NaN / non-numeric. */
export function num(s: string | undefined): number | null {
  if (s === undefined) return null;
  const t = s.trim();
  if (NULL_TOKENS.has(t)) return null;
  if (t === "inf" || t === "Infinity") return Infinity;
  if (t === "-inf" || t === "-Infinity") return -Infinity;
  const v = Number(t);
  return Number.isNaN(v) ? null : v;
}

/** Replace bare NaN / Infinity / -Infinity tokens (emitted by Python's json) with null. */
export function sanitizePythonJson(text: string): string {
  let out = "";
  let inString = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i] as string;
    if (inString) {
      out += c;
      if (c === "\\") {
        out += text[i + 1] ?? "";
        i++;
      } else if (c === '"') {
        inString = false;
      }
      continue;
    }
    if (c === '"') {
      inString = true;
      out += c;
    } else if (text.startsWith("NaN", i)) {
      out += "null";
      i += 2;
    } else if (text.startsWith("-Infinity", i)) {
      out += "null";
      i += 8;
    } else if (text.startsWith("Infinity", i)) {
      out += "null";
      i += 7;
    } else {
      out += c;
    }
  }
  return out;
}

export function parseJson(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return JSON.parse(sanitizePythonJson(text));
  }
}

export function isObject(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

export function parseJsonObject(text: string, rel: string): Record<string, unknown> {
  const obj = parseJson(text);
  if (!isObject(obj)) throw new BundleError(`${rel}: expected a JSON object`);
  return obj;
}

export function parseJsonl(text: string, rel: string): Record<string, unknown>[] {
  const out: Record<string, unknown>[] = [];
  text.split(/\r?\n/).forEach((line, i) => {
    if (!line.trim()) return;
    let obj: unknown;
    try {
      obj = parseJson(line);
    } catch (e) {
      throw new BundleError(`${rel}:${i + 1}: invalid JSON (${(e as Error).message})`);
    }
    if (!isObject(obj)) throw new BundleError(`${rel}:${i + 1}: expected a JSON object per line`);
    out.push(obj);
  });
  return out;
}

export function decodeUtf8(bytes: Uint8Array): string {
  return new TextDecoder("utf-8").decode(bytes);
}
