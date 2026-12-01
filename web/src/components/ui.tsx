import type { ReactNode } from "react";
import { NOT_RUN, type Tone } from "../lib/status";

export function NotAvailable({ what, note }: { what: string; note?: ReactNode }) {
  return (
    <div className="notice notice-info" role="note">
      <StatusIcon tone="notrun" />
      <div>
        <strong>{what}</strong>: {NOT_RUN}.{note && <div className="notice-sub">{note}</div>}
      </div>
    </div>
  );
}

export function Notice({ tone = "info", title, children }: { tone?: "info" | "warn" | "error"; title?: string; children: ReactNode }) {
  return (
    <div className={`notice notice-${tone}`} role={tone === "error" ? "alert" : "note"}>
      <StatusIcon tone={tone === "info" ? "info" : "fail"} />
      <div>
        {title && <strong className="notice-title">{title}</strong>}
        <div>{children}</div>
      </div>
    </div>
  );
}

/** Status is never colour alone: icon + text label. */
export function StatusIcon({ tone }: { tone: Tone }) {
  const sym = tone === "pass" ? "✓" : tone === "fail" ? "✕" : tone === "notrun" ? "–" : "i";
  return (
    <span className={`status-icon status-${tone}`} aria-hidden="true">
      {sym}
    </span>
  );
}

export function PassLabel({ passed }: { passed: boolean | null | undefined }) {
  const tone: Tone = passed === true ? "pass" : passed === false ? "fail" : "notrun";
  return (
    <span className="pass-label">
      <StatusIcon tone={tone} />
      {passed === true ? "passed" : passed === false ? "not passed" : "n/a"}
    </span>
  );
}

export function Caveats({ items }: { items: unknown }) {
  if (!Array.isArray(items) || items.length === 0) return null;
  return (
    <section className="caveats" aria-label="Caveats">
      <h3>Caveats</h3>
      <ul>
        {items.map((c, i) => (
          <li key={i}>{String(c)}</li>
        ))}
      </ul>
    </section>
  );
}

export function KV({ items }: { items: [string, ReactNode][] }) {
  return (
    <dl className="kv">
      {items.map(([k, v]) => (
        <div key={k}>
          <dt>{k}</dt>
          <dd>{v}</dd>
        </div>
      ))}
    </dl>
  );
}

export function Stat({ label, value, sub }: { label: string; value: ReactNode; sub?: ReactNode }) {
  return (
    <div className="stat">
      <div className="stat-label">{label}</div>
      <div className="stat-value">{value}</div>
      {sub && <div className="stat-sub">{sub}</div>}
    </div>
  );
}

export function Code({ children }: { children: ReactNode }) {
  return <code className="code">{children}</code>;
}
