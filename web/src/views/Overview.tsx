import { Code, KV, NotAvailable, Stat, StatusIcon } from "../components/ui";
import type { Bundle } from "../lib/bundle";
import { isObject } from "../lib/parse";
import { fmtNum, provenanceRows, statusRows } from "../lib/status";

export const RESEARCH_QUESTION =
  "Do independently estimated emotion-valence (A) and game-outcome (B) directions in a language " +
  "model's activations align, and does a setback earlier in a matched game history change " +
  "projections onto them later, after the goal has been reached? An optional extension tests " +
  "whether researcher-side suppression of that direction is calibrated enough to support a " +
  "self-regulation choice study.";

export const DISCLAIMER =
  "These are functional, measurement-level questions about internal representations. Nothing " +
  "here establishes or implies consciousness, suffering or subjective experience; null results " +
  "and failed gates are reported as results.";

const o = (v: unknown) => (isObject(v) ? v : {});

export function Overview({ bundle }: { bundle: Bundle }) {
  const rows = statusRows(bundle);
  const prov = provenanceRows(bundle);
  const m = bundle.manifest;
  const d = bundle.discovery;
  const h1 = o(d?.h1);
  const r = bundle.recurrence;
  const primaryKey = typeof r?.primary_direction === "string" ? r.primary_direction : "B";
  const prim = o(o(r?.primary)[primaryKey]);
  const iv = bundle.intervention;

  return (
    <div className="stack">
      <section aria-labelledby="rq">
        <h2 id="rq">Research question</h2>
        <p className="lede">{RESEARCH_QUESTION}</p>
        <p className="muted small">{DISCLAIMER}</p>
      </section>

      <section className="stats" aria-label="Headline results">
        <Stat
          label="H1 alignment cos(A, B)"
          value={d ? fmtNum(h1.cosine) : "n/a"}
          sub={
            d ? (
              <>
                <StatusIcon tone={h1.passed === true ? "pass" : h1.passed === false ? "fail" : "notrun"} />
                threshold {fmtNum(h1.threshold)}: {h1.passed === true ? "passed" : h1.passed === false ? "not passed" : "n/a"}
              </>
            ) : (
              "not run"
            )
          }
        />
        <Stat
          label={`Recurrence, primary mean d (${primaryKey})`}
          value={r ? fmtNum(prim.mean_d) : "n/a"}
          sub={r ? <>95% CI [{fmtNum(prim.ci_low)}, {fmtNum(prim.ci_high)}] · {String(r.decision ?? "n/a")}</> : "not run"}
        />
        <Stat
          label="Intervention (M4)"
          value={iv ? String(iv.decision ?? "n/a") : "n/a"}
          sub={iv ? <>main study run: {iv.main_run ? "yes" : "no"}</> : "not run"}
        />
        <Stat label="Self-regulation (M5)" value={bundle.choices ? "available" : "not run"} sub={bundle.choices ? `${bundle.choices.length} rows` : "gated on intervention calibration"} />
      </section>

      <section aria-labelledby="status">
        <h2 id="status">Status by stage</h2>
        <div className="table-wrap">
          <table className="data status-table">
            <thead>
              <tr>
                <th scope="col">stage</th>
                <th scope="col">item</th>
                <th scope="col">result</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row, i) => (
                <tr key={i} className={row.tone === "notrun" ? "row-notrun" : undefined}>
                  <td>{i === 0 || rows[i - 1]?.stage !== row.stage ? row.stage : ""}</td>
                  <td>{row.item}</td>
                  <td>
                    {row.tone !== "info" && <StatusIcon tone={row.tone} />}
                    {row.result}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="muted small">✓ / ✕ mark pre-specified checks that passed / did not pass; – marks stages not run.</p>
      </section>

      <section aria-labelledby="prov">
        <h2 id="prov">Provenance</h2>
        <KV
          items={[
            ["bundle", m.name],
            ["created", m.created_at],
            ["schema version", m.schema_version],
            ["synthetic", m.synthetic ? "YES" : "no"],
            ["git commit", <Code key="g">{(m.git_commit ?? "n/a") + (m.git_dirty ? " (dirty)" : "")}</Code>],
            ["package version", m.package_version ?? "n/a"],
          ]}
        />
        <h3>Source runs</h3>
        {prov.length === 0 ? (
          <NotAvailable what="Source runs" />
        ) : (
          <div className="table-wrap">
            <table className="data">
              <thead>
                <tr>
                  {["run_id", "stage", "synthetic", "model", "revision", "config_hash", "status"].map((c) => (
                    <th key={c} scope="col">
                      {c}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {prov.map((p) => (
                  <tr key={p.run_id + p.stage}>
                    <td>
                      <Code>{p.run_id}</Code>
                    </td>
                    <td>{p.stage}</td>
                    <td>{p.synthetic ? "YES" : "no"}</td>
                    <td>{p.model ?? "n/a"}</td>
                    <td>
                      <Code>{p.revision ?? "n/a"}</Code>
                    </td>
                    <td>
                      <Code>{p.config_hash ?? "n/a"}</Code>
                    </td>
                    <td>{p.status ?? "n/a"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {m.notes.length > 0 && (
          <>
            <h3>Bundle notes</h3>
            <ul>
              {m.notes.map((n, i) => (
                <li key={i}>{n}</li>
              ))}
            </ul>
          </>
        )}
        {bundle.smoke && (
          <details>
            <summary>Smoke / environment summary (raw JSON)</summary>
            <pre className="json">{JSON.stringify(bundle.smoke, null, 2)}</pre>
          </details>
        )}
      </section>
    </div>
  );
}
