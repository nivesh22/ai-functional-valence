import { BarChart, type BarDatum } from "../charts/BarChart";
import { ChartFrame, useChartEnv, type LegendItem } from "../charts/common";
import { LineCiChart, type RefLine } from "../charts/LineCiChart";
import { Caveats, KV, Notice, NotAvailable, PassLabel } from "../components/ui";
import type { Bundle } from "../lib/bundle";
import { competenceShape, kLabel } from "../lib/derive";
import { isObject } from "../lib/parse";
import { fmtCi, fmtNum, interventionReason } from "../lib/status";
import { seriesColor } from "../theme";

const o = (v: unknown) => (isObject(v) ? v : {});
const numOrNull = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v : null);

export function Interventions({ bundle }: { bundle: Bundle }) {
  const iv = bundle.intervention;
  if (iv === null && bundle.dose === null) return <NotAvailable what="Intervention study (M4)" />;
  const checks = Object.entries(o(bundle.interventionChecks));
  return (
    <div className="stack">
      {iv !== null && (
        <section aria-labelledby="iv-dec">
          <h2 id="iv-dec">Decision</h2>
          <KV
            items={[
              ["decision", <code key="d">{String(iv.decision ?? "n/a")}</code>],
              ["selected k", fmtNum(iv.selected_k)],
              ["event gap [95% CI]", fmtCi(iv.event_gap, "value")],
              ["pre-specified min_gap_closed", fmtNum(iv.min_gap_closed)],
              ["main study run", iv.main_run ? "yes" : "no"],
            ]}
          />
          {!iv.main_run && (
            <Notice tone="warn" title="Main intervention study not run">
              The calibration gate was not met: no dose closed at least min_gap_closed = {fmtNum(iv.min_gap_closed)} of the event gap with
              the required checks passing. Only calibration results are shown.
              {interventionReason(iv) && (
                <p>
                  <strong>Reason recorded in the bundle:</strong> {interventionReason(iv)}
                </p>
              )}
            </Notice>
          )}
        </section>
      )}
      {bundle.dose ? <DoseChart bundle={bundle} /> : <NotAvailable what="Dose–response table" />}
      <section aria-labelledby="iv-checks">
        <h2 id="iv-checks">Integrity checks</h2>
        {checks.length === 0 ? (
          <NotAvailable what="Integrity checks" />
        ) : (
          <div className="table-wrap">
            <table className="data">
              <thead>
                <tr>
                  <th scope="col">check</th>
                  <th scope="col">result</th>
                  <th scope="col">detail</th>
                </tr>
              </thead>
              <tbody>
                {checks.map(([k, v]) => {
                  const c = o(v);
                  return (
                    <tr key={k}>
                      <td>{k}</td>
                      <td>
                        <PassLabel passed={c.passed === true ? true : c.passed === false ? false : null} />
                      </td>
                      <td>
                        <code className="detail">{JSON.stringify(c.detail ?? null)}</code>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
      <section aria-labelledby="iv-comp">
        <h2 id="iv-comp">Competence</h2>
        {bundle.competence ? <Competence bundle={bundle} /> : <NotAvailable what="Competence table" />}
        {iv?.recall_informative === false && <p className="muted small">Recall was not informative in this run (e.g. ceiling/floor).</p>}
      </section>
      {iv !== null && <Caveats items={iv.caveats} />}
    </div>
  );
}

function DoseChart({ bundle }: { bundle: Bundle }) {
  const { palette } = useChartEnv();
  const rows = [...(bundle.dose ?? [])].filter((r) => r.k !== null).sort((a, b) => (a.k as number) - (b.k as number));
  const minGap = numOrNull(bundle.intervention?.min_gap_closed);
  const selK = numOrNull(bundle.intervention?.selected_k);
  const color = seriesColor(palette, 0);
  const hLines: RefLine[] = [{ value: 0, label: "", kind: "zero" }];
  if (minGap !== null) hLines.push({ value: minGap, label: `pre-specified min_gap_closed = ${fmtNum(minGap)}`, kind: "threshold" });
  const legend: LegendItem[] = [{ label: "fraction of event gap closed (± 95% CI)", color, kind: "line" }];
  if (minGap !== null) legend.push({ label: "pre-specified threshold", color: palette.ink, kind: "dash" });
  return (
    <ChartFrame
      title="Intervention dose–response"
      subtitle="Fraction of the event-phase readout gap closed by suppression strength k, with 95% CI."
      legend={legend}
      table={{
        columns: ["k", "gap_closed", "ci_low", "ci_high", "p"],
        rows: rows.map((r) => [r.k, r.gap_closed, r.gap_closed_ci_low, r.gap_closed_ci_high, r.p]),
      }}
    >
      {(w) => (
        <LineCiChart
          width={w}
          series={[
            {
              id: "gap",
              label: "gap closed",
              color,
              ci: "band",
              points: rows.map((r) => ({ x: r.k as number, y: r.gap_closed, lo: r.gap_closed_ci_low, hi: r.gap_closed_ci_high, note: `p = ${fmtNum(r.p)}` })),
            },
          ]}
          xLabel="suppression strength k"
          yLabel="gap closed"
          xTicks={rows.map((r) => ({ value: r.k as number, label: fmtNum(r.k) }))}
          hLines={hLines}
          vLines={selK !== null ? [{ value: selK, label: `selected k = ${fmtNum(selK)}`, kind: "selected" }] : []}
          ariaLabel="Dose-response line of gap closed by suppression strength with the pre-specified threshold line; see the table view."
        />
      )}
    </ChartFrame>
  );
}

function Competence({ bundle }: { bundle: Bundle }) {
  const { palette } = useChartEnv();
  const rows = bundle.competence ?? [];
  const { groups, categories } = competenceShape(rows);
  if (groups.length > 8) {
    return <p>{groups.length} mode · history groups exceed the colour budget; see the table below.</p>;
  }
  const legend: LegendItem[] = groups.map((g, i) => ({ label: g, color: seriesColor(palette, i), kind: "rect" }));
  const mk = (metric: "nll_per_token" | "recall_accuracy"): BarDatum[] =>
    rows.map((r) => ({ category: kLabel(r.k), group: `${r.mode} · ${r.history}`, value: r[metric], note: `n = ${fmtNum(r.n)}` }));
  return (
    <ChartFrame
      title="Competence checks by mode, k and history"
      subtitle="Left: NLL per token (lower = better prediction of the continuation). Right: recall accuracy. k = — means no suppression."
      legend={legend}
      table={{
        columns: ["mode", "k", "history", "nll_per_token", "recall_accuracy", "n"],
        rows: rows.map((r) => [r.mode, kLabel(r.k), r.history, r.nll_per_token, r.recall_accuracy, r.n]),
      }}
    >
      {(w) => {
        const pw = w > 760 ? Math.floor((w - 16) / 2) : w;
        return (
          <div className="multiples">
            <BarChart width={pw} data={mk("nll_per_token")} categories={categories} groups={legend} xLabel="k" yLabel="NLL per token" title="NLL per token" ariaLabel="Grouped bars of NLL per token by k and group; see the table view." />
            <BarChart width={pw} data={mk("recall_accuracy")} categories={categories} groups={legend} xLabel="k" yLabel="recall accuracy" yDomain={[0, 1]} title="Recall accuracy" ariaLabel="Grouped bars of recall accuracy by k and group; see the table view." />
          </div>
        );
      }}
    </ChartFrame>
  );
}
