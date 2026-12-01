import { ChartFrame, useChartEnv, type LegendItem } from "../charts/common";
import { LineCiChart, type LineSeries, type RefBand } from "../charts/LineCiChart";
import { Caveats, KV, NotAvailable } from "../components/ui";
import type { Bundle } from "../lib/bundle";
import { directionsOf, trajectorySeries, trajectorySteps } from "../lib/derive";
import { isObject } from "../lib/parse";
import { controlsMaxAbsD, fmtNum } from "../lib/status";
import { DIRECTION_SLOT, seriesColor } from "../theme";

const o = (v: unknown) => (isObject(v) ? v : {});

export function Recurrence({ bundle }: { bundle: Bundle }) {
  const r = bundle.recurrence;
  if (r === null && bundle.trajectory === null) return <NotAvailable what="Recurrence study (M3)" />;
  const prim = Object.entries(o(r?.primary));
  const byPhase = Object.entries(o(r?.controls_max_abs_d_by_phase));
  return (
    <div className="stack">
      {bundle.trajectory ? <TrajectoryChart bundle={bundle} /> : <NotAvailable what="Recurrence trajectory" />}
      {r !== null && (
        <>
          <section aria-labelledby="rec-dec">
            <h2 id="rec-dec">Decision</h2>
            <KV
              items={[
                ["decision", <code key="d">{String(r.decision ?? "n/a")}</code>],
                ["pairs", fmtNum(r.n_pairs)],
                ["excluded", fmtNum(r.n_excluded)],
                ...(typeof r.primary_direction === "string" ? ([["primary direction", r.primary_direction]] as [string, string][]) : []),
              ]}
            />
            {typeof r.decision_text === "string" && <p>{r.decision_text}</p>}
          </section>
          <section aria-labelledby="rec-prim">
            <h2 id="rec-prim">Primary statistics</h2>
            {prim.length === 0 ? (
              <p>No primary statistics in this bundle.</p>
            ) : (
              <div className="table-wrap">
                <table className="data">
                  <thead>
                    <tr>
                      {["direction", "mean_d", "95% CI", "p", "dz"].map((c) => (
                        <th key={c} scope="col">
                          {c}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {prim.map(([k, v]) => {
                      const p = o(v);
                      return (
                        <tr key={k}>
                          <td>
                            {k}
                            {typeof p.role === "string" ? <span className="muted small"> ({p.role})</span> : null}
                          </td>
                          <td className="num">{fmtNum(p.mean_d)}</td>
                          <td className="num">
                            [{fmtNum(p.ci_low)}, {fmtNum(p.ci_high)}]
                          </td>
                          <td className="num">{fmtNum(p.p)}</td>
                          <td className="num">{fmtNum(p.dz)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>
          <section aria-labelledby="rec-ctl">
            <h2 id="rec-ctl">Controls</h2>
            <p>
              Largest absolute setback − neutral difference in identical-input control conditions (max |d|):{" "}
              <strong>{fmtNum(controlsMaxAbsD(r.controls_max_abs_d))}</strong>
            </p>
            {byPhase.length > 0 && (
              <KV items={byPhase.map(([k, v]) => [`max |d| · ${k}`, fmtNum(v)] as [string, string])} />
            )}
          </section>
          <Caveats items={r.caveats} />
        </>
      )}
    </div>
  );
}

function TrajectoryChart({ bundle }: { bundle: Bundle }) {
  const { palette } = useChartEnv();
  const rows = bundle.trajectory ?? [];
  const steps = trajectorySteps(rows);
  const dirs = directionsOf(rows);
  const series: LineSeries[] = dirs.map((dir, i) => ({
    id: dir,
    label: `direction ${dir}`,
    color: seriesColor(palette, DIRECTION_SLOT[dir] ?? i + 2),
    ci: "band",
    points: trajectorySeries(rows, dir).map((p) => ({ ...p, note: `${p.step} (${p.phase}), n=${fmtNum(p.n)}` })),
  }));
  const legend: LegendItem[] = series.map((s) => ({ label: `${s.label} (mean ± 95% CI)`, color: s.color, kind: "line" }));
  const ctl = controlsMaxAbsD(bundle.recurrence?.controls_max_abs_d);
  const hBands: RefBand[] = ctl !== null ? [{ from: -ctl, to: ctl, label: `control range ±${fmtNum(ctl)} (max |d|)` }] : [];
  const vBands: RefBand[] = steps.filter((s) => s.phase.toLowerCase().includes("baseline")).map((s) => ({ from: s.order - 0.5, to: s.order + 0.5 }));
  if (ctl !== null) legend.push({ label: "identical-input control range", color: palette.ink2, kind: "band" });
  if (vBands.length) legend.push({ label: "baseline step (shaded)", color: palette.ink2, kind: "band" });
  return (
    <ChartFrame
      title="Recurrence: setback − neutral projection difference"
      subtitle="Mean standardized difference d per step with 95% CI, per direction. Steps after the goal are continuations (c1, c2, …)."
      legend={legend}
      table={{
        columns: ["direction", "step_order", "step", "phase", "n", "mean_z_setback", "mean_z_neutral", "mean_d", "ci_low", "ci_high"],
        rows: rows.map((r) => [r.direction, r.step_order, r.step, r.phase, r.n, r.mean_z_setback, r.mean_z_neutral, r.mean_d, r.mean_d_ci_low, r.mean_d_ci_high]),
      }}
    >
      {(w) => (
        <LineCiChart
          width={w}
          height={340}
          series={series}
          xLabel="step"
          yLabel="mean standardized difference d"
          xTicks={steps.map((s) => ({ value: s.order, label: s.step }))}
          hLines={[{ value: 0, label: "", kind: "zero" }]}
          hBands={hBands}
          vBands={vBands}
          ariaLabel="Line chart of the setback minus neutral difference per step and direction with confidence bands; use arrow keys or the table view."
        />
      )}
    </ChartFrame>
  );
}
