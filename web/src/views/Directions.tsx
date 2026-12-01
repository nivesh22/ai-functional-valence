import { BarChart } from "../charts/BarChart";
import { ChartFrame, useChartEnv, type LegendItem } from "../charts/common";
import { DivergingLegend, Heatmap } from "../charts/Heatmap";
import { LineCiChart, type LineSeries, type RefLine } from "../charts/LineCiChart";
import { Scatter, type ScatterPoint } from "../charts/Scatter";
import { NotAvailable, PassLabel } from "../components/ui";
import type { Bundle } from "../lib/bundle";
import { alignmentMatrix, aurocSeries, directionsOf } from "../lib/derive";
import { isObject } from "../lib/parse";
import { fmtCi, fmtNum } from "../lib/status";
import { DIRECTION_SLOT, seriesColor } from "../theme";

const o = (v: unknown) => (isObject(v) ? v : {});
const numOrNull = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v : null);

export function Directions({ bundle }: { bundle: Bundle }) {
  const { palette } = useChartEnv();
  const d = bundle.discovery;
  if (d === null && bundle.layerMetrics === null && bundle.alignment === null && bundle.projections === null) {
    return <NotAvailable what="Direction discovery (M2)" />;
  }
  const sel = numOrNull(d?.selected_layer);
  const dirColor = (dir: string, i: number) => seriesColor(palette, DIRECTION_SLOT[dir] ?? i + 2);

  return (
    <div className="stack">
      {bundle.layerMetrics ? <AurocChart bundle={bundle} selected={sel} dirColor={dirColor} /> : <NotAvailable what="Layer metrics" />}
      <div className="grid-2">
        {bundle.alignment ? <AlignmentChart bundle={bundle} /> : <NotAvailable what="Alignment matrix" />}
        {bundle.projections ? <ProjectionsChart bundle={bundle} /> : <NotAvailable what="Test projections" />}
      </div>
      {d !== null ? <DiscoveryDetails discovery={d} /> : <NotAvailable what="Discovery summary (gates, lexical baseline)" />}
      <p className="muted small">
        The layer × phase activation heatmap has its own tab (Activation heatmap).
      </p>
    </div>
  );
}

function AurocChart({ bundle, selected, dirColor }: { bundle: Bundle; selected: number | null; dirColor: (d: string, i: number) => string }) {
  const rows = bundle.layerMetrics ?? [];
  const dirs = directionsOf(rows);
  const series: LineSeries[] = [];
  const legend: LegendItem[] = [];
  dirs.forEach((dir, i) => {
    const c = dirColor(dir, i);
    const val = aurocSeries(rows, dir, "validation");
    const test = aurocSeries(rows, dir, "test");
    if (val.length) {
      series.push({ id: `${dir}-val`, label: `${dir} validation`, color: c, points: val, ci: "band" });
      legend.push({ label: `${dir} validation (95% CI band)`, color: c, kind: "line" });
    }
    if (test.length) {
      series.push({ id: `${dir}-test`, label: `${dir} test`, color: c, points: test, ci: "bars", markersOnly: true, marker: "diamond" });
      legend.push({ label: `${dir} test (95% CI)`, color: c, kind: "diamond" });
    }
  });
  const thr = numOrNull(o(bundle.discovery?.gate_thresholds).min_auroc_ci_low);
  const hLines: RefLine[] = [{ value: 0.5, label: "chance", kind: "chance" }];
  if (thr !== null) hLines.push({ value: thr, label: `gate: CI low ≥ ${fmtNum(thr)}`, kind: "threshold" });
  return (
    <ChartFrame
      title="AUROC by layer"
      subtitle="Validation split as line with 95% CI band; test split (evaluated once) as diamonds with 95% CI."
      legend={legend}
      table={{
        columns: ["split", "direction", "layer", "auroc", "ci_low", "ci_high"],
        rows: rows.map((r) => [r.split, r.direction, r.layer, r.auroc, r.auroc_ci_low, r.auroc_ci_high]),
      }}
    >
      {(w) => (
        <LineCiChart
          width={w}
          series={series}
          xLabel="layer"
          yLabel="AUROC"
          yDomain={[0, 1]}
          hLines={hLines}
          vLines={selected !== null ? [{ value: selected, label: `selected layer ${selected}`, kind: "selected" }] : []}
          ariaLabel="AUROC by layer per direction; see the table view for values."
        />
      )}
    </ChartFrame>
  );
}

function AlignmentChart({ bundle }: { bundle: Bundle }) {
  const m = alignmentMatrix(bundle.alignment ?? []);
  return (
    <ChartFrame
      title="Direction alignment cos(A@layer_a, B@layer_b)"
      subtitle={`Diverging scale fixed at ±1; largest |cos| in this matrix: ${fmtNum(m.maxAbs)}.`}
      table={{
        columns: ["layer_a", "layer_b", "cosine"],
        rows: (bundle.alignment ?? []).map((r) => [r.layer_a, r.layer_b, r.cosine]),
      }}
      footer={<DivergingLegend max={1} label="cosine" />}
    >
      {(w) => (
        <Heatmap
          width={w}
          rows={m.rows}
          cols={m.cols}
          cells={m.cells}
          max={1}
          rowLabel="layer_a (A)"
          colLabel="layer_b (B)"
          valueLabel="cosine"
          ariaLabel="Heatmap of cosine similarity between direction A and direction B across layers; use arrow keys to inspect cells or the table view."
        />
      )}
    </ChartFrame>
  );
}

function ProjectionsChart({ bundle }: { bundle: Bundle }) {
  const { palette } = useChartEnv();
  const rows = bundle.projections ?? [];
  const neg = palette.series[6] as string; // violet
  const pos = palette.series[2] as string; // aqua
  const labelName = (l: number | null) => (l === 1 ? "negative / setback" : l === 0 ? "positive / success" : `label ${l}`);
  const points: ScatterPoint[] = rows
    .filter((r) => r.proj_A !== null && r.proj_B !== null)
    .map((r) => ({
      id: r.item_id,
      x: r.proj_A as number,
      y: r.proj_B as number,
      color: r.label === 1 ? neg : r.label === 0 ? pos : palette.ink2,
      shape: r.domain === "game" ? "square" : "dot",
      group: `${r.domain} · ${labelName(r.label)}`,
    }));
  const domains = [...new Set(rows.map((r) => r.domain))].sort();
  const legend: LegendItem[] = [
    { label: "label 1: negative / setback", color: neg, kind: "dot" },
    { label: "label 0: positive / success", color: pos, kind: "dot" },
    ...domains.map((dm) => ({ label: `${dm} items (${dm === "game" ? "square" : "circle"})`, color: palette.ink2, kind: (dm === "game" ? "square" : "dot") as "square" | "dot" })),
  ];
  return (
    <ChartFrame
      title="Test-split projections at the selected layer"
      subtitle={`Standardized projections onto A (x) and B (y); ${points.length} items.`}
      legend={legend}
      table={{
        columns: ["item_id", "domain", "label", "proj_A", "proj_B"],
        rows: rows.map((r) => [r.item_id, r.domain, r.label, r.proj_A, r.proj_B]),
      }}
    >
      {(w) => <Scatter width={w} points={points} xLabel="proj_A (emotion direction)" yLabel="proj_B (outcome direction)" ariaLabel="Scatter of test-split projections onto directions A and B, coloured by label and shaped by domain; see the table view for values." />}
    </ChartFrame>
  );
}

function DiscoveryDetails({ discovery: d }: { discovery: Record<string, unknown> }) {
  const { palette } = useChartEnv();
  const test = o(d.test);
  const lex = o(d.lexical_baseline);
  const cr = o(d.cross_readout);
  const gates = Object.entries(o(d.gates));
  const pairs: [string, string][] = [
    ["emotion", "A"],
    ["game", "B"],
  ];
  const cats = pairs.map(([dom, dir]) => `${dom} (probe ${dir})`);
  const probeColor = seriesColor(palette, 0);
  const data = pairs.flatMap(([dom, dir], i) => {
    const t = o(test[dir]);
    return [
      { category: cats[i] as string, group: "direction probe (test)", value: numOrNull(t.auroc), lo: numOrNull(t.ci_low), hi: numOrNull(t.ci_high) },
      { category: cats[i] as string, group: "lexical baseline", value: numOrNull(lex[dom]) },
    ];
  });
  return (
    <>
      <section aria-labelledby="gates">
        <h2 id="gates">Gates</h2>
        {gates.length === 0 ? (
          <p>No gate results in this bundle.</p>
        ) : (
          <div className="table-wrap">
            <table className="data">
              <thead>
                <tr>
                  <th scope="col">gate</th>
                  <th scope="col">result</th>
                </tr>
              </thead>
              <tbody>
                {gates.map(([k, v]) => (
                  <tr key={k}>
                    <td>{k}</td>
                    <td>
                      <PassLabel passed={Boolean(v)} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
      <ChartFrame
        title="Direction probe vs lexical baseline (test AUROC)"
        subtitle="Probe bars carry 95% CIs; the lexical baseline is a bag-of-words classifier on the same items."
        legend={[
          { label: "direction probe (test)", color: probeColor, kind: "rect" },
          { label: "lexical baseline", color: palette.ink2, kind: "rect" },
        ]}
        table={{
          columns: ["domain", "series", "AUROC", "ci_low", "ci_high"],
          rows: data.map((r) => [r.category, r.group, r.value, "lo" in r ? r.lo ?? null : null, "hi" in r ? r.hi ?? null : null]),
        }}
        footer={
          <>
            Cross-readout AUROC: A on game = {fmtNum(cr.A_on_game)}, B on emotion = {fmtNum(cr.B_on_emotion)}. Test AUROC A ={" "}
            {fmtCi(test.A)}, B = {fmtCi(test.B)}.
          </>
        }
      >
        {(w) => (
          <BarChart
            width={Math.min(w, 640)}
            data={data}
            categories={cats}
            groups={[
              { label: "direction probe (test)", color: probeColor, kind: "rect" },
              { label: "lexical baseline", color: palette.ink2, kind: "rect" },
            ]}
            yLabel="AUROC"
            yDomain={[0, 1]}
            hLines={[{ value: 0.5, label: "chance" }]}
            ariaLabel="Grouped bars comparing the direction probe test AUROC with the lexical baseline per domain; see the table view."
          />
        )}
      </ChartFrame>
    </>
  );
}
