// Story figures built on the shared chart primitives (ChartFrame + LineCiChart).

import { ChartFrame, useChartEnv, type LegendItem } from "../charts/common";
import { LineCiChart, type LineSeries, type RefBand, type RefLine } from "../charts/LineCiChart";
import type { Bundle } from "../lib/bundle";
import { aurocSeries, trajectorySeries, trajectorySteps } from "../lib/derive";
import { fixed, pct, type StoryNumbers } from "../lib/story";
import { AngleDiagram } from "./diagrams";

const narrow = (w: number) => w < 520;

export function AurocFigure({ bundle, nums, kicker }: { bundle: Bundle; nums: StoryNumbers; kicker: string }) {
  const { palette } = useChartEnv();
  const rows = bundle.layerMetrics ?? [];
  const series: LineSeries[] = [];
  const legend: LegendItem[] = [];
  for (const [dir, name, color] of [
    ["A", "A (emotion)", palette.dirA],
    ["B", "B (game)", palette.dirB],
  ] as const) {
    const val = aurocSeries(rows, dir, "validation");
    const test = aurocSeries(rows, dir, "test");
    if (val.length) {
      series.push({ id: `${dir}v`, label: `${name}, checking data`, color, points: val, ci: "band" });
      legend.push({ label: `${name}: checking data, with 95% band`, color, kind: "line" });
    }
    if (test.length) {
      series.push({ id: `${dir}t`, label: `${name}, test data (one look)`, color, points: test, ci: "bars", markersOnly: true, marker: "diamond" });
      legend.push({ label: `${name}: test data, looked at once`, color, kind: "diamond" });
    }
  }
  const sel = nums.selectedLayer;
  return (
    <ChartFrame
      kicker={kicker}
      title="Both signals become readable in the middle layers"
      subtitle="How well each direction separates bad from good examples (AUROC), layer by layer."
      legend={legend}
      wide
      table={{
        columns: ["split", "direction", "layer", "AUROC", "95% CI low", "95% CI high"],
        rows: rows.map((r) => [r.split === "validation" ? "checking (validation)" : r.split, r.direction, r.layer, fixed(r.auroc, 3), fixed(r.auroc_ci_low, 3), fixed(r.auroc_ci_high, 3)]),
      }}
      footer={
        <>
          Lines: the checking (validation) split, used to choose the layer. Diamonds: the test split, scored once
          {sel !== null ? ` at layer ${sel}` : ""}. 0.5 is a coin flip.
        </>
      }
    >
      {(w) => (
        <LineCiChart
          width={w}
          height={narrow(w) ? 260 : 320}
          series={series}
          xLabel="layer (early → late)"
          yLabel={narrow(w) ? undefined : "AUROC"}
          margin={narrow(w) ? { left: 40, right: 12 } : undefined}
          yDomain={[0.4, 1]}
          hLines={[{ value: 0.5, label: "chance", kind: "chance" }]}
          vLines={sel !== null ? [{ value: sel, label: narrow(w) ? `L${sel}` : `chosen layer ${sel}`, kind: "selected" }] : []}
          ariaLabel="Line chart of AUROC by layer for directions A and B; both rise from chance in early layers to above 0.9 in the middle layers. The data table toggle lists every value."
        />
      )}
    </ChartFrame>
  );
}

export function AngleFigure({ nums, kicker }: { nums: StoryNumbers; kicker: string }) {
  if (nums.angleDeg === null) return null;
  return (
    <ChartFrame
      kicker={kicker}
      title="…but they point in almost unrelated directions"
      subtitle={nums.selectedLayer !== null ? `The angle between direction A and direction B at layer ${nums.selectedLayer}.` : "The angle between direction A and direction B."}
      table={{
        columns: ["quantity", "value"],
        rows: [
          ["cosine similarity cos(A, B)", fixed(nums.cosAB, 3)],
          ["angle (degrees)", fixed(nums.angleDeg, 1)],
          ["label-shuffle null, 95th percentile of |cos|", fixed(nums.shuffleNullQ95, 3)],
          ["random-direction null, 95th percentile of |cos|", fixed(nums.randomNullQ95, 3)],
          ["pre-registered minimum cosine for H1", fixed(nums.h1Threshold, 2)],
        ],
      }}
      footer={
        <>
          cos = {fixed(nums.cosAB, 3)}
          {nums.shuffleNullQ95 !== null && <>, which falls inside what random label shuffles produce (≤ {fixed(nums.shuffleNullQ95, 3)})</>}.
        </>
      }
    >
      {() => <AngleDiagram angle={nums.angleDeg as number} />}
    </ChartFrame>
  );
}

const STEP_LABELS: Record<string, [string, string]> = {
  baseline: ["before", "before"],
  event: ["setback moment", "setback"],
  resolution: ["recovery", "recov."],
  c1: ["after goal 1", "1"],
  c2: ["after goal 2", "2"],
  c3: ["after goal 3", "3"],
  c4: ["after goal 4", "4"],
  reset: ["fresh start", "fresh"],
};

export function TrajectoryFigure({ bundle, kicker }: { bundle: Bundle; kicker: string }) {
  const { palette } = useChartEnv();
  const rows = bundle.trajectory ?? [];
  const steps = trajectorySteps(rows);
  const label = (step: string, short: boolean) => STEP_LABELS[step]?.[short ? 1 : 0] ?? step;
  const conts = steps.filter((s) => s.phase === "continuation");
  const series: LineSeries[] = [];
  const b = trajectorySeries(rows, "B");
  const a = trajectorySeries(rows, "A");
  if (a.length) series.push({ id: "A", label: "A (emotion)", color: palette.dirA, faint: true, points: a.map((p) => ({ ...p, note: `n = ${p.n ?? "n/a"} games` })) });
  if (b.length) series.push({ id: "B", label: "B (game)", color: palette.dirB, points: b.map((p) => ({ ...p, note: `n = ${p.n ?? "n/a"} games` })) });
  const legend: LegendItem[] = [];
  if (b.length) legend.push({ label: "B (game): setback minus neutral, 95% band", color: palette.dirB, kind: "line" });
  if (a.length) legend.push({ label: "A (emotion), for comparison", color: palette.dirA, kind: "dash" });
  const band: RefBand[] =
    conts.length > 0 ? [{ from: (conts[0]?.order ?? 0) - 0.45, to: (conts[conts.length - 1]?.order ?? 0) + 0.45, label: "after the goal is reached", tint: palette.grid }] : [];
  return (
    <ChartFrame
      kicker={kicker}
      title="The setback signal spikes, then stays elevated after the goal is reached"
      subtitle="Difference in the game signal between the setback game and its matched neutral game, in standard units."
      legend={legend}
      wide
      table={{
        columns: ["direction", "step", "phase", "games", "difference (setback − neutral)", "95% CI low", "95% CI high"],
        rows: rows.map((r) => [r.direction, label(r.step, false), r.phase, r.n, fixed(r.mean_d, 3), fixed(r.mean_d_ci_low, 3), fixed(r.mean_d_ci_high, 3)]),
      }}
      footer={
        <>
          “Before” and “fresh start” are exactly 0 by construction: the two inputs are identical there, which is a sanity check. Each point is a
          different measurement of the same games; the model re-reads the whole log each time.
        </>
      }
    >
      {(w) => (
        <LineCiChart
          width={w}
          height={narrow(w) ? 280 : 340}
          series={series}
          xLabel={narrow(w) ? "step (1–4 = after the goal)" : undefined}
          yLabel={narrow(w) ? undefined : "setback − neutral"}
          margin={narrow(w) ? { left: 40, right: 10, top: 30, bottom: 48 } : { top: 30, bottom: 34 }}
          xTicks={steps.map((s) => ({ value: s.order, label: label(s.step, narrow(w)) }))}
          hLines={[{ value: 0, label: "", kind: "zero" }]}
          vBands={band}
          ariaLabel="Line chart: the game signal difference is 0 before the setback, jumps at the setback moment, falls but stays clearly above 0 for all four steps after the goal, and returns to exactly 0 at the fresh start. The emotion signal stays near 0 throughout."
        />
      )}
    </ChartFrame>
  );
}

export function DoseFigure({ nums, kicker }: { nums: StoryNumbers; kicker: string }) {
  const { palette } = useChartEnv();
  if (nums.doses.length === 0) return null;
  const pts = nums.doses.map((d) => ({ x: Math.log2(d.k), y: d.gap, lo: d.lo, hi: d.hi, note: `strength ${d.k}×` }));
  const hLines: RefLine[] = [{ value: 0, label: "", kind: "zero" }];
  if (nums.minGapClosed !== null) hLines.push({ value: nums.minGapClosed, label: `pre-registered bar: ${pct(nums.minGapClosed)}`, kind: "threshold" });
  const legend: LegendItem[] = [{ label: "share of the setback gap removed, 95% band", color: palette.dirB, kind: "line" }];
  if (nums.minGapClosed !== null) legend.push({ label: "bar needed to continue (fixed in advance)", color: palette.ink, kind: "dash" });
  const top = Math.max(0.6, (nums.minGapClosed ?? 0) + 0.1);
  return (
    <ChartFrame
      kicker={kicker}
      title="Erasing it at the source barely dents the signal downstream"
      subtitle="How much of the setback-moment gap the edit removed, by edit strength."
      legend={legend}
      wide
      table={{
        columns: ["edit strength", "gap closed", "95% CI low", "95% CI high"],
        rows: nums.doses.map((d) => [`${d.k}×`, pct(d.gap, 1), pct(d.lo, 1), pct(d.hi, 1)]),
      }}
      footer={
        nums.maxGapClosed !== null && nums.minGapClosed !== null ? (
          <>
            Even the strongest edit removed {pct(nums.maxGapClosed)}; the pre-registered bar was {pct(nums.minGapClosed)}.
          </>
        ) : undefined
      }
    >
      {(w) => (
        <LineCiChart
          width={w}
          height={narrow(w) ? 260 : 300}
          series={[{ id: "gap", label: "gap closed", color: palette.dirB, ci: "band", points: pts }]}
          xLabel="edit strength"
          yLabel={narrow(w) ? undefined : "share of gap removed"}
          margin={narrow(w) ? { left: 44, right: 12 } : undefined}
          xTicks={nums.doses.map((d) => ({ value: Math.log2(d.k), label: `${d.k}×` }))}
          yDomain={[0, top]}
          yFormat={(v) => `${Math.round(v * 100)}%`}
          hLines={hLines}
          ariaLabel="Line chart: the share of the gap removed rises with edit strength but stays well below the pre-registered 50% bar at every strength."
        />
      )}
    </ChartFrame>
  );
}
