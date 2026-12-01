import { BarChart } from "../charts/BarChart";
import { ChartFrame, useChartEnv, type LegendItem } from "../charts/common";
import { Notice } from "../components/ui";
import type { Bundle } from "../lib/bundle";
import { M5_NOT_RUN } from "../lib/status";
import { seriesColor } from "../theme";

export function Choices({ bundle }: { bundle: Bundle }) {
  const { palette } = useChartEnv();
  const rows = bundle.choices;
  if (rows === null) {
    return (
      <Notice title="Not run">
        {M5_NOT_RUN}. No choice-rate table exists in this bundle, so no rates are shown.
      </Notice>
    );
  }
  const conditions = [...new Set(rows.map((r) => r.condition))];
  const choices = [...new Set(rows.map((r) => r.choice))].sort();
  if (choices.length > 8) return <Notice tone="warn">Too many choice categories to chart ({choices.length}); see Downloads for the table.</Notice>;
  const groups: LegendItem[] = choices.map((c, i) => ({ label: c, color: seriesColor(palette, i), kind: "rect" }));
  return (
    <ChartFrame
      title="Choice rates by condition"
      subtitle="Rate of each choice with 95% CI."
      legend={groups}
      table={{
        columns: ["condition", "choice", "rate", "ci_low", "ci_high", "n"],
        rows: rows.map((r) => [r.condition, r.choice, r.rate, r.ci_low, r.ci_high, r.n]),
      }}
    >
      {(w) => (
        <BarChart
          width={w}
          data={rows.map((r) => ({ category: r.condition, group: r.choice, value: r.rate, lo: r.ci_low, hi: r.ci_high, note: `n = ${r.n ?? "n/a"}` }))}
          categories={conditions}
          groups={groups}
          yLabel="rate"
          yDomain={[0, 1]}
          xLabel="condition"
          ariaLabel="Grouped bars of choice rates by condition with confidence intervals; see the table view."
        />
      )}
    </ChartFrame>
  );
}
