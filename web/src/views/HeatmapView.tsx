import { ChartFrame } from "../charts/common";
import { DivergingLegend, Heatmap } from "../charts/Heatmap";
import { NotAvailable } from "../components/ui";
import type { Bundle } from "../lib/bundle";
import { heatmapPanels } from "../lib/derive";
import { fmtNum } from "../lib/status";

export function HeatmapView({ bundle }: { bundle: Bundle }) {
  const rows = bundle.heatmap;
  if (rows === null) {
    const notes = bundle.manifest.notes.filter((n) => /heatmap/i.test(n));
    return (
      <NotAvailable
        what="Activation heatmap"
        note={
          notes.length ? (
            <>
              Bundle note: {notes.join(" ")}
            </>
          ) : (
            "The bundle contains no activations/heatmap.csv and no note explaining why."
          )
        }
      />
    );
  }
  const { panels, maxAbs } = heatmapPanels(rows);
  return (
    <ChartFrame
      title="Activation difference heatmap (layer × phase)"
      subtitle={`Mean standardized setback − neutral difference; one panel per source · direction, shared symmetric scale ±${fmtNum(maxAbs)}.`}
      table={{
        columns: ["source", "direction", "layer", "phase", "mean_d"],
        rows: rows.map((r) => [r.source, r.direction, r.layer, r.phase, r.mean_d]),
      }}
      footer={<DivergingLegend max={maxAbs} label="mean d" />}
    >
      {(w) => {
        const n = panels.length;
        const per = n > 1 && w > 560 ? Math.max(220, Math.floor((w - 16 * (n - 1)) / Math.min(n, 3))) : w;
        return (
          <div className="multiples">
            {panels.map((p) => (
              <Heatmap
                key={`${p.source}-${p.direction}`}
                width={per}
                title={`${p.source} · ${p.direction}`}
                rows={p.matrix.rows}
                cols={p.matrix.cols}
                cells={p.matrix.cells}
                max={maxAbs}
                rowLabel="layer"
                colLabel="phase"
                valueLabel="mean d"
                maxCell={36}
                maxCellWidth={96}
                ariaLabel={`Heatmap for ${p.source}, direction ${p.direction}: mean difference by layer and phase; use arrow keys or the table view.`}
              />
            ))}
          </div>
        );
      }}
    </ChartFrame>
  );
}
