import { scaleLinear } from "d3-scale";
import { useId, useState, type KeyboardEvent } from "react";
import { fmtNum } from "../lib/status";
import { TipRow, Tooltip, Watermark, useChartEnv } from "./common";

export interface HeatCell {
  row: string;
  col: string;
  value: number | null;
}

interface Props {
  rows: string[];
  cols: string[];
  cells: HeatCell[];
  width: number;
  /** symmetric diverging domain [-max, max] */
  max: number;
  rowLabel: string;
  colLabel: string;
  valueLabel: string;
  ariaLabel: string;
  title?: string;
  /** cap on cell height (px) */
  maxCell?: number;
  /** cap on cell width (px); defaults to maxCell */
  maxCellWidth?: number;
}

export function useDiverging(max: number) {
  const { palette } = useChartEnv();
  const m = max > 0 && Number.isFinite(max) ? max : 1;
  return scaleLinear<string>().domain([-m, 0, m]).range([palette.divNeg, palette.divMid, palette.divPos]).clamp(true);
}

const M = { top: 26, right: 12, bottom: 44, left: 56 };

/** Diverging heatmap with per-cell hover/focus tooltip and arrow-key navigation. */
export function Heatmap({ rows, cols, cells, width, max, rowLabel, colLabel, valueLabel, ariaLabel, title, maxCell = 40, maxCellWidth }: Props) {
  const { palette } = useChartEnv();
  const color = useDiverging(max);
  const iw = Math.max(80, width - M.left - M.right);
  const cw = Math.min(maxCellWidth ?? maxCell, iw / Math.max(1, cols.length));
  const ch = Math.min(maxCell, Math.max(12, cw));
  const ih = ch * rows.length;
  const height = ih + M.top + M.bottom;
  const svgW = Math.min(width, M.left + M.right + cw * cols.length);
  const byKey = new Map(cells.map((c) => [`${c.row}\u0000${c.col}`, c]));
  const [active, setActive] = useState<[number, number] | null>(null);
  const gap = cw > 8 ? 1 : 0.5;

  const onKey = (e: KeyboardEvent<SVGSVGElement>) => {
    const [r, c] = active ?? [0, 0];
    const mv: Record<string, [number, number]> = {
      ArrowUp: [Math.max(0, r - 1), c],
      ArrowDown: [Math.min(rows.length - 1, r + 1), c],
      ArrowLeft: [r, Math.max(0, c - 1)],
      ArrowRight: [r, Math.min(cols.length - 1, c + 1)],
    };
    if (e.key === "Escape") setActive(null);
    else if (mv[e.key]) setActive(active ? (mv[e.key] as [number, number]) : [0, 0]);
    else return;
    e.preventDefault();
  };
  const step = Math.max(1, Math.ceil(cols.length / Math.max(1, Math.floor((cw * cols.length) / 28))));
  const ac = active ? byKey.get(`${rows[active[0]]}\u0000${cols[active[1]]}`) : undefined;
  const tip =
    active && ac
      ? {
          x: M.left + (active[1] + 1) * cw,
          y: M.top + active[0] * ch,
          content: (
            <>
              <div className="tip-head">
                {rowLabel} {ac.row} · {colLabel} {ac.col}
              </div>
              <TipRow color={ac.value === null ? undefined : color(ac.value)} kind="rect" value={fmtNum(ac.value)} label={valueLabel} />
            </>
          ),
        }
      : null;

  return (
    <div className="plot" style={{ position: "relative" }}>
      <svg
        width={svgW}
        height={height}
        role="img"
        aria-label={ariaLabel}
        tabIndex={0}
        onKeyDown={onKey}
        onBlur={() => setActive(null)}
        className="focusable-plot"
      >
        {title && (
          <text x={M.left} y={14} className="panel-title" fill={palette.ink}>
            {title}
          </text>
        )}
        <g transform={`translate(${M.left},${M.top})`}>
          {rows.map((r, i) =>
            cols.map((c, j) => {
              const cell = byKey.get(`${r}\u0000${c}`);
              const v = cell?.value ?? null;
              const isActive = active?.[0] === i && active?.[1] === j;
              return (
                <rect
                  key={`${r}-${c}`}
                  x={j * cw + gap}
                  y={i * ch + gap}
                  width={Math.max(0.5, cw - 2 * gap)}
                  height={Math.max(0.5, ch - 2 * gap)}
                  rx={cw > 16 ? 2 : 0}
                  fill={v === null ? "transparent" : color(v)}
                  stroke={isActive ? palette.ink : v === null ? palette.grid : "none"}
                  strokeWidth={isActive ? 2 : 1}
                  onPointerEnter={() => setActive([i, j])}
                  onPointerLeave={() => setActive(null)}
                />
              );
            }),
          )}
          {rows.map((r, i) => (
            <text key={r} x={-6} y={i * ch + ch / 2} dy="0.32em" textAnchor="end" className="tick" fill={palette.ink2}>
              {ch >= 11 || i % 2 === 0 ? r : ""}
            </text>
          ))}
          {cols.map((c, j) =>
            j % step === 0 ? (
              <text key={c} x={j * cw + cw / 2} y={ih + 14} textAnchor="middle" className="tick" fill={palette.ink2}>
                {c}
              </text>
            ) : null,
          )}
          <text x={(cw * cols.length) / 2} y={ih + 34} textAnchor="middle" className="axis-label" fill={palette.ink2}>
            {colLabel}
          </text>
          <text transform={`translate(-40 ${ih / 2}) rotate(-90)`} textAnchor="middle" className="axis-label" fill={palette.ink2}>
            {rowLabel}
          </text>
        </g>
        <Watermark width={svgW} height={height} />
      </svg>
      <Tooltip tip={tip} width={width} />
    </div>
  );
}

/** Horizontal diverging scale legend. */
export function DivergingLegend({ max, label }: { max: number; label: string }) {
  const { palette } = useChartEnv();
  const color = useDiverging(max);
  const w = 200;
  const stops = [-1, -0.5, 0, 0.5, 1];
  const id = `div${useId().replace(/[^A-Za-z0-9_-]/g, "")}`;
  return (
    <div className="scale-legend">
      <span>{label}</span>
      <svg width={w + 20} height={34} aria-hidden="true">
        <defs>
          <linearGradient id={id}>
            {stops.map((s) => (
              <stop key={s} offset={`${((s + 1) / 2) * 100}%`} stopColor={color(s * max)} />
            ))}
          </linearGradient>
        </defs>
        <rect x={10} y={2} width={w} height={10} rx={2} fill={`url(#${id})`} />
        {[-1, 0, 1].map((s) => (
          <text key={s} x={10 + ((s + 1) / 2) * w} y={28} textAnchor="middle" className="tick" fill={palette.ink2}>
            {fmtNum(s * max, 2)}
          </text>
        ))}
      </svg>
    </div>
  );
}
