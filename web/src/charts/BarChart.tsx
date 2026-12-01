import { max as d3max, min as d3min } from "d3-array";
import { scaleBand, scaleLinear } from "d3-scale";
import { useState, type KeyboardEvent } from "react";
import { fmtNum } from "../lib/status";
import { TipRow, Tooltip, Watermark, YAxis, barPath, fmtTick, useChartEnv, type LegendItem } from "./common";
import type { RefLine } from "./LineCiChart";

export interface BarDatum {
  category: string;
  group: string;
  value: number | null;
  lo?: number | null;
  hi?: number | null;
  note?: string;
}

interface Props {
  data: BarDatum[];
  categories: string[];
  groups: LegendItem[];
  width: number;
  height?: number;
  yLabel?: string;
  xLabel?: string;
  yDomain?: [number, number];
  hLines?: RefLine[];
  ariaLabel: string;
  title?: string;
}

const M = { top: 22, right: 16, bottom: 48, left: 60 };

/** Grouped bars (<=24px, 4px rounded data-end, 2px gaps) with optional CI whiskers. */
export function BarChart({ data, categories, groups, width, height = 300, yLabel, xLabel, yDomain, hLines = [], ariaLabel, title }: Props) {
  const { palette } = useChartEnv();
  const iw = Math.max(120, width - M.left - M.right);
  const ih = height - M.top - M.bottom;
  const vals = data.flatMap((d) => [d.value, d.lo, d.hi]).filter((v): v is number => typeof v === "number" && Number.isFinite(v));
  const lo = yDomain?.[0] ?? Math.min(0, d3min(vals) ?? 0);
  const hi = yDomain?.[1] ?? Math.max(0, d3max(vals) ?? 1);
  const y = scaleLinear().domain([lo, hi === lo ? lo + 1 : hi]).range([ih, 0]).nice();
  const x0 = scaleBand<string>().domain(categories).range([0, iw]).paddingInner(0.25).paddingOuter(0.15);
  const groupNames = groups.map((g) => g.label);
  const bw = Math.min(24, (x0.bandwidth() - 2 * (groupNames.length - 1)) / Math.max(1, groupNames.length));
  const clusterW = bw * groupNames.length + 2 * (groupNames.length - 1);
  const colorOf = new Map(groups.map((g) => [g.label, g.color]));
  const bars = data.filter((d) => d.value !== null && categories.includes(d.category));
  const [active, setActive] = useState<number | null>(null);

  const xOf = (d: BarDatum) => {
    const gi = groupNames.indexOf(d.group);
    return (x0(d.category) ?? 0) + (x0.bandwidth() - clusterW) / 2 + gi * (bw + 2);
  };
  const onKey = (e: KeyboardEvent<SVGSVGElement>) => {
    if (e.key === "ArrowRight") setActive((a) => Math.min(bars.length - 1, (a ?? -1) + 1));
    else if (e.key === "ArrowLeft") setActive((a) => Math.max(0, (a ?? bars.length) - 1));
    else if (e.key === "Escape") setActive(null);
    else return;
    e.preventDefault();
  };
  const ad = active === null ? undefined : bars[active];
  const tip = ad
    ? {
        x: M.left + xOf(ad) + bw,
        y: M.top + y(ad.value as number),
        content: (
          <>
            <div className="tip-head">{ad.category}</div>
            <TipRow
              color={colorOf.get(ad.group)}
              kind="rect"
              value={`${fmtNum(ad.value)}${ad.lo != null && ad.hi != null ? ` [${fmtNum(ad.lo)}, ${fmtNum(ad.hi)}]` : ""}`}
              label={ad.group}
            />
            {ad.note && <div className="tip-note">{ad.note}</div>}
          </>
        ),
      }
    : null;

  return (
    <div className="plot" style={{ position: "relative" }}>
      <svg width={width} height={height} role="img" aria-label={ariaLabel} tabIndex={0} onKeyDown={onKey} onBlur={() => setActive(null)} className="focusable-plot">
        {title && (
          <text x={M.left} y={14} className="panel-title" fill={palette.ink}>
            {title}
          </text>
        )}
        <g transform={`translate(${M.left},${M.top})`}>
          <YAxis ticks={y.ticks(5).map((v) => ({ value: v, label: fmtTick(v) }))} y={y} width={iw} label={yLabel} height={ih} />
          <line x1={0} x2={iw} y1={y(0)} y2={y(0)} stroke={palette.axis} />
          {categories.map((c) => (
            <text key={c} x={(x0(c) ?? 0) + x0.bandwidth() / 2} y={ih + 16} textAnchor="middle" className="tick" fill={palette.ink2}>
              {c}
            </text>
          ))}
          {xLabel && (
            <text x={iw / 2} y={ih + 38} textAnchor="middle" className="axis-label" fill={palette.ink2}>
              {xLabel}
            </text>
          )}
          {bars.map((d, i) => {
            const bx = xOf(d);
            const c = colorOf.get(d.group) ?? palette.ink2;
            return (
              <g key={`${d.category}-${d.group}`} onPointerEnter={() => setActive(i)} onPointerLeave={() => setActive(null)}>
                <rect x={bx - 2} y={0} width={bw + 4} height={ih} fill="transparent" />
                <path d={barPath(bx, bw, y(0), y(d.value as number))} fill={c} opacity={active === null || active === i ? 1 : 0.55} />
                {d.lo != null && d.hi != null && (
                  <g stroke={palette.ink} strokeWidth={1.25}>
                    <line x1={bx + bw / 2} x2={bx + bw / 2} y1={y(d.lo)} y2={y(d.hi)} />
                    <line x1={bx + bw / 2 - 4} x2={bx + bw / 2 + 4} y1={y(d.lo)} y2={y(d.lo)} />
                    <line x1={bx + bw / 2 - 4} x2={bx + bw / 2 + 4} y1={y(d.hi)} y2={y(d.hi)} />
                  </g>
                )}
              </g>
            );
          })}
          {hLines.map((h, i) => (
            <g key={i}>
              <line x1={0} x2={iw} y1={y(h.value)} y2={y(h.value)} stroke={palette.ink2} strokeDasharray="3 4" />
              <text x={iw - 4} y={y(h.value) - 5} textAnchor="end" className="ref-label" fill={palette.ink2}>
                {h.label}
              </text>
            </g>
          ))}
        </g>
        <Watermark width={width} height={height} />
      </svg>
      <Tooltip tip={tip} width={width} />
    </div>
  );
}
