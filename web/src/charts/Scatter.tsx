import { extent } from "d3-array";
import { scaleLinear } from "d3-scale";
import { useState, type PointerEvent } from "react";
import { fmtNum } from "../lib/status";
import { TipRow, Tooltip, Watermark, XAxis, YAxis, fmtTick, useChartEnv } from "./common";

export interface ScatterPoint {
  id: string;
  x: number;
  y: number;
  color: string;
  shape: "dot" | "square";
  group: string;
}

interface Props {
  points: ScatterPoint[];
  width: number;
  height?: number;
  xLabel: string;
  yLabel: string;
  ariaLabel: string;
}

const M = { top: 16, right: 16, bottom: 48, left: 60 };

/** Scatter with nearest-point hover (no pinpoint targets). */
export function Scatter({ points, width, height = 360, xLabel, yLabel, ariaLabel }: Props) {
  const { palette } = useChartEnv();
  const iw = Math.max(120, width - M.left - M.right);
  const ih = height - M.top - M.bottom;
  const [x0 = -1, x1 = 1] = extent(points, (p) => p.x);
  const [y0 = -1, y1 = 1] = extent(points, (p) => p.y);
  const x = scaleLinear().domain([x0, x1]).range([0, iw]).nice();
  const y = scaleLinear().domain([y0, y1]).range([ih, 0]).nice();
  const [active, setActive] = useState<ScatterPoint | null>(null);

  const onMove = (e: PointerEvent<SVGRectElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - r.left;
    const py = e.clientY - r.top;
    let best: ScatterPoint | null = null;
    let bd = 24 * 24;
    for (const p of points) {
      const d = (x(p.x) - px) ** 2 + (y(p.y) - py) ** 2;
      if (d < bd) {
        bd = d;
        best = p;
      }
    }
    setActive(best);
  };
  const tip = active
    ? {
        x: M.left + x(active.x),
        y: M.top + y(active.y),
        content: (
          <>
            <div className="tip-head">{active.id}</div>
            <TipRow color={active.color} kind={active.shape} value={`${fmtNum(active.x)}, ${fmtNum(active.y)}`} label={active.group} />
          </>
        ),
      }
    : null;
  const r = points.length > 400 ? 3 : 4;

  return (
    <div className="plot" style={{ position: "relative" }}>
      <svg width={width} height={height} role="img" aria-label={ariaLabel}>
        <g transform={`translate(${M.left},${M.top})`}>
          <YAxis ticks={y.ticks(6).map((v) => ({ value: v, label: fmtTick(v) }))} y={y} width={iw} label={yLabel} height={ih} />
          <XAxis ticks={x.ticks(Math.max(3, Math.floor(iw / 70))).map((v) => ({ value: v, label: fmtTick(v) }))} x={x} y={ih} label={xLabel} width={iw} />
          {x0 < 0 && x1 > 0 && <line x1={x(0)} x2={x(0)} y1={0} y2={ih} stroke={palette.axis} />}
          {points.map((p, i) =>
            p.shape === "square" ? (
              <rect key={`${p.id}-${i}`} x={x(p.x) - r} y={y(p.y) - r} width={2 * r} height={2 * r} fill={p.color} fillOpacity={0.75} stroke={palette.surface} strokeWidth={1} />
            ) : (
              <circle key={`${p.id}-${i}`} cx={x(p.x)} cy={y(p.y)} r={r} fill={p.color} fillOpacity={0.75} stroke={palette.surface} strokeWidth={1} />
            ),
          )}
          {active && <circle cx={x(active.x)} cy={y(active.y)} r={r + 4} fill="none" stroke={palette.ink} strokeWidth={2} />}
          <rect width={iw} height={ih} fill="transparent" onPointerMove={onMove} onPointerLeave={() => setActive(null)} />
        </g>
        <Watermark width={width} height={height} />
      </svg>
      <Tooltip tip={tip} width={width} />
    </div>
  );
}
