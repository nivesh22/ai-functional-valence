import { extent } from "d3-array";
import { scaleLinear } from "d3-scale";
import { area, line } from "d3-shape";
import { useState, type KeyboardEvent, type PointerEvent, type ReactNode } from "react";
import { fmtNum } from "../lib/status";
import { TipRow, Tooltip, Watermark, XAxis, YAxis, fmtTick, useChartEnv, type Tick } from "./common";

export interface CiPoint {
  x: number;
  y: number | null;
  lo?: number | null;
  hi?: number | null;
  /** extra tooltip text */
  note?: string;
}

export interface LineSeries {
  id: string;
  label: string;
  color: string;
  points: CiPoint[];
  /** draw the CI as a band (default) or as error bars */
  ci?: "band" | "bars" | "none";
  /** draw markers only (no connecting line), e.g. test-split points */
  markersOnly?: boolean;
  marker?: "dot" | "diamond";
  /** de-emphasised context series */
  faint?: boolean;
}

export interface RefLine {
  value: number;
  label: string;
  kind?: "chance" | "threshold" | "selected" | "zero";
}

export interface RefBand {
  from: number;
  to: number;
  label?: string;
  tint?: string;
}

interface Props {
  series: LineSeries[];
  width: number;
  height?: number;
  xLabel?: string;
  yLabel?: string;
  xTicks?: Tick[];
  xFormat?: (x: number) => string;
  yFormat?: (y: number) => string;
  margin?: Partial<typeof DEFAULT_M>;
  yDomain?: [number, number];
  hLines?: RefLine[];
  vLines?: RefLine[];
  hBands?: RefBand[];
  vBands?: RefBand[];
  ariaLabel: string;
  tooltipExtra?: (x: number) => ReactNode;
}

const DEFAULT_M = { top: 22, right: 20, bottom: 48, left: 60 };

/** Line chart with CI bands / error bars, reference lines, crosshair tooltip and keyboard. */
export function LineCiChart(props: Props) {
  const { palette } = useChartEnv();
  const { series, width, height = 320, xLabel, yLabel, hLines = [], vLines = [], hBands = [], vBands = [] } = props;
  const M = { ...DEFAULT_M, ...props.margin };
  const iw = Math.max(120, width - M.left - M.right);
  const ih = height - M.top - M.bottom;

  const xs = [...new Set(series.flatMap((s) => s.points.map((p) => p.x)))].sort((a, b) => a - b);
  const ysAll = series.flatMap((s) => s.points.flatMap((p) => [p.y, p.lo, p.hi]))
    .concat(hLines.map((h) => h.value))
    .filter((v): v is number => typeof v === "number" && Number.isFinite(v));
  const [y0, y1] = props.yDomain ?? (extent(ysAll) as [number, number]);
  const pad = props.yDomain ? 0 : ((y1 ?? 1) - (y0 ?? 0)) * 0.08 || 0.5;
  const y = scaleLinear().domain([(y0 ?? 0) - pad, (y1 ?? 1) + pad]).range([ih, 0]).nice();
  const [xMin, xMax] = [xs[0] ?? 0, xs[xs.length - 1] ?? 1];
  const xPad = xMin === xMax ? 1 : (xMax - xMin) * 0.04;
  const x = scaleLinear().domain([xMin - xPad, xMax + xPad]).range([0, iw]);
  const xTicks = props.xTicks ?? x.ticks(Math.min(10, Math.max(2, Math.floor(iw / 70)))).map((v) => ({ value: v, label: props.xFormat ? props.xFormat(v) : fmtTick(v) }));
  const yTicks = y.ticks(Math.max(3, Math.floor(ih / 50))).map((v) => ({ value: v, label: props.yFormat ? props.yFormat(v) : fmtTick(v) }));

  const [active, setActive] = useState<number | null>(null);
  const activeX = active === null ? null : xs[active] ?? null;

  const nearest = (px: number) => {
    let best = 0;
    let bd = Infinity;
    xs.forEach((v, i) => {
      const d = Math.abs(x(v) - px);
      if (d < bd) {
        bd = d;
        best = i;
      }
    });
    return best;
  };
  const onMove = (e: PointerEvent<SVGRectElement>) => {
    const r = (e.currentTarget as SVGRectElement).getBoundingClientRect();
    setActive(nearest(e.clientX - r.left));
  };
  const onKey = (e: KeyboardEvent<SVGSVGElement>) => {
    if (!xs.length) return;
    if (e.key === "ArrowRight") setActive((a) => Math.min(xs.length - 1, (a ?? -1) + 1));
    else if (e.key === "ArrowLeft") setActive((a) => Math.max(0, (a ?? xs.length) - 1));
    else if (e.key === "Escape") setActive(null);
    else return;
    e.preventDefault();
  };

  const fmtX = (v: number) => xTicks.find((t) => t.value === v)?.label ?? (props.xFormat ? props.xFormat(v) : fmtNum(v));

  const refStyle = (k: RefLine["kind"]) =>
    k === "zero"
      ? { stroke: palette.axis, dash: undefined, w: 1 }
      : k === "threshold"
        ? { stroke: palette.ink, dash: "6 4", w: 1.5 }
        : k === "selected"
          ? { stroke: palette.ink2, dash: "2 3", w: 1.5 }
          : { stroke: palette.ink2, dash: "3 4", w: 1 };

  const tip =
    activeX === null
      ? null
      : {
          x: M.left + x(activeX),
          y: M.top,
          content: (
            <>
              <div className="tip-head">{fmtX(activeX)}</div>
              {series.map((s) => {
                const p = s.points.find((q) => q.x === activeX);
                if (!p || p.y === null) return null;
                const ci = p.lo != null && p.hi != null ? ` [${fmtNum(p.lo)}, ${fmtNum(p.hi)}]` : "";
                return (
                  <div key={s.id}>
                    <TipRow color={s.color} kind={s.markersOnly ? (s.marker === "diamond" ? "diamond" : "dot") : "line"} value={`${fmtNum(p.y)}${ci}`} label={s.label} />
                    {p.note && <div className="tip-note">{p.note}</div>}
                  </div>
                );
              })}
              {props.tooltipExtra?.(activeX)}
            </>
          ),
        };

  return (
    <div className="plot" style={{ position: "relative" }}>
      <svg
        width={width}
        height={height}
        role="img"
        aria-label={props.ariaLabel}
        tabIndex={0}
        onKeyDown={onKey}
        onBlur={() => setActive(null)}
        className="focusable-plot"
      >
        <g transform={`translate(${M.left},${M.top})`}>
          {vBands.map((b, i) => (
            <rect
              key={`vb${i}`}
              x={Math.max(0, x(b.from))}
              width={Math.max(0, Math.min(iw, x(b.to)) - Math.max(0, x(b.from)))}
              y={0}
              height={ih}
              fill={b.tint ?? palette.grid}
              opacity={0.55}
            />
          ))}
          {vBands.map((b, i) =>
            b.label ? (
              <text key={`vbl${i}`} x={(Math.max(0, x(b.from)) + Math.min(iw, x(b.to))) / 2} y={-8} textAnchor="middle" className="ref-label" fill={palette.ink2}>
                {b.label}
              </text>
            ) : null,
          )}
          {hBands.map((b, i) => {
            const top = y(Math.max(b.from, b.to));
            const h = Math.max(1, Math.abs(y(b.from) - y(b.to)));
            return (
              <g key={`hb${i}`}>
                <rect x={0} width={iw} y={top} height={h} fill={b.tint ?? palette.ink2} opacity={0.14} />
                {b.label && h >= 6 && (
                  <text x={4} y={top - 4} className="ref-label" fill={palette.ink2}>
                    {b.label}
                  </text>
                )}
              </g>
            );
          })}
          <YAxis ticks={yTicks} y={y} width={iw} label={yLabel} height={ih} />
          <XAxis ticks={xTicks} x={x} y={ih} label={xLabel} width={iw} />
          {hLines.map((h, i) => {
            const st = refStyle(h.kind);
            return (
              <g key={`h${i}`}>
                <line x1={0} x2={iw} y1={y(h.value)} y2={y(h.value)} stroke={st.stroke} strokeDasharray={st.dash} strokeWidth={st.w} />
                {h.label && (
                  <text x={iw - 4} y={y(h.value) - 5} textAnchor="end" className="ref-label" fill={palette.ink2}>
                    {h.label}
                  </text>
                )}
              </g>
            );
          })}
          {vLines.map((v, i) => {
            const st = refStyle(v.kind ?? "selected");
            return (
              <g key={`v${i}`}>
                <line x1={x(v.value)} x2={x(v.value)} y1={0} y2={ih} stroke={st.stroke} strokeDasharray={st.dash} strokeWidth={st.w} />
                <text x={x(v.value) + 4} y={ih - 6} className="ref-label" fill={palette.ink2}>
                  {v.label}
                </text>
              </g>
            );
          })}
          {series.map((s) => {
            const pts = s.points.filter((p) => p.y !== null);
            const ciPts = pts.filter((p) => p.lo != null && p.hi != null);
            const mode = s.ci ?? "band";
            const bandPath =
              mode === "band" && ciPts.length > 1
                ? area<CiPoint>()
                    .x((p) => x(p.x))
                    .y0((p) => y(p.lo as number))
                    .y1((p) => y(p.hi as number))(ciPts)
                : null;
            const linePath = !s.markersOnly && pts.length > 1 ? line<CiPoint>().x((p) => x(p.x)).y((p) => y(p.y as number))(pts) : null;
            return (
              <g key={s.id} opacity={s.faint ? 0.55 : 1}>
                {bandPath && <path d={bandPath} fill={s.color} opacity={s.faint ? 0.1 : 0.16} />}
                {(mode === "bars" || (mode === "band" && ciPts.length === 1)) &&
                  ciPts.map((p) => (
                    <g key={`e${p.x}`} stroke={s.color} strokeWidth={1.5}>
                      <line x1={x(p.x)} x2={x(p.x)} y1={y(p.lo as number)} y2={y(p.hi as number)} />
                      <line x1={x(p.x) - 4} x2={x(p.x) + 4} y1={y(p.lo as number)} y2={y(p.lo as number)} />
                      <line x1={x(p.x) - 4} x2={x(p.x) + 4} y1={y(p.hi as number)} y2={y(p.hi as number)} />
                    </g>
                  ))}
                {linePath && <path d={linePath} fill="none" stroke={s.color} strokeWidth={s.faint ? 1.5 : 2.25} strokeDasharray={s.faint ? "5 4" : undefined} strokeLinejoin="round" strokeLinecap="round" />}
                {pts.map((p) =>
                  s.marker === "diamond" ? (
                    <path
                      key={`m${p.x}`}
                      d={`M${x(p.x)} ${y(p.y as number) - 7}l7 7l-7 7l-7 -7z`}
                      fill={s.color}
                      stroke={palette.surface}
                      strokeWidth={2}
                    />
                  ) : (
                    <circle key={`m${p.x}`} cx={x(p.x)} cy={y(p.y as number)} r={activeX === p.x ? 5.5 : 4} fill={s.color} stroke={palette.surface} strokeWidth={2} />
                  ),
                )}
              </g>
            );
          })}
          {activeX !== null && <line x1={x(activeX)} x2={x(activeX)} y1={0} y2={ih} stroke={palette.ink2} strokeWidth={1} pointerEvents="none" />}
          <rect
            width={iw}
            height={ih}
            fill="transparent"
            onPointerMove={onMove}
            onPointerLeave={() => setActive(null)}
          />
        </g>
        <Watermark width={width} height={height} />
      </svg>
      <Tooltip tip={tip} width={width} />
    </div>
  );
}
