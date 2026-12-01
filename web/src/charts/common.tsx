import { createContext, useContext, useEffect, useId, useRef, useState, type ReactNode } from "react";
import { PALETTES, type Palette } from "../theme";

export const SYNTHETIC_LABEL = "SYNTHETIC — not a measurement";

export interface ChartEnv {
  palette: Palette;
  synthetic: boolean;
}

export const ChartContext = createContext<ChartEnv>({ palette: PALETTES.light, synthetic: false });
export const useChartEnv = () => useContext(ChartContext);

/** Width of an element, tracked with ResizeObserver. */
export function useWidth<T extends HTMLElement>(fallback = 640): [React.RefObject<T | null>, number] {
  const ref = useRef<T>(null);
  const [w, setW] = useState(fallback);
  useEffect(() => {
    const el = ref.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver((entries) => {
      const cw = entries[0]?.contentRect.width;
      if (cw) setW((prev) => (Math.abs(cw - prev) > 1 ? Math.floor(cw) : prev));
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, w];
}

export type LegendKind = "line" | "rect" | "dot" | "square" | "diamond" | "band" | "dash" | "star";
export interface LegendItem {
  label: string;
  color: string;
  kind: LegendKind;
}

export function LegendKey({ kind, color }: { kind: LegendKind; color: string }) {
  const s = 14;
  return (
    <svg width={s + 6} height={s} aria-hidden="true" className="legend-key">
      {kind === "line" && <line x1={1} x2={s + 5} y1={s / 2} y2={s / 2} stroke={color} strokeWidth={2} strokeLinecap="round" />}
      {kind === "dash" && (
        <line x1={1} x2={s + 5} y1={s / 2} y2={s / 2} stroke={color} strokeWidth={1.5} strokeDasharray="4 3" />
      )}
      {kind === "rect" && <rect x={3} y={1} width={s} height={s - 2} rx={3} fill={color} />}
      {kind === "band" && <rect x={1} y={2} width={s + 4} height={s - 4} fill={color} opacity={0.18} />}
      {kind === "dot" && <circle cx={(s + 6) / 2} cy={s / 2} r={4.5} fill={color} />}
      {kind === "square" && <rect x={(s + 6) / 2 - 4.5} y={s / 2 - 4.5} width={9} height={9} fill={color} />}
      {kind === "star" && (
        <polygon
          points="10,0 12.4,4.6 17.6,5.2 13.8,8.8 14.7,14 10,11.5 5.3,14 6.2,8.8 2.4,5.2 7.6,4.6"
          fill={color}
        />
      )}
      {kind === "diamond" && (
        <path d={`M${(s + 6) / 2} ${s / 2 - 6}l6 6l-6 6l-6 -6z`} fill={color} />
      )}
    </svg>
  );
}

export function Legend({ items }: { items: LegendItem[] }) {
  if (items.length === 0) return null;
  return (
    <ul className="legend" aria-label="Legend">
      {items.map((it) => (
        <li key={it.label}>
          <LegendKey kind={it.kind} color={it.color} />
          <span>{it.label}</span>
        </li>
      ))}
    </ul>
  );
}

export interface TableSpec {
  columns: string[];
  rows: (string | number | null)[][];
  caption?: string;
}

export function DataTable({ spec }: { spec: TableSpec }) {
  return (
    <div className="table-wrap">
      <table className="data">
        {spec.caption && <caption>{spec.caption}</caption>}
        <thead>
          <tr>
            {spec.columns.map((c) => (
              <th key={c} scope="col">
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {spec.rows.map((r, i) => (
            <tr key={i}>
              {r.map((v, j) => (
                <td key={j} className={typeof v === "number" ? "num" : undefined}>
                  {v === null ? "n/a" : String(v)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function SyntheticBadge() {
  return (
    <span className="synthetic-badge" role="note">
      {SYNTHETIC_LABEL}
    </span>
  );
}

/** Large diagonal watermark drawn inside every chart SVG of a synthetic bundle. */
export function Watermark({ width, height }: { width: number; height: number }) {
  const { synthetic, palette } = useChartEnv();
  if (!synthetic) return null;
  const size = Math.max(11, Math.min(34, width / 21));
  return (
    <text
      x={width / 2}
      y={height / 2}
      textAnchor="middle"
      dominantBaseline="middle"
      transform={`rotate(-18 ${width / 2} ${height / 2})`}
      fill={palette.synthetic}
      opacity={0.28}
      fontSize={size}
      fontWeight={700}
      pointerEvents="none"
      aria-hidden="true"
    >
      {SYNTHETIC_LABEL}
    </text>
  );
}

interface FrameProps {
  title: string;
  /** small label above the title, e.g. "Figure 2" */
  kicker?: string;
  /** wide figures break out of the prose column */
  wide?: boolean;
  className?: string;
  subtitle?: ReactNode;
  legend?: LegendItem[];
  table: TableSpec;
  children: (width: number) => ReactNode;
  footer?: ReactNode;
}

/** Chart card: title, synthetic label, legend, chart/table toggle (table = accessible twin). */
export function ChartFrame({ title, kicker, wide, className, subtitle, legend = [], table, children, footer }: FrameProps) {
  const { synthetic } = useChartEnv();
  const [showTable, setShowTable] = useState(false);
  const [ref, width] = useWidth<HTMLDivElement>();
  const id = useId();
  return (
    <figure className={`chart${wide ? " chart-wide" : ""}${className ? ` ${className}` : ""}`} aria-labelledby={`${id}-t`}>
      <div className="chart-head">
        <div>
          {kicker && <div className="chart-kicker">{kicker}</div>}
          <h3 id={`${id}-t`} className="chart-title">
            {synthetic && <span className="synthetic-prefix">[SYNTHETIC] </span>}
            {title}
          </h3>
          {subtitle && <p className="chart-sub">{subtitle}</p>}
        </div>
        <button
          type="button"
          className="btn btn-ghost"
          aria-pressed={showTable}
          onClick={() => setShowTable((v) => !v)}
        >
          {showTable ? "Show chart" : "Data table"}
        </button>
      </div>
      {synthetic && <SyntheticBadge />}
      {!showTable && <Legend items={legend} />}
      <div ref={ref} className="chart-body">
        {showTable ? <DataTable spec={table} /> : children(width)}
      </div>
      {footer && <figcaption className="chart-foot">{footer}</figcaption>}
    </figure>
  );
}

export interface TipState {
  x: number;
  y: number;
  content: ReactNode;
}

/** Positioned tooltip (React text nodes only: labels are untrusted data). */
export function Tooltip({ tip, width }: { tip: TipState | null; width: number }) {
  if (!tip) return null;
  const left = Math.min(Math.max(tip.x + 14, 4), Math.max(4, width - 230));
  return (
    <div className="tooltip" style={{ left, top: Math.max(0, tip.y - 10) }} role="status" aria-live="polite">
      {tip.content}
    </div>
  );
}

export function TipRow({ color, value, label, kind = "line" }: { color?: string; value: string; label: string; kind?: LegendKind }) {
  return (
    <div className="tip-row">
      {color && <LegendKey kind={kind} color={color} />}
      <strong>{value}</strong>
      <span>{label}</span>
    </div>
  );
}

// ---- axes ----------------------------------------------------------------------------------

export interface Tick {
  value: number;
  label: string;
}

export function XAxis({ ticks, x, y, label, width }: { ticks: Tick[]; x: (v: number) => number; y: number; label?: string; width: number }) {
  const { palette } = useChartEnv();
  return (
    <g aria-hidden="true">
      <line x1={0} x2={width} y1={y} y2={y} stroke={palette.axis} />
      {ticks.map((t) => (
        <text key={`${t.value}`} x={x(t.value)} y={y + 16} textAnchor="middle" className="tick" fill={palette.ink2}>
          {t.label}
        </text>
      ))}
      {label && (
        <text x={width / 2} y={y + 36} textAnchor="middle" className="axis-label" fill={palette.ink2}>
          {label}
        </text>
      )}
    </g>
  );
}

export function YAxis({ ticks, y, width, label, height }: { ticks: Tick[]; y: (v: number) => number; width: number; label?: string; height: number }) {
  const { palette } = useChartEnv();
  return (
    <g aria-hidden="true">
      {ticks.map((t) => (
        <g key={`${t.value}`}>
          <line x1={0} x2={width} y1={y(t.value)} y2={y(t.value)} stroke={palette.grid} />
          <text x={-8} y={y(t.value)} dy="0.32em" textAnchor="end" className="tick" fill={palette.ink2}>
            {t.label}
          </text>
        </g>
      ))}
      {label && (
        <text
          transform={`translate(${-44} ${height / 2}) rotate(-90)`}
          textAnchor="middle"
          className="axis-label"
          fill={palette.ink2}
        >
          {label}
        </text>
      )}
    </g>
  );
}

export function fmtTick(v: number): string {
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a >= 10000) return `${+(v / 1000).toFixed(1)}K`;
  if (a >= 1) return `${+v.toFixed(2)}`;
  return `${+v.toPrecision(2)}`;
}

/** Path for a vertical bar with a 4px rounded data-end, square at the baseline. */
export function barPath(x: number, w: number, yBase: number, yVal: number, r = 4): string {
  const h = Math.abs(yBase - yVal);
  const rr = Math.min(r, h, w / 2);
  if (yVal <= yBase) {
    // grows upward
    return `M${x},${yBase}V${yVal + rr}Q${x},${yVal} ${x + rr},${yVal}H${x + w - rr}Q${x + w},${yVal} ${x + w},${yVal + rr}V${yBase}Z`;
  }
  return `M${x},${yBase}V${yVal - rr}Q${x},${yVal} ${x + rr},${yVal}H${x + w - rr}Q${x + w},${yVal} ${x + w},${yVal - rr}V${yBase}Z`;
}
