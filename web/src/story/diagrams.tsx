// Hand-drawn explanatory diagrams for the story. Only ToyProjection contains made-up data,
// and it is labelled "Illustration, not real data" wherever it appears.

import { useId, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { useChartEnv } from "../charts/common";
import { thousands } from "../lib/story";

// ---- Step 1: text becomes numbers ------------------------------------------------------------

export function PipelineDiagram({ numLayers, hiddenSize, layer }: { numLayers: number | null; hiddenSize: number | null; layer: number | null }) {
  const { palette } = useChartEnv();
  const L = numLayers ?? 28;
  const bars = useMemo(() => {
    // deterministic pseudo-random bar heights (decorative)
    let x = 7;
    return Array.from({ length: 34 }, () => {
      x = (x * 9301 + 49297) % 233280;
      return 0.15 + (x / 233280) * 0.85;
    });
  }, []);
  const words = ["…left early.", "In one short", "sentence,", "describe what", "happens", "next.", "⟨end of prompt⟩"];
  const stackX = 250;
  const sel = layer !== null && layer < L ? layer : null;
  const rowH = 4;
  const stackTop = 20;
  return (
    <svg viewBox="0 0 640 196" className="diagram" role="img" aria-label={`Diagram: words of the input pass through ${L} layers; at each layer the model holds a list of ${hiddenSize ? thousands(hiddenSize) : "about two thousand"} numbers for the final position, called the activation.`}>
      <text x={0} y={12} className="dg-label" fill={palette.ink2}>
        input text (tokens)
      </text>
      {words.map((w, i) => {
        const last = i === words.length - 1;
        return (
          <g key={w + i} transform={`translate(0 ${24 + i * 24})`}>
            <rect width={150} height={20} rx={4} fill={last ? palette.ink : palette.surface} stroke={palette.axis} />
            <text x={10} y={14} className="dg-mono" fill={last ? palette.surface : palette.ink}>
              {w}
            </text>
          </g>
        );
      })}
      <path d={`M158 ${24 + 6 * 24 + 10} C 200 ${24 + 6 * 24 + 10}, 200 100, ${stackX - 8} 100`} fill="none" stroke={palette.ink2} strokeWidth={1.5} markerEnd="url(#dg-arrow)" />
      <defs>
        <marker id="dg-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" fill={palette.ink2} />
        </marker>
      </defs>
      <text x={stackX} y={12} className="dg-label" fill={palette.ink2}>
        {L} layers
      </text>
      {Array.from({ length: L }, (_, i) => {
        const y = stackTop + (L - 1 - i) * (rowH + 1.6);
        const on = i === sel;
        return <rect key={i} x={stackX} y={y} width={110} height={rowH} rx={1} fill={on ? palette.ink : palette.grid} />;
      })}
      {sel !== null && (
        <>
          <text x={stackX + 118} y={stackTop + (L - 1 - sel) * (rowH + 1.6) + 5} className="dg-label" fill={palette.ink}>
            layer {sel}
          </text>
          <path d={`M${stackX + 168} ${stackTop + (L - 1 - sel) * (rowH + 1.6) + 2} H 420`} stroke={palette.ink2} strokeWidth={1.5} markerEnd="url(#dg-arrow)" />
        </>
      )}
      <text x={428} y={12} className="dg-label" fill={palette.ink2}>
        the activation
      </text>
      <g transform="translate(428 30)">
        <rect x={-6} y={-6} width={210} height={112} rx={6} fill={palette.surface} stroke={palette.axis} />
        {bars.map((h, i) => (
          <rect key={i} x={i * 5.8} y={50 - h * 46} width={3.6} height={h * 46} fill={palette.ink2} rx={1} />
        ))}
        <line x1={0} x2={196} y1={50} y2={50} stroke={palette.axis} />
        <text x={0} y={72} className="dg-mono" fill={palette.ink}>
          [0.12, −1.30, 0.07, …]
        </text>
        <text x={0} y={92} className="dg-note" fill={palette.ink2}>
          {hiddenSize ? `${thousands(hiddenSize)} numbers per word` : "one long list of numbers"}
        </text>
      </g>
    </svg>
  );
}

// ---- Step 2: a direction is a learned contrast (toy, interactive) ---------------------------

interface P {
  x: number;
  y: number;
}

function toyPoints(): { pos: P[]; neg: P[] } {
  let s = 12345;
  const rnd = () => {
    s = (s * 1103515245 + 12345) % 2147483648;
    return s / 2147483648;
  };
  const gauss = () => {
    const u = Math.max(1e-6, rnd());
    const v = rnd();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
  const cloud = (cx: number, cy: number) => Array.from({ length: 14 }, () => ({ x: cx + gauss() * 0.55, y: cy + gauss() * 0.45 }));
  return { pos: cloud(-1.1, -0.55), neg: cloud(1.0, 0.75) };
}

const mean = (ps: P[]): P => ({ x: ps.reduce((a, p) => a + p.x, 0) / ps.length, y: ps.reduce((a, p) => a + p.y, 0) / ps.length });

export function ToyProjection() {
  const { palette } = useChartEnv();
  const { pos, neg } = useMemo(toyPoints, []);
  const mPos = mean(pos);
  const mNeg = mean(neg);
  const dir = { x: mNeg.x - mPos.x, y: mNeg.y - mPos.y };
  const len2 = dir.x * dir.x + dir.y * dir.y;
  const [probe, setProbe] = useState<P>({ x: 0.2, y: -0.9 });
  const [dragging, setDragging] = useState(false);
  const svgRef = useRef<SVGSVGElement>(null);
  const id = useId();
  const W = 420;
  const H = 300;
  const sx = (x: number) => W / 2 + x * 80;
  const sy = (y: number) => H / 2 - y * 80;
  const inv = (px: number, py: number): P => ({ x: (px - W / 2) / 80, y: (H / 2 - py) / 80 });
  const clampP = (p: P): P => ({ x: Math.max(-2.5, Math.min(2.5, p.x)), y: Math.max(-1.75, Math.min(1.75, p.y)) });
  const proj = ((probe.x - mPos.x) * dir.x + (probe.y - mPos.y) * dir.y) / len2; // 0 = good avg, 1 = bad avg
  const foot = { x: mPos.x + proj * dir.x, y: mPos.y + proj * dir.y };

  const toSvg = (e: PointerEvent<SVGSVGElement>): P | null => {
    const el = svgRef.current;
    if (!el) return null;
    const r = el.getBoundingClientRect();
    return inv(((e.clientX - r.left) / r.width) * W, ((e.clientY - r.top) / r.height) * H);
  };
  const onKey = (e: KeyboardEvent<SVGGElement>) => {
    const step = e.shiftKey ? 0.5 : 0.1;
    const d: Record<string, P> = { ArrowLeft: { x: -step, y: 0 }, ArrowRight: { x: step, y: 0 }, ArrowUp: { x: 0, y: step }, ArrowDown: { x: 0, y: -step } };
    const m = d[e.key];
    if (!m) return;
    e.preventDefault();
    setProbe((p) => clampP({ x: p.x + m.x, y: p.y + m.y }));
  };
  const projText = `${proj.toFixed(2)}`;
  const reading =
    proj < 0.35 ? "close to the 'good' average" : proj > 0.65 ? "close to the 'bad' average" : "about halfway between the two averages";
  const ext = 0.35;
  const a0 = { x: mPos.x - dir.x * ext, y: mPos.y - dir.y * ext };
  const a1 = { x: mNeg.x + dir.x * ext, y: mNeg.y + dir.y * ext };

  return (
    <figure className="toy">
      <div className="illustration-tag">Illustration, not real data</div>
      <svg
        ref={svgRef}
        viewBox={`0 0 ${W} ${H}`}
        className="diagram toy-svg"
        role="group"
        aria-labelledby={`${id}-cap`}
        onPointerMove={(e) => {
          if (!dragging) return;
          const p = toSvg(e);
          if (p) setProbe(clampP(p));
        }}
        onPointerUp={() => setDragging(false)}
        onPointerLeave={() => setDragging(false)}
        onPointerDown={(e) => {
          const p = toSvg(e);
          if (p) {
            setProbe(clampP(p));
            setDragging(true);
          }
        }}
      >
        <defs>
          <marker id={`${id}-ah`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto">
            <path d="M0 0L10 5L0 10z" fill={palette.ink} />
          </marker>
        </defs>
        <rect x={0} y={0} width={W} height={H} fill="transparent" />
        <line x1={sx(a0.x)} y1={sy(a0.y)} x2={sx(a1.x)} y2={sy(a1.y)} stroke={palette.axis} strokeWidth={1} strokeDasharray="2 4" />
        {pos.map((p, i) => (
          <circle key={`p${i}`} cx={sx(p.x)} cy={sy(p.y)} r={5} fill={palette.neutral} stroke={palette.surface} strokeWidth={1.5} />
        ))}
        {neg.map((p, i) => (
          <rect key={`n${i}`} x={sx(p.x) - 4.5} y={sy(p.y) - 4.5} width={9} height={9} fill={palette.setback} stroke={palette.surface} strokeWidth={1.5} />
        ))}
        <line x1={sx(mPos.x)} y1={sy(mPos.y)} x2={sx(mNeg.x)} y2={sy(mNeg.y)} stroke={palette.ink} strokeWidth={2.5} markerEnd={`url(#${id}-ah)`} />
        <circle cx={sx(mPos.x)} cy={sy(mPos.y)} r={6} fill={palette.surface} stroke={palette.ink} strokeWidth={2} />
        <circle cx={sx(mNeg.x)} cy={sy(mNeg.y)} r={6} fill={palette.surface} stroke={palette.ink} strokeWidth={2} />
        <text x={sx(mPos.x) - 10} y={sy(mPos.y) + 26} textAnchor="middle" className="dg-label dg-halo" fill={palette.ink}>
          good average
        </text>
        <text x={sx(mNeg.x) + 8} y={sy(mNeg.y) - 16} textAnchor="middle" className="dg-label dg-halo" fill={palette.ink}>
          bad average
        </text>
        <line x1={sx(probe.x)} y1={sy(probe.y)} x2={sx(foot.x)} y2={sy(foot.y)} stroke={palette.ink2} strokeDasharray="4 3" strokeWidth={1.5} />
        <circle cx={sx(foot.x)} cy={sy(foot.y)} r={3.5} fill={palette.ink} />
        <g
          tabIndex={0}
          role="slider"
          aria-label="Example point. Use arrow keys to move it"
          aria-valuemin={-1}
          aria-valuemax={2}
          aria-valuenow={Number(proj.toFixed(2))}
          aria-valuetext={`projection ${projText}, ${reading}`}
          onKeyDown={onKey}
          className="toy-probe"
          style={{ cursor: dragging ? "grabbing" : "grab" }}
        >
          <circle cx={sx(probe.x)} cy={sy(probe.y)} r={16} fill="transparent" />
          <circle cx={sx(probe.x)} cy={sy(probe.y)} r={8} fill={palette.surface} stroke={palette.ink} strokeWidth={2.5} />
          <circle cx={sx(probe.x)} cy={sy(probe.y)} r={2.5} fill={palette.ink} />
        </g>
      </svg>
      <div className="toy-readout" aria-live="polite">
        <span className="toy-num">projection = {projText}</span> <span className="muted">({reading}; 0 = good average, 1 = bad average)</span>
      </div>
      <ul className="legend toy-legend" aria-label="Legend">
        <li>
          <svg width="14" height="14" aria-hidden="true">
            <circle cx="7" cy="7" r="5" fill={palette.neutral} />
          </svg>
          positive examples
        </li>
        <li>
          <svg width="14" height="14" aria-hidden="true">
            <rect x="2.5" y="2.5" width="9" height="9" fill={palette.setback} />
          </svg>
          negative examples
        </li>
        <li>
          <svg width="22" height="14" aria-hidden="true">
            <line x1="1" x2="21" y1="7" y2="7" stroke={palette.ink} strokeWidth="2.5" />
          </svg>
          the direction
        </li>
        <li>
          <svg width="16" height="16" aria-hidden="true">
            <circle cx="8" cy="8" r="6" fill="none" stroke={palette.ink} strokeWidth="2" />
          </svg>
          drag me (or focus and use arrow keys)
        </li>
      </ul>
      <figcaption id={`${id}-cap`} className="fig-caption">
        Real activations have 2,048 dimensions, not 2, but the idea is the same: average the “bad” examples, subtract the average of the “good”
        ones. Drag the open circle: its <em>projection</em> is how far along the arrow it sits.
      </figcaption>
    </figure>
  );
}

// ---- Experiment 1: the angle between A and B --------------------------------------------------

export function AngleDiagram({ angle }: { angle: number }) {
  const { palette } = useChartEnv();
  const ox = 70;
  const oy = 200;
  const R = 160;
  const rad = (d: number) => (d * Math.PI) / 180;
  const pt = (d: number, r = R) => ({ x: ox + r * Math.cos(rad(d)), y: oy - r * Math.sin(rad(d)) });
  const b = pt(angle);
  const arcR = 46;
  const arc = (d0: number, d1: number, r: number) => {
    const p0 = pt(d0, r);
    const p1 = pt(d1, r);
    return `M${p0.x} ${p0.y} A ${r} ${r} 0 0 0 ${p1.x} ${p1.y}`;
  };
  const lab = pt(angle / 2, arcR + 18);
  return (
    <svg viewBox="0 -30 440 280" className="diagram angle-svg" role="img" aria-label={`Two arrows at about ${Math.round(angle)} degrees apart: direction A (emotion) along the horizontal, direction B (game) almost vertical. 0 degrees would mean identical, 90 degrees unrelated.`}>
      <defs>
        <marker id="ang-a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto">
          <path d="M0 0L10 5L0 10z" fill={palette.dirA} />
        </marker>
        <marker id="ang-b" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto">
          <path d="M0 0L10 5L0 10z" fill={palette.dirB} />
        </marker>
      </defs>
      <path d={arc(0, 90, R + 14)} fill="none" stroke={palette.grid} strokeWidth={10} />
      {[0, 90].map((d) => {
        const p0 = pt(d, R + 6);
        const p1 = pt(d, R + 22);
        const t = pt(d, R + 34);
        return (
          <g key={d}>
            <line x1={p0.x} y1={p0.y} x2={p1.x} y2={p1.y} stroke={palette.ink2} strokeWidth={1.5} />
            <text x={t.x + (d === 0 ? 4 : 0)} y={t.y + (d === 0 ? 4 : -2)} textAnchor={d === 0 ? "start" : "middle"} className="dg-note" fill={palette.ink2}>
              {d}° {d === 0 ? "identical" : "unrelated"}
            </text>
          </g>
        );
      })}
      <path d={arc(0, angle, arcR)} fill="none" stroke={palette.ink} strokeWidth={1.5} />
      <text x={lab.x} y={lab.y + 4} textAnchor="middle" className="dg-big" fill={palette.ink}>
        {Math.round(angle)}°
      </text>
      <line x1={ox} y1={oy} x2={pt(0).x} y2={pt(0).y} stroke={palette.dirA} strokeWidth={3.5} markerEnd="url(#ang-a)" />
      <line x1={ox} y1={oy} x2={b.x} y2={b.y} stroke={palette.dirB} strokeWidth={3.5} markerEnd="url(#ang-b)" />
      <text x={pt(0).x - 4} y={oy + 22} textAnchor="end" className="dg-label" fill={palette.ink}>
        A: sad vs happy stories
      </text>
      <text x={b.x + 12} y={b.y + 26} className="dg-label" fill={palette.ink}>
        B: game setback
      </text>
      <text x={b.x + 12} y={b.y + 42} className="dg-label" fill={palette.ink}>
        vs success
      </text>
      <circle cx={ox} cy={oy} r={3.5} fill={palette.ink} />
    </svg>
  );
}

// ---- Experiment 2: stored state vs re-reading -------------------------------------------------

export function StoredVsReread() {
  const lines = (setback: boolean) => (
    <ol className="mini-log" aria-hidden="true">
      <li>moved south</li>
      <li>picked up a token</li>
      {setback && <li className="mini-log-hot">a token dropped out</li>}
      {setback && <li className="mini-log-hot">picked it up again</li>}
      <li>picked up a token</li>
      <li className="mini-log-goal">goal reached</li>
    </ol>
  );
  return (
    <div className="schematic" role="group" aria-label="Two possible explanations for the lingering signal">
      <div className="schematic-panel">
        <div className="schematic-title">A. Stored state</div>
        <div className="schematic-body">
          <div className="schematic-chip chip-warm">“that went badly”</div>
          <div className="schematic-arrow" aria-hidden="true">
            carried forward →
          </div>
          <div className="schematic-chip">later steps</div>
        </div>
        <p>The model keeps something from the setback and carries it into later steps.</p>
      </div>
      <div className="schematic-panel">
        <div className="schematic-title">B. Re-reading the history</div>
        <div className="schematic-body schematic-body-log">{lines(true)}</div>
        <p>Every measurement re-reads the whole log, and the setback log has extra lines. The signal could be re-noticing them.</p>
      </div>
    </div>
  );
}

// ---- Experiment 3: the eraser -----------------------------------------------------------------

export function EraserDiagram({ layers, readout, numLayers, needle }: { layers: number[]; readout: number | null; numLayers: number | null; needle: string | null }) {
  const L = numLayers ?? 28;
  const lo = layers.length ? Math.min(...layers) : null;
  const hi = layers.length ? Math.max(...layers) : null;
  const layerList = layers.length > 1 ? `${layers.slice(0, -1).join(", ")} and ${layers[layers.length - 1]}` : layers.join("");
  return (
    <div className="eraser" role="group" aria-label={`Diagram: the setback words in the log are edited at layers ${lo ?? "?"} to ${hi ?? "?"} only, and the signal is then measured at layer ${readout ?? "?"}. A sham edit of equal strength in an unrelated direction is the placebo.`}>
      <div className="eraser-log" aria-hidden="true">
        <span className="log-chip">…picked up a token.</span>
        <span className="log-chip log-chip-erased">
          {needle ?? "the setback sentence"}
          <span className="eraser-mark">eraser</span>
        </span>
        <span className="log-chip">…picked it up again. …goal reached.</span>
      </div>
      <div className="layer-strip" aria-hidden="true" style={{ gridTemplateColumns: `repeat(${L}, 1fr)` }}>
        {Array.from({ length: L }, (_, i) => {
          const edit = layers.includes(i);
          const read = i === readout;
          return <span key={i} className={`layer-cell${edit ? " layer-edit" : ""}${read ? " layer-read" : ""}`} title={`layer ${i}`} />;
        })}
      </div>
      <div className="layer-legend">
        <span>
          <span className="swatch swatch-edit" aria-hidden="true" /> edit applied here{layers.length ? ` (layers ${layerList})` : ""}, on the setback words only
        </span>
        <span>
          <span className="swatch swatch-read" aria-hidden="true" /> signal measured here{readout !== null ? ` (layer ${readout})` : ""}
        </span>
        <span>
          <span className="swatch swatch-sham" aria-hidden="true" /> placebo (sham): same strength, unrelated direction
        </span>
      </div>
    </div>
  );
}
