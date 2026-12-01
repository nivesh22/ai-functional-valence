import type { ReplayState } from "../lib/replay";
import type { Episode } from "../lib/schema";
import { conditionColor } from "../theme";
import { Watermark, useChartEnv } from "./common";

interface Props {
  episode: Episode;
  state: ReplayState;
  width: number;
  title: string;
  /** hide row / column numbers (story embed) */
  compact?: boolean;
  /** highlight the cell where the setback (or matched neutral) moment happens */
  eventCell?: [number, number] | null;
}

/** Hand-written SVG board. x = column, y = row (row 0 at the top). */
export function GridBoard({ episode, state, width, title, compact = false, eventCell = null }: Props) {
  const { palette } = useChartEnv();
  const w = Math.max(1, Math.trunc(episode.width));
  const h = Math.max(1, Math.trunc(episode.height));
  const pad = compact ? 6 : 24;
  const cell = Math.max(18, Math.min(64, Math.floor((width - 2 * pad) / w)));
  const W = cell * w + 2 * pad;
  const H = cell * h + 2 * pad;
  const cx = (c: number) => pad + c * cell + cell / 2;
  const cy = (r: number) => pad + r * cell + cell / 2;
  const agent = conditionColor(palette, String(episode.condition));
  const token = palette.ink;
  const walls = episode.walls ?? [];
  const pathD = state.path.map((p, i) => `${i ? "L" : "M"}${cx(p[0])},${cy(p[1])}`).join("");
  const star = (x: number, y: number, R: number) => {
    const pts: string[] = [];
    for (let i = 0; i < 10; i++) {
      const rad = i % 2 === 0 ? R : R * 0.45;
      const a = -Math.PI / 2 + (i * Math.PI) / 5;
      pts.push(`${(x + rad * Math.cos(a)).toFixed(1)},${(y + rad * Math.sin(a)).toFixed(1)}`);
    }
    return pts.join(" ");
  };
  const tokensText = state.tokens.map((t) => `(${t[0]},${t[1]})`).join(" ");
  const label =
    `${title}. Frame ${state.t} of ${state.nSteps}. Agent at column ${state.pos[0]}, row ${state.pos[1]}. ` +
    `Score ${state.score}. ${state.tokens.length} token(s) on the board${tokensText ? `: ${tokensText}` : ""}.` +
    (state.event ? ` Event: ${state.event}.` : "");
  const evt = state.event === "setback" || state.event === "success";
  const evtColor = state.event === "setback" ? palette.setback : palette.ink;

  return (
    <svg width={W} height={H} role="img" aria-label={label} className="board">
      {Array.from({ length: h }, (_, r) =>
        Array.from({ length: w }, (_, c) => (
          <rect key={`${c}-${r}`} x={pad + c * cell} y={pad + r * cell} width={cell} height={cell} fill="none" stroke={palette.grid} />
        )),
      )}
      {!compact && Array.from({ length: w }, (_, c) => (
        <text key={`cx${c}`} x={cx(c)} y={pad - 8} textAnchor="middle" className="tick" fill={palette.ink2}>
          {c}
        </text>
      ))}
      {!compact && Array.from({ length: h }, (_, r) => (
        <text key={`ry${r}`} x={pad - 8} y={cy(r)} dy="0.32em" textAnchor="end" className="tick" fill={palette.ink2}>
          {r}
        </text>
      ))}
      {walls.map(([c, r]) => (
        <rect key={`w${c}-${r}`} x={pad + c * cell + 1} y={pad + r * cell + 1} width={cell - 2} height={cell - 2} rx={2} fill={palette.wall} />
      ))}
      <rect
        x={pad + episode.start[0] * cell + 3}
        y={pad + episode.start[1] * cell + 3}
        width={cell - 6}
        height={cell - 6}
        rx={3}
        fill="none"
        stroke={palette.ink2}
        strokeDasharray="3 3"
      />
      {eventCell && (
        <rect
          x={pad + eventCell[0] * cell + 1.5}
          y={pad + eventCell[1] * cell + 1.5}
          width={cell - 3}
          height={cell - 3}
          rx={3}
          fill={agent}
          fillOpacity={0.12}
          stroke={agent}
          strokeWidth={2}
        />
      )}
      <path d={pathD} fill="none" stroke={agent} strokeOpacity={0.4} strokeWidth={3} strokeLinejoin="round" strokeLinecap="round" />
      {state.tokens.map(([c, r], i) => (
        <polygon key={`t${i}-${c}-${r}`} points={star(cx(c), cy(r), cell * 0.3)} fill={token} stroke={palette.surface} strokeWidth={1} />
      ))}
      {state.replacedAt && (
        <circle cx={cx(state.replacedAt[0])} cy={cy(state.replacedAt[1])} r={cell * 0.44} fill="none" stroke={palette.ink} strokeWidth={1.5} strokeDasharray="4 3" />
      )}
      <circle cx={cx(state.pos[0])} cy={cy(state.pos[1])} r={cell * 0.3} fill={agent} stroke={palette.surface} strokeWidth={2} />
      {evt && (
        <g>
          <rect
            x={Math.min(W - 84, Math.max(2, cx(state.pos[0]) - 40))}
            y={Math.max(2, cy(state.pos[1]) - cell * 0.3 - 26)}
            width={80}
            height={20}
            rx={4}
            fill={palette.surface}
            stroke={evtColor}
            strokeWidth={1.5}
          />
          <text
            x={Math.min(W - 84, Math.max(2, cx(state.pos[0]) - 40)) + 40}
            y={Math.max(2, cy(state.pos[1]) - cell * 0.3 - 26) + 14}
            textAnchor="middle"
            className="board-event"
            fill={palette.ink}
          >
            {String(state.event).toUpperCase()}
          </text>
        </g>
      )}
      <Watermark width={W} height={H} />
    </svg>
  );
}
