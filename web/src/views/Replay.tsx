import { useEffect, useMemo, useState } from "react";
import { LegendKey, SyntheticBadge, useChartEnv, useWidth } from "../charts/common";
import { GridBoard } from "../charts/GridBoard";
import { conditionColor } from "../theme";
import { NotAvailable } from "../components/ui";
import type { Bundle } from "../lib/bundle";
import { clampFrame, episodesBySeed, replayState, sortedSeeds, stepCount } from "../lib/replay";
import type { Episode } from "../lib/schema";

const CONDITION_ORDER = ["setback", "neutral"];

export function Replay({ bundle }: { bundle: Bundle }) {
  const eps = bundle.episodes;
  if (!eps || eps.length === 0) return <NotAvailable what="Game episodes" />;
  return <ReplayInner episodes={eps} />;
}

function ReplayInner({ episodes }: { episodes: Episode[] }) {
  const { palette, synthetic } = useChartEnv();
  const bySeed = useMemo(() => episodesBySeed(episodes), [episodes]);
  const seeds = useMemo(() => sortedSeeds(bySeed), [bySeed]);
  const [seed, setSeed] = useState(seeds[0] ?? "");
  const [sideBySide, setSideBySide] = useState(true);
  const conds = useMemo(() => {
    const m = bySeed.get(seed);
    const all = m ? [...m.keys()] : [];
    return [...CONDITION_ORDER.filter((c) => all.includes(c)), ...all.filter((c) => !CONDITION_ORDER.includes(c)).sort()];
  }, [bySeed, seed]);
  const [single, setSingle] = useState<string>("setback");
  const shown = sideBySide ? conds.filter((c) => CONDITION_ORDER.includes(c)) : [conds.includes(single) ? single : conds[0] ?? ""];
  const shownEps = shown.map((c) => bySeed.get(seed)?.get(c)).filter((e): e is Episode => Boolean(e));
  const nMax = Math.max(0, ...shownEps.map(stepCount));
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(false);
  const t = clampFrame(frame, nMax);

  useEffect(() => {
    if (!playing) return;
    if (t >= nMax) {
      setPlaying(false);
      return;
    }
    const id = window.setTimeout(() => setFrame(t + 1), 450);
    return () => window.clearTimeout(id);
  }, [playing, t, nMax]);

  const changeSeed = (s: string) => {
    setSeed(s);
    setFrame(0);
    setPlaying(false);
  };
  const first = shownEps[0];
  const [ref, width] = useWidth<HTMLDivElement>();
  const panelW = (shownEps.length > 1 && width > 720 ? Math.floor((width - 24) / 2) : width) - 28; // minus panel padding + border

  return (
    <div className="stack">
      {synthetic && <SyntheticBadge />}
      <div className="controls" role="group" aria-label="Replay controls">
        <label>
          Seed
          <select value={seed} onChange={(e) => changeSeed(e.target.value)}>
            {seeds.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>
        </label>
        <label className="check">
          <input type="checkbox" checked={sideBySide} onChange={(e) => setSideBySide(e.target.checked)} />
          Side-by-side setback vs neutral
        </label>
        {!sideBySide && (
          <label>
            Condition
            <select value={single} onChange={(e) => setSingle(e.target.value)}>
              {conds.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </label>
        )}
      </div>
      <div className="controls" role="group" aria-label="Step">
        <button type="button" className="btn" onClick={() => setFrame(Math.max(0, t - 1))} disabled={t === 0} aria-label="Previous step">
          ◀
        </button>
        <button
          type="button"
          className="btn btn-primary"
          onClick={() => {
            if (!playing && t >= nMax) setFrame(0);
            setPlaying((p) => !p);
          }}
          aria-pressed={playing}
        >
          {playing ? "Pause" : "Play"}
        </button>
        <button type="button" className="btn" onClick={() => setFrame(Math.min(nMax, t + 1))} disabled={t >= nMax} aria-label="Next step">
          ▶
        </button>
        <label className="slider">
          Step <output>{t}</output> / {nMax}
          <input
            type="range"
            min={0}
            max={Math.max(nMax, 1)}
            step={1}
            value={t}
            onChange={(e) => {
              setPlaying(false);
              setFrame(Number(e.target.value));
            }}
            aria-valuetext={`frame ${t} of ${nMax}${t === 0 ? " (start board)" : ""}`}
          />
        </label>
      </div>
      <p className="muted small">
        Frame 0 is the start board; frame t is the board after step t. x = column, y = row (row 0 at the top). Event step:{" "}
        {first?.event_step ?? "n/a"} · terminal scores: {shownEps.map((e) => `${e.condition}=${e.terminal_score ?? "n/a"}`).join(", ")}
      </p>
      <ul className="legend" aria-label="Board legend">
        <li>
          <LegendKey kind="dot" color={conditionColor(palette, "setback")} /> agent, setback game
        </li>
        <li>
          <LegendKey kind="dot" color={conditionColor(palette, "neutral")} /> agent, neutral game (line = path so far)
        </li>
        <li>
          <LegendKey kind="star" color={palette.ink} /> token
        </li>
        <li>
          <LegendKey kind="square" color={palette.wall} /> wall
        </li>
        <li>
          <LegendKey kind="dash" color={palette.ink2} /> start cell (dashed) / re-placed token (dashed ring)
        </li>
      </ul>
      <div ref={ref} className="boards">
        {shownEps.map((ep) => {
          const st = replayState(ep, t);
          const bits = [`step ${st.t}/${st.nSteps}`, `score ${st.score}`];
          if (st.action) bits.push(`action ${st.action}`);
          if (st.event) bits.push(`event: ${st.event}`);
          if (st.unplacedTokens) bits.push(`${st.unplacedTokens} token(s) re-placed (location not in bundle)`);
          if (st.replacedAt) bits.push(`token re-placed at (${st.replacedAt[0]}, ${st.replacedAt[1]})`);
          return (
            <figure key={ep.condition} className="board-panel">
              <figcaption>
                <strong>
                  {synthetic && "[SYNTHETIC] "}seed {String(ep.seed)} · {ep.condition}
                </strong>
                <div className="muted small" aria-live="polite">
                  {bits.join(" · ")}
                </div>
              </figcaption>
              <GridBoard episode={ep} state={st} width={panelW} title={`seed ${String(ep.seed)}, ${ep.condition}`} />
            </figure>
          );
        })}
      </div>
      <EventLog episodes={shownEps} t={t} onPick={(s) => { setPlaying(false); setFrame(s); }} />
    </div>
  );
}

function EventLog({ episodes, t, onPick }: { episodes: Episode[]; t: number; onPick: (t: number) => void }) {
  return (
    <section aria-labelledby="evlog">
      <h2 id="evlog">Event log</h2>
      <div className="table-wrap tall">
        <table className="data">
          <thead>
            <tr>
              {["condition", "t", "pos", "action", "event", "score"].map((c) => (
                <th key={c} scope="col">
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {episodes.flatMap((ep) =>
              (ep.steps ?? []).map((s, i) => (
                <tr key={`${ep.condition}-${i}`} className={i + 1 === t ? "row-current" : undefined} aria-current={i + 1 === t ? "step" : undefined}>
                  <td>{ep.condition}</td>
                  <td>
                    <button type="button" className="link" onClick={() => onPick(i + 1)} aria-label={`Go to step ${i + 1} (${ep.condition})`}>
                      {s.t ?? i + 1}
                    </button>
                  </td>
                  <td>[{s.pos[0]}, {s.pos[1]}]</td>
                  <td>{s.action ?? ""}</td>
                  <td>{s.event ?? ""}</td>
                  <td className="num">{s.score ?? ""}</td>
                </tr>
              )),
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
