import { useEffect, useMemo, useState } from "react";
import { useChartEnv, useWidth } from "../charts/common";
import { GridBoard } from "../charts/GridBoard";
import { clampFrame, episodesBySeed, replayState, sortedSeeds, stepCount } from "../lib/replay";
import type { Episode } from "../lib/schema";

const prefersReducedMotion = () => typeof window !== "undefined" && typeof window.matchMedia === "function" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/** Side-by-side setback vs neutral replay of the same seed (story embed). */
export function GameReplay({ episodes, needle }: { episodes: Episode[]; needle: string | null }) {
  const { palette } = useChartEnv();
  const bySeed = useMemo(() => episodesBySeed(episodes), [episodes]);
  const seeds = useMemo(() => sortedSeeds(bySeed).filter((s) => bySeed.get(s)?.has("setback") && bySeed.get(s)?.has("neutral")), [bySeed]);
  const [seed, setSeed] = useState(seeds[0] ?? "");
  const pair = bySeed.get(seed);
  const setback = pair?.get("setback");
  const neutral = pair?.get("neutral");
  const nMax = Math.max(0, stepCount(setback ?? ({} as Episode)), stepCount(neutral ?? ({} as Episode)));
  const eventStep = typeof setback?.event_step === "number" ? setback.event_step : null;
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(false);
  const t = clampFrame(frame, nMax);
  const [ref, width] = useWidth<HTMLDivElement>(640);

  useEffect(() => {
    if (!playing) return;
    if (t >= nMax) {
      setPlaying(false);
      return;
    }
    const id = window.setTimeout(() => setFrame(t + 1), prefersReducedMotion() ? 900 : 650);
    return () => window.clearTimeout(id);
  }, [playing, t, nMax]);

  if (!setback || !neutral) return <p className="muted">Game episodes are not available in this bundle.</p>;

  const shuffle = () => {
    if (seeds.length < 2) return;
    let next = seed;
    while (next === seed) next = seeds[Math.floor(Math.random() * seeds.length)] ?? seed;
    setSeed(next);
    setFrame(0);
    setPlaying(false);
  };
  const gap = 16;
  const panelW = Math.min(320, Math.floor((width - gap) / 2));
  const atEvent = eventStep !== null && t === eventStep;
  const eventPos = (ep: Episode): [number, number] | null => {
    if (eventStep === null || !ep.steps) return null;
    const st = ep.steps[eventStep - 1];
    return st ? [st.pos[0], st.pos[1]] : null;
  };

  const panel = (ep: Episode, cond: "setback" | "neutral") => {
    const st = replayState(ep, t);
    const color = cond === "setback" ? palette.setback : palette.neutral;
    let line: string;
    if (t === 0) line = "Start.";
    else if (st.event === "setback") line = "Setback: a token drops out of the bag and goes back on the board.";
    else if (atEvent) line = "Same moment: nothing happens.";
    else if (st.event === "success") line = "Collected a token.";
    else line = "Moved.";
    const done = t === stepCount(ep) && t > 0;
    return (
      <figure className={`replay-panel replay-${cond}`} style={{ borderTopColor: color }}>
        <figcaption>
          <span className="replay-cond">
            <span className="replay-dot" style={{ background: color }} aria-hidden="true" />
            {cond === "setback" ? "Setback game" : "Neutral game"}
          </span>
          <span className="replay-score">score {st.score}{done ? " · goal reached" : ""}</span>
        </figcaption>
        <GridBoard episode={ep} state={st} width={panelW} title={`${cond} game, seed ${String(ep.seed)}`} compact eventCell={atEvent ? eventPos(ep) : null} />
        <p className="replay-line" aria-live="polite">
          {line}
        </p>
      </figure>
    );
  };

  return (
    <div className="replay" ref={ref}>
      <div className="replay-boards">
        {panel(setback, "setback")}
        {panel(neutral, "neutral")}
      </div>
      <div className="replay-controls" role="group" aria-label="Replay controls">
        <button
          type="button"
          className="btn btn-primary"
          onClick={() => {
            if (!playing && t >= nMax) setFrame(0);
            setPlaying((p) => !p);
          }}
          aria-pressed={playing}
        >
          {playing ? "Pause" : t >= nMax ? "Replay" : "Play"}
        </button>
        <div className="replay-slider">
          <label htmlFor="replay-step" className="sr-only">
            Step
          </label>
          <input
            id="replay-step"
            type="range"
            min={0}
            max={Math.max(nMax, 1)}
            value={t}
            onChange={(e) => {
              setPlaying(false);
              setFrame(Number(e.target.value));
            }}
            aria-valuetext={`step ${t} of ${nMax}${eventStep !== null && t === eventStep ? ", the setback moment" : ""}`}
          />
          {eventStep !== null && nMax > 0 && (
            <span className="replay-event-tick" style={{ left: `calc(${(eventStep / nMax) * 100}% + ${8 - (eventStep / nMax) * 16}px)`, background: palette.setback }} aria-hidden="true" />
          )}
        </div>
        <output className="replay-step">
          step {t}/{nMax}
        </output>
        {eventStep !== null && (
          <button
            type="button"
            className="btn"
            onClick={() => {
              setPlaying(false);
              setFrame(eventStep);
            }}
          >
            Jump to setback
          </button>
        )}
        <button type="button" className="btn" onClick={shuffle} disabled={seeds.length < 2}>
          New game
        </button>
      </div>
      <p className="replay-log">
        <span className="replay-log-label">What the model reads</span>
        {atEvent && needle ? (
          <>
            At this moment the setback log adds the sentence <q className="mono">{needle}</q> and a later line about collecting the token again. The neutral
            log has no such lines.
          </>
        ) : (
          <>
            Each step adds a short line to a plain-text log of the game (the move and what happened).
            {needle && (
              <>
                {" "}
                In the setback game the extra sentence is <q className="mono">{needle}</q>
              </>
            )}
          </>
        )}
      </p>
      <p className="replay-meta muted small">
        Game #{String(setback.seed)} · one of {seeds.length} recorded pairs · same board in both versions · final score{" "}
        {String(setback.terminal_score ?? "n/a")} vs {String(neutral.terminal_score ?? "n/a")}
      </p>
    </div>
  );
}
