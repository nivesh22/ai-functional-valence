import { useCallback, useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { authorName, site } from "../../content/site";
import { parseHash, sectionHref } from "../../lib/route";
import { PALETTES } from "../../theme";
import { ExtLink } from "../primitives";
import { cameraFor, COUNTER_AT, finalFrame, labelAnchor, metrics, toPx, type Box, type Cam } from "./layout";
import { GOAL_QUAD as GOAL_POLY, GRID_LINES, HOOK_END, HOOK_SUMMARY, state, type FigureDraw, type RunState, type S2, type TokenDraw } from "./timeline";

// The opening hook: a hand-built SVG animation driven by the pure timeline `state(t)` and
// requestAnimationFrame. Plays once per session; reduced motion and `#/?hook=<s>` render a
// single frame; Skip (button or Esc) jumps to the final frame; Replay plays it again.

const BG = "#0a0a0b";
const INK = PALETTES.dark.ink;
const WARM = PALETTES.dark.setback;
const COOL = PALETTES.dark.neutral;
const SESSION_KEY = "fv-hook-played";

type Mode = "play" | "done" | "still";

function reducedMotion(): boolean {
  return typeof window.matchMedia === "function" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

function playedThisSession(): boolean {
  try {
    return window.sessionStorage.getItem(SESSION_KEY) === "1";
  } catch {
    return false;
  }
}

function markPlayed() {
  try {
    window.sessionStorage.setItem(SESSION_KEY, "1");
  } catch {
    /* storage unavailable: the intro simply plays again next time */
  }
}

function initial(): { mode: Mode; t: number } {
  const route = parseHash(window.location.hash);
  const freeze = route.page === "story" ? route.hook : undefined;
  if (freeze !== undefined) return { mode: "still", t: freeze };
  if (reducedMotion()) return { mode: "still", t: HOOK_END };
  if (playedThisSession()) return { mode: "done", t: HOOK_END };
  return { mode: "play", t: 0 };
}

const raf = (cb: FrameRequestCallback): number =>
  typeof window.requestAnimationFrame === "function" ? window.requestAnimationFrame(cb) : window.setTimeout(() => cb(performance.now()), 16);
const caf = (id: number) => (typeof window.cancelAnimationFrame === "function" ? window.cancelAnimationFrame(id) : window.clearTimeout(id));

export function Hook({ date }: { date: string | null }) {
  const heroRef = useRef<HTMLElement>(null);
  const copyRef = useRef<HTMLDivElement>(null);
  const h1Ref = useRef<HTMLHeadingElement>(null);
  const [init] = useState(initial);
  const [mode, setMode] = useState<Mode>(init.mode);
  const [t, setT] = useState(init.t);
  const [box, setBox] = useState<Box>({ w: 1440, h: 900, copyTop: 470 });
  const visible = useRef(true);
  const elapsed = useRef(init.t);
  const wake = useRef<() => void>(() => {});

  // measure the hero and the copy block (the final composition sits above the copy)
  useLayoutEffect(() => {
    const hero = heroRef.current;
    const copy = copyRef.current;
    if (!hero || !copy) return;
    const measure = () => {
      const w = hero.clientWidth;
      const h = hero.clientHeight;
      if (w > 0 && h > 0) setBox({ w, h, copyTop: copy.offsetTop });
    };
    measure();
    if (typeof ResizeObserver !== "function") return;
    const ro = new ResizeObserver(measure);
    ro.observe(hero);
    ro.observe(copy);
    return () => ro.disconnect();
  }, []);

  // pause while the hero is off screen or the tab is hidden
  useEffect(() => {
    const hero = heroRef.current;
    const onVis = () => wake.current();
    document.addEventListener("visibilitychange", onVis);
    let io: IntersectionObserver | null = null;
    if (hero && typeof IntersectionObserver === "function") {
      io = new IntersectionObserver((entries) => {
        visible.current = entries.some((e) => e.isIntersecting);
        wake.current();
      });
      io.observe(hero);
    }
    return () => {
      document.removeEventListener("visibilitychange", onVis);
      io?.disconnect();
    };
  }, []);

  const finish = useCallback(() => {
    markPlayed();
    elapsed.current = HOOK_END;
    setT(HOOK_END);
    setMode("done");
  }, []);

  // the clock: rAF while playing; a slow tick afterwards for the number-column flicker
  useEffect(() => {
    if (mode === "still") return;
    let id = 0;
    let timer = 0;
    let running = false;
    let origin = 0;
    const active = () => visible.current && !document.hidden;
    const frame = (now: number) => {
      const tt = (now - origin) / 1000;
      elapsed.current = tt;
      if (mode === "play" && tt >= HOOK_END) {
        running = false;
        finish();
        return;
      }
      setT(tt);
      if (mode === "play") id = raf(frame);
    };
    const start = () => {
      if (running) return;
      running = true;
      origin = performance.now() - elapsed.current * 1000;
      if (mode === "play") id = raf(frame);
      else timer = window.setInterval(() => frame(performance.now()), 450);
    };
    const stop = () => {
      if (!running) return;
      running = false;
      caf(id);
      window.clearInterval(timer);
    };
    wake.current = () => (active() ? start() : stop());
    wake.current();
    return () => {
      stop();
      wake.current = () => {};
    };
  }, [mode, finish]);

  const skip = useCallback(
    (moveFocus: boolean) => {
      finish();
      if (moveFocus) h1Ref.current?.focus({ preventScroll: true });
    },
    [finish],
  );

  useEffect(() => {
    if (mode !== "play") return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") skip(true);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [mode, skip]);

  const replay = () => {
    elapsed.current = 0;
    setT(0);
    setMode("play");
  };

  const S = state(t);
  const playing = mode === "play";
  const reveal = (i: number): CSSProperties | undefined => {
    const u = S.copy[i] ?? 1;
    return u >= 1 ? undefined : { opacity: u, transform: `translateY(${((1 - u) * 14).toFixed(2)}px)` };
  };

  return (
    <section id="question" ref={heroRef} className={`hook${playing ? " is-playing" : ""}`} aria-labelledby="question-h" data-hook-t={t.toFixed(2)}>
      <p className="sr-only">{HOOK_SUMMARY}</p>
      <div className="hook-stage" aria-hidden="true">
        <Stage S={S} box={box} />
        <div className="hook-caption" style={{ opacity: S.caption.o, left: metrics(box).mx }}>
          {S.caption.text.slice(0, S.caption.chars)}
          {S.caption.cursor && S.caption.o > 0 && <span className="hook-cursor" />}
        </div>
      </div>
      {playing && (
        <button type="button" className="hook-skip" onClick={() => skip(true)} aria-keyshortcuts="Escape" aria-label="Skip intro animation">
          Skip intro <kbd>Esc</kbd>
        </button>
      )}
      <div className="hook-copy" ref={copyRef} onFocus={() => playing && skip(false)}>
        <p className="hook-same" aria-hidden="true" style={reveal(0)}>
          Same score. Same ending.
        </p>
        <div className="hook-kicker" style={reveal(1)}>
          AI interpretability · pre-registered pilot
        </div>
        <h1 id="question-h" className="hook-title" ref={h1Ref} tabIndex={-1} style={reveal(2)}>
          Same ending, different journey.
        </h1>
        <p className="hook-dek" style={reveal(3)}>
          Two AI game runs finish with the same score, but only one hit a setback on the way. Is there any trace of it left inside the model?
        </p>
        <p className="hook-support" style={reveal(4)}>
          I opened up a small open-source language model and measured the numbers inside it to find out.
        </p>
        <p className="hook-cta-wrap" style={reveal(5)}>
          <a className={`hook-cta${S.done ? " is-ready" : ""}`} href={sectionHref("why")}>
            Scroll to look inside <span className="hook-arrow" aria-hidden="true">↓</span>
          </a>
        </p>
        <div className="hook-links" style={reveal(6)}>
          <a href={sectionHref("answers")}>Short on time? Skip to the answers</a>
          <button type="button" className="hook-replay" onClick={replay} aria-label="Replay the intro animation" disabled={playing}>
            <ReplayIcon /> Replay
          </button>
          <span className="hook-byline">
            <Dot>By {authorName()}</Dot>
            {date && <Dot>{date}</Dot>}
            <Dot>Read time ~5 min</Dot>
            {site.repoUrl && (
              <Dot>
                <ExtLink href={site.repoUrl}>Code</ExtLink>
              </Dot>
            )}
            {site.reportUrl && (
              <Dot>
                <ExtLink href={site.reportUrl}>Report</ExtLink>
              </Dot>
            )}
          </span>
        </div>
      </div>
    </section>
  );
}

const Dot = ({ children }: { children: ReactNode }) => <span className="hook-dot">{children}</span>;

function ReplayIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
      <path d="M2.5 8a5.5 5.5 0 1 0 1.7-4" />
      <path d="M2.5 2.5v3.2h3.2" />
    </svg>
  );
}

// ---- drawing ----------------------------------------------------------------------------------

const f1 = (n: number) => n.toFixed(1);
const pts = (cam: Cam, ps: S2[]) =>
  ps
    .map((p) => {
      const q = toPx(cam, p);
      return `${f1(q.x)},${f1(q.y)}`;
    })
    .join(" ");

function mixColor(a: string, b: string, u: number): string {
  const pa = [1, 3, 5].map((i) => parseInt(a.slice(i, i + 2), 16));
  const pb = [1, 3, 5].map((i) => parseInt(b.slice(i, i + 2), 16));
  return `rgb(${pa.map((v, i) => Math.round(v + ((pb[i] as number) - v) * u)).join(",")})`;
}

function Stage({ S, box }: { S: ReturnType<typeof state>; box: Box }) {
  const m = metrics(box);
  const cams = [cameraFor(box, 0, S.split, S.final), cameraFor(box, 1, S.split, S.final)] as const;
  const figPx = S.runs[0].figure.height * cams[0].sc;
  const sw = Math.min(3.2, Math.max(1.4, figPx * 0.026));
  const ff = finalFrame(box);
  return (
    <svg className="hook-svg" width={box.w} height={box.h} viewBox={`0 0 ${box.w} ${box.h}`} focusable="false">
      <defs>
        <radialGradient id="hook-glow-cool">
          <stop offset="0" stopColor={INK} stopOpacity="0.9" />
          <stop offset="1" stopColor={INK} stopOpacity="0" />
        </radialGradient>
        <radialGradient id="hook-glow-warm">
          <stop offset="0" stopColor={WARM} stopOpacity="0.95" />
          <stop offset="1" stopColor={WARM} stopOpacity="0" />
        </radialGradient>
      </defs>
      {S.runs.map((r, i) =>
        r.o > 0.001 ? <Run key={i} r={r} cam={cams[i as 0 | 1]} which={i as 0 | 1} sw={sw} box={box} final={S.final} mobile={m.mobile} figPxFinal={ff.figPx} /> : null,
      )}
    </svg>
  );
}

function Run({ r, cam, which, sw, box, final, mobile, figPxFinal }: { r: RunState; cam: Cam; which: 0 | 1; sw: number; box: Box; final: number; mobile: boolean; figPxFinal: number }) {
  const P = (p: S2) => toPx(cam, p);
  const accent = which === 0 ? WARM : COOL;
  // tokens and the figure are depth-sorted together, so a token behind the figure is occluded
  const items: { z: number; el: ReactNode }[] = r.tokens.map((tk, i) => ({ z: tk.z, el: <Token key={`t${i}`} tk={tk} cam={cam} /> }));
  items.push({ z: (r.figure.lines.find((l) => l.o === 1)?.z ?? 0) + 0.001, el: <Figure key="fig" f={r.figure} cam={cam} sw={sw} o={r.figureO} /> });
  items.sort((a, b) => a.z - b.z);
  const counter = P(COUNTER_AT);
  const label = labelAnchor(box, cam, r.figure.feet, r.label.follow);
  const labelSize = mobile ? 12.5 : 15;
  const labelText = which === 0 ? "with a setback" : "without";
  const labelW = labelText.length * labelSize * 0.53;
  const head = P(r.figure.headTop);
  const glyph = Math.max(9, Math.min(13.5, figPxFinal * 0.11));
  const lineH = glyph * 1.32;
  return (
    <g opacity={r.o}>
      <g opacity={r.gridO}>
        {GRID_DRAW(r, cam)}
        <polygon
          points={pts(cam, GOAL_POLY)}
          fill={INK}
          fillOpacity={0.07 * r.goal.lit}
          stroke={INK}
          strokeOpacity={(0.3 + 0.55 * r.goal.lit) * r.goal.o}
          strokeWidth={1.25}
          strokeDasharray={r.goal.lit > 0.5 ? undefined : "3 4"}
        />
      </g>
      {r.tokens.map((tk, i) =>
        tk.shadow && tk.shadow.o > 0.01 ? (
          <ellipse key={`s${i}`} cx={P(tk.shadow.p).x} cy={P(tk.shadow.p).y} rx={tk.shadow.rx * cam.sc} ry={tk.shadow.ry * cam.sc} fill={INK} opacity={tk.shadow.o} />
        ) : null,
      )}
      {items.map((it) => it.el)}
      {r.glows.map((g, i) => (
        <circle key={`g${i}`} cx={P(g.p).x} cy={P(g.p).y} r={g.r * cam.sc} fill={`url(#hook-glow-${g.warm ? "warm" : "cool"})`} opacity={g.o} />
      ))}
      {r.counter.o > 0.01 && (
        <text
          x={counter.x}
          y={counter.y}
          textAnchor="end"
          className="hook-counter"
          fontSize={mobile ? (which === 0 && final === 0 && cam.sc > 40 ? 15 : 12) : 18}
          fill={mixColor(INK, WARM, r.counter.warm)}
          opacity={r.counter.o}
        >
          <tspan dy={r.counter.since < 0.22 ? (1 - r.counter.since / 0.22) * 6 : 0}>{Math.max(0, r.counter.value)}</tspan>
          <tspan className="hook-counter-of">/3</tspan>
        </text>
      )}
      {r.label.o > 0.01 && (
        <g opacity={r.label.o}>
          <text x={label.x} y={label.y} textAnchor="middle" className="hook-label" fontSize={labelSize} fill={INK}>
            {labelText}
          </text>
          <line
            x1={label.x - (labelW / 2) * r.label.underline}
            x2={label.x + (labelW / 2) * r.label.underline}
            y1={label.y + labelSize * 0.45}
            y2={label.y + labelSize * 0.45}
            stroke={accent}
            strokeWidth={mobile ? 2 : 2.5}
            strokeLinecap="round"
          />
        </g>
      )}
      {r.column.reveal.some((v) => v > 0) && (
        <g className="hook-column" fontSize={glyph}>
          {r.column.rows.map((txt, i) => {
            const rv = r.column.reveal[i] ?? 0;
            if (rv <= 0) return null;
            const y = head.y - glyph * 0.9 - i * lineH + (1 - rv) * 6;
            return (
              <text key={i} x={head.x} y={y} textAnchor="middle" fill={INK} opacity={rv * (0.78 - i * 0.075)}>
                {txt}
              </text>
            );
          })}
        </g>
      )}
    </g>
  );
}

function GRID_DRAW(r: RunState, cam: Cam) {
  return GRID_LINES.map((ln, i) => {
    const p = r.grid[i] ?? 1;
    if (p <= 0) return null;
    const a = toPx(cam, ln.a);
    const b = toPx(cam, ln.b);
    return (
      <line
        key={i}
        x1={f1(a.x)}
        y1={f1(a.y)}
        x2={f1(b.x)}
        y2={f1(b.y)}
        stroke={INK}
        strokeOpacity={0.2}
        strokeWidth={1}
        pathLength={1}
        strokeDasharray={p < 1 ? `${p.toFixed(3)} 1` : undefined}
      />
    );
  });
}

function Figure({ f, cam, sw, o }: { f: FigureDraw; cam: Cam; sw: number; o: number }) {
  if (o <= 0.001) return null;
  const parts: { z: number; el: ReactNode }[] = f.lines.map((l, i) => ({
    z: l.z,
    el: <polyline key={i} points={pts(cam, l.pts)} fill="none" stroke={INK} strokeOpacity={l.o} strokeWidth={sw} strokeLinecap="round" strokeLinejoin="round" />,
  }));
  const hc = toPx(cam, f.head.c);
  parts.push({ z: f.head.z + 0.0005, el: <circle key="h" cx={f1(hc.x)} cy={f1(hc.y)} r={f1(f.head.r * cam.sc)} fill={BG} stroke={INK} strokeWidth={sw} /> });
  const bc = toPx(cam, f.bag.c);
  const bw = f.bag.w * cam.sc;
  const bh = f.bag.h * cam.sc;
  parts.push({
    z: f.bag.z,
    el: (
      <g key="b" opacity={f.bag.o}>
        <rect x={bc.x - bw / 2} y={bc.y - bh / 2} width={bw} height={bh} rx={Math.min(bw, bh) * 0.32} fill={BG} stroke={INK} strokeWidth={sw * 0.75} />
      </g>
    ),
  });
  parts.sort((a, b) => a.z - b.z);
  return <g opacity={o}>{parts.map((p) => p.el)}</g>;
}

function Token({ tk, cam }: { tk: TokenDraw; cam: Cam }) {
  if (tk.o <= 0.01 || tk.sx <= 0.01) return null;
  const c = toPx(cam, tk.p);
  const r = tk.r * cam.sc;
  const fill = tk.warm ? WARM : INK;
  const deg = (tk.rot * 180) / Math.PI;
  return (
    <g transform={`translate(${f1(c.x)} ${f1(c.y + r)}) scale(${tk.sx.toFixed(3)} ${tk.sy.toFixed(3)}) translate(0 ${f1(-r)})`} opacity={tk.o}>
      <circle r={r} fill={fill} />
      <circle r={r * 0.58} fill="none" stroke={BG} strokeOpacity={0.55} strokeWidth={Math.max(0.75, r * 0.13)} />
      <circle cx={0} cy={-r * 0.58} r={Math.max(0.6, r * 0.13)} fill={BG} fillOpacity={0.7} transform={`rotate(${deg.toFixed(1)})`} />
    </g>
  );
}
