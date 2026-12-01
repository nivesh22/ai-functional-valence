import { Suspense, lazy, useEffect, useMemo, useRef, useState } from "react";
import { ChartContext } from "./charts/common";
import { Notice } from "./components/ui";
import { loadBundle, type Bundle } from "./lib/bundle";
import { SECTIONS, VIEWS, exploreHref, parseHash, sectionHref, type Anchor, type Route, type Section } from "./lib/route";
import { defaultBundle, fetchIndex, httpSource, type BundleIndexEntry } from "./lib/source";
import { verifyFiles } from "./lib/verify";
import { Icon } from "./story/primitives";
import { NO_FEELINGS_CLAIM, Story, type VerifyState } from "./story/Story";
import { PALETTES, useTheme } from "./theme";

const Explore = lazy(() => import("./explore/Explore"));

/** The story always reads this bundle (falls back to the first non-synthetic one). */
export const STORY_BUNDLE = "pilot";

function useRoute(): Route {
  const [route, setRoute] = useState(() => parseHash(window.location.hash));
  useEffect(() => {
    const on = () => setRoute(parseHash(window.location.hash));
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return route;
}

type Load =
  | { state: "loading" }
  | { state: "error"; message: string }
  | { state: "ready"; bundle: Bundle; verify: VerifyState };

/** Loads each bundle at most once and shares it between the story and the appendix. */
function useBundles(dirs: (BundleIndexEntry | undefined)[]): Record<string, Load> {
  const [loads, setLoads] = useState<Record<string, Load>>({});
  const started = useRef(new Set<string>());
  useEffect(() => {
    for (const entry of dirs) {
      if (!entry || started.current.has(entry.dir)) continue;
      started.current.add(entry.dir);
      const dir = entry.dir;
      const set = (l: Load) => setLoads((prev) => ({ ...prev, [dir]: l }));
      set({ state: "loading" });
      const src = httpSource(entry);
      loadBundle(src).then(
        (bundle) => {
          set({ state: "ready", bundle, verify: { result: null } });
          verifyFiles(bundle.manifest.files, (rel) => src.get(rel).catch(() => null)).then(
            (result) => set({ state: "ready", bundle, verify: { result } }),
            (e: Error) => set({ state: "ready", bundle, verify: { result: null, error: e.message } }),
          );
        },
        (e: Error) => set({ state: "error", message: e.message }),
      );
    }
  }, [dirs]);
  return loads;
}

const prefersReducedMotion = () => typeof window.matchMedia === "function" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function scrollToSection(s: Anchor | null, smooth: boolean) {
  const el = s ? document.getElementById(s) : null;
  if (el) el.scrollIntoView({ behavior: smooth && !prefersReducedMotion() ? "smooth" : "auto", block: "start" });
  else if (!s) window.scrollTo({ top: 0 });
}

export function App() {
  const theme = useTheme();
  const route = useRoute();
  const [index, setIndex] = useState<BundleIndexEntry[] | null>(null);
  const [indexError, setIndexError] = useState<string | null>(null);
  useEffect(() => {
    fetchIndex().then(setIndex, (e: Error) => setIndexError(e.message));
  }, []);

  const storyEntry = useMemo(() => (index ? (index.find((e) => e.dir === STORY_BUNDLE) ?? defaultBundle(index)) : undefined), [index]);
  const exploreEntry = useMemo(() => {
    if (!index || route.page !== "explore") return undefined;
    return index.find((e) => e.dir === route.bundle) ?? defaultBundle(index);
  }, [index, route]);
  const wanted = useMemo(() => [route.page === "story" ? storyEntry : exploreEntry], [route.page, storyEntry, exploreEntry]);
  const loads = useBundles(wanted);

  const active = route.page === "story" ? storyEntry : exploreEntry;
  const load = active ? loads[active.dir] : undefined;
  const bundle = load?.state === "ready" ? load.bundle : null;
  const synthetic = bundle ? bundle.manifest.synthetic : active?.synthetic === true;
  const env = useMemo(() => ({ palette: PALETTES[theme.resolved], synthetic }), [theme.resolved, synthetic]);

  // titles
  useEffect(() => {
    if (route.page === "story") document.title = "Same ending, different journey";
    else {
      const l = VIEWS.find(([v]) => v === route.view)?.[1] ?? "";
      document.title = `${synthetic ? "[SYNTHETIC] " : ""}${l} · Explore the data · functional-valence pilot`;
    }
  }, [route, synthetic]);

  // scroll on navigation: story sections scroll into view; appendix views start at the top
  const storyReady = route.page === "story" && bundle !== null;
  const section = route.page === "story" ? route.section : null;
  useEffect(() => {
    if (route.page === "explore") window.scrollTo({ top: 0 });
  }, [route]);
  const firstScroll = useRef(true);
  useEffect(() => {
    if (!storyReady) return;
    scrollToSection(section, !firstScroll.current);
    firstScroll.current = false;
  }, [storyReady, section]);

  return (
    <ChartContext.Provider value={env}>
      <a className="skip" href="#main" onClick={(e) => { e.preventDefault(); document.getElementById("main")?.focus(); }}>
        Skip to content
      </a>
      <TopBar route={route} theme={theme} storyReady={storyReady} />
      <main id="main" tabIndex={-1}>
        {indexError ? (
          <div className="prose pad-top">
            <Notice tone="error" title="No bundle index">
              {indexError}. Run <code>npm run sync-bundles</code> (it runs automatically before dev/build).
            </Notice>
          </div>
        ) : index && index.length === 0 ? (
          <div className="prose pad-top">
            <Notice tone="warn" title="No results bundles">
              No directories containing bundle.json were found under results/ at build time.
            </Notice>
          </div>
        ) : route.page === "story" ? (
          load?.state === "error" ? (
            <div className="prose pad-top">
              <Notice tone="error" title="Cannot load the results bundle">
                {load.message}
              </Notice>
            </div>
          ) : bundle ? (
            <Story bundle={bundle} verify={load?.state === "ready" ? load.verify : null} />
          ) : (
            <StorySkeleton />
          )
        ) : (
          <Suspense fallback={<p className="prose pad-top" aria-busy="true">Loading…</p>}>
            <Explore
              view={route.view}
              bundle={bundle}
              dir={active?.dir ?? null}
              index={index}
              verify={load?.state === "ready" ? load.verify : null}
              error={load?.state === "error" ? `Cannot load bundle ${active?.name ?? ""}: ${load.message}` : null}
            />
          </Suspense>
        )}
      </main>
      <footer className="site-footer">
        <div className="footer-inner">
          <p data-disclaimer>{NO_FEELINGS_CLAIM}</p>
          <p className="muted small">
            Static site. Data are fetched from this site only and verified in your browser against the sha256 fingerprints in each bundle. No
            analytics, no external requests.
          </p>
          <p className="small">
            <a href={sectionHref("question")}>Story</a> · <a href={exploreHref("overview", null)}>Explore the data</a> ·{" "}
            <a href={exploreHref("downloads", null)}>Downloads</a>
          </p>
        </div>
      </footer>
    </ChartContext.Provider>
  );
}

function StorySkeleton() {
  // same black stage as the opening hook, so loading does not flash a light page first
  return (
    <section id="question" className="hook hook-skeleton" aria-busy="true">
      <p className="sr-only">Loading and verifying the results bundle…</p>
    </section>
  );
}

function TopBar({ route, theme, storyReady }: { route: Route; theme: ReturnType<typeof useTheme>; storyReady: boolean }) {
  const [progress, setProgress] = useState(0);
  const [current, setCurrent] = useState<Section | null>(null);
  const [overHero, setOverHero] = useState(route.page === "story");
  const isStory = route.page === "story";

  useEffect(() => {
    if (!isStory) return;
    let raf = 0;
    const on = () => {
      // over the black opening hook the bar stays out of the way until the reader scrolls past it
      const hero = document.getElementById("question");
      setOverHero(hero !== null && hero.getBoundingClientRect().bottom > 72);
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => {
        const h = document.documentElement;
        const max = h.scrollHeight - h.clientHeight;
        setProgress(max > 0 ? Math.min(1, Math.max(0, h.scrollTop / max)) : 0);
        let cur: Section | null = null;
        for (const [s] of SECTIONS) {
          const el = document.getElementById(s);
          if (el && el.getBoundingClientRect().top <= 120) cur = s;
        }
        setCurrent(cur);
      });
    };
    on();
    window.addEventListener("scroll", on, { passive: true });
    window.addEventListener("resize", on);
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("scroll", on);
      window.removeEventListener("resize", on);
    };
  }, [isStory, storyReady]);

  const dark = theme.resolved === "dark";
  return (
    <header className={`topbar${isStory ? " is-story" : ""}${isStory && overHero ? " is-over-hero" : ""}`}>
      <div className="topbar-inner">
        <a className="brand" href={sectionHref("question")} onClick={() => isStory && scrollToSection(null, true)}>
          <span className="brand-mark" aria-hidden="true" />
          <span className="brand-text">Carrying a setback</span>
        </a>
        <nav className="section-nav" aria-label="Sections">
          <ul>
            {SECTIONS.map(([s, label]) => (
              <li key={s}>
                <a
                  href={sectionHref(s)}
                  aria-current={isStory && current === s ? "location" : undefined}
                  onClick={() => {
                    if (isStory && route.section === s) scrollToSection(s, true);
                  }}
                >
                  {label}
                </a>
              </li>
            ))}
          </ul>
        </nav>
        <div className="topbar-actions">
          <a className="btn btn-explore" href={exploreHref("overview", null)} aria-current={route.page === "explore" ? "page" : undefined}>
            Explore the data
          </a>
          <button
            type="button"
            className="btn btn-icon"
            onClick={() => theme.setPref(dark ? "light" : "dark")}
            aria-label={dark ? "Switch to light mode" : "Switch to dark mode"}
            title={dark ? "Light mode" : "Dark mode"}
          >
            <Icon name={dark ? "sun" : "moon"} />
          </button>
        </div>
      </div>
      {isStory && (
        <div className="progress" aria-hidden="true">
          <div className="progress-bar" style={{ transform: `scaleX(${progress})` }} />
        </div>
      )}
    </header>
  );
}
