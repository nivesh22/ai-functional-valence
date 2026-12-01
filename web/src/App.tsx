import { useEffect, useMemo, useState, type ReactNode } from "react";
import { ChartContext, SYNTHETIC_LABEL } from "./charts/common";
import { Notice, StatusIcon } from "./components/ui";
import { loadBundle, type Bundle } from "./lib/bundle";
import { defaultBundle, fetchIndex, httpSource, type BundleIndexEntry } from "./lib/source";
import { verifyFiles, type VerifyResult } from "./lib/verify";
import { PALETTES, useTheme, type ThemePref } from "./theme";
import { Choices } from "./views/Choices";
import { Directions } from "./views/Directions";
import { Downloads } from "./views/Downloads";
import { HeatmapView } from "./views/HeatmapView";
import { Interventions } from "./views/Interventions";
import { Overview } from "./views/Overview";
import { Recurrence } from "./views/Recurrence";
import { Replay } from "./views/Replay";
import { VIEWS, parseHash, routeHref, type Route, type View } from "./lib/route";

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
  | { state: "ready"; bundle: Bundle; entry: BundleIndexEntry };

export function App() {
  const theme = useTheme();
  const route = useRoute();
  const [index, setIndex] = useState<BundleIndexEntry[] | null>(null);
  const [indexError, setIndexError] = useState<string | null>(null);
  const [load, setLoad] = useState<Load>({ state: "loading" });
  const [verify, setVerify] = useState<{ dir: string; result: VerifyResult | null; error?: string } | null>(null);

  useEffect(() => {
    fetchIndex().then(setIndex, (e: Error) => setIndexError(e.message));
  }, []);

  const entry = useMemo(() => {
    if (!index) return undefined;
    return index.find((e) => e.dir === route.bundle) ?? defaultBundle(index);
  }, [index, route.bundle]);

  useEffect(() => {
    if (!entry) return;
    let cancelled = false;
    setLoad({ state: "loading" });
    setVerify({ dir: entry.dir, result: null });
    const src = httpSource(entry);
    loadBundle(src).then(
      (bundle) => {
        if (cancelled) return;
        setLoad({ state: "ready", bundle, entry });
        verifyFiles(bundle.manifest.files, (rel) => src.get(rel).catch(() => null)).then(
          (result) => !cancelled && setVerify({ dir: entry.dir, result }),
          (e: Error) => !cancelled && setVerify({ dir: entry.dir, result: null, error: e.message }),
        );
      },
      (e: Error) => !cancelled && setLoad({ state: "error", message: e.message }),
    );
    return () => {
      cancelled = true;
    };
  }, [entry]);

  const bundle = load.state === "ready" ? load.bundle : null;
  const synthetic = bundle ? bundle.manifest.synthetic : entry?.synthetic === true;
  const env = useMemo(() => ({ palette: PALETTES[theme.resolved], synthetic }), [theme.resolved, synthetic]);
  const dir = entry?.dir ?? null;
  const viewLabel = VIEWS.find(([v]) => v === route.view)?.[1] ?? "";

  useEffect(() => {
    document.title = `${synthetic ? "[SYNTHETIC] " : ""}${viewLabel} · ${bundle?.manifest.name ?? "Functional valence"} results`;
  }, [synthetic, viewLabel, bundle]);

  return (
    <ChartContext.Provider value={env}>
      <a className="skip" href="#main">
        Skip to content
      </a>
      {synthetic && (
        <div className="synthetic-banner" role="alert">
          <strong>{SYNTHETIC_LABEL}</strong>
          <span> — this bundle is not a measurement of any model; all figures and numbers are placeholders for UI testing.</span>
        </div>
      )}
      <header className="topbar">
        <div className="brand">
          <h1>Functional valence — results</h1>
          {bundle && (
            <span className="muted small">
              bundle <strong>{bundle.manifest.name}</strong> · created {bundle.manifest.created_at}
            </span>
          )}
        </div>
        <div className="topbar-controls">
          {index && index.length > 0 && (
            <label>
              Bundle
              <select
                value={dir ?? ""}
                onChange={(e) => {
                  window.location.hash = routeHref(route.view, e.target.value);
                }}
              >
                {index.map((b) => (
                  <option key={b.dir} value={b.dir}>
                    {b.name}
                    {b.synthetic ? " (SYNTHETIC)" : ""}
                  </option>
                ))}
              </select>
            </label>
          )}
          <label>
            Theme
            <select value={theme.pref} onChange={(e) => theme.setPref(e.target.value as ThemePref)}>
              <option value="system">System</option>
              <option value="light">Light</option>
              <option value="dark">Dark</option>
            </select>
          </label>
        </div>
      </header>
      <VerificationBar verify={verify && verify.dir === dir ? verify : null} warnings={bundle?.warnings ?? []} />
      <nav className="tabs" aria-label="Views">
        {VIEWS.map(([v, label]) => (
          <a key={v} href={routeHref(v, dir)} aria-current={route.view === v ? "page" : undefined}>
            {label}
          </a>
        ))}
      </nav>
      <main id="main" tabIndex={-1}>
        <h2 className="view-title">{viewLabel}</h2>
        {indexError ? (
          <Notice tone="error" title="No bundle index">
            {indexError}. Run <code>npm run sync-bundles</code> (it runs automatically before dev/build).
          </Notice>
        ) : index && index.length === 0 ? (
          <Notice tone="warn" title="No results bundles">
            No directories containing bundle.json were found under results/ at build time.
          </Notice>
        ) : load.state === "error" ? (
          <Notice tone="error" title={`Cannot load bundle ${entry?.name ?? ""}`}>
            {load.message}
          </Notice>
        ) : !bundle || !dir ? (
          <p aria-busy="true">Loading bundle…</p>
        ) : (
          <ViewSwitch view={route.view} bundle={bundle} dir={dir} verify={verify?.result ?? null} />
        )}
      </main>
      <footer className="footer muted small">
        Static dashboard. Data are fetched from this site only and verified in your browser against the sha256 hashes in bundle.json.
        Nothing here establishes or implies consciousness, suffering or subjective experience.
      </footer>
    </ChartContext.Provider>
  );
}

function ViewSwitch({ view, bundle, dir, verify }: { view: View; bundle: Bundle; dir: string; verify: VerifyResult | null }): ReactNode {
  switch (view) {
    case "overview":
      return <Overview bundle={bundle} />;
    case "directions":
      return <Directions bundle={bundle} />;
    case "replay":
      return <Replay key={dir} bundle={bundle} />;
    case "recurrence":
      return <Recurrence bundle={bundle} />;
    case "interventions":
      return <Interventions bundle={bundle} />;
    case "choices":
      return <Choices bundle={bundle} />;
    case "heatmap":
      return <HeatmapView bundle={bundle} />;
    case "downloads":
      return <Downloads bundle={bundle} dir={dir} verify={verify} />;
  }
}

function VerificationBar({ verify, warnings }: { verify: { result: VerifyResult | null; error?: string } | null; warnings: string[] }) {
  let content: ReactNode;
  if (!verify || (!verify.result && !verify.error)) {
    content = (
      <span>
        <StatusIcon tone="notrun" />
        Verifying file hashes…
      </span>
    );
  } else if (verify.error || !verify.result) {
    content = (
      <span>
        <StatusIcon tone="fail" />
        Verification could not run: {verify.error}
      </span>
    );
  } else if (verify.result.ok) {
    content = (
      <span>
        <StatusIcon tone="pass" />
        Verified: {verify.result.checked} file hash(es) match bundle.json
      </span>
    );
  } else {
    content = (
      <details>
        <summary>
          <StatusIcon tone="fail" />
          <strong>Verification FAILED</strong> ({verify.result.problems.length} problem(s)) — the files differ from bundle.json
        </summary>
        <ul>
          {verify.result.problems.map((p) => (
            <li key={p}>{p}</li>
          ))}
        </ul>
      </details>
    );
  }
  return (
    <div className={`verify-bar ${verify?.result && !verify.result.ok ? "verify-fail" : ""}`} aria-live="polite">
      {content}
      {warnings.length > 0 && (
        <details className="warnings">
          <summary>
            <StatusIcon tone="fail" />
            {warnings.length} section(s) could not be loaded
          </summary>
          <ul>
            {warnings.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
}
