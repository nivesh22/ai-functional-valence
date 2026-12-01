import type { ReactNode } from "react";
import { SYNTHETIC_LABEL } from "../charts/common";
import { StatusIcon } from "../components/ui";
import { GLOSSARY } from "../content/glossary";
import type { Bundle } from "../lib/bundle";
import { VIEWS, exploreHref, type View } from "../lib/route";
import type { BundleIndexEntry } from "../lib/source";
import type { VerifyResult } from "../lib/verify";
import type { VerifyState } from "../story/Story";
import { Choices } from "../views/Choices";
import { Directions } from "../views/Directions";
import { Downloads } from "../views/Downloads";
import { HeatmapView } from "../views/HeatmapView";
import { Interventions } from "../views/Interventions";
import { Overview } from "../views/Overview";
import { Recurrence } from "../views/Recurrence";
import { Replay } from "../views/Replay";

export const VIEW_INTROS: Record<View, string> = {
  overview: "What was run, what passed, and where every number comes from.",
  directions: "How well each direction separates bad from good examples, layer by layer, and how the two directions relate.",
  replay: "Step through any recorded game, setback and neutral side by side, with the full event log.",
  recurrence: "The setback-minus-neutral difference at every step of the matched games, with the pre-specified statistics.",
  interventions: "The calibration of the eraser edit: how much of the gap each strength removed, and the integrity checks.",
  choices: "The self-regulation study's choice rates, if it was run.",
  heatmap: "Setback-minus-neutral differences across layers and game phases, where a bundle contains them.",
  downloads: "Every file in the bundle, with its live sha256 verification status, plus the static figures.",
};

export interface ExploreProps {
  view: View;
  bundle: Bundle | null;
  dir: string | null;
  index: BundleIndexEntry[] | null;
  verify: VerifyState | null;
  error: string | null;
}

export function Explore({ view, bundle, dir, index, verify, error }: ExploreProps) {
  const synthetic = bundle ? bundle.manifest.synthetic : index?.find((e) => e.dir === dir)?.synthetic === true;
  const label = VIEWS.find(([v]) => v === view)?.[1] ?? "";
  return (
    <div className="explore">
      {synthetic && (
        <div className="synthetic-banner" role="alert">
          <strong>{SYNTHETIC_LABEL}</strong>
          <span> — this bundle is not a measurement of any model; all figures and numbers are placeholders for UI testing.</span>
        </div>
      )}
      <div className="explore-head">
        <div className="explore-title">
          <div className="kicker">Appendix</div>
          <h1>Explore the data</h1>
          <p className="muted">
            The full results, view by view. The story uses the verified pilot bundle; here you can also open other bundles.
          </p>
        </div>
        {index && index.length > 0 && (
          <label className="bundle-select">
            Bundle
            <select
              value={dir ?? ""}
              onChange={(e) => {
                window.location.hash = exploreHref(view, e.target.value);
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
      </div>
      <VerificationBar verify={verify} warnings={bundle?.warnings ?? []} bundle={bundle} />
      <nav className="tabs" aria-label="Appendix views">
        {VIEWS.map(([v, l]) => (
          <a key={v} href={exploreHref(v, dir)} aria-current={view === v ? "page" : undefined}>
            {l}
          </a>
        ))}
      </nav>
      <div className="explore-body">
        <h2 className="view-title">{label}</h2>
        <p className="view-intro">{VIEW_INTROS[view]}</p>
        {error ? (
          <div className="notice notice-error" role="alert">
            <StatusIcon tone="fail" />
            <div>{error}</div>
          </div>
        ) : !bundle || !dir ? (
          <p aria-busy="true">Loading bundle…</p>
        ) : (
          <ViewSwitch view={view} bundle={bundle} dir={dir} verify={verify?.result ?? null} />
        )}
        <Glossary />
      </div>
    </div>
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

function VerificationBar({ verify, warnings, bundle }: { verify: VerifyState | null; warnings: string[]; bundle: Bundle | null }) {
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
      {bundle && (
        <span className="muted small">
          bundle <strong>{bundle.manifest.name}</strong> · created {bundle.manifest.created_at.slice(0, 10)}
        </span>
      )}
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

function Glossary() {
  return (
    <section className="glossary" aria-labelledby="glossary-h">
      <h2 id="glossary-h">Glossary</h2>
      <dl>
        {Object.entries(GLOSSARY).map(([k, v]) => (
          <div key={k}>
            <dt>{k}</dt>
            <dd>{v}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}

export default Explore;
