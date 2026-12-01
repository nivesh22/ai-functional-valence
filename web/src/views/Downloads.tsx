import { StatusIcon } from "../components/ui";
import type { Bundle } from "../lib/bundle";
import { fileUrl } from "../lib/source";
import type { VerifyResult } from "../lib/verify";

export function Downloads({ bundle, dir, verify }: { bundle: Bundle; dir: string; verify: VerifyResult | null }) {
  const status = new Map(verify?.files.map((f) => [f.rel, f.status]) ?? []);
  const label = (rel: string) => {
    if (rel === "bundle.json") return { tone: "info" as const, text: "manifest (not hashed)" };
    const s = status.get(rel);
    if (!verify) return { tone: "notrun" as const, text: "verifying…" };
    if (s === "ok") return { tone: "pass" as const, text: "sha256 verified" };
    if (s === "mismatch") return { tone: "fail" as const, text: "sha256 MISMATCH" };
    if (s === undefined) return { tone: "notrun" as const, text: "not listed in bundle.json" };
    return { tone: "fail" as const, text: s };
  };
  const dataFiles = bundle.files.filter((f) => !bundle.figures.includes(f));
  return (
    <div className="stack">
      <section aria-labelledby="dl-files">
        <h2 id="dl-files">Bundle files</h2>
        <div className="table-wrap">
          <table className="data">
            <thead>
              <tr>
                <th scope="col">file</th>
                <th scope="col">verification</th>
              </tr>
            </thead>
            <tbody>
              {dataFiles.map((rel) => {
                const l = label(rel);
                return (
                  <tr key={rel}>
                    <td>
                      <a href={fileUrl(dir, rel)} download={`${bundle.manifest.name}_${rel.replace(/\//g, "_")}`}>
                        {rel}
                      </a>
                    </td>
                    <td>
                      <StatusIcon tone={l.tone} />
                      {l.text}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
      <section aria-labelledby="dl-figs">
        <h2 id="dl-figs">Figures</h2>
        {bundle.figures.length === 0 ? (
          <p>No static figures in this bundle.</p>
        ) : (
          <div className="figures">
            {bundle.figures.map((rel) => {
              const l = label(rel);
              return (
                <figure key={rel} className="figure-card">
                  <a href={fileUrl(dir, rel)} target="_blank" rel="noopener">
                    <img src={fileUrl(dir, rel)} alt={`Static figure ${rel}${bundle.manifest.synthetic ? " (synthetic)" : ""}`} loading="lazy" />
                  </a>
                  <figcaption>
                    <a href={fileUrl(dir, rel)} download={`${bundle.manifest.name}_${rel.replace(/\//g, "_")}`}>
                      {rel}
                    </a>
                    <div className="small">
                      <StatusIcon tone={l.tone} />
                      {l.text}
                    </div>
                  </figcaption>
                </figure>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}
