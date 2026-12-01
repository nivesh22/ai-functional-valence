// Hash routing (static hosting friendly, no server rewrites needed):
//   #/                       the story
//   #/?s=<section>           the story, scrolled to a section (deep link)
//   #/?hook=<seconds>        the story with the opening animation frozen at that time (QA)
//   #/explore/<view>         the data appendix (optionally ?bundle=<dir>)
// Legacy dashboard links (#/<view>?bundle=...) still resolve to the matching appendix view.

export const VIEWS = [
  ["overview", "Overview"],
  ["directions", "Directions"],
  ["replay", "Game replay"],
  ["recurrence", "Recurrence"],
  ["interventions", "Interventions"],
  ["choices", "Choices"],
  ["heatmap", "Activation heatmap"],
  ["downloads", "Downloads"],
] as const;
export type View = (typeof VIEWS)[number][0];

export const SECTIONS = [
  ["question", "Question"],
  ["why", "Why it matters"],
  ["method", "Method"],
  ["game", "Game"],
  ["findings", "Findings"],
  ["rigour", "Rigour"],
  ["related", "Related work"],
  ["next", "Next"],
  ["about", "About"],
] as const;
export type Section = (typeof SECTIONS)[number][0];
/** Deep-link targets inside Findings: the three-answer summary and the three experiments. */
export const EXPERIMENTS = ["answers", "exp1", "exp2", "exp3"] as const;
export type Anchor = Section | (typeof EXPERIMENTS)[number];

export type Route =
  | { page: "story"; section: Anchor | null; hook?: number }
  | { page: "explore"; view: View; bundle: string | null };

const isView = (v: string): v is View => VIEWS.some(([x]) => x === v);
const isSection = (s: string | null): s is Anchor => SECTIONS.some(([x]) => x === s) || EXPERIMENTS.some((x) => x === s);

export function parseHash(hash: string): Route {
  const h = hash.replace(/^#\/?/, "");
  const [path = "", query = ""] = h.split("?");
  const params = new URLSearchParams(query);
  const parts = path.split("/").filter(Boolean);
  if (parts[0] === "explore") {
    const v = parts[1] ?? "overview";
    return { page: "explore", view: isView(v) ? v : "overview", bundle: params.get("bundle") };
  }
  if (parts[0] && isView(parts[0])) {
    return { page: "explore", view: parts[0], bundle: params.get("bundle") };
  }
  const s = params.get("s");
  const hookRaw = params.get("hook");
  const hook = hookRaw !== null && hookRaw.trim() !== "" && Number.isFinite(Number(hookRaw)) ? Math.max(0, Number(hookRaw)) : undefined;
  return hook === undefined ? { page: "story", section: isSection(s) ? s : null } : { page: "story", section: isSection(s) ? s : null, hook };
}

export function exploreHref(view: View, bundle: string | null): string {
  return `#/explore/${view}${bundle ? `?bundle=${encodeURIComponent(bundle)}` : ""}`;
}

export function sectionHref(s: Anchor): string {
  return `#/?s=${s}`;
}
