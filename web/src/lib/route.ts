// Hash routing (static hosting friendly): #/<view>?bundle=<dir>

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

export interface Route {
  view: View;
  bundle: string | null;
}

export function parseHash(hash: string): Route {
  const h = hash.replace(/^#\/?/, "");
  const [path = "", query = ""] = h.split("?");
  const view = (VIEWS.find(([v]) => v === path)?.[0] ?? "overview") as View;
  const bundle = new URLSearchParams(query).get("bundle");
  return { view, bundle };
}

export function routeHref(view: View, bundle: string | null): string {
  return `#/${view}${bundle ? `?bundle=${encodeURIComponent(bundle)}` : ""}`;
}

