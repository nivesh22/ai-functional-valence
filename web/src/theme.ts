// Chart palette (dataviz reference instance). Categorical slots are used in fixed order and
// validated with the dataviz validator: slots 1-4 adjacent (light + dark), slots 1-2 all-pairs.
// Light-mode slots 2-4 sit below 3:1 on white, so every chart ships a table view (relief rule).
import { useEffect, useState } from "react";

export type ThemeName = "light" | "dark";
export type ThemePref = ThemeName | "system";

export interface Palette {
  surface: string;
  page: string;
  ink: string;
  ink2: string;
  grid: string;
  axis: string;
  series: readonly string[];
  /** diverging: negative pole, neutral midpoint, positive pole */
  divNeg: string;
  divMid: string;
  divPos: string;
  wall: string;
  synthetic: string;
}

export const PALETTES: Record<ThemeName, Palette> = {
  light: {
    surface: "#ffffff",
    page: "#f9f9f9",
    ink: "#191919",
    ink2: "#666666",
    grid: "#e7e7e7",
    axis: "#c2c2c2",
    series: ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
    divNeg: "#1757ac",
    divMid: "#efefef",
    divPos: "#c43c3d",
    wall: "#666666",
    synthetic: "#b42318",
  },
  dark: {
    surface: "#191919",
    page: "#0b0b0b",
    ink: "#efefef",
    ink2: "#9c9c9c",
    grid: "#303030",
    axis: "#474747",
    series: ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
    divNeg: "#519ced",
    divMid: "#383838",
    divPos: "#eb6263",
    wall: "#9c9c9c",
    synthetic: "#ff8a80",
  },
};

/** Stable colour per direction (entity), never by rank. */
export const DIRECTION_SLOT: Record<string, number> = { A: 0, B: 1 };

export function seriesColor(p: Palette, slot: number): string {
  // never cycle: callers fold beyond 8 series; clamp defensively
  return p.series[Math.min(Math.max(slot, 0), p.series.length - 1)] as string;
}

const STORAGE_KEY = "fv-theme";

function systemTheme(): ThemeName {
  return typeof window !== "undefined" && window.matchMedia?.("(prefers-color-scheme: dark)").matches
    ? "dark"
    : "light";
}

export function useTheme(): { pref: ThemePref; resolved: ThemeName; setPref: (p: ThemePref) => void } {
  const [pref, setPrefState] = useState<ThemePref>(() => {
    const v = typeof localStorage !== "undefined" ? localStorage.getItem(STORAGE_KEY) : null;
    return v === "light" || v === "dark" ? v : "system";
  });
  const [sys, setSys] = useState<ThemeName>(systemTheme);
  useEffect(() => {
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const on = () => setSys(mq.matches ? "dark" : "light");
    mq.addEventListener("change", on);
    return () => mq.removeEventListener("change", on);
  }, []);
  const resolved = pref === "system" ? sys : pref;
  useEffect(() => {
    const root = document.documentElement;
    if (pref === "system") delete root.dataset.theme;
    else root.dataset.theme = pref;
    root.style.colorScheme = resolved;
  }, [pref, resolved]);
  const setPref = (p: ThemePref) => {
    setPrefState(p);
    if (p === "system") localStorage.removeItem(STORAGE_KEY);
    else localStorage.setItem(STORAGE_KEY, p);
  };
  return { pref, resolved, setPref };
}
