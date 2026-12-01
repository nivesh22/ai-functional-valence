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
  /** fixed semantic roles used on every figure and in the game replay */
  setback: string;
  neutral: string;
  dirA: string;
  dirB: string;
  /** neutral fill for the "sham" / baseline marks */
  sham: string;
}

export const PALETTES: Record<ThemeName, Palette> = {
  light: {
    surface: "#ffffff",
    page: "#fbfaf7",
    ink: "#1a1a1a",
    ink2: "#5f5f5b",
    grid: "#ebe9e4",
    axis: "#bdbab3",
    series: ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
    divNeg: "#1757ac",
    divMid: "#efefef",
    divPos: "#c43c3d",
    wall: "#8a8a86",
    synthetic: "#b42318",
    setback: "#d4561c",
    neutral: "#2370cd",
    dirA: "#7357d8",
    dirB: "#00917a",
    sham: "#8a8a86",
  },
  dark: {
    surface: "#17181b",
    page: "#111214",
    ink: "#ecebe8",
    ink2: "#a6a5a1",
    grid: "#2c2d31",
    axis: "#4a4b50",
    series: ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
    divNeg: "#519ced",
    divMid: "#383838",
    divPos: "#eb6263",
    wall: "#6b6b6b",
    synthetic: "#ff8a80",
    setback: "#e76624",
    neutral: "#338ced",
    dirA: "#9887ef",
    dirB: "#00a888",
    sham: "#8a8a8a",
  },
};

/** Stable colour per direction (entity), never by rank. A = emotion, B = game. */
export function dirColor(p: Palette, dir: string, fallbackSlot = 0): string {
  if (dir === "A") return p.dirA;
  if (dir === "B") return p.dirB;
  return seriesColor(p, fallbackSlot);
}

/** Setback is warm, neutral is cool, everywhere. */
export function conditionColor(p: Palette, condition: string): string {
  if (condition === "setback") return p.setback;
  if (condition === "neutral") return p.neutral;
  return p.ink2;
}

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
    if (typeof window.matchMedia !== "function") return;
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
