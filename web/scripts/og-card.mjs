#!/usr/bin/env node
// Writes a 1200x630 typographic Open Graph card (HTML) whose numbers are read from the pilot
// results bundle. Render it to public/og-image.png with any headless browser, e.g.:
//
//   node scripts/og-card.mjs /tmp/og.html
//   msedge --headless=new --disable-gpu --hide-scrollbars --window-size=1200,630 \
//          --screenshot=public/og-image.png file:///tmp/og.html
//
// The PNG is committed; this script only exists so the card can be regenerated from data.

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const pilot = path.resolve(here, "..", "..", "results", "pilot");
const out = process.argv[2] ?? path.join(here, "..", "og-card.html");
const json = (rel) => JSON.parse(fs.readFileSync(path.join(pilot, rel), "utf8"));

const disc = json("discovery/summary.json");
const rec = json("recurrence/summary.json");
const iv = json("intervention/summary.json");
const gaps = fs
  .readFileSync(path.join(pilot, "intervention", "dose.csv"), "utf8")
  .trim()
  .split(/\r?\n/)
  .slice(1)
  .map((l) => Number(l.split(",")[1]));

const angle = `${Math.round((Math.acos(disc.h1.cosine) * 180) / Math.PI)}°`;
const d = `+${rec.primary[rec.primary_direction].mean_d.toFixed(2)}`;
const gap = `${Math.round(Math.max(...gaps) * 100)}%`;
const bar = `${Math.round(iv.min_gap_closed * 100)}%`;

const html = `<!doctype html><html><head><meta charset="utf-8"><style>
*{box-sizing:border-box}html,body{margin:0;width:1200px;height:630px;background:#fbfaf7;color:#1a1a1a}
body{padding:64px 72px;font-family:system-ui,"Segoe UI",Roboto,sans-serif;display:flex;flex-direction:column}
.k{font-size:20px;font-weight:600;letter-spacing:.1em;text-transform:uppercase;color:#5f5f5b}
h1{font-family:Charter,"Iowan Old Style",Cambria,Georgia,serif;font-size:76px;line-height:1.03;margin:18px 0 0;letter-spacing:-.015em;max-width:900px}
.row{display:flex;gap:28px;margin-top:auto}
.c{flex:1;border-top:4px solid #1a1a1a;padding-top:16px}
.n{font-family:Charter,"Iowan Old Style",Cambria,Georgia,serif;font-size:58px;font-weight:700;line-height:1}
.n small{font-size:24px;color:#5f5f5b;font-weight:600}
.t{font-size:21px;margin-top:10px;color:#1a1a1a;line-height:1.3}
.f{font-size:17px;color:#5f5f5b;margin-top:26px}
.dot{display:inline-block;width:14px;height:14px;border-radius:50%;margin-right:4px;vertical-align:-1px}
</style></head><body>
<div class="k"><span class="dot" style="background:#d4561c"></span><span class="dot" style="background:#2370cd"></span> Interpretability · pre-registered pilot · Qwen3-1.7B</div>
<h1>Does an AI carry a setback forward?</h1>
<div class="row">
<div class="c"><div class="n">${angle}</div><div class="t">Game setbacks and sad stories: almost unrelated directions</div></div>
<div class="c"><div class="n">${d}</div><div class="t">Signal lingers after the goal, probably from re-reading the log</div></div>
<div class="c"><div class="n">${gap} <small>/ ${bar} needed</small></div><div class="t">Erasing it fell short of the bar, so no causal claim</div></div>
</div>
<div class="f">Measures patterns of numbers inside a model. No claim that it has any experience.</div>
</body></html>`;

fs.writeFileSync(out, html);
console.log(`wrote ${out} (angle ${angle}, d ${d}, gap ${gap} / ${bar})`);
