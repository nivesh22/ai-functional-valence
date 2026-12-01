#!/usr/bin/env node
// Writes the 1200x630 Open Graph card (HTML) for the opening hook: the headline, the dek and the
// two twins. It deliberately shows no result numbers (the hero is a hook, not a summary).
// Render it to public/og-image.png with any headless browser, e.g.:
//
//   node scripts/og-card.mjs /tmp/og.html
//   msedge --headless=new --disable-gpu --hide-scrollbars --window-size=1200,630 \
//          --screenshot=public/og-image.png file:///tmp/og.html
//
// The PNG is committed; this script only exists so the card can be regenerated.

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const out = process.argv[2] ?? path.join(here, "..", "og-card.html");

// colours mirror src/theme.ts (dark palette) and the hook's background
const BG = "#0a0a0b";
const INK = "#ecebe8";
const INK2 = "#b4b3ae";
const INK3 = "#8d8c88";
const WARM = "#e76624";
const COOL = "#338ced";

/** a faceless front-view stick figure standing on (x, y), height 150 */
const figure = (x, y) => `
  <g transform="translate(${x} ${y})" fill="none" stroke="${INK}" stroke-width="4.2" stroke-linecap="round" stroke-linejoin="round">
    <path d="M-11 0 L-6 -66 M11 0 L6 -66" />
    <path d="M0 -64 L0 -118" />
    <path d="M-5 -112 L-15 -84 L-18 -60 M5 -112 L15 -84 L18 -60" />
    <circle cx="0" cy="-134" r="15" fill="${BG}" />
    <rect x="-26" y="-70" width="13" height="12" rx="4" fill="${BG}" stroke-width="3.2" />
  </g>`;

const column = (x, y, vals) =>
  vals
    .map((v, i) => `<text x="${x}" y="${y - i * 19}" text-anchor="middle" fill="${INK}" opacity="${(0.8 - i * 0.1).toFixed(2)}">${v}</text>`)
    .join("");

const html = `<!doctype html><html><head><meta charset="utf-8"><style>
*{box-sizing:border-box}html,body{margin:0;width:1200px;height:630px;background:${BG};color:${INK}}
body{padding:64px 72px;font-family:system-ui,"Segoe UI",Roboto,sans-serif;display:flex;gap:40px;align-items:center}
.l{flex:1}
.k{font-size:18px;font-weight:600;letter-spacing:.12em;text-transform:uppercase;color:${INK3}}
h1{font-family:Charter,"Iowan Old Style",Cambria,Georgia,serif;font-size:72px;line-height:1.02;margin:18px 0 24px;letter-spacing:-.02em}
p{font-family:Charter,"Iowan Old Style",Cambria,Georgia,serif;font-size:27px;line-height:1.42;margin:0;color:${INK};max-width:620px}
.s{font-family:ui-monospace,"Cascadia Mono",Consolas,monospace;font-size:17px;letter-spacing:.05em;color:${INK2};margin-top:26px}
svg text{font-family:ui-monospace,"Cascadia Mono",Consolas,monospace;font-size:15px}
.lab{font-family:system-ui,"Segoe UI",sans-serif;font-size:19px;font-weight:600}
</style></head><body>
<div class="l">
<div class="k">AI interpretability · pre-registered pilot</div>
<h1>Same ending, different journey.</h1>
<p>Two AI game runs finish with the same score, but only one hit a setback on the way. Is there any trace of it left inside the model?</p>
</div>
<svg width="330" height="470" viewBox="0 0 330 470" aria-hidden="true">
  ${column(85, 200, ["−0.71", "+1.06", "−1.42", "+0.19", "−0.93", "+1.64", "−0.27"])}
  ${column(245, 200, ["+0.64", "−1.18", "+0.31", "−0.82", "+1.47", "−0.09", "+0.92"])}
  ${figure(85, 372)}
  ${figure(245, 372)}
  <text class="lab" x="85" y="410" text-anchor="middle" fill="${INK}">with a setback</text>
  <line x1="18" x2="152" y1="420" y2="420" stroke="${WARM}" stroke-width="3.5" stroke-linecap="round" />
  <text class="lab" x="245" y="410" text-anchor="middle" fill="${INK}">without</text>
  <line x1="208" x2="282" y1="420" y2="420" stroke="${COOL}" stroke-width="3.5" stroke-linecap="round" />
  <text x="165" y="462" text-anchor="middle" fill="${INK2}" style="font-size:16px;letter-spacing:.05em">Same score. Same ending.</text>
</svg>
</body></html>`;

fs.writeFileSync(out, html);
console.log(`wrote ${out}`);
