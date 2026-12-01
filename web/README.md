# Functional-valence portfolio site (static web app)

A Vite + React + TypeScript single-page app with two parts:

- **The story** (`#/`): an editorial "explorable explanation" of the pilot for readers with no
  context. Every number in it is read at runtime from the verified `pilot` bundle
  (`src/lib/story.ts`); a missing value drops the number, never the sentence. The only
  hard-coded data is the toy scatter in the Method section, labelled "Illustration, not real
  data". Sections are deep-linkable as `#/?s=<section>` (`question`, `why`, `method`, `game`,
  `findings`, `rigour`, `related`, `next`, `about`).
- **Explore the data** (`#/explore/<view>`): the appendix with the full dashboard views
  (overview, directions, replay, recurrence, interventions, choices, heatmap, downloads), the
  bundle selector and a glossary. Old dashboard links (`#/<view>?bundle=...`) still work.

It displays the project's *results bundles* (`../results/<bundle>/`, see
`src/functional_valence/reporting/bundle_schema.py`). It is a fully static site: no server
code, no external network calls, no analytics, no web fonts (system font stacks only).

## Author details

All personal fields live in **`src/content/site.ts`** (`name`, `bio`, `github`, `linkedin`,
`repoUrl`, `reportUrl`). Empty strings are hidden on the page; an empty `name` is shown as
"the author" in the byline. Related-work references are in `src/content/references.ts`
(copied from `docs/REPORT.md` §7) and glossary definitions in `src/content/glossary.ts`.

## Sharing image

`public/og-image.png` (1200×630, referenced by the Open Graph tags in `index.html`) is a
typographic card whose numbers come from the pilot bundle. Regenerate it after new results
with `node scripts/og-card.mjs <out.html>` and a headless-browser screenshot (instructions in
the script header). The `og:image` URL is relative; set an absolute URL once the site has a
domain, as some link unfurlers require one.

## How data gets in

`scripts/sync-bundles.mjs` runs automatically before `npm run dev` and `npm run build`
(`predev` / `prebuild`). It:

1. finds every `../results/<name>/` directory that contains a `bundle.json`
   (override the root with `FV_RESULTS_ROOT=/path/to/results` or a CLI argument),
2. copies each bundle **byte-for-byte** into `public/bundles/<name>/`,
3. writes `public/bundles/index.json` listing each bundle (`dir`, `name`, `synthetic`,
   `created_at`, and the list of files present).

`public/bundles/` is generated and gitignored. In the browser the app fetches the files,
parses CSV / JSON / JSONL, and verifies every file listed in `bundle.json` with
`crypto.subtle.digest("SHA-256")` against the recorded hash (paths escaping the bundle are
rejected and never fetched). The verification result is shown under the header; per-file
status is on the Downloads tab. A missing or malformed section is shown as
"not run / not available" (with a warning for malformed files); nothing is invented.

A bundle with `"synthetic": true` gets a persistent red "SYNTHETIC — not a measurement"
banner and the same label on every chart (appendix only; the story always uses `pilot`). The
default appendix bundle is the first non-synthetic one.

## Develop

```bash
cd web
npm ci
npm run dev          # http://localhost:5173  (bundles re-synced on start)
```

Routes are hash-based (`#/`, `#/?s=<section>`, `#/explore/<view>?bundle=<dir>`), so the
build works on any static host without rewrites. The story and the appendix share one load
(and one sha256 verification) per bundle.

## Check

```bash
npm run typecheck    # tsc (strict)
npm run lint         # eslint
npm test             # vitest: parsers, sha256 verification/tamper detection, tolerant
                     # loading, replay state, status table, sync script (uses ../results),
                     # plus jsdom render tests: story numbers come from the bundle, no
                     # overclaiming phrases outside the disclaimers, synthetic banner rules
npm run build        # sync bundles + typecheck + vite build -> web/dist
npm run preview      # serve web/dist locally
```

## Deploy to Vercel

The repository root contains `vercel.json` (install `cd web && npm ci`, build
`cd web && npm run build`, output `web/dist`) and `.vercelignore` (keeps `runs/`, `.venv/`,
`hf-cache/`, `tests/`, `notebooks/` out of the upload). `results/` **must** be uploaded:
the build copies the bundles from it.

- Dashboard: *Add New → Project → Import* this Git repository. Keep the **Root Directory**
  as the repository root (the settings come from `vercel.json`). Every push builds a preview;
  the production branch deploys to production.
- CLI, from the repository root:

  ```bash
  npm i -g vercel      # once
  vercel               # preview deployment (first run links the project)
  vercel --prod        # production deployment
  ```

To publish new results: run the Python exporter to update `results/<bundle>/`, commit, and
redeploy. Bundle files are never edited by the web build, so their sha256 hashes stay valid.
