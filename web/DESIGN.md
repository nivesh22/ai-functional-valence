# Portfolio site design brief

## Goal
A portfolio piece that a reader with **no context** can follow in about 3 minutes, and that an AI-safety researcher can probe in depth. It should present the author as someone with sound AI-safety judgement. That comes from rigour, not from claims:
- careful framing;
- honest nulls;
- explicit confounds;
- pre-registration;
- refusing to overclaim about model "feelings".

Never claim consciousness, suffering or subjective experience. Never inflate a result. Every number shown comes from the verified bundle (`results/pilot`) at runtime, not hard-coded, except the illustrative toy example, which is labelled as an illustration.

## Audience layers
1. **Skimmer (30 s):** hero question, a one-line answer, three finding cards, and the "no claim of feelings" line.
2. **Curious reader (3–5 min):** the scrolling story, with every technical term explained inline (glossary tooltips) and one figure per idea.
3. **Expert (10+ min):** "For experts" expanders in each section (statistics, gates, CIs, run IDs); the "How I avoided fooling myself" section; the Explore-the-data appendix (the existing views); links to the report and code.

## Structure and routes (hash routing, static hosting)
- `#/`: the story (single long page).
- `#/explore/<view>`: the data appendix, which is the existing dashboard views (overview, directions, replay, recurrence, interventions, choices, heatmap, downloads), restyled to match.
- A sticky slim top bar holds the project title, section anchors (Question · Why it matters · Method · Game · Findings · Rigour · Next · About), an "Explore the data" button and a reading-progress line. Section anchors work as deep links (`#/?s=findings`, or another scheme that survives hash routing).

## Visual tone: editorial research
- Light by default; keep a dark mode that respects `prefers-color-scheme`, plus a toggle.
- Typography: serif headlines from a system stack (`Charter, "Iowan Old Style", "Source Serif Pro", Georgia, serif`); sans body from a system stack. **No web fonts from CDNs**, because the CSP is `default-src 'self'`.
- Measure: about 68 characters per line for prose. Figures may break out wider, Distill-style.
- Restrained palette:
  - one ink colour and one accent;
  - categorical colours only in figures, colour-blind safe, following the `dataviz` skill;
  - the setback condition is warm and the neutral condition cool, used consistently on every figure and in the game replay;
  - Direction A (emotion) and Direction B (game) each get a consistent hue across the whole site.
- Figures are the stars: each has a short title that states the takeaway ("The setback signal lingers after the goal is reached"), a caption, and a "data table" toggle.
- Motion is subtle and respects `prefers-reduced-motion`.

## The story: sections and copy
Copy below is the source of truth. Light edits for flow are fine; changing claims is not. `{…}` marks values read from the bundle.

### 1. Hero
- Kicker: "AI interpretability · pre-registered pilot"
- Title: **"Does an AI carry a setback forward?"**
- Dek: "I looked inside a small open language model (Qwen3-1.7B) to find the internal signal for 'that went badly', checked whether it shares anything with emotional language, measured whether it lingers after the task is done, and tried to switch it off."
- Three finding cards, each with a big number, one plain sentence and a link to its section:
  1. **"Different signals."** "Bad game news and sad stories are encoded along almost unrelated directions." Big number: angle **{arccos(cos) in degrees, ≈ 87°}** between them, with "90° = unrelated" as small text.
  2. **"It lingers, but probably because the model re-reads the history."** "After the goal is reached, the setback signal is still elevated." Big number: **+{d B primary, 0.38}** standard units, with a "not proof of memory" tag.
  3. **"Switching it off didn't work well enough to test causally."** "Removing the signal at the setback words closed at most {max gap closed, 25%} of the gap. My pre-registered bar was 50%, so I stopped." Big number: **{25%} / 50% needed**.
- Under the cards (small, important): "This measures patterns of numbers inside a model. It says nothing about whether the model feels anything, and the project makes no claim that it does."
- Byline: author name · date · "Read time ~5 min" · links to GitHub repo, technical report (`docs/REPORT.md` on GitHub) and "Explore the data".

### 2. Why this matters for AI safety
Short prose with three small cards:
- **Agents carry history.** "Language models increasingly act as agents over long tasks. If an internal 'that went badly' state persists and shapes later behaviour, we want to know, because it bears on reliability, on hidden influences on decisions, and on emerging questions about model welfare."
- **Outputs aren't enough.** "A model's self-reports about its 'feelings' are unreliable evidence in either direction. Interpretability lets us test claims against what is actually computed inside."
- **It is easy to fool yourself.** "It's easy to find a direction that looks like 'emotion' in a model. It is much harder to show it isn't just tracking wording, length or score. This project is as much about doing that carefully as about the answer."

### 3. How do you read a model's internal state? (Method explainer)
Three steps, each with a small figure:
1. **"Text becomes numbers."** A diagram: tokens → 28 layers → at each layer a list of {hidden size, 2,048} numbers (the *activation*). "I record these numbers at one fixed point, the last word of a standard closing sentence, so every input is measured the same way."
2. **"A direction is a learned contrast."** An *interactive toy illustration*, clearly labelled "Illustration, not real data": a 2-D scatter of blue (positive) and orange (negative) dots. The arrow from the positive average to the negative average is the *direction*. Hovering or dragging a point shows its *projection*: how far it sits along the arrow. Caption: "Real activations have 2,048 dimensions, not 2, but the idea is the same: average the 'bad' examples, subtract the average of the 'good' ones."
3. **"Test it on examples it has never seen."** Explain AUROC in one line: "If you pick one bad and one good example at random, how often does the bad one score higher? 50% is a coin flip; 100% is perfect." Note the three splits: discover, choose and test, with the test split looked at *once*.

Two directions:
- **Direction A (emotion):** from short everyday scenarios written in positive and negative versions, with no feeling words. Example pair: a bus arrives on time vs. the bus leaves without you. Use an actual template-style example if available in the bundle; otherwise write a clearly generic one.
- **Direction B (game):** from game moments where a setback happened vs. moments of success.

### 4. The game
- "A tiny 6×6 grid world. The agent walks around collecting 3 tokens. In the **setback** version, at one moment a token drops out of the bag and has to be collected again. In the **neutral** version the same moment passes without incident. Both versions end with the **same final score**, so any lingering difference can't be about winning or losing."
- Embed the **live side-by-side replay** (setback vs neutral, same seed): play/pause, step slider, seed shuffle, and the setback moment highlighted. Under it, the log line the model actually reads for that step (if available in the bundle; otherwise describe it).
- Note: "The model doesn't play the game. It reads a text log of the game, and I measure its internal state at each point."

### 5. Findings
Each experiment uses the same template:
- **Question** (one line);
- **What I did** (two or three lines);
- **Figure**, whose title is the takeaway;
- **Answer**, in plain English;
- an expander, "The fine print", for caveats;
- an expander, "For experts", for statistics, gates and run IDs.

**Experiment 1: Is a game setback encoded like a sad story? (H1)**
- Figure A, "Both signals become readable in the middle layers": AUROC by layer for A and B, with validation CI bands, test points at layer {18} and the chance line at 0.5.
- Figure B, "…but they point in almost unrelated directions": two arrows at the measured angle (≈ 87°), with reference ticks at 0° (identical) and 90° (unrelated). Small text: cos = {0.052}, which falls inside what random label shuffles produce (≤ {0.173}).
- Answer: "**No.** At the layer where both signals are clearest, the model encodes 'my game went badly' and 'this story is sad' in nearly unrelated ways. That's a real negative result, so the rest of the project treats them as two separate signals."
- Fine print: a bag-of-words model (word counts only) reaches {0.66} on emotion and {0.88} on the game, so the game signal is only modestly better than surface wording. Single model, single layer position.
- For experts: the gates table (CI lower bound, random-direction null, permutation p, confound baselines), cross-readouts, and v1 → v2 protocol history (v1 failed and is kept on record).

**Experiment 2: After the goal is reached, does the setback signal linger? (H2)**
- Figure, "The setback signal spikes, then stays elevated after the goal is reached": B trajectory (setback minus neutral, with 95% CIs) across baseline → event → resolution → c1…c4 → reset, with phases annotated in plain words (before, setback moment, recovery, after the goal ×4, fresh start). Show A as a faint line near 0. The before and fresh-start points are exactly 0, by construction: the inputs are identical, as a sanity check.
- Answer: "**Yes, the signal is still there afterwards**, about {0.38} standard units higher than in the neutral game, across {89} matched games."
- **"But here's the catch"** gets a visible callout, not hidden in an expander, because it's the most important honesty point: "The model re-reads the entire game log every time. The setback log contains extra lines about the dropped token. So the lingering signal may just be the model re-noticing those lines, not a 'memory' it carries. This design can't tell the two apart, which is why I ran Experiment 3." Include a small two-panel schematic: "stored state" vs "re-reading the history".
- Fine print: the length-matched subset (n = {8}) gives a similar value, but it's exploratory. The pilot is not powered for confirmatory claims.
- For experts: pre-specified endpoint, the sign-flip permutation p, the control |d| ≤ 1e-15, exclusions (11 of 100 seeds) and why they were excluded.

**Experiment 3: Can I switch the signal off at the source? (causal test)**
- Diagram: the setback words in the log, with an "eraser" applied to those words only, at layers 10–16, plus a **sham** eraser of equal strength pointing in an unrelated direction as a control. Then measure at layer 18.
- Figure, "Erasing it at the source barely dents the signal downstream": the gap closed vs dose (0.5×, 1×, 2×, 4×) with CIs and a bold dashed line at the **pre-registered 50% bar**.
- Answer: "**Not enough to test.** The edit worked in the right direction and scaled with strength, but even the strongest dose removed only {25%} of the signal. I had committed in advance to needing 50% before running the main causal study, so I stopped and made no causal claim."
- "What it hints at", clearly labelled as a hunch, not a result: "If erasing the signal at the source barely matters downstream, the later signal may be rebuilt from the words still in context. That fits the re-reading explanation from Experiment 2."
- Fine print: the model's fluency was unchanged (perplexity stable). A yes/no memory question turned out to be useless, because the model answered "yes" to everything, and a rule written before the data caught that.
- For experts: integrity checks (no-op exact, sham leakage at most 0.7%, weights unchanged), amendments A1–A3 made before data, and the dose table.

**Experiment 4, self-regulation:** a short greyed-out card: "Planned: would the model, given a choice, prefer to turn the signal down? This was gated on Experiment 3 working, so it wasn't run."

### 6. How I avoided fooling myself
This is the expertise showcase. A grid of 8–9 compact cards, each with an icon, a title, one plain sentence and an expert detail on hover or expand:
1. **Decided before looking:** analysis plans and pass/fail rules were fixed in config files and hashed before any data was collected.
2. **One look at the test set:** layer chosen on validation data; the test set was evaluated exactly once.
3. **Compared against chance:** random directions and shuffled labels give the bar to beat.
4. **Ruled out shortcuts:** length, step number, score and plain word counts were checked as alternative explanations.
5. **Sanity checks that must be exactly zero:** identical inputs gave differences of ~1e-16.
6. **A placebo for the brain edit:** every intervention was paired with an equal-strength edit in an unrelated direction.
7. **Kept the failures:** the first protocol (v1) failed and stays on record; it wasn't quietly re-scored.
8. **Stopped when the rule said stop:** Experiment 3's main study was not run, and no claim was made.
9. **Verifiable:** every number on this page is loaded from a results bundle whose fingerprints (sha256) are checked in your browser right now. Show the live verification status here.

### 7. What I'd do next
A short list:
- remove the confound with histories whose text is identical in length and content;
- a stronger, pre-registered intervention (all positions after the setback, more layers);
- replicate on larger models;
- only then, the self-regulation study.

Also a "Limitations at a glance" list: one 1.7B model; a pilot-scale sample; the CIs treat directions as fixed; directions are probes, not mechanisms.

### 8. About
Name, one-paragraph bio placeholder, links (GitHub, LinkedIn, repo, report), plus "Built with: PyTorch, Transformers, uv, React, D3; runs on a laptop GPU (RTX 4060, 8 GB)". All personal fields come from one file, `web/src/content/site.ts`. Empty fields are hidden.

### 9. Explore the data (appendix)
The existing views, restyled to the editorial theme, with a one-line plain-English intro at the top of each view. The bundle selector lives here only (the story always uses `pilot`). The synthetic demo keeps its red banner.

## Glossary (tooltips on first use, plus a glossary block in the appendix)
| Term | Definition |
|---|---|
| activation | the list of numbers a model computes for a piece of text at one layer |
| layer | one of the model's 28 processing stages |
| direction | an arrow in activation space learned from a good-vs-bad contrast |
| projection | how far an input points along a direction |
| AUROC | how reliably a score ranks bad above good (0.5 chance, 1 perfect) |
| confidence interval | the plausible range for the true value |
| pre-registration | fixing the analysis and decision rules before seeing the data |
| sham | a placebo edit of equal strength in an unrelated direction |
| confound | something else that differs between conditions and could explain the result |
| standard units | differences expressed relative to the signal's typical spread |

## Quality bar
- Responsive down to 360 px; figures stay legible on mobile, with simplified tick labels.
- Accessibility:
  - keyboard navigation everywhere;
  - expanders are `<details>` or proper ARIA;
  - figures have text alternatives and data tables;
  - contrast meets WCAG AA;
  - `prefers-reduced-motion` is respected.
- Performance: no new heavy dependencies, gzip JS ideally under 150 kB. Load the bundle once and share it across story and appendix.
- SEO and sharing: `<title>`, meta description, Open Graph tags, and a static `og-image.png` rendered from real data (e.g. the trajectory figure) or a typographic card.
- Content integrity: a unit test asserts that each story number is read from the bundle (e.g. render the story with the pilot bundle and check the hero shows the values computed from `recurrence/summary.json` and `intervention/dose.csv`).

---

## Revision 2: opening hook (replaces the §1 hero)
The reader's feedback was that the old hero gave the answers away before anyone cared, and that "carry a setback forward" was opaque. The new hero is a **hook, not a summary**: a short, well-crafted animation on black that sets up the question and stops before the answer.

### Concept: "Twins: same ending"
A faceless stick figure plays the game; a twin plays it without the setback; both finish equal; then we ask whether anything is different *inside*. This mirrors the real experimental design (matched setback and neutral games with the same final score). It is a metaphor: in the experiment a language model reads the game's text log. The Game section later says so.

### Copy
- Kicker: "AI interpretability · pre-registered pilot"
- H1: **"Same ending, different journey."**
- Dek: "Two AI game runs finish with the same score, but only one hit a setback on the way. Is there any trace of it left inside the model?"
- Supporting line: "I opened up a small open-source language model and measured the numbers inside it to find out."
- Call to action: "Scroll to look inside ↓"
- Secondary links: "Short on time? Skip to the answers" (goes to the findings summary), "Replay", and the byline (name · date · read time · Code · Report).
- **No result numbers in the hero.** The three finding cards move to the top of the Findings section as "Short on time? The three answers", unchanged otherwise.

### Storyboard (about 12 s; plays once per session)
Background is near-black (#0a0a0b); line art and text are off-white. Accents: setback = the site's warm orange, no setback = the site's cool blue. Ease everything: no linear motion except the falling token's gravity.

| Time | Beat |
|---|---|
| 0.0–1.2 s | Black. A faint 6×6 grid draws itself in (stroke draw-on, staggered). A mono caption types in at the lower left: "A tiny game: collect three tokens." |
| 1.2–5.0 s | A stick figure enters and walks cell to cell along a fixed route. It collects token 1, which glides into a small bag at its hip with a soft glow pulse; the counter at top-right reads "1/3". It then collects token 2 ("2/3"). |
| 5.0–6.6 s | **Setback.** A token slips out of the bag, falls with gravity, gives one small bounce and rolls into a neighbouring cell. The counter ticks back to "1/3" in warm orange, and the caption reads "A token drops out of the bag." The figure stops for 0.4 s (no facial or body emotion, just a stop), turns, walks back and re-collects it ("2/3"). |
| 6.6–8.4 s | It collects the third token ("3/3") and reaches the goal cell, which is outlined. Caption: "Goal reached. Final score: 3." |
| 8.4–10.0 s | Split. The first run slides left and is labelled "with a setback", with a warm underline. A twin fades in on the right, labelled "without", with a cool underline, and replays the same route at about 2× speed with no slip, ending "3/3". |
| 10.0–12.0 s | The grids dissolve. Both figures stand still side by side. Above each head a thin column of monospaced numbers rises and flickers; the digits change deterministically and look alike at a glance. The line "Same score. Same ending." fades in, then the hero copy reveals (kicker, H1, dek, supporting line, call to action). The call-to-action arrow gently bobs. |
| After | It holds the final frame. The number columns keep a very slow flicker, which pauses when the hero is offscreen or the tab is hidden. |

### Craft requirements (it must not feel like a template or "AI slop")
- **Walk cycle:** real procedural kinematics. Leg swing, knee bend, counter-swinging arms, a subtle head bob, and step cadence tied to travel distance so the feet don't slide. Include turn-around and idle poses.
- **Line art:** one consistent stroke weight with round caps and joins, crisp at any DPI (SVG). Proportions are tuned by eye, not default primitives.
- **Timing:** anticipation and settle on starts and stops; the token pickup has a short squash/glow. The fall uses gravity and one damped bounce.
- **Engine:** a deterministic timeline function `state(t)`. All motion is derived from `t`, with no accumulated drift, driven by `requestAnimationFrame`. **No new dependencies** (CSP is `default-src 'self'`).
- **Controls:**
  - a "Skip intro" button, top-right, also triggered by Esc;
  - Replay;
  - after the first play, return visits in the same session (sessionStorage) show the final frame with Replay available;
  - `prefers-reduced-motion` shows the final frame statically.
- **QA hook:** the URL parameter `#/?hook=<seconds>` freezes the hook at that time, for screenshots and tests.
- **Layout:** full viewport height (`100svh`) and responsive. On mobile the twins stay side by side but scale down, and captions wrap cleanly.
- **Nav:** over the hero the top bar is transparent on dark, or hidden until the reader scrolls past the hero. The transition from the black hero into the light editorial story is a clean edge or a short gradient. Dark mode stays consistent.
- **Accessibility:**
  - the animation is `aria-hidden`, and the hero copy is real text, readable without the animation;
  - a visually hidden summary of the animation is provided;
  - controls are focusable and labelled;
  - nothing flashes more than 3 times per second.
- **Sharing:** update `<title>`, `og:title` and `twitter:title` to "Same ending, different journey", and regenerate `og-image.png` with the new headline and dek (no result numbers).
