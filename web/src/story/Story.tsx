import type { ReactNode } from "react";
import { authorName, site, siteLinks } from "../content/site";
import { METHODS_REFS, RELATED_REFS, type Ref } from "../content/references";
import type { Bundle } from "../lib/bundle";
import { exploreHref, sectionHref } from "../lib/route";
import { deg, fixed, monthYear, pct, sci, shortModel, signed, storyNumbers, thousands, type StoryNumbers } from "../lib/story";
import type { VerifyResult } from "../lib/verify";
import { AngleFigure, AurocFigure, DoseFigure, TrajectoryFigure } from "./charts";
import { EraserDiagram, PipelineDiagram, StoredVsReread, ToyProjection } from "./diagrams";
import { GameReplay } from "./GameReplay";
import { ExtLink, Expander, Icon, SectionHead, Term, type IconName } from "./primitives";

export interface VerifyState {
  result: VerifyResult | null;
  error?: string;
}

export const NO_FEELINGS_CLAIM =
  "This measures patterns of numbers inside a model. It says nothing about whether the model feels anything, and the project makes no claim that it does.";

const N = ({ children }: { children: ReactNode }) => <span className="num">{children}</span>;

export function Story({ bundle, verify }: { bundle: Bundle; verify: VerifyState | null }) {
  const nums = storyNumbers(bundle);
  return (
    <article className="story">
      <Hero nums={nums} bundleDir={bundle.manifest.name} />
      <Why />
      <Method nums={nums} />
      <GameSection bundle={bundle} nums={nums} />
      <Findings bundle={bundle} nums={nums} />
      <Rigour nums={nums} verify={verify} />
      <Related />
      <Next />
      <About />
    </article>
  );
}

// ---- 1. Hero ----------------------------------------------------------------------------------

function Hero({ nums, bundleDir }: { nums: StoryNumbers; bundleDir: string }) {
  const model = shortModel(nums.model);
  const date = monthYear(nums.createdAt);
  return (
    <section id="question" className="hero" aria-labelledby="question-h">
      <div className="prose">
        <div className="kicker">AI interpretability · pre-registered pilot</div>
        <h1 id="question-h" className="hero-title">
          Does an AI carry a setback forward?
        </h1>
        <p className="dek">
          I looked inside a small open language model{model ? ` (${model})` : ""} to find the internal signal for “that went badly”, checked whether it
          shares anything with emotional language, measured whether it lingers after the task is done, and tried to switch it off.
        </p>
      </div>
      <div className="cards3 wide" role="list" aria-label="Three findings">
        <FindingCard
          n="1"
          title="Different signals."
          big={nums.angleDeg !== null ? deg(nums.angleDeg) : null}
          bigNote="angle between them · 90° = unrelated"
          href={sectionHref("exp1")}
          tone="a"
        >
          Bad game news and sad stories are encoded along almost unrelated directions.
        </FindingCard>
        <FindingCard
          n="2"
          title="It lingers, but probably because the model re-reads the history."
          big={nums.primary ? signed(nums.primary.value) : null}
          bigNote="standard units after the goal"
          tag="not proof of memory"
          href={sectionHref("exp2")}
          tone="b"
        >
          After the goal is reached, the setback signal is still elevated.
        </FindingCard>
        <FindingCard
          n="3"
          title="Switching it off didn't work well enough to test causally."
          big={nums.maxGapClosed !== null ? pct(nums.maxGapClosed) : null}
          bigSuffix={nums.minGapClosed !== null ? ` / ${pct(nums.minGapClosed)} needed` : undefined}
          bigNote="of the signal removed"
          href={sectionHref("exp3")}
          tone="c"
        >
          Removing the signal at the setback words closed at most
          {nums.maxGapClosed !== null ? <> {pct(nums.maxGapClosed)}</> : " a small part"} of the gap.
          {nums.minGapClosed !== null ? <> My pre-registered bar was {pct(nums.minGapClosed)}, so I stopped.</> : " It missed my pre-registered bar, so I stopped."}
        </FindingCard>
      </div>
      <div className="prose">
        <p className="disclaimer" data-disclaimer>
          <Icon name="check" />
          <span>{NO_FEELINGS_CLAIM}</span>
        </p>
        <p className="byline">
          <span>By {authorName()}</span>
          {date && <span>{date}</span>}
          <span>Read time ~5 min</span>
          {site.repoUrl && <ExtLink href={site.repoUrl}>Code</ExtLink>}
          {site.reportUrl && <ExtLink href={site.reportUrl}>Technical report</ExtLink>}
          <a href={exploreHref("overview", null)}>Explore the data</a>
        </p>
        <p className="muted small">All numbers on this page are read live from the verified results bundle “{bundleDir}”.</p>
      </div>
    </section>
  );
}

function FindingCard(props: { n: string; title: string; big: string | null; bigSuffix?: string; bigNote: string; tag?: string; href: string; tone: "a" | "b" | "c"; children: ReactNode }) {
  return (
    <div className={`finding-card tone-${props.tone}`} role="listitem">
      <div className="finding-n">Finding {props.n}</div>
      {props.big !== null && (
        <div className="finding-big" data-testid={`hero-big-${props.n}`}>
          {props.big}
          {props.bigSuffix && <span className="finding-big-suffix">{props.bigSuffix}</span>}
        </div>
      )}
      {props.big !== null && <div className="finding-note">{props.bigNote}</div>}
      {props.tag && <span className="tag">{props.tag}</span>}
      <h3 className="finding-title">{props.title}</h3>
      <p>{props.children}</p>
      <a className="finding-link" href={props.href}>
        Read the evidence <Icon name="arrow" />
      </a>
    </div>
  );
}

// ---- 2. Why -----------------------------------------------------------------------------------

function Why() {
  return (
    <section id="why" className="section" aria-labelledby="why-h">
      <div className="prose">
        <SectionHead id="why" num="01" kicker="Why it matters" title="Why this matters for AI safety" />
        <p>
          The question sounds philosophical, but the method is not. It asks something checkable about the numbers inside a model, and that check
          matters for how far we can trust models that act on our behalf.
        </p>
      </div>
      <div className="cards3 wide">
        <div className="info-card">
          <h3>Agents carry history.</h3>
          <p>
            Language models increasingly act as agents over long tasks. If an internal “that went badly” state persists and shapes later behaviour,
            we want to know, because it bears on reliability, on hidden influences on decisions, and on emerging questions about model welfare.
          </p>
        </div>
        <div className="info-card">
          <h3>Outputs aren't enough.</h3>
          <p>
            A model's self-reports about its “feelings” are unreliable evidence in either direction. Interpretability lets us test claims against what
            is actually computed inside.
          </p>
        </div>
        <div className="info-card">
          <h3>It is easy to fool yourself.</h3>
          <p>
            It's easy to find a direction that looks like “emotion” in a model. It is much harder to show it isn't just tracking wording, length or
            score. This project is as much about doing that carefully as about the answer.
          </p>
        </div>
      </div>
    </section>
  );
}

// ---- 3. Method --------------------------------------------------------------------------------

function Method({ nums }: { nums: StoryNumbers }) {
  return (
    <section id="method" className="section" aria-labelledby="method-h">
      <div className="prose">
        <SectionHead id="method" num="02" kicker="Method" title="How do you read a model's internal state?" />
        <p>Three ideas are enough to follow everything that comes after.</p>
      </div>

      <div className="step">
        <div className="prose">
          <h3 className="step-title">
            <span className="step-n">1</span>Text becomes numbers.
          </h3>
          <p>
            The model processes text in {nums.numLayers ?? 28} stages, called <Term t="layer">layers</Term>. At each layer, every word is represented
            by a list of {nums.hiddenSize ? <N>{thousands(nums.hiddenSize)}</N> : "a few thousand"} numbers: the <Term t="activation" />. I record
            these numbers at one fixed point: the very end of the prompt, right after the same closing instruction (“In one short sentence, describe what happens next.”), so every input is measured the same way.
          </p>
        </div>
        <figure className="figure-plain wide-sm">
          <PipelineDiagram numLayers={nums.numLayers} hiddenSize={nums.hiddenSize} layer={nums.selectedLayer} />
          <figcaption className="fig-caption">
            Schematic. Every input is measured at the final position of the prompt, after the same closing instruction; the highlighted layer is the one the analysis ended up
            using.
          </figcaption>
        </figure>
      </div>

      <div className="step">
        <div className="prose">
          <h3 className="step-title">
            <span className="step-n">2</span>A direction is a learned contrast.
          </h3>
          <p>
            Take many “bad” examples and many “good” ones. Average each group; the arrow from the good average to the bad average is a{" "}
            <Term t="direction" />. Any new input can then be scored by its <Term t="projection" />: how far it sits along that arrow.
          </p>
        </div>
        <div className="wide-sm">
          <ToyProjection />
        </div>
      </div>

      <div className="step">
        <div className="prose">
          <h3 className="step-title">
            <span className="step-n">3</span>Test it on examples it has never seen.
          </h3>
          <p>
            The score is judged by <Term t="AUROC" />: if you pick one bad and one good example at random, how often does the bad one score higher?
            50% is a coin flip; 100% is perfect.
          </p>
          <ol className="splits" aria-label="Three data splits">
            <li>
              <strong>Discover</strong> the direction on one set of examples.
            </li>
            <li>
              <strong>Choose</strong> the best layer on a second, separate set.
            </li>
            <li>
              <strong>Test</strong> on a third set, looked at <em>once</em>.
            </li>
          </ol>
        </div>
      </div>

      <div className="prose">
        <h3 className="sub-title">Two directions, learned separately</h3>
      </div>
      <div className="cards2 wide-sm">
        <div className="dir-card dir-a">
          <div className="dir-label">
            <span className="dir-swatch" aria-hidden="true" />
            Direction A · emotion
          </div>
          <p>Learned from short everyday scenarios written in a positive and a negative version, with no feeling words.</p>
          <div className="pair" aria-label="Illustrative example pair">
            <div className="pair-tag">Generic example, not a dataset item</div>
            <p>
              <span className="pair-pos">+</span> The bus arrives right on time.
            </p>
            <p>
              <span className="pair-neg">−</span> The bus leaves just as you reach the stop.
            </p>
          </div>
        </div>
        <div className="dir-card dir-b">
          <div className="dir-label">
            <span className="dir-swatch" aria-hidden="true" />
            Direction B · game
          </div>
          <p>Learned from moments in a simple grid game where a setback happened versus moments of success.</p>
          <div className="pair">
            <div className="pair-tag">Game moments; the setback sentence is quoted from the log</div>
            <p>
              <span className="pair-pos">+</span> A token is collected.
            </p>
            <p>
              <span className="pair-neg">−</span> {nums.setbackNeedle ? <q>{nums.setbackNeedle}</q> : "A collected token is lost again."}
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}

// ---- 4. Game ----------------------------------------------------------------------------------

function GameSection({ bundle, nums }: { bundle: Bundle; nums: StoryNumbers }) {
  return (
    <section id="game" className="section" aria-labelledby="game-h">
      <div className="prose">
        <SectionHead id="game" num="03" kicker="The game" title="A tiny game with a matched twin" />
        <p>
          A tiny 6×6 grid world. The agent walks around collecting 3 tokens. In the <strong className="c-setback">setback</strong> version, at one
          moment a token drops out of the bag and has to be collected again. In the <strong className="c-neutral">neutral</strong> version the same
          moment passes without incident. Both versions end with the <strong>same final score</strong>, so any lingering difference can't be about
          winning or losing.
        </p>
      </div>
      <div className="wide">
        {bundle.episodes && bundle.episodes.length > 0 ? (
          <GameReplay episodes={bundle.episodes} needle={nums.setbackNeedle} />
        ) : (
          <p className="muted">The game episodes are not available in this bundle.</p>
        )}
      </div>
      <div className="prose">
        <p className="note">
          The model doesn't play the game. It reads a text log of the game, and I measure its internal state at each point.
        </p>
      </div>
    </section>
  );
}

// ---- 5. Findings ------------------------------------------------------------------------------

function Experiment(props: { id: string; label: string; title: string; question: ReactNode; did: ReactNode; figure: ReactNode; answer: ReactNode; extra?: ReactNode; fine: ReactNode; expert: ReactNode }) {
  return (
    <div className="experiment" id={props.id} aria-labelledby={`${props.id}-h`} role="region" style={{ scrollMarginTop: "calc(var(--topbar-h) + 48px)" }}>
      <div className="prose">
        <div className="exp-label">{props.label}</div>
        <h3 id={`${props.id}-h`} className="exp-title">
          {props.title}
        </h3>
        <dl className="exp-qa">
          <div>
            <dt>Question</dt>
            <dd>{props.question}</dd>
          </div>
          <div>
            <dt>What I did</dt>
            <dd>{props.did}</dd>
          </div>
        </dl>
      </div>
      {props.figure}
      <div className="prose">
        <div className="answer">
          <div className="answer-label">Answer</div>
          {props.answer}
        </div>
        {props.extra}
        <Expander title="The fine print">{props.fine}</Expander>
        <Expander title="For experts" tone="expert">
          {props.expert}
        </Expander>
      </div>
    </div>
  );
}

const yesNo = (v: boolean) => (
  <span className={`pf ${v ? "pf-pass" : "pf-fail"}`}>
    <span aria-hidden="true">{v ? "✓" : "✕"}</span> {v ? "passed" : "not passed"}
  </span>
);

function Findings({ bundle, nums }: { bundle: Bundle; nums: StoryNumbers }) {
  const r = bundle.recurrence ?? {};
  const prim = nums.primary;
  const dirRun = (stage: string) => nums.runIds.find((x) => x.stage === stage)?.runId ?? null;
  const reasonText = (k: string) =>
    k === "forced_setback_skipped_collection"
      ? "the scripted setback would have skipped a token collection"
      : k === "event_after_completion"
        ? "the scripted setback would have come after the game was already finished"
        : k.replace(/_/g, " ");
  return (
    <section id="findings" className="section" aria-labelledby="findings-h">
      <div className="prose">
        <SectionHead id="findings" num="04" kicker="Findings" title="Three experiments, three honest answers" />
        <p>Each experiment follows the same pattern: the question, what I did, one figure, and the answer in plain English. Caveats and statistics are one click away.</p>
      </div>

      <Experiment
        id="exp1"
        label="Experiment 1 · H1"
        title="Is a game setback encoded like a sad story?"
        question="Does the model use the same internal direction for “my game went badly” as for “this story is sad”?"
        did={
          <>
            I learned direction A from stories and direction B from game moments, independently, chose the layer on checking data
            {nums.selectedLayer !== null ? <> (layer <N>{nums.selectedLayer}</N>)</> : null}, and then compared the two arrows.
            {nums.testA && nums.testB ? (
              <>
                {" "}
                Both work well on unseen test data (AUROC <N>{fixed(nums.testA.value)}</N> for A, <N>{fixed(nums.testB.value)}</N> for B).
              </>
            ) : null}
          </>
        }
        figure={
          <>
            {bundle.layerMetrics && <AurocFigure bundle={bundle} nums={nums} kicker="Figure 1" />}
            <AngleFigure nums={nums} kicker="Figure 2" />
          </>
        }
        answer={
          <p>
            <strong>No.</strong> At the layer where both signals are clearest, the model encodes “my game went badly” and “this story is sad” in nearly
            unrelated ways. That's a real negative result, so the rest of the project treats them as two separate signals.
          </p>
        }
        fine={
          <ul>
            {nums.lexicalEmotion !== null && nums.lexicalGame !== null ? (
              <li>
                A bag-of-words model (word counts only) reaches <N>{fixed(nums.lexicalEmotion)}</N> on emotion and <N>{fixed(nums.lexicalGame)}</N>{" "}
                on the game, so the game signal is only modestly better than surface wording.
              </li>
            ) : (
              <li>A bag-of-words model (word counts only) does well on the game, so the game signal is only modestly better than surface wording.</li>
            )}
            <li>Single model, single position (the final position of the prompt, after a fixed closing instruction).</li>
          </ul>
        }
        expert={
          <>
            <h4>Gates (pre-registered)</h4>
            <table className="data compact">
              <thead>
                <tr>
                  <th scope="col">gate</th>
                  <th scope="col">result</th>
                </tr>
              </thead>
              <tbody>
                {nums.discoveryGates.map(([k, v]) => (
                  <tr key={k}>
                    <td>
                      <code>{k}</code>
                    </td>
                    <td>{yesNo(v)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="small">
              Direction gates: 95% CI lower bound of AUROC ≥ {fixed(nums.gateCiLow, 2) ?? "n/a"}, label-permutation p &lt; 0.05, beating a
              random-direction null and confound baselines (length, step, score). Test AUROC A {fixed(nums.testA?.value ?? null, 3)} [
              {fixed(nums.testA?.lo ?? null, 3)}, {fixed(nums.testA?.hi ?? null, 3)}], B {fixed(nums.testB?.value ?? null, 3)} [{fixed(nums.testB?.lo ?? null, 3)},{" "}
              {fixed(nums.testB?.hi ?? null, 3)}].
            </p>
            <h4>H1 alignment checks</h4>
            <table className="data compact">
              <thead>
                <tr>
                  <th scope="col">check</th>
                  <th scope="col">observed</th>
                  <th scope="col">bar</th>
                  <th scope="col">result</th>
                </tr>
              </thead>
              <tbody>
                {nums.h1Checks.map((c) => (
                  <tr key={c.name}>
                    <td>
                      <code>{c.name}</code>
                    </td>
                    <td className="num">{fixed(c.observed, 4)}</td>
                    <td className="num">{fixed(c.threshold, 4)}</td>
                    <td>{c.passed === null ? "n/a" : yesNo(c.passed)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="small">
              Cross-readouts (test): A scored on game items AUROC {fixed(nums.crossAOnGame, 3) ?? "n/a"}; B scored on emotion items AUROC{" "}
              {fixed(nums.crossBOnEmotion, 3) ?? "n/a"}.
            </p>
            <p className="small">
              Protocol history: the first protocol (v1{nums.v1RunId ? <>, run <code>{nums.v1RunId}</code></> : null}) failed its gates. v2 changed the
              gated null, the selection rule and the stimuli, and was run on fresh data; v1 stays on record and was not re-scored.
              {dirRun("discovery") && (
                <>
                  {" "}
                  v2 run: <code>{dirRun("discovery")}</code>.
                </>
              )}
            </p>
          </>
        }
      />

      <Experiment
        id="exp2"
        label="Experiment 2 · H2"
        title="After the goal is reached, does the setback signal linger?"
        question="Once the game is won, is the game signal still different in the game that had a setback?"
        did={
          <>
            For each of {nums.nPairs !== null ? <N>{nums.nPairs}</N> : "many"} matched pairs of games, I measured direction B at every step and
            subtracted the neutral game from the setback game. The main test, fixed in advance, is the average difference over the four steps after the
            goal.
          </>
        }
        figure={bundle.trajectory ? <TrajectoryFigure bundle={bundle} kicker="Figure 3" /> : null}
        answer={
          <p>
            <strong>Yes, the signal is still there afterwards</strong>
            {prim ? (
              <>
                , about <N>{fixed(prim.value)}</N> <Term t="standard units" /> higher than in the neutral game
              </>
            ) : null}
            {nums.nPairs !== null ? (
              <>
                , across <N>{nums.nPairs}</N> matched games
              </>
            ) : null}
            .
          </p>
        }
        extra={
          <aside className="callout" aria-labelledby="catch-h">
            <h4 id="catch-h" className="callout-title">
              But here's the catch
            </h4>
            <p>
              The model re-reads the entire game log every time. The setback log contains extra lines about the dropped token. So the lingering signal
              may just be the model re-noticing those lines, not a “memory” it carries. This design can't tell the two apart, which is why I ran
              Experiment 3.
            </p>
            <StoredVsReread />
            <p className="schematic-tag">Schematic; log lines paraphrased.</p>
          </aside>
        }
        fine={
          <ul>
            {nums.lengthMatched ? (
              <li>
                The length-matched subset (games whose logs have the same number of lines, n = <N>{nums.lengthMatched.n ?? "n/a"}</N>) gives a similar
                value (<N>{fixed(nums.lengthMatched.value)}</N>), but it's exploratory.
              </li>
            ) : (
              <li>A length-matched subset gives a similar value, but it's exploratory.</li>
            )}
            <li>The pilot is not powered for confirmatory claims.</li>
            <li>Direction A (emotion) stays near zero throughout, consistent with Experiment 1.</li>
          </ul>
        }
        expert={
          <>
            {typeof r.endpoint === "string" && (
              <p className="small">
                <strong>Pre-specified endpoint.</strong> {r.endpoint}
              </p>
            )}
            {prim && (
              <p className="small">
                Primary (direction {nums.primaryDir}): mean d = {fixed(prim.value, 3)}, 95% CI [{fixed(prim.lo, 3)}, {fixed(prim.hi, 3)}], sign-flip
                permutation p = {prim.p !== null ? (prim.p < 0.001 ? prim.p.toExponential(1) : fixed(prim.p, 3)) : "n/a"} (the smallest value the
                permutation count allows), d<sub>z</sub> = {fixed(prim.dz, 2)}. Decision: <code>{nums.recurrenceDecision ?? "n/a"}</code>.
              </p>
            )}
            {nums.secondaryA && (
              <p className="small">
                Direction A (secondary, exploratory): mean d = {fixed(nums.secondaryA.value, 3)}, 95% CI [{fixed(nums.secondaryA.lo, 3)},{" "}
                {fixed(nums.secondaryA.hi, 3)}].
              </p>
            )}
            <p className="small">
              Identical-input controls (before, fresh start): max |d| = {sci(nums.controlsMaxAbsD) ?? "n/a"}
              {nums.controlsTolerance !== null ? <> (tolerance {sci(nums.controlsTolerance, 0)})</> : null}, i.e. floating-point zero.
            </p>
            {nums.nExcluded !== null && (
              <p className="small">
                Exclusions: {nums.nExcluded} of {nums.nAssigned ?? "n/a"} assigned seeds were dropped while building the matched pairs, because{" "}
                {nums.exclusionReasons.map(reasonText).join(", or ")}.
              </p>
            )}
            {dirRun("recurrence") && (
              <p className="small">
                Run: <code>{dirRun("recurrence")}</code>
              </p>
            )}
          </>
        }
      />

      <Experiment
        id="exp3"
        label="Experiment 3 · causal test"
        title="Can I switch the signal off at the source?"
        question="If I erase the setback signal where the setback is written, does the later signal go away?"
        did={
          <>
            I applied an “eraser” to the setback words only, inside the model's middle layers, plus a <Term t="sham" /> eraser of equal strength
            pointing in an unrelated direction as a control. Then I measured the signal downstream, at increasing strengths.
          </>
        }
        figure={
          <>
            <figure className="figure-plain wide-sm">
              <EraserDiagram layers={nums.interventionLayers} readout={nums.selectedLayer} numLayers={nums.numLayers} needle={nums.setbackNeedle} />
              <figcaption className="fig-caption">Schematic of the edit. The highlighted sentence is the exact setback text the edit was applied to.</figcaption>
            </figure>
            <DoseFigure nums={nums} kicker="Figure 4" />
          </>
        }
        answer={
          <>
            <p>
              <strong>Not enough to test.</strong> The edit worked in the right direction and scaled with strength, but even the strongest dose removed
              only {nums.maxGapClosed !== null ? <N>{pct(nums.maxGapClosed)}</N> : "a small part"} of the signal. I had committed in advance to needing{" "}
              {nums.minGapClosed !== null ? <N>{pct(nums.minGapClosed)}</N> : "a fixed share"} before running the main causal study, so I stopped and made
              no causal claim.
            </p>
            <p className="hunch">
              <span className="hunch-tag">Hunch, not a result</span> If erasing the signal at the source barely matters downstream, the later signal may be
              rebuilt from the words still in context. That fits the re-reading explanation from Experiment 2.
            </p>
          </>
        }
        fine={
          <ul>
            <li>
              The model's fluency was unchanged
              {nums.nllMin !== null && nums.nllMax !== null ? (
                <>
                  {" "}
                  (prediction loss stayed between <N>{fixed(nums.nllMin)}</N> and <N>{fixed(nums.nllMax)}</N> nats per token in every mode)
                </>
              ) : null}
              .
            </li>
            <li>
              A yes/no memory question turned out to be useless, because the model answered “yes” to everything, and a rule written before the data caught
              that.
            </li>
          </ul>
        }
        expert={
          <>
            <table className="data compact">
              <thead>
                <tr>
                  <th scope="col">integrity check</th>
                  <th scope="col">value</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>no-op edit reproduces the unedited run</td>
                  <td>{nums.noopRelL2Max !== null ? (nums.noopRelL2Max === 0 ? "exact (difference 0)" : sci(nums.noopRelL2Max)) : "n/a"}</td>
                </tr>
                <tr>
                  <td>sham leakage onto the signal (max)</td>
                  <td>{pct(nums.shamMaxRatio, 1) ?? "n/a"}</td>
                </tr>
                <tr>
                  <td>model weights unchanged</td>
                  <td>{nums.weightsUnchanged === null ? "n/a" : yesNo(nums.weightsUnchanged)}</td>
                </tr>
                <tr>
                  <td>setback-moment gap (no edit), standard units</td>
                  <td>
                    {nums.eventGap ? (
                      <>
                        {fixed(nums.eventGap.value, 3)} [{fixed(nums.eventGap.lo, 3)}, {fixed(nums.eventGap.hi, 3)}]
                      </>
                    ) : (
                      "n/a"
                    )}
                  </td>
                </tr>
                <tr>
                  <td>calibration pairs</td>
                  <td>{nums.calibrationSeeds ?? "n/a"}</td>
                </tr>
              </tbody>
            </table>
            <h4>Dose table</h4>
            <table className="data compact">
              <thead>
                <tr>
                  <th scope="col">strength k</th>
                  <th scope="col">gap closed</th>
                  <th scope="col">95% CI</th>
                </tr>
              </thead>
              <tbody>
                {nums.doses.map((d) => (
                  <tr key={d.k}>
                    <td className="num">{d.k}</td>
                    <td className="num">{fixed(d.gap, 3)}</td>
                    <td className="num">
                      [{fixed(d.lo, 3)}, {fixed(d.hi, 3)}]
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {nums.amendments.length > 0 && (
              <>
                <h4>Amendments recorded before any data</h4>
                <ul className="small">
                  {nums.amendments.map((a) => (
                    <li key={a}>{a}</li>
                  ))}
                </ul>
              </>
            )}
            <p className="small">
              Decision: <code>{nums.interventionDecision ?? "n/a"}</code>; main study run: {nums.mainRun === null ? "n/a" : nums.mainRun ? "yes" : "no"};
              causal claim permitted: {nums.causalClaimPermitted === null ? "n/a" : nums.causalClaimPermitted ? "yes" : "no"}.
              {dirRun("intervention") && (
                <>
                  {" "}
                  Run: <code>{dirRun("intervention")}</code>.
                </>
              )}
            </p>
          </>
        }
      />

      <div className="prose">
        <div className="exp-planned" role="note">
          <div className="exp-label">Experiment 4 · self-regulation</div>
          <p>
            <strong>Planned:</strong> would the model, given a choice, prefer to turn the signal down? This was gated on Experiment 3 working, so it
            {nums.choicesRun ? " has results in the appendix." : " wasn't run."}
          </p>
        </div>
      </div>
    </section>
  );
}

// ---- 6. Rigour --------------------------------------------------------------------------------

function Rigour({ nums, verify }: { nums: StoryNumbers; verify: VerifyState | null }) {
  const cards: { icon: IconName; title: string; body: ReactNode; detail: ReactNode }[] = [
    {
      icon: "lock",
      title: "Decided before looking",
      body: "Analysis plans and pass/fail rules were fixed in config files and hashed before any data was collected.",
      detail: <>Each run records the sha256 of its config; the bundle lists them per run (see Explore → Overview).</>,
    },
    {
      icon: "eye",
      title: "One look at the test set",
      body: "The layer was chosen on validation data; the test set was evaluated exactly once.",
      detail: <>Selection rule “max-min AUROC among gated layers”; the test split was scored only at freeze time{nums.selectedLayer !== null ? `, for layer ${nums.selectedLayer}` : ""}.</>,
    },
    {
      icon: "dice",
      title: "Compared against chance",
      body: "Random directions and shuffled labels give the bar to beat.",
      detail: (
        <>
          Every gate compares against random directions and permuted labels
          {nums.shuffleNullQ95 !== null ? <>; the shuffle null for cos(A, B) reaches {fixed(nums.shuffleNullQ95, 3)} at its 95th percentile</> : null}.
        </>
      ),
    },
    {
      icon: "split",
      title: "Ruled out shortcuts",
      body: "Length, step number, score and plain word counts were checked as alternative explanations.",
      detail: <>Each direction had to beat these confound baselines on the same items before it was allowed through.</>,
    },
    {
      icon: "zero",
      title: "Sanity checks that must be exactly zero",
      body: (
        <>
          Identical inputs gave differences of {nums.controlsMaxAbsD !== null ? <N>{sci(nums.controlsMaxAbsD)}</N> : "floating-point zero"} or less.
        </>
      ),
      detail: <>The before and fresh-start steps feed both games identical text; any difference there would mean a pipeline bug.</>,
    },
    {
      icon: "placebo",
      title: "A placebo for the brain edit",
      body: "Every intervention was paired with an equal-strength edit in an unrelated direction.",
      detail: <>Sham leakage onto the measured signal was at most {pct(nums.shamMaxRatio, 1) ?? "n/a"}.</>,
    },
    {
      icon: "archive",
      title: "Kept the failures",
      body: "The first protocol (v1) failed and stays on record; it wasn't quietly re-scored.",
      detail: <>v2 was run on fresh data with a changed, pre-written protocol.</>,
    },
    {
      icon: "stop",
      title: "Stopped when the rule said stop",
      body: "Experiment 3's main study was not run, and no claim was made.",
      detail: <>Stop rule: no dose closed at least {pct(nums.minGapClosed) ?? "the pre-registered share"} of the gap → stop, report, no causal claim.</>,
    },
  ];
  return (
    <section id="rigour" className="section section-tint" aria-labelledby="rigour-h">
      <div className="prose">
        <SectionHead id="rigour" num="05" kicker="Rigour" title="How I avoided fooling myself">
          Most of the work in a project like this is trying to break your own result. These are the guard rails, all fixed by{" "}
          <Term t="pre-registration" /> before the data came in.
        </SectionHead>
      </div>
      <div className="rigour-grid wide">
        {cards.map((c) => (
          <div className="rigour-card" key={c.title}>
            <div className="rigour-icon">
              <Icon name={c.icon} />
            </div>
            <h3>{c.title}</h3>
            <p>{c.body}</p>
            <details className="rigour-detail">
              <summary>Detail</summary>
              <p>{c.detail}</p>
            </details>
          </div>
        ))}
        <div className="rigour-card rigour-verify">
          <div className="rigour-icon">
            <Icon name="check" />
          </div>
          <h3>Verifiable</h3>
          <p>Every number on this page is loaded from a results bundle whose fingerprints (sha256) are checked in your browser right now.</p>
          <VerifyBadge verify={verify} />
        </div>
      </div>
    </section>
  );
}

export function VerifyBadge({ verify }: { verify: VerifyState | null }) {
  if (!verify || (!verify.result && !verify.error)) {
    return (
      <p className="verify-badge verify-pending" aria-live="polite">
        <span className="pulse" aria-hidden="true" /> Checking fingerprints…
      </p>
    );
  }
  if (verify.error || !verify.result) {
    return (
      <p className="verify-badge verify-bad" aria-live="polite">
        ✕ Verification could not run: {verify.error}
      </p>
    );
  }
  if (verify.result.ok) {
    return (
      <p className="verify-badge verify-ok" aria-live="polite">
        <span aria-hidden="true">✓</span> Verified just now: {verify.result.checked} of {verify.result.checked} files match their recorded sha256.
      </p>
    );
  }
  return (
    <p className="verify-badge verify-bad" aria-live="polite">
      ✕ Verification failed: {verify.result.problems.length} file(s) differ from the recorded fingerprints. Treat the numbers with suspicion.
    </p>
  );
}

// ---- 7. Related -------------------------------------------------------------------------------

function RefList({ refs }: { refs: Ref[] }) {
  return (
    <ul className="refs">
      {refs.map((r) => (
        <li key={r.cite}>
          {r.href ? <ExtLink href={r.href}>{r.cite}</ExtLink> : <span className="ref-cite">{r.cite}</span>}
          <span className="ref-gloss">{r.gloss}</span>
        </li>
      ))}
    </ul>
  );
}

function Related() {
  return (
    <section id="related" className="section" aria-labelledby="related-h">
      <div className="prose">
        <SectionHead id="related" num="06" kicker="Context" title="Where this sits" />
        <p>
          <strong>No novelty is claimed; this is an exploratory replication/extension.</strong> The tools are standard, and several recent papers ask
          closely related questions.
        </p>
      </div>
      <div className="cards2 wide-sm refs-grid">
        <div>
          <h3 className="sub-title">Methods I built on</h3>
          <RefList refs={METHODS_REFS} />
        </div>
        <div>
          <h3 className="sub-title">Closest related work on valence in LLMs</h3>
          <RefList refs={RELATED_REFS} />
        </div>
      </div>
    </section>
  );
}

// ---- 8. Next ----------------------------------------------------------------------------------

function Next() {
  return (
    <section id="next" className="section" aria-labelledby="next-h">
      <div className="prose">
        <SectionHead id="next" num="07" kicker="Next" title="What I'd do next" />
        <ol className="next-list">
          <li>
            Use a hidden-state design (as in Berg &amp; Kaiser 2026): keep the visible history identical and vary only the model's internal cache, to
            separate stored state from re-reading.
          </li>
          <li>
            Remove the <Term t="confound" /> with histories whose text is identical in length and content.
          </li>
          <li>A stronger, pre-registered intervention (all positions after the setback, more layers).</li>
          <li>Replicate on larger models.</li>
          <li>Only then, the self-regulation study.</li>
        </ol>
        <h3 className="sub-title">Limitations at a glance</h3>
        <ul className="limits">
          <li>One 1.7B model.</li>
          <li>A pilot-scale sample.</li>
          <li>
            The <Term t="confidence interval">confidence intervals</Term> treat the directions as fixed.
          </li>
          <li>Directions are probes, not mechanisms.</li>
        </ul>
      </div>
    </section>
  );
}

// ---- 9. About ---------------------------------------------------------------------------------

function About() {
  const links = siteLinks();
  return (
    <section id="about" className="section" aria-labelledby="about-h">
      <div className="prose">
        <SectionHead id="about" num="08" kicker="About" title={site.name.trim() ? `About ${site.name.trim()}` : "About this project"} />
        {site.bio.trim() && <p>{site.bio}</p>}
        {links.length > 0 && (
          <ul className="about-links">
            {links.map((l) => (
              <li key={l.href}>
                <ExtLink href={l.href}>{l.label}</ExtLink>
              </li>
            ))}
            <li>
              <a href={exploreHref("overview", null)}>Explore the data</a>
            </li>
          </ul>
        )}
        <p className="muted">
          Built with: PyTorch, Transformers, uv, React, D3; runs on a laptop GPU (RTX 4060, 8 GB).
        </p>
      </div>
    </section>
  );
}
