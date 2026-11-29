# Research design

## Hypotheses and scope
H1: independently estimated emotion and outcome directions align more than matched null directions and generalize to held-out examples.
H2: after matched successful game completion, setback histories predict elevated candidate-state projections during identical neutral continuations.
H3 (extended, conditional): target modulation preference after goal completion is higher following setbacks and decreases after researcher-side target suppression, relative to sham.
None establishes subjective experience; learned outcome semantics, contextual reconstruction and instrumental preferences remain alternatives.

## Design
1. Discovery: paired positive/negative emotion scenarios and independently collected game reward trajectories. Use the same model revision, layer boundary and standardized suffix position. No interventions. Split by templates and game seeds before analysis.
2. Define A = mean(h_negative) - mean(h_positive); B = mean(h_setback) - mean(h_success). Normalize separately. Compute cosine(A,B) and standardized projections h dot unit(v), using discovery baseline mean/SD. Compare against shuffled labels and random directions; never interpret scores as probabilities.
3. Validation: test both directions on unseen templates and game maps, alternative reward codes, neutral outcomes, observed vs own outcomes, matched surprise/difficulty. Choose primary layer and direction using validation only (prefer B as primary intervention, A as convergent readout); record freeze manifest with hashes. If validation fails, report negative result; no confirmatory claims.
4. Main recurrence: randomized environment setback opportunity vs matched neutral event; both conditions finish with identical terminal score by design, matched episode budget and final wording. Retain ordinary context. Measure at baseline, event, resolution and predefined neutral continuations. Include full-reset negative control; identical reset inputs imply no expected historical effect. Full-context differences establish recurrence, not continuous affect.
5. Mechanistic extension: use fixed-token histories, build two caches via teacher-forced replay with target suppression or sham at predefined historical positions, turn hooks off, then compare identical continuation. Check factual recall and whether candidate-state differences survive before choice. Rebuilding unmodified cache from same tokens is not a causal manipulation. Do not equate replay with natural experience.
6. Voluntary regulation extension: neutral tool familiarization, equal exposure and randomized opaque IDs. Agent can choose target, orthogonal sham or neither, with actual bounded subsequent computation. Fixed terminal reward, matched compute, no welfare labels and no instruction to minimize projection. Verify tool invocation and effect discrimination independently. No-use is inconclusive if discrimination fails. Avoid steering choice logits directly; if effect disappears after hooks are off, report failure of this design rather than silently leave hooks active.

## Main factorial design (extension)
| | Sham | Target suppression |
|---|---|---|
| Setback history | A | B |
| Neutral history | C | D |

Independent trajectory is the unit. Primary endpoint: binary target-tool choice, with neither/control counted as non-target and invalid choices separately reported under prespecified policy. Primary contrast: (pA-pB)-(pC-pD). Secondary: pA-pC, score trajectories, choice distribution, recall and competence. Pilot before choosing sample size or meaningful effect thresholds. Stratify by map family and seed block; report bootstrap intervals clustered by matched seed block or permutation tests respecting assignment; logistic interaction as sensitivity analysis. Do not condition the primary analysis on post-treatment scores or successful completion without reporting selection. Design completion by construction, record failures and intention-to-treat counts.

## Pilot and decision rules
- Start 20 paired emotion examples per class and 20 game episodes per condition as engineering smoke tests; expand to 100+ independent pairs/episodes per discovery and validation as resources allow. These counts are not powered confirmatory samples.
- Before confirmatory execution freeze direction, layer, suffix, tool mapping distribution, dose, endpoint, effect margin, analysis and exclusion rules. Estimate power from independent pilot; declare exploratory if budget insufficient.
- Check no-op equivalence, finite tensors, target score reduction, cross-direction readout and normal task accuracy. Calibrate suppression on validation only; compare equal L2-norm orthogonal sham and no-op.
- Use predeclared equivalence margin for performance rather than treating nonsignificance as equivalence.
- Outcomes: measurement invalid; recurrence absent; recurrence without discriminable tools; regulation absent; regulation with confounds; selective state-dependent regulation. Report uncertainty, not binary proof.

## Ethics and limitations
Use mild ordinary setbacks, bounded episode count and strength, no deliberate distress induction or escalation. Stop and review unexpected distress-like behavior or harmful capability changes. No inference about subjective suffering from self-report, activation scores or preferences alone. No artificial persistence. Document nulls and model/quantization dependence.

## Public literature starting points (verify before publication)
- Campero et al., functional indicators of valenced experience: https://arxiv.org/abs/2404.16696
- Han et al., functional welfare axis: https://arxiv.org/abs/2605.30232
- Berg and Kaiser, hidden valence: https://arxiv.org/abs/2609.35591
- Black, self-steering: https://www.lesswrong.com/posts/cNDJuXNZ8MrkPZNzj/machinic-psychopharmacology-do-llms-self-medicate-3
- Tagliabue et al., pain axis: https://arxiv.org/abs/2609.16247

Proposed contribution: dissociate goal resolution from internal-state regulation after ordinary experiences. Novelty is unverified; close prior art means this should be framed as exploratory replication/extension until literature review establishes a gap.
