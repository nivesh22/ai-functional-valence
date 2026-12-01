# Technical report: functional-valence pilot (Qwen3-1.7B)

**Status:** an exploratory engineering pilot on one small model. It is not powered for confirmatory claims. Nothing here is evidence of consciousness, subjective experience, suffering or welfare. Projections are standardized scores along fixed directions, AUROCs are discrimination scores, and neither is a probability.

All numbers below come from local runs on an RTX 4060 Laptop GPU (8 GB):
- Model: `Qwen/Qwen3-1.7B` at revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, bf16, `enable_thinking=False`.
- Software: torch 2.11.0+cu128, transformers 4.57.6.

The derived tables and figures are published in [`results/pilot/`](../results/pilot). Browse them with the static React dashboard in [`web/`](../web). Each section names its source run ID; the run directories themselves stay local and are gitignored.

## 1. Question
The question has two parts:
1. Do ordinary game setbacks recruit an internal direction shared with emotion-related text (H1)?
2. Does a setback-related readout recur after the game's goal is complete (H2)?

If both hold, a mechanistic test would ask whether the recurrence depends on a stored internal state or is rebuilt from the context. The extended self-regulation study (H3, Milestone 5) was gated on that mechanistic step working.

## 2. Methods (summary)
**Capture**
- Residual stream at the `post` boundary of decoder layers, at the last token of a fixed standard suffix.
- Forward hooks are removed in `finally`.
- Weight checksums are compared before and after every run.

**Directions (M2, protocol v2)**
- A (emotion) = mean(negative) − mean(positive) over paired, template-generated scenarios. The v2 bank has 43 templates with no feeling words.
- B (game) = mean(setback) − mean(success) over states from a seeded 6×6 grid game.
- Both directions are fit on the *discovery* split only.
- The layer was chosen on the *validation* split, using a rule fixed in advance: maximize the minimum AUROC among layers whose gates pass.
- The *test* split was evaluated once, with a write-once freeze manifest.
- Gates:
  - bootstrap CI lower bound ≥ 0.6;
  - beats a random-direction null;
  - eval-label permutation p < 0.05;
  - beats length, step and score confounds.
- A bag-of-words lexical baseline is reported for comparison only.
- H1 gate: cos(A, B) ≥ 0.1 and above both null distributions.

**Recurrence (M3)**
- 100 seeds assigned and 89 matched pairs. Each pair has a setback episode and a neutral episode with the same terminal score.
- Captures at baseline, event, resolution and four neutral continuations (c1–c4), plus a full-reset control.
- Primary endpoint, fixed in advance: the per-seed mean of the setback − neutral B readout over the continuations.
- Statistics: seed bootstrap CI and a sign-flip permutation test. The identical-input controls must show |d| ≤ 1e-6.

**Intervention (M4)**
- On the setback-clause tokens only, at layers 10/12/14/16, subtract k·‖B_l‖·unit(B_l). The sham subtracts a norm-matched vector orthogonal to B, and a no-op hook is the third arm.
- The readout is the frozen layer-18 projection with hooks off.
- Dose calibration used separate calibration seeds. The rule: the smallest k in {0.5, 1, 2, 4} that closes ≥ 50% of the event-phase setback−neutral B gap. Otherwise the study stops as `manipulation_failed`.
- Competence: continuation NLL and a Yes/No recall probe, scored with equivalence (90% CI) margins.

Three amendments to the M4 protocol (A1–A3) were recorded *before* any M4 data was collected; they are listed in the run report. The M2 protocol was also revised from v1 to v2 after the v1 pilot failed. v2 was run on fresh data, and v1 was kept on record without re-scoring (§6).

## 3. Results

### M1: model and hooks (`local-qwen3-1p7b-20261129T204242-80d611`)
All 7 checks passed:
- deterministic repeat;
- generation with no-op hooks equal to generation without hooks;
- capture shapes;
- teacher-forced capture equal to prefill (bitwise);
- layer indexing;
- weights unchanged;
- no leaked hooks.

Peak GPU memory was 4224 MiB reserved, at a 1,900-token context. Decode speed measured 10–23 tokens/s, and these timings were noisy.

### M2: independent directions (`local-qwen3-1p7b-v2-20261129T213340-138e93`)
| | A (emotion) | B (game) |
|---|---|---|
| Test AUROC, layer 18 [95% CI] | 0.989 [0.972, 1.000] | 0.952 [0.934, 0.970] |
| Lexical bag-of-words baseline | 0.664 [0.530, 0.805] | 0.883 [0.858, 0.911] |
| Cross-readout | A on game: 0.584 [0.538, 0.629] | B on emotion: 0.620 [0.539, 0.712] |

- Both directions pass every gate and the run is `confirmatory_eligible`.
- **H1 is not supported:** cos(A, B) = 0.052. That fails the 0.1 minimum and does not exceed the label-shuffle null's 95th percentile of 0.173. The emotion and game-outcome directions are close to orthogonal, so later stages treat them as separate readouts.
- Exploratory, not gated: B separates setback from windfall (0.992). Its score-matched setback-vs-success AUROC is 0.924.

### M3: post-goal recurrence (`m3-recurrence-pilot-20261129T215910-137277`)
- **Primary (B):** mean d = 0.377, 95% CI [0.350, 0.402], sign-flip p = 0.0002, n = 89 seeds, giving the decision `recurrence_detected`.
- The identical-input controls show max |d| ≤ 8.9e-16.
- The difference is largest at the event (1.61) and declines over the continuations: c1 0.48, then 0.38, 0.36, and c4 0.29.
- **Direction A** shows no comparable effect: every step's |d| is ≤ 0.03.

**Main caveat.** The two histories are not textually identical: the setback log has extra pickup and drop-out lines. Each capture re-reads the whole history. So the result shows that a *readout* recurs while the setback text is in context; it does not show a persisting internal state. A length-matched subset gives a similar d of 0.357, but it is post hoc, has only n = 8, and is exploratory.

### M4: position-restricted intervention (`m4-intervention-pilot-20261130T211412-7b5e0f`)
The no-op event gap was 1.486 [1.340, 1.636] (n = 23 calibration pairs).

| k | B reduction vs sham [CI] | gap closed [CI] |
|---|---|---|
| 0.5 | 0.047 [0.038, 0.059] | 0.032 [0.026, 0.038] |
| 1 | 0.095 [0.082, 0.109] | 0.064 [0.056, 0.074] |
| 2 | 0.205 [0.179, 0.230] | 0.138 [0.130, 0.145] |
| 4 | 0.371 [0.322, 0.421] | 0.249 [0.234, 0.264] |

- **Decision: `manipulation_failed`.** No dose closed ≥ 50% of the gap, so the main study was not run and no causal claim is made in either direction.
- The reductions are sham-controlled and grow linearly with dose, with every p = 0.0002. They are too small to count as a working manipulation.
- Integrity checks all passed:
  - the no-op replay matched exactly;
  - the sham's effect on B was at most 0.7% of the edit size;
  - weights were unchanged;
  - no hooks leaked.
- Recall probe: in the no-op arm the model answered "Yes" (a token dropped out) to every history, including neutral ones, where accuracy was 0.0. Under rule A3, recall would have been reported as *uninformative*.

### M5: self-regulation
Not run. It was gated on a working M4 manipulation, which did not pass.

## 4. Summary of evidence
| Claim | Status |
|---|---|
| Separate, well-validated A and B readouts exist at layer 18 | Supported, with the caveat that B's advantage over a lexical baseline is modest (0.95 vs 0.88) |
| H1: setback and emotion share a direction | Not supported (cos 0.05) |
| H2: the B readout recurs after goal completion | Readout recurrence detected; a stored state is **not** distinguished from re-reading the history |
| The recurrence depends on a mid-layer B feature at the setback tokens | Untested: the manipulation failed calibration. Descriptively the dependence is weak, which fits contextual reconstruction but proves nothing |
| H3: voluntary self-regulation | Not run (gated) |

## 5. Limitations
- **Scope:** one 1.7B model, one revision, bf16, one capture position and one prompt family. Nothing generalizes without replication.
- **Sample size:** pilot sizes are not powered for confirmatory inference.
- **Bootstrap CIs:** they resample templates and seeds but treat the fitted direction as fixed, so they understate uncertainty.
- **Lexical content:** the stimuli are text the project generated. Strong probe AUROCs can partly reflect wording; the bag-of-words baseline only bounds this.
- **M3 confound:** recurrence is confounded by the history text (§3). The full-context design cannot separate a persisting state from contextual reconstruction.
- **M4 intervention directions:**
  - The per-layer intervention directions at layers 10–14 are discovery-fit vectors that *failed* the confound gate on validation.
  - The intervention edits only the clause tokens. Information that reaches later tokens through attention at unedited layers stays intact.
  - A stronger or broader manipulation would need a new pre-registered protocol on fresh seeds; the grid was not widened after seeing data.
- **Recall probe:** the Yes/No probe is not usable with this model as worded.
- **Interpretation:** no claim of affect, experience or welfare follows from any projection or choice.

## 6. Protocol history (deviations)
- **M2 v1** (`local-qwen3-1p7b-20261129T210910-b4858e`) was not eligible: A's discovery-refit null saturated, and the v1 stimuli were lexically easy. Protocol v2 changed the gated null, the selection rule and the template bank, and was run on fresh data. v1 stays on record unchanged.
- **M3:** the config hash is computed over the raw YAML dict, so it is unaffected by schema defaults.
- **M4 amendments, all made before any M4 data:**
  - A1: measure with a single forward pass, because two-pass bf16 replay differed by about 2% rel-L2;
  - A2: score NLL on continuation lines only;
  - A3: apply the recall-informativeness threshold to each history separately.

## 7. References
Identifiers below were checked against arXiv, ACL Anthology or the original posting on 2026-12-01. The classic textbook and journal references (Belinkov, Lakens, Efron & Tibshirani) are standard and were not re-checked.

**Methods**
- Belinkov, Y. (2022). Probing classifiers: Promises, shortcomings, and advances. *Computational Linguistics*, 48(1).
- Hewitt, J., & Liang, P. (2019). Designing and interpreting probes with control tasks. *EMNLP-IJCNLP 2019*, 2733–2743. ACL Anthology D19-1275.
- Turner, A. M., et al. (2023). Activation addition: Steering language models without optimization. arXiv:2308.10248. The latest version is titled "Steering Language Models With Activation Engineering".
- Rimsky (Panickssery), N., et al. (2024). Steering Llama 2 via contrastive activation addition. *ACL 2024*, 15504–15522. arXiv:2312.06681.
- Zou, A., et al. (2023). Representation engineering: A top-down approach to AI transparency. arXiv:2310.01405.
- Tigges, C., Hollinsworth, O. J., Geiger, A., & Nanda, N. (2024). Language models linearly represent sentiment. *BlackboxNLP 2024*. arXiv:2310.15154.
- Marks, S., & Tegmark, M. (2024). The geometry of truth: Emergent linear structure in large language model representations of true/false datasets. *COLM 2024*. arXiv:2310.06824.
- Arditi, A., et al. (2024). Refusal in language models is mediated by a single direction. arXiv:2406.11717.
- Lakens, D. (2017). Equivalence tests: A practical primer for t tests, correlations, and meta-analyses. *Social Psychological and Personality Science*, 8(4).
- Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Qwen Team (2025). Qwen3 technical report. arXiv:2505.09388. Model licence: Apache-2.0.

**Closest prior work on functional valence in language models.** This pilot is an exploratory replication and extension; no novelty is claimed.
- Campero, A. (2024). Report on candidate computational indicators for conscious valenced experience. arXiv:2404.16696.
- Han et al. (2026). How's it going? Reinforcement learning in language models recruits a functional welfare axis. arXiv:2605.30232.
- Black, S., & Bloom, J. (2026). Machinic psychopharmacology: Do LLMs self-medicate? LessWrong / AI Alignment Forum. This is the closest design to the gated self-regulation study (H3).
- Tagliabue, V., Dung, L., & Berg, C. (2026). The pain axis: LLMs represent self-directed harm and act on it. arXiv:2609.16247.
- Berg, C., & Kaiser, C. (2026). Language models act on hidden valence. arXiv:2609.35591.
  - This paper holds the surface tokens fixed and varies only the hidden KV cache. That directly addresses the contextual-reconstruction confound which limits Experiment 2 here, and it is the natural next design for this project.
- Williams, I. (2026). Do bots feel bad? Assessing empirical evidence for functional valence in LLMs. arXiv:2610.36962.
  - Williams argues that current paradigms do not separate valence from preferences, value judgements or role-play.
  - That critique applies here too. This pilot measures outcome-related readouts, not valence itself.
