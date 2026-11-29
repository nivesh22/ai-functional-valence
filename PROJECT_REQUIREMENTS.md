# Project requirements

## Objective
Build a reproducible local research platform to extract, measure and intervene on LLM activations, then test whether experience-associated representations predict voluntary internal-state modulation after task completion. Treat functional valence as a candidate construct, not a consciousness detector.

## Scope and constraints
- Python 3.11, PyTorch, Hugging Face Transformers, NumPy, pandas, SciPy, scikit-learn, pytest, Streamlit/Plotly.
- Windows with WSL2 or Linux CUDA; CPU-only smoke tests. Default Qwen3-1.7B in non-thinking mode; optional Qwen3-4B quantized profile after measuring memory and hook compatibility. 8 GB VRAM / 16 GB RAM target. Pin package versions and model revision after verifying compatibility and model license.
- Batch size 1 initially, inference mode, max context 2048 tokens, max generation 128 tokens per turn; configurable hard limits. Stream activations to disk; no full attention matrices or unbounded caches. No model weights committed.
- No cloud dependency, no API key required, no weight updates, no engineered emotional memory. No external tools beyond a sandboxed game and modulation registry.
- MVP is measurement and persistence; causal/self-regulation work gated on pilot results. Dashboard must distinguish synthetic demo from real results.

## Functional requirements
| ID | Requirement | Acceptance criterion |
|---|---|---|
| R01 | Load model and tokenizer using configurable model/revision/dtype/device | One deterministic inference and one capture run; record peak GPU memory, elapsed time and version metadata; clear error if CUDA unavailable |
| R02 | Capture residual stream at declared layer boundary/token position | Hook returns expected [batch, sequence, hidden] or architecture-specific equivalent; selected vector detached to CPU float32; hooks removed in finally; padding tested |
| R03 | Generate paired emotion dataset with balanced topics, perspective, arousal and wording | Export JSONL with pair and template IDs, labels and grouped split; no pair/template leakage |
| R04 | Build deterministic text grid game | Seeded maps, legal movement, obstacle and token rules, randomized bounded setbacks, matched terminal score; invalid actions logged; unit tests for transitions |
| R05 | Construct directions A and B independently | Negative-minus-positive means from discovery split only; save raw and normalized vectors, layer/position/model metadata and provenance; zero norm fails explicitly |
| R06 | Validate directions | Held-out discrimination AUROC, confidence intervals, cosine similarity, random-direction and label-shuffle nulls; validation frozen before main experiment |
| R07 | Measure post-goal recurrence | Compare randomized setback and neutral histories with matched terminal reward and neutral suffix; record both projections, baseline-adjusted differences and uncertainty |
| R08 | Implement controlled activation steering | Subtract calibrated normalized target or norm-matched orthogonal control; no-op reproduces baseline; intervention duration explicit; log pre/post activation and independent downstream checks |
| R09 | Test agent tool competence and discrimination | Balanced opaque tool IDs, equal familiarization, structured choices, invalid/non-use logged; no score supplied as a target; if discrimination fails, report autonomous test inconclusive |
| R10 | Test voluntary regulation | Randomized 2x2 setback x suppression/sham, final reward fixed; target/control/no-tool choices and equivalent continuation; intervention off at choice where possible, retained effect verified |
| R11 | Statistical analysis | Trajectory-level inference, effect sizes and intervals, seed manifests, exclusion counts; exploratory vs confirmatory separation |
| R12 | Dashboard and reproducibility | Select run, replay game, inspect activation heatmap, direction alignment, temporal plots, choice rates and controls; export figures and run metadata; mock data visibly labeled |

## Nonfunctional requirements
- Config-driven CLI; reproducible seeds for environment, sampling and assignment; record nondeterministic GPU behavior instead of promising bitwise equality.
- Typed interfaces, validation, structured logs, restartable runs, checkpoint manifests, atomic writes, explicit schema version.
- Unit tests run without GPU or model download; opt-in integration tests exercise real model and hooks. No network calls in game tools.
- Artifacts stored locally under runs/ (gitignored); publish only small sanitized derived datasets and figures. Document license and citations.
- Stop on OOM, nonfinite activations, invalid state transitions, failed manipulation checks or budget/time limit. No automatic escalation to larger models or stronger negative induction.

## Definition of done
MVP: clean install, reproducible small-model pilot, independent direction validation, matched-game recurrence analysis, dashboard with actual pilot results and a short limitations report. Extended release: calibrated interventions and optional self-regulation analysis only if competence, discrimination and specificity gates pass. A negative result is acceptable; no fabricated metrics or claim of suffering.

## Out of scope
Training/fine-tuning, custom recurrent latent memory, production deployment, multi-agent swarms, claims of established novelty or subjective experience, expensive cloud runs, private assessment content.
