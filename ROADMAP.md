# Implementation roadmap

## Milestone 0 — Setup
- Create pyproject, dependency lock, local config, .gitignore, CPU CI, README install instructions.
- Implement deterministic mock adapter and tiny synthetic fixtures.
- Acceptance: clean CPU test suite, no downloads during tests, documented CUDA setup.

## Milestone 1 — Model and hooks
- Benchmark Qwen3-1.7B with batch size 1 on 8 GB VRAM; non-thinking mode, fixed context limit.
- Verify layer indexing and final token capture; compare hook/no-hook generation.
- Acceptance: reproducible smoke run with real activations, memory/time report, no leaked hooks or weight mutation.

## Milestone 2 — Independent directions
- Paired emotion prompts, deterministic grid environment, scripted planner, reward trajectory collection.
- Grouped splits, mean differences, cosine and projections, null comparisons.
- Acceptance: independent artifacts, held-out validation report including failures; frozen metadata.

## Milestone 3 — Recurrence MVP
- Matched setback/neutral paths, identical terminal rewards, neutral continuation and reset controls.
- Run small randomized pilot; report activation trajectories and uncertainty.
- Acceptance: repeatable analysis, no claims beyond data. This is a valid standalone portfolio release even if null.

## Milestone 4 — Causal intervention
- Target/sham/noop hooks, dose calibration, factual recall and competence controls.
- Fixed-token cache replay with hooks disabled at decision time; verify residual effect.
- Acceptance: preregistered manipulation and equivalence gates met or failure documented.

## Milestone 5 — Autonomous regulation (conditional)
- Opaque tool mapping and balanced familiarization; independent invocation/discrimination check.
- Factorial pilot with terminal reward fixed, target/control/neither options, intention-to-treat logging.
- Freeze thresholds and power analysis before any confirmatory run. If tools cannot be distinguished or performance confounds persist, do not claim regulation.
- Acceptance: transparent effect sizes, confidence intervals, negative/inconclusive outcomes reported.

## Milestone 6 — Portfolio presentation
- Streamlit run browser, grid replay, vector alignment and projection charts, intervention/choice plots, downloadable results.
- Publish reproducibility instructions, small actual pilot artifacts, limitations, citations and a concise technical report.
- Acceptance: another user can reproduce a documented small run; screenshots reflect actual data or explicitly labeled mock data.

## Budget and timeline
Local-first; initial monetary compute budget $0 excluding hardware/electricity. Suggested 2–4 weeks part-time for MVP, not a guarantee. Measure throughput before scheduling larger runs. No paid cloud jobs without explicit approval. Use 4B only if benchmark and hook tests pass. Confirmatory sample size TBD, not the earlier proposal's large-scale estimate.

## Instructions for coding agents
Implement one milestone at a time; run tests and summarize changes. Do not generate synthetic results and present them as measurements. Do not download large checkpoints automatically in CI. Do not weaken gates to force positive findings. Keep private assessment materials out of the repository. Ask before paid compute or destructive changes.
