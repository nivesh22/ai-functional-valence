# Architecture

## Planned layout
```
configs/               # local, smoke, research profiles
src/functional_valence/
  models/              # HF adapter, generation, device management
  activations/         # hook lifecycle, capture, projection
  environments/        # deterministic grid game, planner baseline
  datasets/            # prompt pairs, split generation, manifests
  probing/             # direction fit, validation, freeze
  steering/            # intervention registry, calibration
  agents/              # bounded action parser, tool selection, replay
  experiments/         # runners, randomization, resume
  evaluation/          # estimates, uncertainty, reports
dashboard/             # Streamlit, read-only run browser
tests/                 # CPU unit and opt-in GPU integration
runs/                  # local artifacts (gitignored)
notebooks/             # exploratory analysis, not core pipeline
```

## Data flow
```mermaid
flowchart LR
  P[Prompt pairs] --> M[Model adapter]
  G[Grid environment] --> M
  M --> H[Activation hooks]
  H --> S[Local run store]
  S --> D[Direction fitting and validation]
  D --> F[Frozen directions]
  F --> I[Intervention registry]
  I --> M
  S --> E[Analysis]
  E --> U[Dashboard]
```

## Contracts
- ModelAdapter.generate(messages, generation_config, capture_spec, intervention_spec) -> text, token IDs, captures, timings; no hidden mutable cross-run state.
- CaptureSpec: model revision, zero-based layer index, explicit pre/post-block boundary, token selector, dtype. Verify shape and architecture before use. Capture matching final suffix token, not padding. Generation and teacher-forced replay separate APIs.
- GridEnv.reset(seed), step(action) -> observation, reward, done, metadata. Actions N/S/E/W; invalid actions bounded and logged. No filesystem/network access. Deterministic scripted planner for baseline and fixtures.
- DirectionArtifact: vector, norm, model/revision, tokenizer, layer/boundary, token selector, split hashes, sign, baseline mean/SD, validation results. Reject mismatched artifact.
- InterventionSpec: direction ID, alpha, layer, token range, duration, mode (target/sham/noop). Same norm and location for controls. Apply only when explicit; remove hooks even on exceptions. No weight changes.
- AgentRunner: text history, bounded action parser, tool registry; optional structured choice. Registry maps opaque IDs to interventions outside agent context. Tool logs record actual execution, not merely model text.
- RunStore: schema version, config, seeds, assignment, status, checksums, software/hardware versions, peak memory and elapsed time. JSONL events plus compressed NumPy tensors and Parquet metrics. Write temp then rename; resume by immutable trajectory ID.

## Minimum event schema
run_id, trajectory_id, seed_block, split, condition, step, phase, prompt_hash, token_index, layer, action, reward, done, terminal_score, direction_id, projection, intervention_id, tool_choice, parse_status, elapsed_ms, error. Raw vectors referenced by artifact key; never expose researcher labels to agent. Store prompts locally only if generated synthetic data; no secrets.

## Proposed CLI (implement, not available yet)
```sh
python -m functional_valence doctor --config configs/local.yaml
python -m functional_valence smoke --config configs/local.yaml
python -m functional_valence discover --config configs/local.yaml
python -m functional_valence validate --run RUN_ID
python -m functional_valence freeze --run RUN_ID
python -m functional_valence experiment --config configs/local.yaml --directions ARTIFACT
python -m functional_valence analyze --run RUN_ID
cd web && npm ci && npm run dev   # React dashboard over results/ bundles
```

## Dashboard
Run selector with provenance and real/synthetic indicator; grid replay with token count/reward; A/B projection timeline with completion marker; cosine and null distributions; layer comparison; factorial choice rates with confidence intervals; exclusions, competence and performance checks. Read-only by default; no model inference required to view saved runs.

## Security and resource management
No secrets in Git; local-only tool execution, fixed action enum, no arbitrary code execution. Hard caps on generation, episodes, context and disk. Log peak allocated and reserved GPU memory; start batch size one; release tensors and hooks. Prefer unquantized small model first; quantized model compatibility and direction transfer must be tested separately.
