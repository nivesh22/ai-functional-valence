# AI Functional Valence

An exploratory mechanistic interpretability project investigating whether open-weight language models exhibit candidate valence-related representations and preferences over their own internal states.

## Research question
Do ordinary game setbacks recruit representations shared with emotion-related prompts, and do agents selectively regulate these representations after their external goal is complete?

This project does not measure subjective experience or establish consciousness. Negative and null results are valuable.

## Documentation
- [Project requirements](PROJECT_REQUIREMENTS.md)
- [Research design](RESEARCH_DESIGN.md)
- [Architecture](ARCHITECTURE.md)
- [Implementation roadmap](ROADMAP.md)
- [Technical report: pilot results and limitations](docs/REPORT.md)
- [Reproducing the pilot](docs/REPRODUCE.md)

## Status
Exploratory pilot complete (Milestones 0–4 and 6) on Qwen3-1.7B with an RTX 4060 Laptop GPU (8 GB). See the [technical report](docs/REPORT.md).

| Stage | Pre-specified outcome |
|---|---|
| M2 directions | A (emotion) and B (game outcome) validated at layer 18. Test AUROC: A 0.989, B 0.952 |
| H1 shared direction | **Not supported**: cos(A, B) = 0.05 |
| M3 recurrence | `recurrence_detected` for the B readout (d = 0.38 [0.35, 0.40]). Confounded by the history text, so it is not evidence of a persisting state |
| M4 intervention | `manipulation_failed`: at most 25% of the gap closed (≥ 50% was required). Main study not run, no causal claim |
| M5 self-regulation | Not run (gated on M4) |

Dashboard: a static React site in [`web/`](web) (`cd web && npm ci && npm run dev`) shows the published bundle in [`results/pilot`](results/pilot) and checks every file's sha256 in the browser. It deploys to Vercel as a static site (see [web/README.md](web/README.md)). Bundles marked synthetic are labelled as such.

## Install
Requires [uv](https://docs.astral.sh/uv/) and Python 3.11 (uv fetches it automatically via `.python-version`).
An extra must be selected so that the pinned PyTorch build is used:

```sh
uv sync --extra cu128   # local NVIDIA GPU (CUDA 12.8 wheels; driver >= 570)
uv sync --extra cpu     # CPU only (CI, laptops without NVIDIA GPU)
```

### CUDA setup
- **Windows (native):** install a current NVIDIA driver; the CUDA runtime ships inside the PyTorch wheel, so no CUDA Toolkit is needed. Check with `nvidia-smi`.
- **WSL2 / Linux:** install the Windows NVIDIA driver (WSL2) or the Linux driver, do *not* install a separate driver inside WSL, then `uv sync --extra cu128`.
- Verify with `uv run python -m functional_valence doctor --config configs/local.yaml`.

Model weights are never committed, and runs load from the local cache only (no network). Download the pinned revision once (~4 GB, Apache-2.0) to the `model.cache_dir` set in the config:

```sh
uv run hf download Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --cache-dir D:/llm-project/hf-cache
```

## Usage
```sh
uv run pytest -m "not gpu"                                         # CPU unit tests, no downloads
uv run python -m functional_valence smoke --config configs/smoke.yaml   # tiny random model (synthetic)
uv run python -m functional_valence smoke --config configs/local.yaml   # real Qwen3-1.7B on GPU
FV_RUN_GPU=1 uv run pytest -m gpu                                 # opt-in GPU integration tests

# Milestone 2: independent directions (discover -> validate -> freeze)
uv run python -m functional_valence discover --config configs/local.yaml   # items, activations, A/B
uv run python -m functional_valence discover --resume runs/<run_id>        # resume an interrupted run
uv run python -m functional_valence validate --run <run_id>                # validation split only
uv run python -m functional_valence freeze --run <run_id>                  # test split, once

# Milestones 3-4 and export (see docs/REPRODUCE.md for the full sequence)
uv run python -m functional_valence experiment --config configs/m3_recurrence.yaml
uv run python -m functional_valence analyze --run <m3_run_id>
uv run python -m functional_valence intervene --config configs/m4_intervention.yaml
uv run python -m functional_valence export --out results/<name> --name <name> --discovery <id> --recurrence <id> --intervention <id>
```
`validate` selects the layer on the validation split only; `freeze` evaluates that layer once on the test split and writes a write-once `freeze_manifest.json` plus `freeze_report.md`. A failed gate is a result (exit 0, reported as FAILED); only errors exit nonzero.
Run artifacts are written to `runs/` (gitignored). Runs from the mock or tiny adapters are marked `synthetic: true` and are not measurements.

Local-first target: NVIDIA RTX 4060 laptop GPU (8 GB VRAM), 16 GB system RAM; start with Qwen3-1.7B, scale only after benchmarking. No paid cloud compute required for the initial prototype.

All research materials in this repository are independently developed for this portfolio project using public literature; do not upload private assessment materials, personal communications, or proprietary datasets.
