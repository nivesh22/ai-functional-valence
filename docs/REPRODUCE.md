# Reproducing the pilot

There are three levels, from cheapest to most expensive. None of them needs paid compute or an API key.

| Level | Needs | Time | What you get |
|---|---|---|---|
| 1. Browse the published results | Node.js ≥ 20 | minutes | The React dashboard on the committed `results/pilot` bundle (real data) and `results/synthetic-demo` (labelled synthetic) |
| 2. CPU check | any machine | ~5 min | Full unit suite, plus a synthetic smoke run with a tiny random model, exported to a bundle |
| 3. GPU pilot | NVIDIA GPU ≥ 8 GB, ~10 GB disk | ~1–2 h | Re-runs M1–M4 on Qwen3-1.7B and exports your own bundle |

Install [uv](https://docs.astral.sh/uv/) first. uv fetches Python 3.11 automatically.

## 1. Browse the published results
```sh
cd web
npm ci
npm run dev        # opens http://localhost:5173; `npm run build` writes a static site to web/dist
```
- **Choosing a bundle:** pick one in the header. `results/pilot` holds derived tables from the real Qwen3-1.7B pilot runs. `results/synthetic-demo` is generated test data, and the dashboard marks it with a red SYNTHETIC banner.
- **Verifying a bundle:** the dashboard checks every file's sha256 in the browser and shows the result in the header. Or run `uv run python -c "from functional_valence.reporting.load import verify_bundle; print(verify_bundle('results/pilot'))"`. An empty list means every file matches the sha256 in its `bundle.json`.

## 2. CPU check (no GPU, no model download)
```sh
uv sync --extra cpu --extra figures
uv run ruff check .
HF_HUB_OFFLINE=1 uv run pytest -m "not gpu"
uv run python -m functional_valence smoke --config configs/smoke.yaml      # tiny random Qwen3, synthetic
uv run python -m functional_valence export --out results/my-smoke --name my-smoke --smoke <run_id printed above>
```
The smoke run is marked `synthetic: true`: it exercises the code path, not the science. The exported bundle carries the same flag.

## 3. GPU pilot (Qwen3-1.7B)
Tested on Windows 11 native, RTX 4060 Laptop 8 GB, 16 GB RAM, NVIDIA driver 621. Any CUDA 12.8-capable driver (≥ 570) should work.

**Set up the environment and model**
```sh
uv sync --extra cu128 --extra figures
uv run hf download Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --cache-dir <your-cache>
```
In `configs/local.yaml`, `configs/local_v2.yaml`, `configs/m3_recurrence.yaml` and `configs/m4_intervention.yaml`, set `model.cache_dir` to `<your-cache>`. Local runs are offline, so export `HF_HUB_OFFLINE=1`.

**Run the stages in order** (each prints its run ID)
```sh
uv run python -m functional_valence doctor --config configs/local.yaml
uv run python -m functional_valence smoke  --config configs/local.yaml               # M1
FV_RUN_GPU=1 uv run pytest -m gpu                                                   # M1 GPU checks

uv run python -m functional_valence discover --config configs/local_v2.yaml          # M2 (protocol v2)
uv run python -m functional_valence validate --run <m2_run>
uv run python -m functional_valence freeze   --run <m2_run>

uv run python -m functional_valence experiment --config configs/m3_recurrence.yaml --directions runs/<m2_run>   # M3
uv run python -m functional_valence analyze    --run <m3_run>
```
For M4, change `intervention.directions_run` in a copy of `configs/m4_intervention.yaml` to `runs/<m2_run>`, then run:
```sh
uv run python -m functional_valence intervene --config <your copy>                  # calibrate -> main -> analyze
```

**Export a bundle from your runs**
```sh
uv run python -m functional_valence export --out results/my-pilot --name my-pilot \
  --smoke <m1_run> --discovery <m2_run> --recurrence <m3_run> --intervention <m4_run>
```

### What should match and what may not
- **Config hashes:** editing `cache_dir` or `directions_run` changes the recorded config hash. That is expected. Every run records the hash of the exact config it ran with, and `.gitattributes` forces LF line endings so hashes do not depend on the OS.
- **Inputs:** seeds, item and episode generation, splits and token IDs are deterministic.
- **Activations:** GPU bf16 kernels are not guaranteed bitwise-reproducible across GPUs, drivers or library versions, so this guide doesn't promise bitwise equality. Expect small numeric differences in activations and second-decimal differences in AUROCs and effect sizes.
- **Decisions:** the pre-specified decisions should match the pilot on similar hardware, but this has not been checked:
  - selected layer 18;
  - H1 failed;
  - M3 `recurrence_detected`;
  - M4 `manipulation_failed`.
- **Stop rules:** the protocol stops at pre-specified rules. A failed gate is a result, and the commands exit 0. Do not change gates or dose grids to get further; a new protocol needs a new pre-registered config and fresh seeds.
- **Memory:** observed peak was about 4.2 GB of GPU memory and under 1 GB of host RAM after load, because weights are loaded directly to the GPU.

## Data policy
- `runs/` (activations, prompts, raw artifacts) is gitignored and never published.
- Only small, sanitized bundles under `results/` are committed. Model weights are never committed.
- All stimuli are generated by this repository's code.
