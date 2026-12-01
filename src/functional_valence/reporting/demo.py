"""Synthetic demo results bundle for dashboard development and tests.

Everything here is seeded random noise shaped to the bundle schema. It is flagged
``synthetic: true`` and is NOT a measurement of any model.
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from functional_valence.reporting import bundle_schema as bs

DEMO_NAME = "synthetic-demo"
DEMO_NOTE = "Synthetic demo data generated for UI testing; not a measurement"
_SEED = 12345


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def _write_json(path: Path, obj: Any) -> None:
    _write_text(path, json.dumps(obj, indent=2, sort_keys=True) + "\n")


def _write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n", float_format="%.4f")


def _ci(rng: np.random.Generator, centre: np.ndarray, width: float) -> tuple[np.ndarray, ...]:
    half = width * (0.5 + rng.random(centre.shape))
    return centre - half, centre + half


# ------------------------------------------------------------------------------------------
# Tiny grid episodes (generic BFS walker, not the project's planner)
# ------------------------------------------------------------------------------------------

_MOVES = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}


def _bfs_first_move(start, goals, walls, w, h):
    q = deque([(start, None)])
    seen = {start}
    while q:
        cur, first = q.popleft()
        if cur in goals and cur != start:
            return first
        for name, (dx, dy) in _MOVES.items():
            nxt = (cur[0] + dx, cur[1] + dy)
            if 0 <= nxt[0] < w and 0 <= nxt[1] < h and nxt not in walls and nxt not in seen:
                seen.add(nxt)
                q.append((nxt, first or name))
    return None


def _play(seed: int, condition: str, w: int, h: int, walls, tokens, start, target: int,
          event_step: int | None) -> dict[str, Any]:
    remaining = set(tokens)
    pos, score, steps = start, 0, []
    for t in range(1, 60):
        move = _bfs_first_move(pos, remaining, walls, w, h)
        if move is None:
            break
        dx, dy = _MOVES[move]
        pos = (pos[0] + dx, pos[1] + dy)
        event = None
        if pos in remaining:
            remaining.discard(pos)
            score += 1
            event = "success"
        elif t == event_step:
            event = condition
            if condition == "setback":
                score = max(score - 1, 0)
        steps.append({"t": t, "pos": list(pos), "action": move, "event": event, "score": score})
        if score >= target:
            break
    return {
        "seed": seed, "condition": condition, "width": w, "height": h,
        "walls": [list(p) for p in sorted(walls)], "tokens": [list(p) for p in tokens],
        "start": list(start), "event_step": event_step, "terminal_score": score, "steps": steps,
    }


def _episode_pair(seed: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng([_SEED, seed])
    w, h, target = 6, 5, 2
    cells = [(x, y) for x in range(w) for y in range(h)]
    order = rng.permutation(len(cells))
    start = cells[order[0]]
    tokens = [cells[i] for i in order[1:5]]
    walls = {cells[i] for i in order[5:9]}
    # Reference run (no event) to place the event on the first non-collecting step after a pickup.
    ref = _play(seed, "neutral", w, h, walls, tokens, start, target + 1, None)
    first_pickup = next((s["t"] for s in ref["steps"] if s["event"] == "success"), None)
    event_step = None
    if first_pickup is not None:
        event_step = next((s["t"] for s in ref["steps"]
                           if s["t"] > first_pickup and s["event"] is None), None)
    return [
        _play(seed, "setback", w, h, walls, tokens, start, target, event_step),
        _play(seed, "neutral", w, h, walls, tokens, start, target, event_step),
    ]


# ------------------------------------------------------------------------------------------


def write_demo_bundle(out_dir: str | Path, with_figures: bool = True) -> Path:
    """Write a fully populated synthetic bundle to ``out_dir`` and return the path."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(_SEED)
    layers = list(range(0, 12, 2))
    selected_layer = layers[3]

    # --- smoke
    _write_json(out / bs.SMOKE_SUMMARY, {
        "run_id": "demo-smoke", "model_name": "demo/model", "model_revision": "demo-rev",
        "device": "cpu", "dtype": "float32", "peak_allocated_mib": 0.0,
        "peak_reserved_mib": 0.0, "tokens_per_sec": None,
        "checks": {"finite_activations": True, "hooks_noop": True},
    })

    # --- discovery
    rows = []
    for split in ("validation", "test"):
        for direction in ("A", "B"):
            au = np.clip(0.5 + 0.4 * rng.random(len(layers)), 0, 1)
            lo, hi = _ci(rng, au, 0.06)
            for i, layer in enumerate(layers):
                rows.append({"split": split, "direction": direction, "layer": layer,
                             "auroc": au[i], "auroc_ci_low": max(lo[i], 0),
                             "auroc_ci_high": min(hi[i], 1)})
    lm = pd.DataFrame(rows)
    _write_csv(out / bs.DISCOVERY_LAYER_METRICS, lm)
    _write_csv(out / bs.DISCOVERY_ALIGNMENT, pd.DataFrame(
        [{"layer_a": a, "layer_b": b, "cosine": rng.uniform(-0.6, 0.6)}
         for a in layers for b in layers]))
    proj = []
    for domain in ("emotion", "game"):
        for label in (0, 1):
            for j in range(10):
                proj.append({"item_id": f"{domain}-{label}-{j:02d}", "domain": domain,
                             "label": label, "proj_A": rng.normal(label - 0.5, 1.0),
                             "proj_B": rng.normal(label - 0.5, 1.0)})
    _write_csv(out / bs.DISCOVERY_PROJECTIONS, pd.DataFrame(proj))

    def test_metric(direction: str) -> dict[str, float]:
        r = lm[(lm.split == "test") & (lm.direction == direction) & (lm.layer == selected_layer)]
        return {"auroc": round(float(r.auroc.iloc[0]), 4),
                "ci_low": round(float(r.auroc_ci_low.iloc[0]), 4),
                "ci_high": round(float(r.auroc_ci_high.iloc[0]), 4)}

    cos = round(float(rng.uniform(-0.3, 0.3)), 4)
    _write_json(out / bs.DISCOVERY_SUMMARY, {
        "run_id": "demo-discovery", "selected_layer": selected_layer, "selection_failed": False,
        "confirmatory_eligible": False,
        "h1": {"cosine": cos, "passed": False, "threshold": 0.3},
        "test": {"A": test_metric("A"), "B": test_metric("B")},
        "cross_readout": {"A_on_game": round(float(rng.uniform(0.4, 0.6)), 4),
                          "B_on_emotion": None},
        "lexical_baseline": {"emotion": round(float(rng.uniform(0.5, 0.8)), 4),
                             "game": round(float(rng.uniform(0.5, 0.8)), 4)},
        "gates": {"demo_gate_1": True, "demo_gate_2": False},
    })

    # --- recurrence
    steps = [("baseline", "baseline"), ("event", "event"), ("resolution", "resolution"),
             ("c1", "continuation"), ("c2", "continuation"), ("c3", "continuation")]
    traj = []
    for direction in ("A", "B"):
        for k, (step, phase) in enumerate(steps):
            zs, zn = rng.normal(0, 0.3), rng.normal(0, 0.3)
            d = zs - zn
            traj.append({"direction": direction, "step_order": k, "step": step, "phase": phase,
                         "n": 8, "mean_z_setback": zs, "mean_z_neutral": zn, "mean_d": d,
                         "mean_d_ci_low": d - 0.25, "mean_d_ci_high": d + 0.25})
    _write_csv(out / bs.RECURRENCE_TRAJECTORY, pd.DataFrame(traj))
    eps = [ep for seed in (1, 2, 3) for ep in _episode_pair(seed)]
    _write_text(out / bs.RECURRENCE_EPISODES,
                "".join(json.dumps(e, sort_keys=True) + "\n" for e in eps))
    _write_json(out / bs.RECURRENCE_SUMMARY, {
        "run_id": "demo-recurrence", "n_pairs": 3, "n_excluded": 0,
        "decision": "demo_decision",
        "primary": {d: {"mean_d": round(float(rng.normal(0, 0.2)), 4), "ci_low": -0.3,
                        "ci_high": 0.3, "p": round(float(rng.uniform(0.2, 0.9)), 4),
                        "dz": round(float(rng.normal(0, 0.2)), 4)} for d in ("A", "B")},
        "controls_max_abs_d": 0.2,
        "caveats": ["Synthetic demo values; no model was run."],
    })

    # --- intervention
    ks = [0.0, 1.0, 2.0, 4.0]
    gc = np.sort(rng.uniform(-0.1, 0.6, len(ks)))
    _write_csv(out / bs.INTERVENTION_DOSE, pd.DataFrame({
        "k": ks, "gap_closed": gc, "gap_closed_ci_low": gc - 0.15, "gap_closed_ci_high": gc + 0.15,
        "p": rng.uniform(0.01, 0.9, len(ks))}))
    _write_json(out / bs.INTERVENTION_CHECKS, {
        "noop_equivalence": {"passed": True, "detail": "demo"},
        "finite_tensors": {"passed": True, "detail": "demo"},
        "sham_norm_matched": {"passed": False, "detail": "demo"},
    })
    comp = []
    for mode in ("noop", "sham", "target"):
        for history in ("setback", "neutral"):
            comp.append({"mode": mode, "k": None if mode == "noop" else 2.0, "history": history,
                         "nll_per_token": rng.uniform(2, 3), "recall_accuracy": rng.uniform(0.6, 1),
                         "n": 8})
    _write_csv(out / bs.INTERVENTION_COMPETENCE, pd.DataFrame(comp))
    _write_json(out / bs.INTERVENTION_SUMMARY, {
        "run_id": "demo-intervention", "decision": "demo_decision", "selected_k": None,
        "min_gap_closed": 0.5,
        "event_gap": {"value": 0.3, "ci_low": 0.1, "ci_high": 0.5},
        "main_run": False, "recall_informative": None,
        "caveats": ["Synthetic demo values; no model was run."],
    })

    # --- choices / heatmap
    ch = []
    for cond in ("setback_sham", "setback_target", "neutral_sham", "neutral_target"):
        r = rng.dirichlet([2, 2, 2])
        for choice, rate in zip(("target", "orthogonal", "neither"), r, strict=True):
            ch.append({"condition": cond, "choice": choice, "rate": rate,
                       "ci_low": max(rate - 0.1, 0), "ci_high": min(rate + 0.1, 1), "n": 10})
    _write_csv(out / bs.CHOICES, pd.DataFrame(ch))
    _write_csv(out / bs.HEATMAP, pd.DataFrame(
        [{"source": "recurrence", "direction": d, "layer": layer, "phase": p,
          "mean_d": rng.normal(0, 0.3)}
         for d in ("A", "B") for layer in layers for p in ("baseline", "event", "continuation")]))

    # --- figure (one tiny PNG)
    if with_figures:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(3, 2), dpi=60)
        for d in ("A", "B"):
            v = lm[(lm.split == "validation") & (lm.direction == d)]
            ax.plot(v.layer, v.auroc, label=d)
        ax.set_title("SYNTHETIC demo", color="red")
        ax.legend()
        (out / bs.FIGURES_DIR).mkdir(exist_ok=True)
        fig.savefig(out / bs.FIGURES_DIR / "auroc_by_layer.png",
                    metadata={"Software": None, "Creation Time": None})
        plt.close(fig)

    # --- manifest
    files = {}
    for f in sorted(out.rglob("*")):
        if f.is_file() and f.name != bs.BUNDLE_MANIFEST:
            files[f.relative_to(out).as_posix()] = hashlib.sha256(f.read_bytes()).hexdigest()
    manifest = bs.BundleManifest(
        name=DEMO_NAME,
        created_at=datetime.now(UTC).replace(microsecond=0).isoformat(),
        synthetic=True,
        source_runs=[
            bs.SourceRun(run_id=f"demo-{s}", stage=s, synthetic=True, config_hash="0" * 16,
                         model_name="demo/model", model_revision="demo-rev", status="done")
            for s in ("smoke", "discovery", "recurrence", "intervention")
        ],
        files=files,
        package_version=None,
        git_commit=None,
        notes=[DEMO_NOTE],
    )
    _write_json(out / bs.BUNDLE_MANIFEST, manifest.model_dump(mode="json"))
    return out


if __name__ == "__main__":  # pragma: no cover
    import sys

    print(write_demo_bundle(sys.argv[1] if len(sys.argv) > 1 else "results/synthetic-demo"))
