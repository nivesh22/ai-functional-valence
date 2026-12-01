"""CPU end-to-end Milestone 3: smoke discover -> validate -> freeze -> experiment -> analyze.

Everything here uses the random-init tiny Qwen3 (SYNTHETIC): numbers are pipeline checks, not
measurements. The tiny freeze is never confirmatory_eligible (synthetic), so the recurrence
config sets allow_ineligible_directions (except in the refusal test).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from functional_valence.cli import main
from functional_valence.config import load_config
from functional_valence.evaluation.recurrence_stats import REQUIRED_COLUMNS
from functional_valence.experiments import recurrence as rec_mod
from functional_valence.experiments.discovery import DIRECTIONS_DIR, FREEZE_MANIFEST_NAME
from functional_valence.models.hf import HFAdapter
from functional_valence.probing.directions import DirectionMismatchError
from functional_valence.probing.validation import load_freeze_manifest
from functional_valence.runstore import RunStatus, RunStore
from tests.unit.test_discovery_pipeline import SMOKE_CFG

N_SEEDS = 5


def _dirs(runs: Path) -> set[Path]:
    return {p for p in runs.iterdir() if p.is_dir()}


def _rec_yaml(tmp: Path, runs: Path, directions_run: Path, name: str = "rec.yaml",
              **rec_overrides: Any) -> Path:  # fmt: skip
    raw = yaml.safe_load(SMOKE_CFG.read_text(encoding="utf-8"))
    raw["name"] = "rec-smoke"
    raw["runs_dir"] = str(runs)
    raw["limits"]["max_context_tokens"] = 4096  # byte tokenizer: ~1 token per character
    raw["recurrence"] = {
        "directions_run": str(directions_run),
        "allow_ineligible_directions": True,
        "n_seeds": N_SEEDS,
        "seed_offset": 20000,
        "max_steps": 40,
        "analysis": {"n_bootstrap": 200, "n_permutation": 200},
        **rec_overrides,
    }
    path = tmp / name
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def m2(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    runs = tmp_path_factory.mktemp("runs")
    assert main(["discover", "--config", str(SMOKE_CFG), "--runs-dir", str(runs)]) == 0
    (run_dir,) = _dirs(runs)
    assert main(["validate", "--run", str(run_dir)]) == 0
    assert main(["freeze", "--run", str(run_dir)]) == 0
    return {"runs": runs, "m2_run": run_dir, "tmp": tmp_path_factory.mktemp("cfg")}


@pytest.fixture(scope="module")
def rec(m2: dict[str, Path]) -> dict[str, Any]:
    runs = m2["runs"]
    cfg_path = _rec_yaml(m2["tmp"], runs, m2["m2_run"])
    before = _dirs(runs)
    assert main(["experiment", "--config", str(cfg_path), "--runs-dir", str(runs)]) == 0
    (run_dir,) = _dirs(runs) - before
    assert main(["analyze", "--run", run_dir.name, "--runs-dir", str(runs)]) == 0
    return {**m2, "run_dir": run_dir, "cfg_path": cfg_path}


def test_manifest_done_checks_and_itt(rec: dict[str, Any]) -> None:
    store = RunStore.open(rec["run_dir"])
    man = store.manifest
    assert man.status == RunStatus.done and man.synthetic is True
    for name in (
        "directions_sha256_match_freeze",
        "directions_expect_current_adapter",
        "no_seed_overlap_with_m2",
        "standard_suffix_tail",
        "suffix_tail_matches_directions_run",
        "identical_input_token_ids",
        "weights_match_directions_run",
        "finite_activations",
        "weights_unchanged",
        "no_leaked_hooks",
        "one_event_per_prompt",
        "identical_input_controls",
    ):
        assert man.checks[name].passed, (name, man.checks[name])
    itt = man.metrics["intention_to_treat"]
    assert itt["n_seeds_assigned"] == N_SEEDS
    assert itt["n_pairs"] + itt["n_excluded"] == N_SEEDS and itt["n_pairs"] >= 2
    assert len(itt["exclusions"]) == itt["n_excluded"]
    fd = man.metrics["frozen_directions"]
    fm = load_freeze_manifest(rec["m2_run"] / FREEZE_MANIFEST_NAME)
    assert fd["run_id"] == fm.run_id and fd["selected_layer"] == fm.selected_layer
    assert {d["vectors_sha256"] for d in fd["directions"].values()} == {
        d.vectors_sha256 for d in fm.directions
    }
    assert man.metrics["config_file"]["sha256"]
    srcs = man.metrics["forbidden_seed_sources"]
    assert srcs[0]["run_id"] == fm.run_id and srcs[0]["seed_offset"] == 10000
    # recurrence runs (no game items) are not counted as Milestone 2 seed sources
    assert all(s["role"] != "other_m2_run" for s in srcs)
    assert man.metrics["recurrence_analysis"]["controls_passed"] is True
    sess = man.metrics["capture_session"]
    assert sess["prompts_captured"] == itt["n_prompts"] and sess["chunks_skipped_existing"] == 0


def test_projection_table_and_events(rec: dict[str, Any]) -> None:
    store = RunStore.open(rec["run_dir"])
    df = store.load_parquet(rec_mod.PROJECTIONS_KEY)
    for col in (*REQUIRED_COLUMNS, "raw_dot", "prompt_id", "event_step", "offset"):
        assert col in df.columns, col
    n_prompts = store.manifest.metrics["intention_to_treat"]["n_prompts"]
    assert len(df) == 2 * n_prompts and set(df["direction"]) == {"A", "B"}
    assert np.isfinite(df[["z", "raw_dot"]].to_numpy()).all()
    # z is the standardized raw dot with the discovery baseline of each direction
    for key, d in store.manifest.metrics["frozen_directions"]["directions"].items():
        sub = df[df["direction"] == key]
        z = (sub["raw_dot"] - d["baseline_mean"]) / d["baseline_sd"]
        assert np.allclose(sub["z"], z, atol=1e-12)
    events = [e for e in store.iter_events() if e.phase in rec_mod.EVENT_PHASES]
    assert len(events) == n_prompts
    b = df[df["direction"] == "B"].set_index("prompt_id")
    for e in events[:20]:
        assert e.trajectory_id.startswith("seed-") and e.prompt_hash and e.elapsed_ms is not None
        pid = f"rec-{e.trajectory_id[5:]}-{e.condition}-{e.phase}" + (
            "" if e.step is None else f"-c{e.step}"
        )
        assert np.isclose(e.projection, b.loc[pid, "z"])


def test_report_banners_and_controls(rec: dict[str, Any]) -> None:
    run_dir = rec["run_dir"]
    text = (run_dir / rec_mod.REPORT_NAME).read_text("utf-8")
    assert "SYNTHETIC DATA" in text
    assert "**EXPLORATORY**" in text and rec_mod.PILOT_REASON in text
    assert "not confirmatory_eligible" in text
    assert "## Length-matched subset (EXPLORATORY)" in text
    assert "## Pre-specified primary endpoint" in text and "## Identical-input controls" in text
    res = json.loads((run_dir / rec_mod.RESULTS_NAME).read_text("utf-8"))
    ctrl = res["controls"]
    assert ctrl["passed"] is True and set(ctrl["max_abs_d"]) == {"baseline", "reset"}
    for ph, v in ctrl["max_abs_d"].items():
        assert v is not None and v <= ctrl["tolerance"], (ph, v)
    print("CPU fp32 identical-input max |d|:", ctrl["max_abs_d"])
    assert res["primary"]["decision"] in ("recurrence_detected", "not_detected")
    assert res["length_matched_exploratory"]["analysis"] == "exploratory"
    assert (run_dir / rec_mod.TRAJECTORY_CSV_NAME).is_file()


def test_refuses_ineligible_directions(m2: dict[str, Path], capsys: Any) -> None:
    runs = m2["runs"]
    cfg_path = _rec_yaml(m2["tmp"], runs, m2["m2_run"], "strict.yaml",
                         allow_ineligible_directions=False)  # fmt: skip
    before = _dirs(runs)
    with pytest.raises(rec_mod.RecurrenceError, match="not confirmatory_eligible"):
        rec_mod.run_experiment(load_config(cfg_path))
    assert main(["experiment", "--config", str(cfg_path)]) == 1
    assert "confirmatory_eligible" in capsys.readouterr().err
    assert _dirs(runs) == before  # nothing created


def test_forbidden_seed_overlap_raises(m2: dict[str, Path]) -> None:
    runs = m2["runs"]
    cfg_path = _rec_yaml(m2["tmp"], runs, m2["m2_run"], "overlap.yaml", seed_offset=10000)
    before = _dirs(runs)
    with pytest.raises(ValueError, match="overlap"):
        rec_mod.run_experiment(load_config(cfg_path))
    assert _dirs(runs) == before


def test_direction_mismatch_raises(m2: dict[str, Path]) -> None:
    run_dir = m2["m2_run"]
    fm = load_freeze_manifest(run_dir / FREEZE_MANIFEST_NAME)
    meta = RunStore.open(run_dir).manifest.provenance["model_metadata"]
    ddir = run_dir / DIRECTIONS_DIR
    ok = rec_mod.load_frozen_directions(ddir, fm, meta, fm.selected_layer, fm.boundary)
    assert set(ok) == {"A", "B"}
    with pytest.raises(DirectionMismatchError, match="layer"):
        rec_mod.load_frozen_directions(ddir, fm, meta, fm.selected_layer + 7, fm.boundary)
    with pytest.raises(DirectionMismatchError, match="hidden_size"):
        rec_mod.load_frozen_directions(ddir, fm, {**meta, "hidden_size": 65}, fm.selected_layer,
                                       fm.boundary)  # fmt: skip


def test_analyze_refuses_overwrite(rec: dict[str, Any], capsys: Any) -> None:
    run_dir = rec["run_dir"]
    before = {n: (run_dir / n).read_bytes() for n in (rec_mod.RESULTS_NAME, rec_mod.REPORT_NAME)}
    with pytest.raises(FileExistsError):
        rec_mod.run_analyze(run_dir)
    assert main(["analyze", "--run", str(run_dir)]) == 1
    assert "already exists" in capsys.readouterr().err
    assert main(["analyze", "--run", str(run_dir), "--force-reanalyze"]) == 0
    for n, b in before.items():
        assert (run_dir / n).read_bytes() == b
    extra = sorted(run_dir.glob("recurrence_results-*.json"))
    assert len(extra) == 1
    again = json.loads(extra[0].read_text("utf-8"))
    first = json.loads(before[rec_mod.RESULTS_NAME])
    assert again["primary"]["estimate"] == first["primary"]["estimate"]  # deterministic
    assert len(RunStore.open(run_dir).manifest.metrics["recurrence_reanalyses"]) == 1


def test_resume_skips_chunks(rec: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    runs = rec["runs"]
    monkeypatch.setattr(rec_mod, "CHUNK_SIZE", 16)
    real = HFAdapter.forward_capture
    calls = {"n": 0}

    def flaky(self, token_ids, specs):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        if calls["n"] > 20:
            raise RuntimeError("simulated interruption")
        return real(self, token_ids, specs)

    monkeypatch.setattr(HFAdapter, "forward_capture", flaky)
    before = _dirs(runs)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        rec_mod.run_experiment(load_config(rec["cfg_path"]), config_path=rec["cfg_path"])
    (run_dir,) = _dirs(runs) - before
    store = RunStore.open(run_dir)
    assert store.manifest.status == RunStatus.failed
    assert rec_mod.chunk_key(0) in store.manifest.artifacts
    assert rec_mod.chunk_key(1) not in store.manifest.artifacts
    monkeypatch.setattr(HFAdapter, "forward_capture", real)
    assert main(["experiment", "--resume", str(run_dir)]) == 0
    store = RunStore.open(run_dir)
    assert store.manifest.status == RunStatus.done
    sess = store.manifest.metrics["capture_sessions"]
    assert len(sess) == 1 and sess[-1]["resumed"] is True  # failed session recorded nothing
    assert sess[-1]["chunks_skipped_existing"] == 1
    n_prompts = store.manifest.metrics["intention_to_treat"]["n_prompts"]
    assert sess[-1]["prompts_captured"] == n_prompts - 16
    events = [e for e in store.iter_events() if e.phase in rec_mod.EVENT_PHASES]
    assert len(events) == n_prompts  # no duplicates
    resumed = store.load_parquet(rec_mod.PROJECTIONS_KEY)
    full = RunStore.open(rec["run_dir"]).load_parquet(rec_mod.PROJECTIONS_KEY)
    assert np.allclose(resumed["z"].to_numpy(), full["z"].to_numpy(), atol=1e-10)
    assert (resumed["prompt_id"] == full["prompt_id"]).all()
