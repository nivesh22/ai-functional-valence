"""CPU end-to-end Milestone 4: tiny frozen M2 run -> intervene (calibrate -> main -> analyze).

Everything uses the random-init tiny Qwen3 (SYNTHETIC): numbers are pipeline checks, not
measurements.

Two test-only devices (documented here, not available in the real pipeline):

- Eligibility: M4 requires ``confirmatory_eligible`` frozen directions and has no allow flag (the
  M3 flag ``allow_ineligible_directions`` belongs to ``RecurrenceConfig``). A synthetic tiny
  freeze is never eligible, so these tests monkeypatch ``intervention.check_eligibility`` to
  accept it (with an exploratory reason).
- Dose status: the random tiny model gives an arbitrary calibration outcome, so the stage gating
  is exercised by monkeypatching the module-level ``intervention.select_dose`` wrapper: it calls
  the real ``intervention_stats.select_dose`` and then forces the status ("full" at the smallest
  k, or "manipulation_failed").
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from functional_valence.cli import main
from functional_valence.config import load_config
from functional_valence.evaluation import intervention_stats as istats
from functional_valence.experiments import intervention as iv_mod
from functional_valence.probing.validation import FreezeManifest
from functional_valence.runstore import RunStatus, RunStore
from tests.unit.test_discovery_pipeline import SMOKE_CFG

N_CAL = 3
N_MAIN = 4
DOSES = [1.0, 2.0]


def _dirs(runs: Path) -> set[Path]:
    return {p for p in runs.iterdir() if p.is_dir()}


def _m4_yaml(tmp: Path, runs: Path, directions_run: Path, name: str, **iv: Any) -> Path:
    raw = yaml.safe_load(SMOKE_CFG.read_text(encoding="utf-8"))
    raw["name"] = "m4-smoke"
    raw["runs_dir"] = str(runs)
    raw["limits"]["max_context_tokens"] = 4096  # byte tokenizer: ~1 token per character
    raw["intervention"] = {
        "directions_run": str(directions_run),
        "calibration_seed_offset": 21000,
        "n_calibration_seeds": N_CAL,
        "main_seed_offset": 22000,
        "n_main_seeds": N_MAIN,
        "max_steps": 40,
        "plan": {
            "intervention_layers": [0],
            "dose_grid": DOSES,
            "n_bootstrap": 200,
            "n_permutation": 200,
        },
        **iv,
    }
    path = tmp / name
    path.write_text("# synthetic M4 test config\n" + yaml.safe_dump(raw, sort_keys=False), "utf-8")
    return path


def _allow_synthetic(fm: FreezeManifest) -> list[str]:
    return [f"TEST ONLY: synthetic frozen run {fm.run_id} accepted (not confirmatory_eligible)"]


def _forced(status: str) -> Any:
    def f(calib_obs: Any, plan: Any, seed: int = 0, **kw: Any) -> istats.DoseSelection:
        real = istats.select_dose(calib_obs, plan, seed, **kw)
        k = min(plan.dose_grid) if status in ("full", "partial") else None
        return real.model_copy(
            update={
                "status": status,
                "selected_k": k,
                "status_text": istats.DOSE_STATUS_TEXT[status],
            }
        )

    return f


@pytest.fixture(scope="module")
def m2(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    runs = tmp_path_factory.mktemp("runs")
    assert main(["discover", "--config", str(SMOKE_CFG), "--runs-dir", str(runs)]) == 0
    (run_dir,) = _dirs(runs)
    assert main(["validate", "--run", str(run_dir)]) == 0
    assert main(["freeze", "--run", str(run_dir)]) == 0
    return {"runs": runs, "m2_run": run_dir, "tmp": tmp_path_factory.mktemp("cfg")}


@pytest.fixture(scope="module")
def go(m2: dict[str, Path]) -> Iterator[dict[str, Any]]:
    """Full pipeline with calibration forced to 'full' (stage gating: main and analyze run)."""
    runs = m2["runs"]
    cfg_path = _m4_yaml(m2["tmp"], runs, m2["m2_run"], "go.yaml")
    before = _dirs(runs)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(iv_mod, "check_eligibility", _allow_synthetic)
        mp.setattr(iv_mod, "select_dose", _forced("full"))
        mp.setattr(iv_mod, "CHUNK_SEEDS", 2)
        assert main(["intervene", "--config", str(cfg_path), "--runs-dir", str(runs)]) == 0
    (run_dir,) = _dirs(runs) - before
    yield {**m2, "run_dir": run_dir, "cfg_path": cfg_path}


@pytest.fixture(scope="module")
def stop(m2: dict[str, Path]) -> Iterator[dict[str, Any]]:
    """Calibration forced to 'manipulation_failed': main must never run."""
    runs = m2["runs"]
    cfg_path = _m4_yaml(m2["tmp"], runs, m2["m2_run"], "stop.yaml")
    before = _dirs(runs)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(iv_mod, "check_eligibility", _allow_synthetic)
        mp.setattr(iv_mod, "select_dose", _forced("manipulation_failed"))
        assert main(["intervene", "--config", str(cfg_path), "--runs-dir", str(runs)]) == 0
    (run_dir,) = _dirs(runs) - before
    yield {**m2, "run_dir": run_dir, "cfg_path": cfg_path}


def test_go_manifest_checks_and_tables(go: dict[str, Any]) -> None:
    store = RunStore.open(go["run_dir"])
    man = store.manifest
    assert man.status == RunStatus.done and man.synthetic is True
    for name in (
        "directions_sha256_match_freeze",
        "directions_expect_current_adapter",
        "seeds_disjoint",
        "span_located_every_setback_prompt_calibration",
        "span_located_every_setback_prompt_main",
        "suffix_tails_identical_calibration",
        "suffix_tails_identical_main",
        "weights_match_directions_run",
        "weights_unchanged",
        "no_leaked_hooks",
        "finite_activations",
        "one_event_per_readout_calibration",
        "one_event_per_readout_main",
    ):
        assert man.checks[name].passed, (name, man.checks[name])
    m = man.metrics
    assert m["calibration_complete"] is True and m["main_complete"] is True
    assert m["dose_selection"]["status"] == "full" and m["main_k"] == min(DOSES)
    sd = man.checks["seeds_disjoint"].detail
    assert sd["calibration"] == [21000, 21000 + N_CAL - 1] and sd["main"] == [22000, 22003]
    for st, n in (("calibration", N_CAL), ("main", N_MAIN)):
        itt = m[f"intention_to_treat_{st}"]
        assert itt["n_seeds_assigned"] == n and itt["n_pairs"] + itt["n_excluded"] == n
    fd = m["frozen_directions"]
    assert set(fd["intervention_directions"]) == {"0"} and "validation-selected" in fd["note"]

    obs = store.load_parquet("main-obs")
    prim = obs[~obs["exploratory"]]
    assert set(prim["mode"]) == {"noop", "sham", "target"}
    assert set(obs[obs["exploratory"]]["history"]) == {"neutral"}
    assert set(prim.loc[prim["history"] == "neutral", "mode"]) == {"noop"}
    istats.validate_obs(prim)
    comp = store.load_parquet("main-comp")
    istats.validate_comp(comp[~comp["exploratory"]])
    assert (comp["n_nll_tokens"] > 0).all()
    cal = store.load_parquet("calibration-obs")
    assert sorted(cal.loc[cal["mode"] != "noop", "k"].unique()) == DOSES

    chk = store.load_parquet("main-checks")
    noop = chk[chk["metric"] == "noop_rel_l2"]
    assert len(noop) == m["intention_to_treat_main"]["n_pairs"]
    assert (noop["value"] == 0.0).all()  # CPU fp32: no-op hooks are bit-identical
    sham = chk[chk["metric"] == "sham_b_ratio"]
    assert (sham["value"] < 1e-4).all()
    log = store.load_parquet("main-ivlog")
    assert (log["calls_applied"] == 1).all()
    t = log[(log["mode"] == "target") & ~log["exploratory"]]
    assert np.allclose(t["proj_change"], -t["delta_norm"], rtol=1e-4)
    spot = m["fp32_replay_spot_check"]
    assert spot["status"] == "ran" and spot["max_rel_l2"] < 1e-5


def test_go_reports(go: dict[str, Any]) -> None:
    run_dir = go["run_dir"]
    text = (run_dir / iv_mod.REPORT_NAME).read_text("utf-8")
    assert "SYNTHETIC DATA" in text and "**EXPLORATORY**" in text
    assert "TEST ONLY: synthetic frozen run" in text
    for sec in (
        "## Results: dose calibration",
        "## Results: manipulation checks (main seeds)",
        "## Results: primary endpoint",
        "## Results: competence and recall equivalence",
        "## Decision",
        "## Protocol amendments and direction provenance",
        "## Exploratory: target edit on neutral histories",
        "## Run details",
    ):
        assert sec in text, sec
    assert iv_mod.ORIGINAL_CONFIG_SHA_PREFIX in text and "A1 (" in text and "A3:" in text
    res = json.loads((run_dir / iv_mod.RESULTS_NAME).read_text("utf-8"))
    assert res["dose"]["status"] == "full" and res["checks"] is not None
    assert res["decision"]["category"] in istats.DECISION_TEXT
    assert "SYNTHETIC" in (run_dir / iv_mod.CALIBRATION_REPORT_NAME).read_text("utf-8")
    dose = json.loads((run_dir / iv_mod.DOSE_SELECTION_NAME).read_text("utf-8"))
    assert dose["main_allowed"] is True


def test_no_overwrite(go: dict[str, Any], capsys: Any) -> None:
    run_dir = go["run_dir"]
    before = (run_dir / iv_mod.REPORT_NAME).read_bytes()
    with pytest.raises(FileExistsError):
        iv_mod.run_analyze_intervention(run_dir)
    assert main(["intervene", "--stage", "analyze", "--run", str(run_dir)]) == 1
    assert "already exists" in capsys.readouterr().err
    with pytest.raises(FileExistsError):
        iv_mod.run_main(run_dir)
    assert (run_dir / iv_mod.REPORT_NAME).read_bytes() == before


def test_stop_rule_main_not_run(stop: dict[str, Any], capsys: Any) -> None:
    run_dir = stop["run_dir"]
    store = RunStore.open(run_dir)
    m = store.manifest.metrics
    assert m["calibration_stopped"] is True and "main_complete" not in m
    assert not any(k.startswith("main-") for k in store.manifest.artifacts)
    with pytest.raises(iv_mod.InterventionError, match="NOT run"):
        iv_mod.run_main(run_dir)
    assert main(["intervene", "--stage", "main", "--run", str(run_dir)]) == 1
    assert "NOT run" in capsys.readouterr().err
    assert not any(k.startswith("main-") for k in RunStore.open(run_dir).manifest.artifacts)
    text = (run_dir / iv_mod.REPORT_NAME).read_text("utf-8")
    assert "SYNTHETIC DATA" in text and "## Stop rule" in text
    assert (
        "**manipulation_failed**" in text and "Not run (the study stopped at calibration)." in text
    )
    assert "main stage is NOT run" in (run_dir / iv_mod.CALIBRATION_REPORT_NAME).read_text("utf-8")


def test_refuses_ineligible_and_overlap(m2: dict[str, Path]) -> None:
    runs = m2["runs"]
    cfg_path = _m4_yaml(m2["tmp"], runs, m2["m2_run"], "strict.yaml")
    before = _dirs(runs)
    with pytest.raises(iv_mod.InterventionError, match="confirmatory_eligible"):
        iv_mod.run_calibrate(load_config(cfg_path))
    assert main(["intervene", "--config", str(cfg_path)]) == 1
    bad = _m4_yaml(m2["tmp"], runs, m2["m2_run"], "overlap.yaml", main_seed_offset=10000)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(iv_mod, "check_eligibility", _allow_synthetic)
        with pytest.raises(ValueError, match="overlap"):
            iv_mod.run_calibrate(load_config(bad))
        both = _m4_yaml(m2["tmp"], runs, m2["m2_run"], "both.yaml", main_seed_offset=21001)
        with pytest.raises(ValueError, match="overlap"):
            iv_mod.run_calibrate(load_config(both))
        wrong = _m4_yaml(m2["tmp"], runs, m2["m2_run"], "layer.yaml", readout_layer=7)
        with pytest.raises(iv_mod.InterventionError, match="readout_layer"):
            iv_mod.run_calibrate(load_config(wrong))
    assert _dirs(runs) == before  # nothing created


def test_m3_ranges_are_forbidden(m2: dict[str, Path], tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    fake = runs / "m3-fake"
    fake.mkdir()
    (fake / "manifest.json").write_text(
        json.dumps({"run_id": "m3-fake", "config": {"recurrence": {"seed_offset": 22002,
                                                                   "n_seeds": 5}}}),
        "utf-8",
    )  # fmt: skip
    cfg = load_config(_m4_yaml(m2["tmp"], runs, m2["m2_run"], "m3.yaml"))
    assert cfg.intervention is not None
    frozen = iv_mod.load_frozen_run(m2["m2_run"], m2["runs"])
    with pytest.raises(ValueError, match="main seeds overlap"):
        iv_mod.check_seed_ranges(cfg.intervention, frozen, runs)
