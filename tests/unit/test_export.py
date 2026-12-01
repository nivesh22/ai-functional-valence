"""Results-bundle exporter (Milestone 6) on SYNTHETIC tiny-model runs (CPU, no network).

One module fixture builds smoke -> discover/validate/freeze -> recurrence experiment/analyze ->
intervention (calibration forced to 'manipulation_failed', so main never runs) with the
project's own pipelines; numbers are pipeline checks, not measurements.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from functional_valence.cli import main
from functional_valence.experiments import intervention as iv_mod
from functional_valence.reporting import bundle_schema as S
from functional_valence.reporting.export import (
    ExportError,
    export_bundle,
    find_unsanitized,
    sanitize,
    sanitize_text,
)
from functional_valence.runstore.atomic import sha256_file
from tests.unit.test_discovery_pipeline import SMOKE_CFG
from tests.unit.test_intervention_pipeline import _allow_synthetic, _forced, _m4_yaml
from tests.unit.test_recurrence_pipeline import _rec_yaml

TEXT = (".json", ".jsonl", ".csv", ".md")


def _new_dir(runs: Path, before: set[Path]) -> Path:
    (d,) = {p for p in runs.iterdir() if p.is_dir()} - before
    return d


def _dirs(runs: Path) -> set[Path]:
    return {p for p in runs.iterdir() if p.is_dir()}


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("runs")
    cfg_dir = tmp_path_factory.mktemp("cfg")
    out: dict[str, Path] = {"root": root, "cfg": cfg_dir}

    b = _dirs(root)
    assert main(["smoke", "--config", str(SMOKE_CFG), "--runs-dir", str(root)]) == 0
    out["smoke"] = _new_dir(root, b)

    b = _dirs(root)
    assert main(["discover", "--config", str(SMOKE_CFG), "--runs-dir", str(root)]) == 0
    out["discovery"] = _new_dir(root, b)
    assert main(["validate", "--run", str(out["discovery"])]) == 0
    assert main(["freeze", "--run", str(out["discovery"])]) == 0

    b = _dirs(root)
    rec_cfg = _rec_yaml(cfg_dir, root, out["discovery"])
    assert main(["experiment", "--config", str(rec_cfg), "--runs-dir", str(root)]) == 0
    out["recurrence"] = _new_dir(root, b)
    assert main(["analyze", "--run", str(out["recurrence"])]) == 0

    b = _dirs(root)
    m4_cfg = _m4_yaml(cfg_dir, root, out["discovery"], "m4.yaml")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(iv_mod, "check_eligibility", _allow_synthetic)
        mp.setattr(iv_mod, "select_dose", _forced("manipulation_failed"))
        assert main(["intervene", "--config", str(m4_cfg), "--runs-dir", str(root)]) == 0
    out["intervention"] = _new_dir(root, b)
    return out


@pytest.fixture(scope="module")
def bundle(runs: dict[str, Path], tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    out = tmp_path_factory.mktemp("results") / "pilot"
    bm = export_bundle(
        out,
        name="synthetic-test",
        smoke_run=runs["smoke"].name,
        discovery_run=runs["discovery"].name,
        recurrence_run=runs["recurrence"].name,
        intervention_run=runs["intervention"].name,
        runs_root=runs["root"],
    )
    return {"dir": out, "manifest": bm}


def _all_files(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if p.is_file()]


def test_file_layout_and_required_columns(bundle: dict[str, Any]) -> None:
    root: Path = bundle["dir"]
    for rel in (
        S.BUNDLE_MANIFEST,
        S.SMOKE_SUMMARY,
        S.DISCOVERY_SUMMARY,
        S.RECURRENCE_SUMMARY,
        S.RECURRENCE_EPISODES,
        S.INTERVENTION_SUMMARY,
        S.INTERVENTION_CHECKS,
    ):
        assert (root / rel).is_file(), rel
    for rel, cols in (
        (S.DISCOVERY_LAYER_METRICS, S.DISCOVERY_LAYER_METRICS_COLUMNS),
        (S.DISCOVERY_ALIGNMENT, S.DISCOVERY_ALIGNMENT_COLUMNS),
        (S.DISCOVERY_PROJECTIONS, S.DISCOVERY_PROJECTIONS_COLUMNS),
        (S.RECURRENCE_TRAJECTORY, S.RECURRENCE_TRAJECTORY_COLUMNS),
        (S.INTERVENTION_DOSE, S.INTERVENTION_DOSE_COLUMNS),
        (S.INTERVENTION_COMPETENCE, S.INTERVENTION_COMPETENCE_COLUMNS),
    ):
        df = pd.read_csv(root / rel)
        assert set(cols) <= set(df.columns), (rel, set(cols) - set(df.columns))
        assert len(df) > 0, rel
    assert not (root / S.HEATMAP).exists()
    assert not (root / S.CHOICES).exists()
    # no arrays / weights / parquet ever copied
    assert not [p for p in _all_files(root) if p.suffix in (".npz", ".npy", ".parquet", ".pt")]


def test_manifest_sha256_synthetic_and_sources(bundle: dict[str, Any]) -> None:
    root: Path = bundle["dir"]
    raw = json.loads((root / S.BUNDLE_MANIFEST).read_text(encoding="utf-8"))
    bm = S.BundleManifest.model_validate(raw)
    assert bm.synthetic is True
    assert any("SYNTHETIC" in n for n in bm.notes)
    assert {s.stage for s in bm.source_runs} == {"smoke", "discovery", "recurrence", "intervention"}
    assert all(s.synthetic for s in bm.source_runs)
    on_disk = {p.relative_to(root).as_posix() for p in _all_files(root)} - {S.BUNDLE_MANIFEST}
    assert set(bm.files) == on_disk
    for rel, sha in bm.files.items():
        assert sha256_file(root / rel) == sha, rel
    assert bm.package_version


def test_summaries_carry_run_values(bundle: dict[str, Any], runs: dict[str, Path]) -> None:
    root: Path = bundle["dir"]
    disc = json.loads((root / S.DISCOVERY_SUMMARY).read_text(encoding="utf-8"))
    fm = json.loads((runs["discovery"] / "freeze_manifest.json").read_text(encoding="utf-8"))
    assert disc["selected_layer"] == fm["selected_layer"]
    assert disc["test"]["A"]["auroc"] == fm["test_result"]["direction_a"]["eval"]["auroc"]
    assert disc["h1"]["cosine"] == fm["test_result"]["cosine_ab"]
    assert disc["test_projection_check"]["matches_freeze_manifest"] is True
    assert disc["confirmatory_eligible"] is False  # synthetic is never eligible

    rec = json.loads((root / S.RECURRENCE_SUMMARY).read_text(encoding="utf-8"))
    res = json.loads((runs["recurrence"] / "recurrence_results.json").read_text("utf-8"))
    assert rec["primary"]["B"]["mean_d"] == res["primary"]["estimate"]
    assert rec["decision"] == res["primary"]["decision"]
    assert rec["primary"]["A"]["role"] == "secondary_exploratory"
    assert any("History-text confound" in c for c in rec["caveats"])

    iv = json.loads((root / S.INTERVENTION_SUMMARY).read_text(encoding="utf-8"))
    assert iv["decision"] == "manipulation_failed"
    assert iv["main_run"] is False and iv["selected_k"] is None
    assert iv["recall_informative"] is None
    assert "manipulation_failed" in iv["reason"]
    dose = pd.read_csv(root / S.INTERVENTION_DOSE)
    assert sorted(dose["k"]) == [1.0, 2.0]
    checks = json.loads((root / S.INTERVENTION_CHECKS).read_text(encoding="utf-8"))
    assert all(set(v) == {"passed", "detail"} for v in checks.values())

    smoke = json.loads((root / S.SMOKE_SUMMARY).read_text(encoding="utf-8"))
    for key in ("run_id", "model_name", "model_revision", "device", "dtype",
                "peak_allocated_mib", "peak_reserved_mib", "tokens_per_sec", "checks"):  # fmt: skip
        assert key in smoke
    assert smoke["checks"] and all(smoke["checks"].values())


def test_episodes_reconstructed_and_match_stored_steps(
    bundle: dict[str, Any], runs: dict[str, Path]
) -> None:
    lines = (bundle["dir"] / S.RECURRENCE_EPISODES).read_text(encoding="utf-8").splitlines()
    eps = [json.loads(x) for x in lines]
    pairs = json.loads((runs["recurrence"] / "recurrence_pairs.json").read_text("utf-8"))
    assert len(eps) == 2 * len(pairs)
    by = {(p["seed"], c): p["steps"][c] for p in pairs for c in ("setback", "neutral")}
    for e in eps:
        assert e["reconstructed"] is True
        for k in ("seed", "condition", "width", "height", "walls", "tokens", "start",
                  "event_step", "terminal_score", "steps"):  # fmt: skip
            assert k in e
        stored = by[(e["seed"], e["condition"])]
        assert [s["pos"] for s in e["steps"]] == [[m["position"][1], m["position"][0]]
                                                  for m in stored]  # fmt: skip
        assert [s["event"] for s in e["steps"]] == [m["event_kind"] for m in stored]
        assert e["steps"][-1]["score"] == e["terminal_score"]
        walls = {tuple(w) for w in e["walls"]}
        assert tuple(e["start"]) not in walls
        assert not any(tuple(s["pos"]) in walls for s in e["steps"])


def test_sanitized_lf_and_small(bundle: dict[str, Any], runs: dict[str, Path]) -> None:
    root: Path = bundle["dir"]
    local = [str(runs["root"]), str(runs["root"].resolve()), runs["root"].as_posix()]
    total = 0
    for p in _all_files(root):
        data = p.read_bytes()
        total += len(data)
        if p.suffix in TEXT:
            assert b"\r\n" not in data, p
            text = data.decode("utf-8")
            assert not find_unsanitized(text), (p, find_unsanitized(text))
            for s in local:
                assert s not in text and s.replace("\\", "\\\\") not in text, p
            assert "cache_dir" not in text
    assert total < 5 * 2**20


def test_figures_render(bundle: dict[str, Any]) -> None:
    pytest.importorskip("matplotlib")
    root: Path = bundle["dir"]
    for name in ("discovery_auroc_by_layer", "direction_alignment", "test_projections",
                 "recurrence_trajectory", "intervention_dose"):  # fmt: skip
        p = root / S.FIGURES_DIR / f"{name}.png"
        assert p.is_file() and p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", name


def test_missing_stages_omitted(runs: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "only-disc"
    bm = export_bundle(out, name="d", discovery_run=runs["discovery"], figures=False)
    assert (out / S.DISCOVERY_SUMMARY).is_file()
    for d in ("smoke", "recurrence", "intervention", S.FIGURES_DIR):
        assert not (out / d).exists(), d
    for st in ("smoke", "recurrence", "intervention"):
        assert any(n.startswith(f"{st}: no run given") for n in bm.notes)
    assert [s.stage for s in bm.source_runs] == ["discovery"]


def test_missing_source_data_is_noted_not_invented(runs: dict[str, Path], tmp_path: Path) -> None:
    rec = tmp_path / "runs" / runs["recurrence"].name
    shutil.copytree(runs["recurrence"], rec)
    (rec / "recurrence_pairs.json").unlink()
    disc = tmp_path / "runs" / runs["discovery"].name
    shutil.copytree(runs["discovery"], disc, ignore=shutil.ignore_patterns("acts-*-test-*"))
    out = tmp_path / "b"
    bm = export_bundle(out, name="m", discovery_run=disc, recurrence_run=rec, figures=False)
    assert not (out / S.RECURRENCE_EPISODES).exists()
    assert (out / S.RECURRENCE_SUMMARY).is_file()
    assert not (out / S.DISCOVERY_PROJECTIONS).exists()
    assert (out / S.DISCOVERY_LAYER_METRICS).is_file()
    assert any("episodes.jsonl omitted" in n for n in bm.notes)
    assert any("test projections not exported" in n for n in bm.notes)


def test_reexport_replaces_and_refuses_foreign_dir(runs: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "b"
    export_bundle(out, name="1", discovery_run=runs["discovery"], figures=False)
    export_bundle(out, name="2", smoke_run=runs["smoke"], figures=False)
    assert not (out / "discovery").exists() and (out / S.SMOKE_SUMMARY).is_file()
    assert not [p for p in tmp_path.iterdir() if p.name.startswith((".tmp-", ".old-"))]
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ExportError):
        export_bundle(foreign, name="x", smoke_run=runs["smoke"], figures=False)
    assert (foreign / "keep.txt").is_file()


def test_cli_export(runs: dict[str, Path], tmp_path: Path, capsys: Any) -> None:
    out = tmp_path / "cli"
    argv = ["export", "--out", str(out), "--name", "cli", "--smoke", runs["smoke"].name,
            "--runs-root", str(runs["root"]), "--no-figures"]  # fmt: skip
    assert main(argv) == 0
    text = capsys.readouterr().out
    assert "SYNTHETIC export" in text and "sections: smoke" in text
    assert (out / S.BUNDLE_MANIFEST).is_file() and not (out / S.FIGURES_DIR).exists()
    assert main(["export", "--out", str(tmp_path / "x"), "--name", "x"]) == 1


def test_sanitize_helpers() -> None:
    obj = {
        "cache_dir": "D:/llm-project/hf-cache",
        "run_dir": "/home/someone/runs/x",
        "note": r"config at C:\Users\someone\cfg.yaml and /tmp/abc/def; rel configs\local.yaml",
        "nested": [{"path": "E:\\data\\a.npz"}, "A:pairs,B:within_group", "https://x.org/a"],
    }
    out = sanitize(obj)
    assert "cache_dir" not in out and "run_dir" not in out
    assert "<local-path>" in out["note"] and "someone" not in out["note"]
    assert "configs\\local.yaml" in out["note"]
    assert out["nested"][0]["path"] == "<local-path>"
    assert out["nested"][1:] == ["A:pairs,B:within_group", "https://x.org/a"]
    assert sanitize_text("no paths here: 21:38:53") == "no paths here: 21:38:53"
    assert not find_unsanitized(json.dumps(out))


def test_dashboard_reader_loads_exported_bundle(bundle: dict[str, Any]) -> None:
    from functional_valence.reporting.load import load_bundle, verify_bundle

    b = load_bundle(bundle["dir"])
    assert b.warnings == []
    assert verify_bundle(bundle["dir"]) == []
    for attr in ("smoke", "discovery", "layer_metrics", "alignment", "projections", "recurrence",
                 "trajectory", "episodes", "intervention", "dose", "intervention_checks",
                 "competence"):  # fmt: skip
        assert getattr(b, attr) is not None, attr
    assert b.synthetic is True
    step = b.episodes[0]["steps"][0]
    assert {"t", "pos", "action", "event", "score", "tokens"} <= set(step)
