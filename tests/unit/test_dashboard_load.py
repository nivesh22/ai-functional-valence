"""Results-bundle loader: load, verify, missing sections, schema version, discovery."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from functional_valence.reporting import bundle_schema as bs
from functional_valence.reporting.demo import DEMO_NOTE, write_demo_bundle
from functional_valence.reporting.load import (
    NOT_RUN,
    BundleError,
    UnsupportedSchemaVersion,
    discover_bundles,
    load_bundle,
    status_rows,
    verify_bundle,
)


@pytest.fixture(scope="module")
def demo_dir(tmp_path_factory) -> Path:
    return write_demo_bundle(tmp_path_factory.mktemp("bundles") / "synthetic-demo")


@pytest.fixture
def demo_copy(demo_dir, tmp_path) -> Path:
    return Path(shutil.copytree(demo_dir, tmp_path / "copy"))


def test_demo_bundle_loads_fully(demo_dir):
    b = load_bundle(demo_dir)
    assert b.synthetic and b.name == "synthetic-demo"
    assert DEMO_NOTE in b.manifest.notes
    assert all(r.synthetic for r in b.manifest.source_runs)
    for attr in ("smoke", "discovery", "recurrence", "intervention", "intervention_checks"):
        assert isinstance(getattr(b, attr), dict), attr
    for attr, cols in (
        ("layer_metrics", bs.DISCOVERY_LAYER_METRICS_COLUMNS),
        ("alignment", bs.DISCOVERY_ALIGNMENT_COLUMNS),
        ("projections", bs.DISCOVERY_PROJECTIONS_COLUMNS),
        ("trajectory", bs.RECURRENCE_TRAJECTORY_COLUMNS),
        ("dose", bs.INTERVENTION_DOSE_COLUMNS),
        ("competence", bs.INTERVENTION_COMPETENCE_COLUMNS),
        ("choices", bs.CHOICES_COLUMNS),
        ("heatmap", bs.HEATMAP_COLUMNS),
    ):
        df = getattr(b, attr)
        assert isinstance(df, pd.DataFrame) and len(df), attr
        assert set(cols) <= set(df.columns), attr
    assert b.episodes and {"setback", "neutral"} == {e["condition"] for e in b.episodes}
    assert b.figures and b.warnings == []


def test_demo_text_files_use_lf(demo_dir):
    for f in demo_dir.rglob("*"):
        if f.suffix in {".csv", ".json", ".jsonl"}:
            assert b"\r\n" not in f.read_bytes(), f


def test_verify_clean_and_tampered(demo_copy):
    assert verify_bundle(demo_copy) == []
    f = demo_copy / bs.DISCOVERY_ALIGNMENT
    f.write_bytes(f.read_bytes() + b"0,0,0.9\n")
    (demo_copy / bs.CHOICES).unlink()
    problems = verify_bundle(demo_copy)
    assert any("alignment.csv" in p and "mismatch" in p for p in problems)
    assert any("choice_rates.csv" in p and "missing" in p for p in problems)


def test_verify_rejects_path_escape(demo_copy):
    mf = demo_copy / bs.BUNDLE_MANIFEST
    raw = json.loads(mf.read_text())
    raw["files"]["../outside.txt"] = "0" * 64
    mf.write_text(json.dumps(raw))
    assert any("escapes" in p for p in verify_bundle(demo_copy))


def test_missing_sections_are_none(demo_copy):
    for rel in (bs.CHOICES, bs.INTERVENTION_SUMMARY, bs.INTERVENTION_DOSE, bs.HEATMAP):
        (demo_copy / rel).unlink()
    shutil.rmtree(demo_copy / bs.FIGURES_DIR)
    b = load_bundle(demo_copy)
    assert b.choices is None and b.intervention is None and b.dose is None
    assert b.heatmap is None and b.figures == []
    assert b.discovery is not None
    rows = {(r["stage"], r["item"]): r["result"] for r in status_rows(b)}
    assert rows[("M4 intervention", "calibrated suppression")] == NOT_RUN
    assert "not run" in rows[("M5 self-regulation", "H3 choice study")]


def test_manifest_only_bundle(tmp_path):
    (tmp_path / bs.BUNDLE_MANIFEST).write_text(json.dumps(
        {"name": "x", "created_at": "2026-01-01T00:00:00Z", "synthetic": False,
         "source_runs": []}))
    b = load_bundle(tmp_path)
    assert b.discovery is None and b.episodes is None and b.trajectory is None
    assert all(r["result"] for r in status_rows(b))
    assert verify_bundle(tmp_path) == []


def test_bad_table_becomes_warning(demo_copy):
    (demo_copy / bs.DISCOVERY_ALIGNMENT).write_text("foo,bar\n1,2\n")
    b = load_bundle(demo_copy)
    assert b.alignment is None
    assert any("alignment.csv" in w for w in b.warnings)


def test_unknown_schema_major_raises(demo_copy):
    mf = demo_copy / bs.BUNDLE_MANIFEST
    raw = json.loads(mf.read_text())
    raw["schema_version"] = "2.0"
    mf.write_text(json.dumps(raw))
    with pytest.raises(UnsupportedSchemaVersion, match="2.0"):
        load_bundle(demo_copy)
    assert verify_bundle(demo_copy)  # reported as a problem, not raised


def test_minor_version_accepted(demo_copy):
    mf = demo_copy / bs.BUNDLE_MANIFEST
    raw = json.loads(mf.read_text())
    raw["schema_version"] = "1.7"
    mf.write_text(json.dumps(raw))
    assert load_bundle(demo_copy).manifest.schema_version == "1.7"


def test_not_a_bundle(tmp_path):
    with pytest.raises(BundleError):
        load_bundle(tmp_path)


def test_discover(tmp_path, demo_dir):
    shutil.copytree(demo_dir, tmp_path / "a")
    shutil.copytree(demo_dir, tmp_path / "nested" / "b")
    (tmp_path / "not_a_bundle").mkdir()
    found = discover_bundles(tmp_path)
    assert [p.name for p in found] == ["a", "b"]
    assert discover_bundles(tmp_path / "does-not-exist") == []


def test_committed_demo_bundle_verifies():
    root = Path(__file__).resolve().parents[2] / "results" / "synthetic-demo"
    if not root.exists():
        pytest.skip("results/synthetic-demo not present")
    assert verify_bundle(root) == []
    assert load_bundle(root).synthetic
