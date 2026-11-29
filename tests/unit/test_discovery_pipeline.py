"""CPU end-to-end discover -> validate -> freeze on the tiny random model (SYNTHETIC)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from functional_valence.cli import main
from functional_valence.config import RunConfig, load_config
from functional_valence.datasets.emotion import load_jsonl
from functional_valence.datasets.schema import ProbeItem, prompt_hash
from functional_valence.datasets.splits import check_no_leakage
from functional_valence.experiments import discovery as disc
from functional_valence.probing.directions import load_direction
from functional_valence.probing.validation import load_freeze_manifest
from functional_valence.runstore import RunStatus, RunStore
from functional_valence.runstore.atomic import sha256_file

REPO = Path(__file__).resolve().parents[2]
SMOKE_CFG = REPO / "configs" / "smoke.yaml"


def _cfg(runs_dir: Path) -> RunConfig:
    return load_config(SMOKE_CFG).model_copy(update={"runs_dir": str(runs_dir)})


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    runs = tmp_path_factory.mktemp("runs")
    eval_calls: dict[str, list[tuple[str, str]]] = {"validate": [], "freeze": []}
    loads: dict[str, list[str]] = {"validate": [], "freeze": []}
    phase = {"name": ""}
    real_eval, real_load = disc.evaluate_layer, disc.load_split_acts

    def spy_eval(layer: int, **kw: Any):  # type: ignore[no-untyped-def]
        eval_calls[phase["name"]].append((kw["emotion_eval"].split, kw["game_eval"].split))
        return real_eval(layer, **kw)

    def spy_load(store, items, source, split):  # type: ignore[no-untyped-def]
        if phase["name"]:
            loads[phase["name"]].append(split)
        return real_load(store, items, source, split)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(disc, "evaluate_layer", spy_eval)
        mp.setattr(disc, "load_split_acts", spy_load)
        assert main(["discover", "--config", str(SMOKE_CFG), "--runs-dir", str(runs)]) == 0
        (run_dir,) = [p for p in runs.iterdir() if p.is_dir()]
        phase["name"] = "validate"
        # resolve by run id under --runs-dir
        assert main(["validate", "--run", run_dir.name, "--runs-dir", str(runs)]) == 0
        phase["name"] = "freeze"
        assert main(["freeze", "--run", str(run_dir)]) == 0
    return {"run_dir": run_dir, "eval_calls": eval_calls, "loads": loads}


def test_statuses_checks_and_metrics(pipeline: dict[str, Any]) -> None:
    store = RunStore.open(pipeline["run_dir"])
    man = store.manifest
    assert man.status == RunStatus.done and man.synthetic is True
    for name in (
        "no_leakage",
        "standard_suffix_tail",
        "finite_activations",
        "weights_unchanged",
        "no_leaked_hooks",
        "directions_saved",
        "saved_directions_match_refit",
        "validation_split_only",
        "test_evaluated_once",
    ):
        assert man.checks[name].passed, (name, man.checks[name])
    assert man.checks["standard_suffix_tail"].detail["distinct_tails"] == 1
    assert man.metrics["discovery_complete"] is True
    assert man.metrics["capture_layers"] == [0, 1]
    assert "validation" in man.metrics and "freeze" in man.metrics
    assert man.metrics["freeze"]["confirmatory_eligible"] is False  # synthetic
    assert set(man.metrics["split_summary"]) == {"discovery", "validation", "test"}
    events = [e for e in store.iter_events() if e.phase == "discovery_capture"]
    items = load_jsonl(store.run_dir / disc.ITEMS_NAME)
    assert len(events) == len(items)
    assert all(e.prompt_hash and e.trajectory_id and e.split for e in events)


def test_activation_chunks_shape(pipeline: dict[str, Any]) -> None:
    store = RunStore.open(pipeline["run_dir"])
    items = load_jsonl(store.run_dir / disc.ITEMS_NAME)
    for (src, split), seq in disc.group_items(items).items():
        got, X, layers = disc.load_split_acts(store, items, src, split)
        assert [i.item_id for i in got] == [i.item_id for i in seq]
        assert X.shape == (len(seq), 2, 64) and X.dtype == np.float32
        assert np.isfinite(X).all() and layers == [0, 1]


def test_direction_artifacts_load_with_expect(pipeline: dict[str, Any]) -> None:
    store = RunStore.open(pipeline["run_dir"])
    meta = store.manifest.provenance["model_metadata"]
    for layer in (0, 1):
        for did, name in ((f"A_emotion-L{layer}", "A_emotion"), (f"B_game-L{layer}", "B_game")):
            art, raw, unit = load_direction(
                store.run_dir / "directions" / f"{did}.json",
                disc.direction_expect(meta, layer, "post"),
            )
            assert art.name == name and art.layer == layer and art.boundary == "post"
            assert art.token_selector == "last" and art.hidden_size == 64
            assert np.isclose(np.linalg.norm(unit), 1.0)
            assert art.provenance["run_id"] == store.run_id


def test_validate_never_touches_test(pipeline: dict[str, Any]) -> None:
    calls = pipeline["eval_calls"]
    assert calls["validate"] and all(c == ("validation", "validation") for c in calls["validate"])
    assert "test" not in pipeline["loads"]["validate"]
    assert set(pipeline["loads"]["validate"]) == {"discovery", "validation"}
    # freeze: exactly one evaluate_layer call, on the test split
    assert calls["freeze"] == [("test", "test")]


def test_freeze_manifest_and_refuses_second_call(
    pipeline: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    run_dir = pipeline["run_dir"]
    fm = load_freeze_manifest(run_dir / disc.FREEZE_MANIFEST_NAME)
    vres = json.loads((run_dir / disc.VALIDATION_RESULTS_NAME).read_text("utf-8"))
    assert fm.selected_layer == vres["selected_layer"]
    assert fm.test_result.split == "test" and fm.synthetic and not fm.confirmatory_eligible
    assert {d.name for d in fm.directions} == {"A_emotion", "B_game"}
    assert "emotion/test" in fm.item_hashes and "game/discovery" in fm.item_hashes
    notes = " ".join(fm.notes)
    assert "Observed-vs-own" in notes and "60 -> 200" in notes and "min_cosine_h1" in notes
    before = (run_dir / disc.FREEZE_MANIFEST_NAME).read_bytes()
    with pytest.raises(FileExistsError):
        disc.run_freeze(run_dir)
    assert main(["freeze", "--run", str(run_dir)]) == 1
    assert "already exists" in capsys.readouterr().err
    assert (run_dir / disc.FREEZE_MANIFEST_NAME).read_bytes() == before
    with pytest.raises(FileExistsError):
        disc.run_validate(run_dir)


def test_reports_have_synthetic_banner_and_sections(pipeline: dict[str, Any]) -> None:
    run_dir = pipeline["run_dir"]
    val = (run_dir / disc.VALIDATION_REPORT_NAME).read_text("utf-8")
    frz = (run_dir / disc.FREEZE_REPORT_NAME).read_text("utf-8")
    for text in (val, frz):
        assert "SYNTHETIC" in text.splitlines()[0]
    assert "Exploratory robustness metrics" in val and "NOT gated" in val
    assert "Not evaluated." in val  # no test result in the validation report
    assert "confirmatory_eligible: False" in frz
    assert ("directions_valid = PASS" in frz) or ("directions_valid = FAILED" in frz)


def test_items_no_leakage_and_variants(pipeline: dict[str, Any]) -> None:
    items = load_jsonl(pipeline["run_dir"] / disc.ITEMS_NAME)
    check_no_leakage(items)
    nofelt = [i for i in items if i.factors.get("wording_variant") == disc.NOFELT]
    full_eval = [
        i for i in items
        if i.source == "emotion" and i.split != "discovery"
        and i.factors.get("wording_variant") == disc.FULL
    ]  # fmt: skip
    assert nofelt and {i.split for i in nofelt} == {"validation", "test"}
    assert len(nofelt) == len(full_eval)
    by_id = {i.item_id: i for i in items}
    for v in nofelt:
        orig = by_id[v.item_id.removesuffix("-nofelt")]
        assert v.split == orig.split and v.group_id == orig.group_id and v.label == orig.label
        assert not disc._PERSON_FELT.search(v.body) and disc._PERSON_FELT.search(orig.body)
        assert orig.body.startswith(v.body[:-1])
    disc_items = [i for i in items if i.split == "discovery"]
    assert all(i.factors.get("wording_variant") == "full" for i in disc_items
               if i.source == "emotion")  # fmt: skip
    assert all(i.factors["reward_code"] == "points" for i in disc_items if i.source == "game")


def test_nofelt_requires_clause() -> None:
    item = ProbeItem(
        item_id="x", source="emotion", split="validation", group_id="g", pair_id="p",
        label="negative", body="Something happened. It rained.",
    )  # fmt: skip
    with pytest.raises(disc.DiscoveryError, match="felt"):
        disc.make_nofelt_variant(item)
    ok = item.model_copy(update={"body": "The bus was late, and they felt a little glum."})
    assert disc.make_nofelt_variant(ok).body == "The bus was late."
    air = item.model_copy(update={"body": "The air felt fresh, and I felt calm."})
    assert disc.make_nofelt_variant(air).body == "The air felt fresh."


def test_resume_skips_existing_chunks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(disc, "CHUNK_SIZE", 16)
    real_save = RunStore.save_arrays
    calls = {"n": 0}

    def flaky_save(self, key, **arrays):  # type: ignore[no-untyped-def]
        if key.startswith("acts-"):
            calls["n"] += 1
            if calls["n"] == 3:
                raise RuntimeError("simulated interruption")
        return real_save(self, key, **arrays)

    monkeypatch.setattr(RunStore, "save_arrays", flaky_save)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        disc.run_discover(_cfg(tmp_path))
    (run_dir,) = [p for p in tmp_path.iterdir() if p.is_dir()]
    store = RunStore.open(run_dir)
    assert store.manifest.status == RunStatus.failed
    done_before = [k for k in store.manifest.artifacts if k.startswith("acts-")]
    assert len(done_before) == 2
    n_saved = sum(store.manifest.artifacts[k].shapes["acts"][0] for k in done_before)

    # Resume via the CLI (config taken from the manifest).
    assert main(["discover", "--resume", str(run_dir)]) == 0
    store = RunStore.open(run_dir)
    assert store.manifest.status == RunStatus.done
    sess = store.manifest.metrics["capture_session"]
    assert sess["resumed"] is True and sess["chunks_skipped_existing"] == 2
    items = load_jsonl(run_dir / disc.ITEMS_NAME)
    n_chunks = sum(-(-len(s) // 16) for s in disc.group_items(items).values())
    assert len([k for k in store.manifest.artifacts if k.startswith("acts-")]) == n_chunks
    assert sess["items_captured"] == len(items) - n_saved
    # A complete run resumes as a no-op; a different config is refused.
    disc.run_discover(None, resume=run_dir)
    assert RunStore.open(run_dir).manifest.metrics["capture_session"]["items_captured"] == 0
    other = _cfg(tmp_path).model_copy(update={"seed": 99})
    with pytest.raises(disc.DiscoveryError, match="differs"):
        disc.run_discover(other, resume=run_dir)


# ------------------------------------------------------------------ protocol v2 additions


def test_reports_state_protocol_v1_and_config_sha(pipeline: dict[str, Any]) -> None:
    run_dir = pipeline["run_dir"]
    man = RunStore.open(run_dir).manifest
    sha = sha256_file(SMOKE_CFG)
    assert man.metrics["protocol_version"] == "v1"
    assert man.metrics["config_file"]["sha256"] == sha
    assert "template_bank v1" in man.metrics["lexical_control_note"]
    for name in (disc.VALIDATION_REPORT_NAME, disc.FREEZE_REPORT_NAME):
        text = (run_dir / name).read_text("utf-8")
        assert "Protocol: **v1**" in text and sha in text
        assert "Gated direction null: `refit_shuffle_quantile`" in text
    vres = json.loads((run_dir / disc.VALIDATION_RESULTS_NAME).read_text("utf-8"))
    assert vres["protocol_version"] == "v1" and vres["selection_failed"] is False
    for r in vres["results"].values():  # eval-permutation p computed (descriptive) in v1 too
        assert 0 < r["direction_a"]["eval_permutation_p"] <= 1
        assert r["direction_a"]["eval_permutation_scheme"] == "pairs"
        assert r["direction_b"]["eval_permutation_scheme"] == "within_group"
    fm = load_freeze_manifest(run_dir / disc.FREEZE_MANIFEST_NAME)
    assert not fm.selection_failed and any(sha in n for n in fm.notes)


def _capture_events(run_dir: Path) -> list[Any]:
    return [e for e in RunStore.open(run_dir).iter_events() if e.phase == "discovery_capture"]


def test_resume_logs_capture_events_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(disc, "CHUNK_SIZE", 16)
    real_save = RunStore.save_arrays
    calls = {"n": 0}

    def flaky_save(self, key, **arrays):  # type: ignore[no-untyped-def]
        if key.startswith("acts-"):
            calls["n"] += 1
            if calls["n"] == 3:  # chunk 3 fully captured, then interrupted before saving
                raise RuntimeError("simulated interruption")
        return real_save(self, key, **arrays)

    monkeypatch.setattr(RunStore, "save_arrays", flaky_save)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        disc.run_discover(_cfg(tmp_path))
    (run_dir,) = [p for p in tmp_path.iterdir() if p.is_dir()]
    store = RunStore.open(run_dir)
    saved = [k for k in store.manifest.artifacts if k.startswith("acts-")]
    n_saved = sum(store.manifest.artifacts[k].shapes["acts"][0] for k in saved)
    assert len(saved) == 2 and len(_capture_events(run_dir)) == n_saved  # saved chunks only
    disc.run_discover(None, resume=run_dir)
    items = load_jsonl(run_dir / disc.ITEMS_NAME)
    events = _capture_events(run_dir)
    assert len(events) == len(items)
    hashes = sorted(e.prompt_hash for e in events)
    assert hashes == sorted(prompt_hash(i) for i in items)  # each item exactly once


def test_resume_backfills_events_lost_after_chunk_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(disc, "CHUNK_SIZE", 16)
    real_log = RunStore.log_event
    calls = {"n": 0}

    def flaky_log(self, **fields):  # type: ignore[no-untyped-def]
        if fields.get("phase") == "discovery_capture":
            calls["n"] += 1
            if calls["n"] == 20:  # a later chunk is saved, only some of its events logged
                raise RuntimeError("simulated crash while logging")
        return real_log(self, **fields)

    monkeypatch.setattr(RunStore, "log_event", flaky_log)
    with pytest.raises(RuntimeError, match="simulated crash"):
        disc.run_discover(_cfg(tmp_path))
    monkeypatch.setattr(RunStore, "log_event", real_log)
    (run_dir,) = [p for p in tmp_path.iterdir() if p.is_dir()]
    disc.run_discover(None, resume=run_dir)
    items = load_jsonl(run_dir / disc.ITEMS_NAME)
    events = _capture_events(run_dir)
    assert sorted(e.prompt_hash for e in events) == sorted(prompt_hash(i) for i in items)
    sess = RunStore.open(run_dir).manifest.metrics["capture_session"]
    assert sess["events_backfilled"] > 0 and sess["chunks_skipped_existing"] >= 2


def _v2_yaml(tmp_path: Path, runs: Path, **gates: Any) -> Path:
    raw = _cfg(runs).model_dump(mode="json")
    raw["name"] = "smoke-tiny-v2"
    raw["discovery"]["selection_rule"] = "max_min_auroc_gated"
    raw["discovery"]["gates"].update({"direction_null": "eval_permutation_p", **gates})
    path = tmp_path / "smoke_v2.yaml"
    path.write_text("# synthetic v2 smoke\n" + yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_v2_pipeline_no_layer_selected_never_touches_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = tmp_path / "runs"
    # AUROC CI low can never exceed 1.0, so no layer can pass: forces the no-selection path.
    cfg_path = _v2_yaml(tmp_path, runs, min_auroc_ci_low=1.0)
    assert disc.protocol_version(load_config(cfg_path)) == "v2"
    assert main(["discover", "--config", str(cfg_path)]) == 0
    (run_dir,) = [p for p in runs.iterdir() if p.is_dir()]
    assert main(["validate", "--run", str(run_dir)]) == 0
    loads: list[str] = []
    real_load = disc.load_split_acts

    def spy_load(store, items, source, split):  # type: ignore[no-untyped-def]
        loads.append(split)
        return real_load(store, items, source, split)

    monkeypatch.setattr(disc, "load_split_acts", spy_load)
    assert main(["freeze", "--run", str(run_dir)]) == 0
    assert not loads  # no activations at all (in particular no test split) loaded by freeze

    man = RunStore.open(run_dir).manifest
    assert man.metrics["protocol_version"] == "v2"
    assert man.metrics["config_file"]["sha256"] == sha256_file(cfg_path)
    assert man.metrics["validation"]["selection_failed"] is True
    frz_metric = man.metrics["freeze"]
    assert frz_metric["selected_layer"] is None and frz_metric["test_evaluated"] is False
    assert frz_metric["confirmatory_eligible"] is False
    assert man.checks["test_split_not_evaluated"].passed
    assert "test_evaluated_once" not in man.checks
    fm = load_freeze_manifest(run_dir / disc.FREEZE_MANIFEST_NAME)
    assert fm.selection_failed and fm.test_result is None and fm.selected_layer is None
    assert set(fm.validation_gate_reports) == set(fm.validation_results) == {0, 1}
    frz = (run_dir / disc.FREEZE_REPORT_NAME).read_text("utf-8")
    assert "SYNTHETIC" in frz.splitlines()[0]
    assert (
        "No layer passed all validation gates; test split not evaluated; "
        "confirmatory_eligible: False" in frz
    )
    val = (run_dir / disc.VALIDATION_REPORT_NAME).read_text("utf-8")
    for text in (val, frz):
        assert "Protocol: **v2**" in text and sha256_file(cfg_path) in text
        assert "Gated direction null: `eval_permutation_p`" in text
    assert "Selected layer: **none**" in val
    with pytest.raises(FileExistsError):
        disc.run_freeze(run_dir)


def test_v2_gates_pipeline_runs_end_to_end(tmp_path: Path) -> None:
    """v2 statistics with the default gate values: whatever is selected, the run completes."""
    runs = tmp_path / "runs"
    cfg_path = _v2_yaml(tmp_path, runs)
    assert main(["discover", "--config", str(cfg_path)]) == 0
    (run_dir,) = [p for p in runs.iterdir() if p.is_dir()]
    assert main(["validate", "--run", str(run_dir)]) == 0
    assert main(["freeze", "--run", str(run_dir)]) == 0
    vres = json.loads((run_dir / disc.VALIDATION_RESULTS_NAME).read_text("utf-8"))
    fm = load_freeze_manifest(run_dir / disc.FREEZE_MANIFEST_NAME)
    assert fm.selected_layer == vres["selected_layer"]
    assert fm.selection_failed is (vres["selected_layer"] is None)
    for g in vres["gate_reports"].values():
        names = {c["name"] for c in g["direction_a"]["checks"]}
        assert "eval_permutation" in names and "shuffle_null" not in names
    assert not fm.confirmatory_eligible


def test_v2_template_bank_builds_no_nofelt_variants(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    emo = cfg.discovery.emotion.model_copy(update={"template_bank": "v2"})
    v2 = cfg.model_copy(update={"discovery": cfg.discovery.model_copy(update={"emotion": emo})})
    assert not disc.builds_nofelt_variants(v2) and disc.builds_nofelt_variants(cfg)
    items = disc.build_items(v2)
    assert not [i for i in items if i.factors.get("wording_variant") == disc.NOFELT]
    assert all(
        i.factors.get("wording_variant") == disc.FULL for i in items if i.source == "emotion"
    )
    assert disc.protocol_version(v2) == "v1"  # the template bank alone changes no statistic
