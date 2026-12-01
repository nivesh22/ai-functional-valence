"""Synthetic-Gaussian tests for direction validation. No model, no real activations."""

from __future__ import annotations

import json

import numpy as np
import pytest

from functional_valence.config import ValidationGates
from functional_valence.datasets.schema import ProbeItem
from functional_valence.probing.validation import (
    FreezeManifest,
    FrozenDirectionRef,
    LayerResult,
    SplitData,
    evaluate_gates,
    evaluate_layer,
    load_freeze_manifest,
    render_validation_report,
    select_layer,
    write_freeze_manifest,
)

D = 32
GATES = ValidationGates(n_bootstrap=200, n_null=200)


def _directions(seed: int):
    rng = np.random.default_rng(seed)
    shared, a_spec, b_spec = rng.standard_normal((3, D))
    vA = shared + 0.5 * a_spec
    vB = shared + 0.5 * b_spec
    return vA / np.linalg.norm(vA), vB / np.linalg.norm(vB)


def _emotion(split, vA, delta, rng, n_templates=10, pairs=4, offset=0):
    rows, labels, groups, pair_ids = [], [], [], []
    for t in range(n_templates):
        tmpl = rng.standard_normal(D) * 0.5
        for p in range(pairs):
            base = tmpl + rng.standard_normal(D) * 0.3
            for lab, sgn in (("negative", 1.0), ("positive", -1.0)):
                rows.append(base + sgn * delta / 2 * vA + rng.standard_normal(D))
                labels.append(lab)
                groups.append(f"{split}-tmpl{offset + t}")
                pair_ids.append(f"{split}-tmpl{offset + t}-p{p}")
    n = len(rows)
    return SplitData(
        source="emotion",
        split=split,
        X=np.asarray(rows, dtype=np.float32),
        labels=np.array(labels),
        groups=np.array(groups),
        pair_ids=np.array(pair_ids),
        factors={"length": rng.integers(80, 120, size=n).astype(float)},
        items_hash=f"emotion-{split}",
    )


def _game(split, vB, delta, rng, n_seeds=10, offset=0):
    rows, labels, groups, codes, steps = [], [], [], [], []
    plan = ["setback", "success"] * 3 + ["neutral", "windfall"]
    for s in range(n_seeds):
        seed_base = rng.standard_normal(D) * 0.5
        code = "points" if s % 2 == 0 else "coins"
        for k, lab in enumerate(plan):
            sgn = {"setback": 1.0, "success": -1.0, "neutral": 0.0, "windfall": -1.0}[lab]
            rows.append(seed_base + sgn * delta / 2 * vB + rng.standard_normal(D))
            labels.append(lab)
            groups.append(f"{split}-seed{offset + s}")
            codes.append(code)
            steps.append(k)
    return SplitData(
        source="game",
        split=split,
        X=np.asarray(rows, dtype=np.float32),
        labels=np.array(labels),
        groups=np.array(groups),
        factors={"reward_code": np.array(codes), "step": np.array(steps, dtype=float)},
        items_hash=f"game-{split}",
    )


def _data(delta: float, seed: int = 0):
    vA, vB = _directions(seed)
    rng = np.random.default_rng(seed + 1)
    return {
        split: (_emotion(split, vA, delta, rng), _game(split, vB, delta, rng))
        for split in ("discovery", "validation", "test")
    }, (vA, vB)


def _eval(data, split, layer=4, seed=0):
    ed, gd = data["discovery"]
    ee, ge = data[split]
    return evaluate_layer(
        layer,
        emotion_discovery=ed,
        game_discovery=gd,
        emotion_eval=ee,
        game_eval=ge,
        gates=GATES,
        seed=seed,
    )


@pytest.fixture(scope="module")
def planted():
    data, truth = _data(delta=3.0)
    return data, truth, _eval(data, "validation")


@pytest.fixture(scope="module")
def null():
    data, _ = _data(delta=0.0, seed=11)
    return data, _eval(data, "validation")


def test_planted_directions_pass_all_gates(planted):
    _, (vA, vB), r = planted
    assert r.split == "validation"
    assert r.direction_a.eval.auroc > 0.9 and r.direction_b.eval.auroc > 0.9
    assert r.cosine_ab > 0.5
    assert r.cosine_ab > r.cosine_shuffle_null_quantile
    rep = evaluate_gates(r, GATES)
    assert rep.direction_a.passed and rep.direction_b.passed, rep
    assert rep.directions_valid and rep.h1_alignment_supported
    # cross-readout works because A and B share a component
    assert r.cross_a_on_game.auroc > 0.7 and r.cross_b_on_emotion.auroc > 0.7
    assert set(r.auroc_b_by_reward_code) == {"points", "coins"}
    # descriptive projections: setback > neutral > success on B
    pb = r.game_label_projection["B"]
    assert pb["setback"].mean > pb["neutral"].mean > pb["success"].mean
    assert pb["windfall"].ci_low <= pb["windfall"].mean <= pb["windfall"].ci_high
    # confound baselines present and uninformative here
    assert abs(r.feature_baseline_auroc["game"]["step"] - 0.5) < 0.2
    assert "length" in r.feature_baseline_auroc["emotion"]


def test_null_data_fails_gates_without_raising(null):
    _, r = null
    rep = evaluate_gates(r, GATES)
    assert not rep.directions_valid
    assert not rep.h1_alignment_supported
    assert not rep.direction_a.passed and not rep.direction_b.passed
    assert any("FAIL" in reason for reason in rep.direction_a.reasons)
    assert r.direction_a.eval.ci_low < GATES.min_auroc_ci_low


def test_evaluate_layer_deterministic(planted):
    data, _, r = planted
    r2 = _eval(data, "validation")
    assert r2 == r
    r3 = _eval(data, "validation", seed=1)
    assert r3.direction_a.random_null_quantile != r.direction_a.random_null_quantile


def test_result_is_json_safe(planted):
    _, _, r = planted
    json.dumps(r.model_dump(mode="json"), allow_nan=False)
    assert LayerResult.model_validate_json(r.model_dump_json()) == r


def test_split_leakage_rejected(planted):
    data, _, _ = planted
    ed, gd = data["discovery"]
    leaked = SplitData(
        source="emotion",
        split="validation",
        X=ed.X,
        labels=ed.labels,
        groups=ed.groups,
        pair_ids=ed.pair_ids,
    )
    with pytest.raises(ValueError, match="leakage"):
        evaluate_layer(
            1,
            emotion_discovery=ed,
            game_discovery=gd,
            emotion_eval=leaked,
            game_eval=data["validation"][1],
            gates=GATES,
            seed=0,
        )


def test_select_layer_rules(planted, null):
    _, _, good = planted
    _, bad = null
    res = {2: bad.model_copy(update={"layer": 2}), 4: good, 6: good.model_copy(update={"layer": 6})}
    assert select_layer(res) == 4  # tie between 4 and 6 -> lower layer
    test_like = good.model_copy(update={"split": "test"})
    with pytest.raises(ValueError, match="validation"):
        select_layer({4: test_like})
    with pytest.raises(ValueError):
        select_layer({5: good})  # key != result.layer
    with pytest.raises(ValueError):
        select_layer({4: good}, rule="best_test")


def _manifest(data, val, synthetic=True):
    test = _eval(data, "test")
    vg, tg = evaluate_gates(val, GATES), evaluate_gates(test, GATES)
    return (
        FreezeManifest(
            run_id="synthetic-run",
            synthetic=synthetic,
            selected_layer=val.layer,
            boundary="post",
            selection_rule="max_min_auroc",
            gates=GATES.model_dump(),
            validation_results={val.layer: val},
            test_result=test,
            validation_gate_report=vg,
            test_gate_report=tg,
            directions=[FrozenDirectionRef(direction_id="A", name="A_emotion", vectors_sha256="x")],
            item_hashes={"emotion/discovery": "h"},
            config_hash="c",
            confirmatory_eligible=False
            if synthetic
            else vg.directions_valid and tg.directions_valid,
        ),
        test,
        vg,
        tg,
    )


def test_freeze_manifest_write_once(tmp_path, planted):
    data, _, val = planted
    m, *_ = _manifest(data, val)
    p = tmp_path / "freeze" / "freeze_manifest.json"
    write_freeze_manifest(m, p)
    assert load_freeze_manifest(p) == m
    with pytest.raises(FileExistsError):
        write_freeze_manifest(m, p)
    assert [x.name for x in p.parent.iterdir()] == ["freeze_manifest.json"]


def test_freeze_manifest_consistency(planted):
    data, _, val = planted
    m, test, vg, tg = _manifest(data, val, synthetic=False)
    assert m.confirmatory_eligible  # planted case passes both splits
    assert m.selection_split == "validation"
    base = m.model_dump()
    with pytest.raises(ValueError):  # lying about eligibility
        FreezeManifest.model_validate({**base, "confirmatory_eligible": False})
    with pytest.raises(ValueError):  # test result for a different layer
        FreezeManifest.model_validate(
            {**base, "test_result": test.model_copy(update={"layer": 9}).model_dump()}
        )
    with pytest.raises(ValueError):  # synthetic can never be confirmatory
        FreezeManifest.model_validate({**base, "synthetic": True})


def test_report_shows_failures_and_synthetic_banner(planted, null):
    _, _, good = planted
    _, bad = null
    bad = bad.model_copy(update={"layer": 2})
    results = {2: bad, 4: good}
    reports = {k: evaluate_gates(v, GATES) for k, v in results.items()}
    md = render_validation_report(results, select_layer(results), reports, None, synthetic=True)
    assert "SYNTHETIC" in md
    assert "FAILED" in md
    assert "| 2 |" in md and "| 4 (selected) |" in md
    assert "not probabilities" in md
    assert "consciousness" in md
    assert "cluster bootstrap" in md
    real = render_validation_report({4: good}, 4, {4: reports[4]}, None, synthetic=False)
    assert "SYNTHETIC" not in real


def test_split_data_from_items():
    items = [
        ProbeItem(
            item_id=f"e{i}",
            source="emotion",
            split="discovery",
            group_id=f"t{i // 2}",
            pair_id=f"p{i // 2}",
            label="negative" if i % 2 == 0 else "positive",
            body="x" * (10 + i),
            factors={"topic": "work"},
        )
        for i in range(6)
    ]
    sd = SplitData.from_items(items, np.zeros((6, 4), dtype=np.float32))
    assert sd.items_hash and sd.pair_ids is not None
    np.testing.assert_array_equal(sd.factors["length"], np.arange(10, 16))
    keep, neg = sd.binary()
    assert keep.all() and neg.sum() == 3
    with pytest.raises(ValueError):
        SplitData(
            source="emotion",
            split="discovery",
            X=np.zeros((1, 4)),
            labels=np.array(["setback"]),
            groups=np.array(["g"]),
        )


# ------------------------------------------------------------------ protocol v2

V2_GATES = GATES.model_copy(update={"direction_null": "eval_permutation_p"})


def test_eval_permutation_metrics_always_computed(planted, null):
    _, _, good = planted
    _, bad = null
    assert good.direction_a.eval_permutation_scheme == "pairs"
    assert good.direction_b.eval_permutation_scheme == "within_group"
    assert good.direction_a.eval_permutation_p == pytest.approx(1 / (GATES.n_null + 1))
    assert bad.direction_a.eval_permutation_p > V2_GATES.alpha
    # v1 gates still check the refit-shuffle quantile, v2 gates the permutation p
    v1_names = {c.name for c in evaluate_gates(good, GATES).direction_a.checks}
    v2_names = {c.name for c in evaluate_gates(good, V2_GATES).direction_a.checks}
    assert "shuffle_null" in v1_names and "eval_permutation" not in v1_names
    assert "eval_permutation" in v2_names and "shuffle_null" not in v2_names
    assert {"ci_low", "random_null", "beats_confounds"} <= v2_names
    rep = evaluate_gates(bad, V2_GATES)
    assert not rep.direction_a.passed and not rep.directions_valid


def test_saturated_refit_null_fails_v1_but_passes_v2():
    """Documents the v1 failure mode and its fix.

    With a strong paired signal, flipping half the discovery pairs and refitting still yields a
    direction carrying the signal, at random sign: the refit-shuffle null's q95 is AUROC 1.0 and
    the observed AUROC (1.0) cannot exceed it. The v2 eval-permutation null keeps the direction
    fixed and permutes eval labels, so it is not degenerate.
    """
    data, _ = _data(delta=10.0)
    r = _eval(data, "validation")
    a = r.direction_a
    assert a.eval.auroc == 1.0 and a.shuffle_null_quantile == 1.0  # saturated
    v1 = evaluate_gates(r, GATES)
    shuffle = next(c for c in v1.direction_a.checks if c.name == "shuffle_null")
    assert not shuffle.passed and not v1.direction_a.passed and not v1.directions_valid
    v2 = evaluate_gates(r, V2_GATES)
    perm = next(c for c in v2.direction_a.checks if c.name == "eval_permutation")
    assert perm.passed and perm.threshold == V2_GATES.alpha
    assert (
        perm.reason == f"PASS: A_emotion eval-permutation p = {a.eval_permutation_p:.4f} < 0.0500"
    )
    assert v2.direction_a.passed and v2.directions_valid
    # the refit-shuffle null is still computed and reported (descriptive in v2)
    assert r.direction_a.shuffle_null_p is not None


def _layers(planted, null):
    _, _, good = planted
    _, bad = null
    # Layer 6 has the best min AUROC but fails its own CI gate.
    flashy_a = good.direction_a.model_copy(
        update={"eval": good.direction_a.eval.model_copy(update={"auroc": 0.999, "ci_low": 0.5})}
    )
    flashy = good.model_copy(
        update={
            "layer": 6,
            "direction_a": flashy_a,
            "direction_b": good.direction_b.model_copy(
                update={"eval": good.direction_b.eval.model_copy(update={"auroc": 0.999})}
            ),
        }
    )
    return {2: bad.model_copy(update={"layer": 2}), 4: good, 6: flashy}


def test_gated_selection_picks_best_passing_layer(planted, null):
    res = _layers(planted, null)
    assert select_layer(res) == 6  # v1 rule picks a layer failing its own gates
    assert not evaluate_gates(res[6], V2_GATES).directions_valid
    assert select_layer(res, "max_min_auroc_gated", V2_GATES) == 4
    both = {**res, 8: res[4].model_copy(update={"layer": 8})}
    assert select_layer(both, "max_min_auroc_gated", V2_GATES) == 4  # tie -> lower layer


def test_gated_selection_none_and_guards(planted, null):
    res = _layers(planted, null)
    assert select_layer({2: res[2], 6: res[6]}, "max_min_auroc_gated", V2_GATES) is None
    with pytest.raises(ValueError, match="requires gates"):
        select_layer(res, "max_min_auroc_gated")
    test_like = res[4].model_copy(update={"split": "test"})
    with pytest.raises(ValueError, match="validation"):
        select_layer({4: test_like}, "max_min_auroc_gated", V2_GATES)


def _no_selection_manifest(val_results, **over):
    reports = {k: evaluate_gates(v, V2_GATES) for k, v in val_results.items()}
    kw = dict(
        run_id="synthetic-run",
        synthetic=True,
        selected_layer=None,
        boundary="post",
        selection_rule="max_min_auroc_gated",
        selection_failed=True,
        gates=V2_GATES.model_dump(),
        validation_results=val_results,
        test_result=None,
        validation_gate_report=None,
        test_gate_report=None,
        directions=[],
        validation_gate_reports=reports,
        item_hashes={"emotion/discovery": "h"},
        config_hash="c",
        confirmatory_eligible=False,
    )
    kw.update(over)
    return FreezeManifest(**kw)


def test_no_selection_freeze_manifest(tmp_path, planted, null):
    data, _, good = planted
    _, bad = null
    m = _no_selection_manifest({2: bad.model_copy(update={"layer": 2})})
    p = tmp_path / "freeze_manifest.json"
    write_freeze_manifest(m, p)
    assert load_freeze_manifest(p) == m
    assert m.selection_failed and m.test_result is None and m.selected_layer is None
    bad2 = {2: bad.model_copy(update={"layer": 2})}
    with pytest.raises(ValueError, match="must not carry"):
        _no_selection_manifest(bad2, test_result=_eval(data, "test", layer=2))
    with pytest.raises(ValueError, match="max_min_auroc_gated"):
        _no_selection_manifest(bad2, selection_rule="max_min_auroc")
    with pytest.raises(ValueError):
        _no_selection_manifest(bad2, confirmatory_eligible=True)
    with pytest.raises(ValueError, match="passes its validation"):
        _no_selection_manifest({4: good})
    with pytest.raises(ValueError, match="cover every"):
        _no_selection_manifest(bad2, validation_gate_reports={})
    # Without selection_failed the selection fields stay mandatory.
    with pytest.raises(ValueError, match="required unless selection_failed"):
        _no_selection_manifest(bad2, selection_failed=False, validation_gate_reports={})


def test_report_states_gated_null_and_no_selection(planted, null):
    res = _layers(planted, null)
    sub = {2: res[2], 6: res[6]}
    reports = {k: evaluate_gates(v, V2_GATES) for k, v in sub.items()}
    md = render_validation_report(
        sub, None, reports, None, synthetic=True, selection_rule="max_min_auroc_gated"
    )
    assert "Selected layer: **none**" in md and "will not be evaluated" in md
    assert "Gated direction null: `eval_permutation_p`" in md
    assert "A perm p" in md and "Not evaluated." in md
    v1 = {k: evaluate_gates(v, GATES) for k, v in res.items()}
    md1 = render_validation_report(res, select_layer(res), v1, None, synthetic=True)
    assert "Gated direction null: `refit_shuffle_quantile`" in md1
