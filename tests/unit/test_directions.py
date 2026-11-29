from __future__ import annotations

import json

import numpy as np
import pytest

from functional_valence.probing.directions import (
    DegenerateBaselineError,
    DirectionArtifact,
    DirectionIntegrityError,
    DirectionMismatchError,
    NonFiniteInputError,
    ZeroNormDirectionError,
    build_direction_artifact,
    direction_paths,
    fit_mean_difference,
    group_ids_hash,
    load_direction,
    project,
    save_direction,
    standardized_projection,
    vectors_sha256,
)

D = 16


def _planted(seed: int = 0, n: int = 60, shift: float = 2.0):
    rng = np.random.default_rng(seed)
    u = np.zeros(D)
    u[3] = 1.0
    neg = np.zeros(n, dtype=bool)
    neg[: n // 2] = True
    X = rng.standard_normal((n, D)).astype(np.float32)
    X[neg] += (shift * u).astype(np.float32)
    return X, neg, u


def _artifact(X, neg, **over):
    md = fit_mean_difference(X, neg)
    kw = dict(
        direction_id="A_emotion-L3-post",
        name="A_emotion",
        model_name="tiny/model",
        model_revision="abc123",
        tokenizer="tiny/model",
        layer=3,
        boundary="post",
        token_selector="last",
        discovery_items_hash="items-hash",
        discovery_group_ids_hash=group_ids_hash(["t1", "t2"]),
        provenance={"synthetic": True},
    )
    kw.update(over)
    return md, build_direction_artifact(md, X, **kw)


EXPECT = dict(
    model_name="tiny/model", model_revision="abc123", layer=3, boundary="post", hidden_size=D
)


def test_mean_difference_sign_and_values():
    X, neg, u = _planted()
    md = fit_mean_difference(X, neg)
    expected = X[neg].astype(np.float64).mean(0) - X[~neg].astype(np.float64).mean(0)
    np.testing.assert_allclose(md.raw, expected)
    assert md.raw.dtype == np.float64
    assert np.isclose(np.linalg.norm(md.unit), 1.0)
    assert md.unit @ u > 0.8  # negative-minus-positive points toward the planted shift
    assert (md.n_negative, md.n_positive) == (30, 30)
    flipped = fit_mean_difference(X, ~neg)
    np.testing.assert_allclose(flipped.unit, -md.unit)


def test_zero_norm_and_empty_class_raise():
    X = np.ones((6, D))
    neg = np.array([True, False] * 3)
    with pytest.raises(ZeroNormDirectionError):
        fit_mean_difference(X, neg)
    with pytest.raises(ZeroNormDirectionError):
        fit_mean_difference(np.random.default_rng(0).standard_normal((6, D)), np.ones(6, bool))


def test_nonfinite_and_bad_labels_raise():
    X, neg, _ = _planted()
    X[0, 0] = np.nan
    with pytest.raises(NonFiniteInputError):
        fit_mean_difference(X, neg)
    with pytest.raises(TypeError):
        fit_mean_difference(np.zeros((4, D)), np.array([1, 0, 1, 0]))


def test_projection_and_standardization():
    X, neg, _ = _planted()
    md, art = _artifact(X, neg)
    p = project(X, md.unit)
    np.testing.assert_allclose(p, X.astype(np.float64) @ md.unit)
    z = standardized_projection(X, md.unit, art.baseline_mean, art.baseline_sd)
    assert abs(z.mean()) < 1e-9 and np.isclose(z.std(ddof=1), 1.0)
    with pytest.raises(DegenerateBaselineError):
        standardized_projection(X, md.unit, 0.0, 0.0)
    with pytest.raises(ValueError):
        project(X[:, :4], md.unit)


def test_save_load_roundtrip(tmp_path):
    X, neg, _ = _planted()
    md, art = _artifact(X, neg)
    path = save_direction(art, md.raw, md.unit, tmp_path)
    assert path.suffix == ".json"
    art2, raw, unit = load_direction(path, EXPECT)
    assert art2 == art
    np.testing.assert_array_equal(raw, md.raw)
    np.testing.assert_array_equal(unit, md.unit)
    assert art2.sign_convention == "negative_minus_positive"
    # npz path works too; write-once by default
    load_direction(path.with_suffix(".npz"), EXPECT)
    with pytest.raises(FileExistsError):
        save_direction(art, md.raw, md.unit, tmp_path)


def test_save_rejects_vectors_not_matching_artifact(tmp_path):
    X, neg, _ = _planted()
    md, art = _artifact(X, neg)
    with pytest.raises(DirectionIntegrityError):
        save_direction(art, md.raw * 2, md.unit, tmp_path)


def test_tamper_detection(tmp_path):
    X, neg, _ = _planted()
    md, art = _artifact(X, neg)
    save_direction(art, md.raw, md.unit, tmp_path)
    npz, js = direction_paths(tmp_path, art.direction_id)
    raw = md.raw.copy()
    raw[0] += 1e-3
    np.savez(npz, raw=raw, unit=raw / np.linalg.norm(raw))
    with pytest.raises(DirectionIntegrityError):
        load_direction(js, EXPECT)


def test_tampered_json_hash_detected(tmp_path):
    X, neg, _ = _planted()
    md, art = _artifact(X, neg)
    js = save_direction(art, md.raw, md.unit, tmp_path)
    d = json.loads(js.read_text(encoding="utf-8"))
    d["vectors_sha256"] = "0" * 64
    js.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(DirectionIntegrityError):
        load_direction(js, EXPECT)


@pytest.mark.parametrize(
    "key,value",
    [
        ("model_name", "other/model"),
        ("model_revision", "def456"),
        ("layer", 4),
        ("boundary", "pre"),
        ("hidden_size", D + 1),
    ],
)
def test_mismatch_rejected(tmp_path, key, value):
    X, neg, _ = _planted()
    md, art = _artifact(X, neg)
    js = save_direction(art, md.raw, md.unit, tmp_path)
    with pytest.raises(DirectionMismatchError):
        load_direction(js, {**EXPECT, key: value})


def test_expect_must_name_required_keys(tmp_path):
    X, neg, _ = _planted()
    md, art = _artifact(X, neg)
    js = save_direction(art, md.raw, md.unit, tmp_path)
    with pytest.raises(ValueError):
        load_direction(js, {"model_name": "tiny/model"})
    with pytest.raises(ValueError):
        load_direction(js, {**EXPECT, "nonsense": 1})


def test_artifact_is_frozen_and_id_safe():
    X, neg, _ = _planted()
    _, art = _artifact(X, neg)
    with pytest.raises(Exception):  # noqa: B017 - pydantic frozen error
        art.layer = 5  # type: ignore[misc]
    with pytest.raises(ValueError):
        _artifact(X, neg, direction_id="../evil")
    assert isinstance(art, DirectionArtifact)


def test_vectors_sha_and_group_hash_stable():
    a = np.arange(4, dtype=np.float64)
    assert vectors_sha256(a, a) == vectors_sha256(a.astype(np.float32), a)
    assert vectors_sha256(a, a) != vectors_sha256(a, a + 1)
    assert group_ids_hash(["b", "a", "a"]) == group_ids_hash(["a", "b"])
