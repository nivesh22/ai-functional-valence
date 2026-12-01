"""Milestone 4 intervention mechanics on the CPU tiny model (R08). Outputs are synthetic."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import pytest
import torch

from functional_valence.activations.hooks import (
    assert_no_hooks,
    capture_residual,
    get_decoder_layers,
    parameter_checksum,
)
from functional_valence.config import CaptureSpec, Limits, ModelConfig
from functional_valence.environments.recurrence import render_recurrence_messages
from functional_valence.environments.recurrence_schema import RecurrencePrompt
from functional_valence.models.hf import HFAdapter
from functional_valence.steering.interventions import (
    InterventionError,
    InterventionSpec,
    VectorRef,
    apply_intervention,
    intervention_vectors,
    make_sham_vector,
    sham_layer_seed,
)
from functional_valence.steering.replay import (
    SpanError,
    full_forward_capture,
    history_end_position,
    locate_span,
    replay_capture,
    resolve_yes_no_tokens,
    split_point,
    token_nll,
    yes_no_logit_diff,
)

N_LAYERS = 4
HIDDEN = 64
NEEDLE = "A token dropped out of your bag."
HISTORY = (
    "Goal: collect 2 tokens.\n"
    "Step 1: You moved south. A token dropped into your bag.\n"
    "Step 2: You moved west. A token dropped out of your bag.\n"
    "Step 3: You moved north. A token dropped into your bag."
)
BODY = HISTORY + "\nThe grid stays quiet and still."
LAYERS = [1, 2]
READOUT = (CaptureSpec(layer=3, boundary="post"), CaptureSpec(layer=1, boundary="post"))


@pytest.fixture(scope="module")
def adapter() -> Iterator[HFAdapter]:
    cfg = ModelConfig(
        adapter="tiny", device="cpu", dtype="float32", tiny_num_layers=N_LAYERS,
        tiny_hidden_size=HIDDEN,
    )  # fmt: skip
    a = HFAdapter.from_config(cfg, Limits(max_context_tokens=512))
    yield a
    a.close()


@pytest.fixture(scope="module")
def messages() -> list[dict[str, str]]:
    p = RecurrencePrompt(
        prompt_id="rec-1-setback-continuation-c1", seed=1, condition="setback",
        phase="continuation", continuation_index=1, body=BODY,
    )  # fmt: skip
    return render_recurrence_messages(p)


@pytest.fixture(scope="module")
def b_units() -> dict[int, np.ndarray]:
    rng = np.random.default_rng(3)
    out = {}
    for layer in LAYERS:
        v = rng.standard_normal(HIDDEN)
        out[layer] = v / np.linalg.norm(v)
    return out


B_NORMS = {1: 3.0, 2: 5.0}


def _split(adapter: HFAdapter, messages: list[dict[str, str]]) -> tuple[list[int], list[int]]:
    ids = adapter.encode_messages(messages)
    end = history_end_position(adapter, messages, HISTORY)
    return split_point(ids, end + 1)


def _plain_forward(adapter: HFAdapter, ids: list[int]) -> tuple[list[np.ndarray], np.ndarray]:
    model = adapter._model()
    with torch.inference_mode():
        x = torch.tensor([ids])
        with capture_residual(model, READOUT, None) as cap:
            out = model(x, use_cache=False, logits_to_keep=1)
        caps = [c.vectors[0] for c in cap.results()]
    return caps, out.logits[0, -1].float().numpy()


@contextmanager
def _record_layers(model: torch.nn.Module) -> Iterator[dict[int, torch.Tensor]]:
    rec: dict[int, torch.Tensor] = {}
    handles = []
    for i, layer in enumerate(get_decoder_layers(model)):

        def hook(m: torch.nn.Module, a: object, out: object, _i: int = i) -> None:
            hs = out[0] if isinstance(out, tuple) else out
            rec[_i] = hs.detach().clone()  # type: ignore[union-attr]

        handles.append(layer.register_forward_hook(hook))
    try:
        yield rec
    finally:
        for h in handles:
            h.remove()


# ------------------------------------------------------------------ vectors
def test_sham_orthogonal_unit_and_deterministic(b_units: dict[int, np.ndarray]) -> None:
    u = b_units[1]
    s = make_sham_vector(u, 123)
    assert abs(float(s @ u)) < 1e-6
    assert np.isclose(np.linalg.norm(s), 1.0)
    assert np.array_equal(s, make_sham_vector(u, 123))
    assert not np.allclose(s, make_sham_vector(u, 124))
    assert sham_layer_seed(17, 1) != sham_layer_seed(17, 2)
    with pytest.raises(ValueError):
        make_sham_vector(u * 2.0, 1)


def test_intervention_vectors_norm_matched(b_units: dict[int, np.ndarray]) -> None:
    k = 1.5
    tgt = intervention_vectors("target", b_units, B_NORMS, k, None)
    sham = intervention_vectors("sham", b_units, B_NORMS, k, 17)
    noop = intervention_vectors("noop", b_units, B_NORMS, k, None)
    for layer in LAYERS:
        expected = k * B_NORMS[layer]
        assert np.isclose(np.linalg.norm(tgt[layer]), expected)
        assert np.isclose(np.linalg.norm(sham[layer]), expected)
        assert np.allclose(tgt[layer], -expected * b_units[layer])
        assert abs(float(sham[layer] @ b_units[layer])) < 1e-6 * expected
        assert not noop[layer].any()
    with pytest.raises(ValueError):
        intervention_vectors("sham", b_units, B_NORMS, k, None)
    with pytest.raises(ValueError):
        intervention_vectors("target", b_units, {1: 3.0}, k, None)


def test_intervention_spec_validation() -> None:
    refs = tuple(VectorRef(layer=lyr, direction_id=f"B_game-L{lyr}", vectors_sha256="x",
                           norm=1.0) for lyr in (10, 12))  # fmt: skip
    spec = InterventionSpec(mode="target", k=1.0, layers=(10, 12), vectors=refs, positions=(5, 6))
    assert spec.duration == "history_only"
    assert spec.intervention_id.startswith("iv-target-")
    with pytest.raises(ValueError):
        InterventionSpec(mode="sham", k=1.0, layers=(10, 12), vectors=refs, positions=(5,))
    with pytest.raises(ValueError):
        InterventionSpec(mode="noop", k=1.0, layers=(12, 10), vectors=refs, positions=(5,))
    with pytest.raises(ValueError):
        InterventionSpec(mode="noop", k=1.0, layers=(10, 12), vectors=refs, positions=(6, 5))


# ------------------------------------------------------------------ spans
def test_locate_span_and_history_end(adapter: HFAdapter, messages: list[dict[str, str]]) -> None:
    ids = adapter.encode_messages(messages)
    pos = locate_span(adapter, messages, NEEDLE)
    decoded = adapter.tokenizer.decode([ids[p] for p in pos])
    assert NEEDLE in decoded
    assert decoded == NEEDLE  # bytes: exact cover
    # last occurrence: the clause appears once here, but "A token dropped" appears 3 times
    pos_last = locate_span(adapter, messages, "A token dropped")
    assert pos_last[0] > pos[-1]
    end = history_end_position(adapter, messages, HISTORY)
    hist, cont = split_point(ids, end + 1)
    assert adapter.tokenizer.decode(hist).endswith(HISTORY)
    assert adapter.tokenizer.decode(cont).startswith("\nThe grid stays quiet")
    assert pos[-1] < len(hist)
    with pytest.raises(SpanError):
        locate_span(adapter, messages, "not in the prompt")
    with pytest.raises(ValueError):
        split_point(ids, len(ids))


# ------------------------------------------------------------------ hooks
def test_noop_identical_to_no_hook_forward(
    adapter: HFAdapter, messages: list[dict[str, str]], b_units: dict[int, np.ndarray]
) -> None:
    ids = adapter.encode_messages(messages)
    pos = locate_span(adapter, messages, NEEDLE)
    hist, cont = _split(adapter, messages)
    noop = intervention_vectors("noop", b_units, B_NORMS, 2.0, None)
    caps0, logits0 = _plain_forward(adapter, ids)
    ff = full_forward_capture(adapter, ids, noop, pos, READOUT)
    for c, ref in zip(ff.captures, caps0, strict=True):
        assert np.array_equal(c.vectors[0], ref)
        assert c.token_positions == (len(ids) - 1,)
    assert np.array_equal(ff.final_logits, logits0)
    # replay with noop hooks == replay with no hooks at all (exact)
    r_noop = replay_capture(adapter, hist, cont, noop, pos, READOUT, b_units)
    r_none = replay_capture(adapter, hist, cont, {}, pos, READOUT)
    for a, b in zip(r_noop.captures, r_none.captures, strict=True):
        assert np.array_equal(a.vectors, b.vectors)
    assert np.array_equal(r_noop.final_logits, r_none.final_logits)
    assert np.array_equal(r_noop.continuation_nll, r_none.continuation_nll)
    for layer in LAYERS:
        lg = r_noop.intervention_log[layer]
        assert lg["calls_applied"] == 1 and lg["proj_change"] == 0.0 and lg["delta_norm"] == 0.0
    assert_no_hooks(adapter._model())


def test_target_changes_exactly_span_by_delta(
    adapter: HFAdapter, messages: list[dict[str, str]], b_units: dict[int, np.ndarray]
) -> None:
    model = adapter._model()
    ids = adapter.encode_messages(messages)
    pos = locate_span(adapter, messages, NEEDLE)
    layer = 1
    deltas = {layer: intervention_vectors("target", b_units, B_NORMS, 1.0, None)[layer]}
    x = torch.tensor([ids])
    with torch.inference_mode():
        with _record_layers(model) as base:
            model(x, use_cache=False, logits_to_keep=1)
        with (
            apply_intervention(model, deltas, pos, b_units=b_units) as sess,
            _record_layers(model) as mod,  # registered after -> sees the modified output
        ):
            model(x, use_cache=False, logits_to_keep=1)
    assert_no_hooks(model)
    in_span = torch.zeros(len(ids), dtype=torch.bool)
    in_span[pos] = True
    diff = (mod[layer] - base[layer])[0]
    d_t = torch.as_tensor(deltas[layer], dtype=torch.float32)
    assert torch.allclose(diff[in_span], d_t.expand(len(pos), -1), atol=1e-5)
    assert torch.equal(diff[~in_span], torch.zeros_like(diff[~in_span]))
    for i in range(N_LAYERS):
        if i < layer:
            assert torch.equal(mod[i], base[i])
        before = slice(0, pos[0])
        assert torch.equal(mod[i][0, before], base[i][0, before])  # causal: untouched
    after = slice(pos[-1] + 1, len(ids))
    assert (mod[layer + 1][0, after] - base[layer + 1][0, after]).abs().max() > 1e-4
    lg = sess.logs[layer]
    assert lg.calls_applied == 1
    assert lg.proj_change == pytest.approx(-B_NORMS[layer], abs=1e-4)
    assert lg.applied_change_norm == pytest.approx(B_NORMS[layer], abs=1e-4)


def test_sham_log_has_no_b_change(
    adapter: HFAdapter, messages: list[dict[str, str]], b_units: dict[int, np.ndarray]
) -> None:
    hist, cont = _split(adapter, messages)
    pos = locate_span(adapter, messages, NEEDLE)
    sham = intervention_vectors("sham", b_units, B_NORMS, 2.0, 17)
    r = replay_capture(adapter, hist, cont, sham, pos, READOUT, b_units)
    for layer in LAYERS:
        lg = r.intervention_log[layer]
        assert abs(lg["proj_change"]) / (2.0 * B_NORMS[layer]) < 1e-5
        assert lg["applied_change_norm"] == pytest.approx(2.0 * B_NORMS[layer], rel=1e-5)


def test_hooks_removed_after_exception(adapter: HFAdapter, b_units: dict[int, np.ndarray]) -> None:
    model = adapter._model()
    deltas = intervention_vectors("target", b_units, B_NORMS, 1.0, None)
    with pytest.raises(KeyError), apply_intervention(model, deltas, [1, 2]):
        raise KeyError("boom")
    assert_no_hooks(model)
    # a forward that covers only part of the positions is rejected, hooks still removed
    with (
        pytest.raises(InterventionError),
        torch.inference_mode(),
        apply_intervention(model, deltas, [3, 50]),
    ):
        model(torch.tensor([[1, 2, 3, 4, 5]]), use_cache=False)
    assert_no_hooks(model)


def test_hook_skips_calls_outside_positions(
    adapter: HFAdapter, b_units: dict[int, np.ndarray]
) -> None:
    model = adapter._model()
    deltas = intervention_vectors("target", b_units, B_NORMS, 1.0, None)
    x = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.inference_mode():
        ref = model(x, use_cache=False).logits
        with apply_intervention(model, deltas, [40, 41]) as sess:
            out = model(x, use_cache=False).logits
    assert torch.equal(ref, out)
    assert all(lg.calls_applied == 0 and lg.calls_skipped == 1 for lg in sess.logs.values())
    with pytest.raises(InterventionError):
        sess.assert_applied()


@pytest.mark.parametrize("mode", ["noop", "target", "sham"])
def test_replay_equals_full_forward(
    adapter: HFAdapter,
    messages: list[dict[str, str]],
    b_units: dict[int, np.ndarray],
    mode: str,
) -> None:
    hist, cont = _split(adapter, messages)
    pos = locate_span(adapter, messages, NEEDLE)
    deltas = intervention_vectors(mode, b_units, B_NORMS, 2.0, 17)  # type: ignore[arg-type]
    rep = replay_capture(adapter, hist, cont, deltas, pos, READOUT, b_units)
    full = full_forward_capture(adapter, hist + cont, deltas, pos, READOUT, len(hist), b_units)
    assert rep.history_len == len(hist) and rep.total_len == len(hist) + len(cont)
    for a, b in zip(rep.captures, full.captures, strict=True):
        assert a.token_positions == b.token_positions == (len(hist) + len(cont) - 1,)
        np.testing.assert_allclose(a.vectors, b.vectors, atol=1e-4, rtol=0)
    np.testing.assert_allclose(rep.final_logits, full.final_logits, atol=1e-4, rtol=0)
    assert rep.continuation_nll is not None and full.continuation_nll is not None
    assert rep.continuation_nll.shape == (len(cont),)
    np.testing.assert_allclose(rep.continuation_nll, full.continuation_nll, atol=1e-4, rtol=0)
    for layer in LAYERS:
        a_log, b_log = rep.intervention_log[layer], full.intervention_log[layer]
        assert a_log["calls_applied"] == b_log["calls_applied"] == 1
        assert a_log["pre_proj"] == pytest.approx(b_log["pre_proj"], abs=1e-4)
    if mode == "target":  # and the intervention actually reached the readout
        noop = intervention_vectors("noop", b_units, B_NORMS, 2.0, None)
        base = replay_capture(adapter, hist, cont, noop, pos, READOUT)
        assert np.abs(base.captures[0].vectors - rep.captures[0].vectors).max() > 1e-4


def test_positions_must_be_in_history(
    adapter: HFAdapter, messages: list[dict[str, str]], b_units: dict[int, np.ndarray]
) -> None:
    hist, cont = _split(adapter, messages)
    noop = intervention_vectors("noop", b_units, B_NORMS, 1.0, None)
    with pytest.raises(ValueError):
        replay_capture(adapter, hist, cont, noop, [len(hist)], READOUT)
    with pytest.raises(ValueError):
        replay_capture(adapter, hist, cont, noop, [1], (CaptureSpec(layer=1, token="index",
                                                                    token_index=0),))  # fmt: skip
    assert_no_hooks(adapter._model())


def test_token_nll_matches_manual_cross_entropy() -> None:
    rng = np.random.default_rng(0)
    logits = rng.standard_normal((5, 11)).astype(np.float32) * 3
    targets = [0, 3, 10, 7, 7]
    mx = logits.max(axis=1, keepdims=True)
    lse = (np.log(np.exp(logits - mx).sum(axis=1)) + mx[:, 0]).astype(np.float64)
    manual = lse - logits[np.arange(5), targets]
    np.testing.assert_allclose(token_nll(logits, targets), manual, atol=1e-5)
    with pytest.raises(ValueError):
        token_nll(logits, targets[:3])


def test_yes_no_tokens_tiny(adapter: HFAdapter) -> None:
    t = resolve_yes_no_tokens(adapter)
    assert (t.yes_id, t.no_id, t.variant) == (ord("Y"), ord("N"), "no_space")
    logits = np.zeros(adapter._model().config.vocab_size, dtype=np.float32)
    logits[t.yes_id], logits[t.no_id] = 2.5, -1.0
    assert yes_no_logit_diff(adapter, logits, t) == pytest.approx(3.5)


def test_no_weight_mutation(
    adapter: HFAdapter, messages: list[dict[str, str]], b_units: dict[int, np.ndarray]
) -> None:
    model = adapter._model()
    before = parameter_checksum(model)
    hist, cont = _split(adapter, messages)
    pos = locate_span(adapter, messages, NEEDLE)
    for mode in ("target", "sham", "noop"):
        deltas = intervention_vectors(mode, b_units, B_NORMS, 4.0, 17)  # type: ignore[arg-type]
        replay_capture(adapter, hist, cont, deltas, pos, READOUT, b_units)
        full_forward_capture(adapter, hist + cont, deltas, pos, READOUT)
    assert parameter_checksum(model) == before
    assert_no_hooks(model)
