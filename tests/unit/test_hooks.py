"""Residual capture hooks on the tiny random-init Qwen3 (CPU)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from functional_valence.activations import (
    CaptureError,
    NonFiniteActivationError,
    assert_no_hooks,
    capture_residual,
    count_hooks,
    get_decoder_layers,
    parameter_checksum,
)
from functional_valence.config import CaptureSpec
from functional_valence.models.tiny import ByteTokenizer, build_tiny_qwen3

pytest_plugins = ("tests.fixtures.tiny_qwen3",)

ATOL = 1e-5


def _ids(tok: ByteTokenizer, text: str = "The quick brown fox.") -> torch.Tensor:
    return torch.tensor([tok.apply_chat_template([{"role": "user", "content": text}])])


@pytest.fixture(scope="module")
def three_layer_model() -> torch.nn.Module:
    return build_tiny_qwen3(num_layers=3, hidden_size=32, seed=1)


@pytest.mark.parametrize("token", ["last", "index"])
def test_layer_indexing_matches_hidden_states(
    three_layer_model: torch.nn.Module, byte_tokenizer: ByteTokenizer, token: str
) -> None:
    model = three_layer_model
    ids = _ids(byte_tokenizer)
    mask = torch.ones_like(ids)
    n = len(get_decoder_layers(model))
    kw = {"token_index": 3} if token == "index" else {}
    specs = [
        CaptureSpec(layer=i, boundary=b, token=token, **kw)  # type: ignore[arg-type]
        for i in range(n)
        for b in ("pre", "post")
    ]
    with torch.no_grad():
        ref = model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
        with capture_residual(model, specs, mask) as session:
            model(input_ids=ids, attention_mask=mask)
    caps = session.results()
    assert len(ref) == n + 1
    pos = ids.shape[1] - 1 if token == "last" else 3
    for cap in caps:
        assert cap.vectors.dtype == np.float32
        assert cap.vectors.shape == (1, model.config.hidden_size)
        assert cap.token_positions == (pos,)
        i = cap.resolved_layer
        if cap.spec.boundary == "pre":
            expected = ref[i][0, pos]
        elif i < n - 1:
            expected = ref[i + 1][0, pos]
        else:
            continue  # last-layer post checked in test_last_hidden_state_is_post_final_norm
        np.testing.assert_allclose(cap.vectors[0], expected.numpy(), atol=ATOL, rtol=0)
    assert count_hooks(model) == 0


def test_last_hidden_state_is_post_final_norm(
    three_layer_model: torch.nn.Module, byte_tokenizer: ByteTokenizer
) -> None:
    """transformers 4.57: hidden_states[-1] is last_hidden_state (after model.model.norm).

    Our "post" capture of the last layer is the raw residual, so it equals
    hidden_states[-1] only after applying the final norm.
    """
    model = three_layer_model
    ids = _ids(byte_tokenizer)
    mask = torch.ones_like(ids)
    spec = CaptureSpec(layer=-1, boundary="post")
    with torch.no_grad():
        out = model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        with capture_residual(model, [spec], mask) as session:
            model(input_ids=ids, attention_mask=mask)
        (cap,) = session.results()
        raw = torch.from_numpy(cap.vectors[0])
        last_ref = out.hidden_states[-1][0, -1]
        normed = model.model.norm(raw)
    assert cap.resolved_layer == len(get_decoder_layers(model)) - 1
    np.testing.assert_allclose(normed.numpy(), last_ref.numpy(), atol=ATOL, rtol=0)
    # And the raw residual is genuinely different from the post-norm entry.
    assert not np.allclose(raw.numpy(), last_ref.numpy(), atol=1e-3)


def test_negative_layer_indices_resolve(
    three_layer_model: torch.nn.Module, byte_tokenizer: ByteTokenizer
) -> None:
    model = three_layer_model
    ids = _ids(byte_tokenizer)
    mask = torch.ones_like(ids)
    specs = [CaptureSpec(layer=-3), CaptureSpec(layer=-1, boundary="pre"), CaptureSpec(layer=0)]
    with torch.no_grad(), capture_residual(model, specs, mask) as session:
        model(input_ids=ids, attention_mask=mask)
    caps = session.results()
    assert [c.resolved_layer for c in caps] == [0, 2, 0]
    np.testing.assert_array_equal(caps[0].vectors, caps[2].vectors)


@pytest.mark.parametrize("layer", [3, -4, 100])
def test_out_of_range_layer_raises(three_layer_model: torch.nn.Module, layer: int) -> None:
    with (
        pytest.raises(IndexError),
        capture_residual(three_layer_model, [CaptureSpec(layer=layer)], None),
    ):
        pass
    assert count_hooks(three_layer_model) == 0


def test_hooks_removed_after_normal_exit(
    tiny_model: torch.nn.Module, byte_tokenizer: ByteTokenizer
) -> None:
    ids = _ids(byte_tokenizer)
    specs = [CaptureSpec(layer=0, boundary="pre"), CaptureSpec(layer=1)]
    with capture_residual(tiny_model, specs, torch.ones_like(ids)) as session:
        assert count_hooks(tiny_model) == 2
        with pytest.raises(RuntimeError, match="leftover hooks"):
            assert_no_hooks(tiny_model)
        with torch.no_grad():
            tiny_model(input_ids=ids)
    assert count_hooks(tiny_model) == 0
    assert_no_hooks(tiny_model)
    assert len(session.results()) == 2


def test_hooks_removed_after_exception(tiny_model: torch.nn.Module) -> None:
    specs = [CaptureSpec(layer=0, boundary="pre"), CaptureSpec(layer=1)]
    with pytest.raises(KeyError), capture_residual(tiny_model, specs, None):
        assert count_hooks(tiny_model) == 2
        raise KeyError("boom")
    assert count_hooks(tiny_model) == 0
    assert_no_hooks(tiny_model)


def test_results_without_forward_raises(tiny_model: torch.nn.Module) -> None:
    with capture_residual(tiny_model, [CaptureSpec(layer=0)], None) as session:
        pass
    with pytest.raises(CaptureError, match="did not fire"):
        session.results()


def test_hooks_are_noop_for_logits_and_weights(
    tiny_model: torch.nn.Module, byte_tokenizer: ByteTokenizer
) -> None:
    ids = _ids(byte_tokenizer)
    mask = torch.ones_like(ids)
    before = parameter_checksum(tiny_model)
    specs = [CaptureSpec(layer=i, boundary=b) for i in range(2) for b in ("pre", "post")]
    with torch.no_grad():
        baseline = tiny_model(input_ids=ids, attention_mask=mask).logits
        with capture_residual(tiny_model, specs, mask):
            hooked = tiny_model(input_ids=ids, attention_mask=mask).logits
    assert torch.equal(baseline, hooked)
    assert parameter_checksum(tiny_model) == before
    assert_no_hooks(tiny_model)


def test_parameter_checksum_detects_mutation() -> None:
    model = build_tiny_qwen3(seed=5)
    same = build_tiny_qwen3(seed=5)
    before = parameter_checksum(model)
    assert before == parameter_checksum(same)
    with torch.no_grad():
        model.model.layers[0].mlp.down_proj.weight[0, 0] += 1e-3
    assert parameter_checksum(model) != before


def test_generation_with_hooks_identical_and_prefill_only(
    tiny_model: torch.nn.Module, byte_tokenizer: ByteTokenizer
) -> None:
    ids = _ids(byte_tokenizer)
    mask = torch.ones_like(ids)
    gen_kw = {
        "max_new_tokens": 8,
        "do_sample": False,
        "pad_token_id": byte_tokenizer.pad_token_id,
        "eos_token_id": None,
    }
    specs = [CaptureSpec(layer=0, boundary="pre"), CaptureSpec(layer=-1)]
    with torch.no_grad():
        plain = tiny_model.generate(input_ids=ids, attention_mask=mask, **gen_kw)
        with capture_residual(tiny_model, specs, mask) as session:
            hooked = tiny_model.generate(input_ids=ids, attention_mask=mask, **gen_kw)
        with capture_residual(tiny_model, specs, mask) as fwd_session:
            tiny_model(input_ids=ids, attention_mask=mask)
    assert torch.equal(plain, hooked)
    assert hooked.shape[1] == ids.shape[1] + 8
    # One prefill call plus one call per subsequent decoded token.
    assert session.call_counts == [8, 8]
    for gen_cap, fwd_cap in zip(session.results(), fwd_session.results(), strict=True):
        assert gen_cap.token_positions == (ids.shape[1] - 1,)
        np.testing.assert_allclose(gen_cap.vectors, fwd_cap.vectors, atol=ATOL, rtol=0)
    assert_no_hooks(tiny_model)


def test_nonfinite_activation_detected(
    tiny_model: torch.nn.Module, byte_tokenizer: ByteTokenizer
) -> None:
    ids = _ids(byte_tokenizer)

    def inject_nan(module: torch.nn.Module, args: object, output: torch.Tensor) -> torch.Tensor:
        return output * float("nan")

    layer0 = get_decoder_layers(tiny_model)[0]
    handle = layer0.register_forward_hook(inject_nan)  # test-only corruption
    try:
        for spec in (CaptureSpec(layer=0, boundary="post"), CaptureSpec(layer=1, boundary="pre")):
            with (
                pytest.raises(NonFiniteActivationError),
                torch.no_grad(),
                capture_residual(tiny_model, [spec], torch.ones_like(ids)) as session,
            ):
                tiny_model(input_ids=ids)
            with pytest.raises(NonFiniteActivationError):
                session.results()
    finally:
        handle.remove()
    assert_no_hooks(tiny_model)


def test_unsupported_architecture_raises() -> None:
    model = torch.nn.Sequential(torch.nn.Linear(4, 4))
    with pytest.raises(TypeError, match="Unsupported architecture"):
        get_decoder_layers(model)
    with pytest.raises(TypeError), capture_residual(model, [CaptureSpec(layer=0)], None):
        pass


def test_attention_mask_shape_mismatch_raises(
    tiny_model: torch.nn.Module, byte_tokenizer: ByteTokenizer
) -> None:
    ids = _ids(byte_tokenizer)
    bad_mask = torch.ones((1, ids.shape[1] + 2), dtype=torch.long)
    with (
        pytest.raises(ValueError, match="attention_mask shape"),
        torch.no_grad(),
        capture_residual(tiny_model, [CaptureSpec(layer=0)], bad_mask),
    ):
        tiny_model(input_ids=ids)
    assert_no_hooks(tiny_model)


class _FakeDecoder(torch.nn.Module):
    """Minimal model exposing model.layers, for shape-validation tests."""

    def __init__(self, hidden: int, config_hidden: int) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([torch.nn.Linear(hidden, hidden)])
        self.config = SimpleNamespace(hidden_size=config_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.layers[0](x)


def test_hidden_size_mismatch_raises() -> None:
    model = _FakeDecoder(hidden=8, config_hidden=16)
    with (
        pytest.raises(ValueError, match="hidden_size"),
        capture_residual(model, [CaptureSpec(layer=0)], None),
    ):
        model(torch.zeros(1, 3, 8))
    assert count_hooks(model) == 0


def test_non_3d_activation_raises() -> None:
    model = _FakeDecoder(hidden=8, config_hidden=8)
    with (
        pytest.raises(ValueError, match="3-D"),
        capture_residual(model, [CaptureSpec(layer=0, boundary="pre")], None),
    ):
        model(torch.zeros(3, 8))
    assert count_hooks(model) == 0
