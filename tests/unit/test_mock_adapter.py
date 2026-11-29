"""MockAdapter: deterministic, torch-free implementation of the ModelAdapter protocol."""

from __future__ import annotations

import numpy as np
import pytest

from functional_valence.config import CaptureSpec, GenerationConfig
from functional_valence.models import MockAdapter, ModelAdapter

MSGS = [{"role": "user", "content": "Describe a grid world."}]
SPECS = (
    CaptureSpec(layer=0, boundary="pre"),
    CaptureSpec(layer=-1, boundary="post"),
    CaptureSpec(layer=1, token="index", token_index=2),
)


def test_protocol_and_shapes() -> None:
    adapter = MockAdapter()
    assert isinstance(adapter, ModelAdapter)
    assert adapter.num_layers == 4
    assert adapter.hidden_size == 16
    result = adapter.generate(MSGS, GenerationConfig(max_new_tokens=12), SPECS)
    assert len(result.new_token_ids) == 12
    assert all(0x20 <= t < 0x7F for t in result.new_token_ids)
    assert result.text == bytes(result.new_token_ids).decode("ascii")
    assert result.prompt_token_ids == tuple(adapter.encode_messages(MSGS))
    assert result.timings.new_tokens == 12
    assert [c.resolved_layer for c in result.captures] == [0, 3, 1]
    n = len(result.prompt_token_ids)
    assert [c.token_positions for c in result.captures] == [(n - 1,), (n - 1,), (2,)]
    for cap in result.captures:
        assert cap.vectors.shape == (1, 16)
        assert cap.vectors.dtype == np.float32
        assert np.isfinite(cap.vectors).all()


def test_metadata_synthetic() -> None:
    meta = MockAdapter().metadata()
    assert meta["adapter"] == "mock"
    assert meta["synthetic"] is True


def test_deterministic_across_instances() -> None:
    cfg = GenerationConfig(max_new_tokens=40)
    a = MockAdapter(seed=7).generate(MSGS, cfg, SPECS)
    b = MockAdapter(seed=7).generate(MSGS, cfg, SPECS)
    assert a.new_token_ids == b.new_token_ids
    assert a.text == b.text
    for ca, cb in zip(a.captures, b.captures, strict=True):
        np.testing.assert_array_equal(ca.vectors, cb.vectors)


def test_different_seeds_and_inputs_differ() -> None:
    cfg = GenerationConfig(max_new_tokens=16)
    a = MockAdapter(seed=0).generate(MSGS, cfg, SPECS)
    b = MockAdapter(seed=1).generate(MSGS, cfg, SPECS)
    assert a.new_token_ids != b.new_token_ids
    assert not np.array_equal(a.captures[0].vectors, b.captures[0].vectors)
    other = MockAdapter(seed=0).generate([{"role": "user", "content": "other"}], cfg, SPECS)
    assert a.new_token_ids != other.new_token_ids
    # Distinct layers / boundaries give distinct vectors.
    assert not np.array_equal(a.captures[0].vectors, a.captures[1].vectors)


def test_forward_capture_matches_generate_prefill() -> None:
    adapter = MockAdapter(seed=2)
    gen = adapter.generate(MSGS, GenerationConfig(max_new_tokens=4), SPECS)
    fwd = adapter.forward_capture(list(gen.prompt_token_ids), SPECS)
    assert fwd.token_ids == gen.prompt_token_ids
    for cg, cf in zip(gen.captures, fwd.captures, strict=True):
        np.testing.assert_array_equal(cg.vectors, cf.vectors)


def test_context_limit_enforced() -> None:
    adapter = MockAdapter(max_context_tokens=32)
    long_msgs = [{"role": "user", "content": "x" * 100}]
    with pytest.raises(ValueError, match="max_context_tokens"):
        adapter.encode_messages(long_msgs)
    with pytest.raises(ValueError, match="max_context_tokens"):
        adapter.generate(long_msgs, GenerationConfig(max_new_tokens=1))
    with pytest.raises(ValueError, match="max_context_tokens"):
        adapter.forward_capture(list(range(33)), ())
    short = [{"role": "user", "content": "hi"}]
    n = len(adapter.encode_messages(short))
    adapter.generate(short, GenerationConfig(max_new_tokens=32 - n))
    with pytest.raises(ValueError, match="max_new_tokens"):
        adapter.generate(short, GenerationConfig(max_new_tokens=32 - n + 1))


def test_intervention_rejected() -> None:
    with pytest.raises(NotImplementedError):
        MockAdapter().generate(MSGS, GenerationConfig(), intervention_spec=object())


def test_invalid_capture_specs() -> None:
    adapter = MockAdapter(num_layers=4)
    with pytest.raises(IndexError):
        adapter.forward_capture([1, 2, 3], (CaptureSpec(layer=4),))
    with pytest.raises(IndexError):
        adapter.forward_capture([1, 2, 3], (CaptureSpec(layer=0, token="index", token_index=3),))
