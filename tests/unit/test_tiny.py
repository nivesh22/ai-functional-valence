"""ByteTokenizer and build_tiny_qwen3."""

from __future__ import annotations

import pytest
import torch

from functional_valence.models.tiny import ByteTokenizer, build_tiny_qwen3

pytest_plugins = ("tests.fixtures.tiny_qwen3",)


def test_vocab_and_specials(byte_tokenizer: ByteTokenizer) -> None:
    assert byte_tokenizer.vocab_size == 261
    assert byte_tokenizer.pad_token_id == 256
    assert byte_tokenizer.eos_token_id == 257
    assert byte_tokenizer.name_or_path == "byte-tokenizer"


@pytest.mark.parametrize("text", ["", "hello", "Grüße, 世界! \n\t", "emoji \U0001f600"])
def test_roundtrip(byte_tokenizer: ByteTokenizer, text: str) -> None:
    ids = byte_tokenizer.encode(text)
    assert all(0 <= i < 256 for i in ids)
    assert byte_tokenizer.decode(ids) == text


def test_decode_specials(byte_tokenizer: ByteTokenizer) -> None:
    ids = [259, *byte_tokenizer.encode("hi"), 260, 257]
    assert byte_tokenizer.decode(ids) == "hi"
    assert byte_tokenizer.decode(ids, skip_special_tokens=False) == "<|im_start|>hi<|im_end|><eos>"
    with pytest.raises(ValueError):
        byte_tokenizer.decode([999])


def test_chat_template_layout_and_determinism(byte_tokenizer: ByteTokenizer) -> None:
    msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]
    a = byte_tokenizer.apply_chat_template(msgs)
    b = ByteTokenizer().apply_chat_template(msgs)
    assert a == b
    enc = byte_tokenizer.encode
    expected = (
        [259, *enc("system\nBe brief."), 260, *enc("\n")]
        + [259, *enc("user\nHi"), 260, *enc("\n")]
        + [259, *enc("assistant\n")]
    )
    assert a == expected
    no_prompt = byte_tokenizer.apply_chat_template(msgs, add_generation_prompt=False)
    assert a[: len(no_prompt)] == no_prompt
    assert len(a) == len(no_prompt) + 1 + len(enc("assistant\n"))


def test_tiny_model_properties(tiny_model: torch.nn.Module) -> None:
    cfg = tiny_model.config
    assert cfg.num_hidden_layers == 2
    assert cfg.hidden_size == 64
    assert cfg.vocab_size == ByteTokenizer.vocab_size
    assert cfg.head_dim == 16
    assert not tiny_model.training
    assert all(not p.requires_grad for p in tiny_model.parameters())
    assert all(p.dtype == torch.float32 for p in tiny_model.parameters())
    assert tiny_model.lm_head.weight.data_ptr() == tiny_model.model.embed_tokens.weight.data_ptr()


def test_build_is_deterministic_and_seeded() -> None:
    a, b, c = build_tiny_qwen3(seed=3), build_tiny_qwen3(seed=3), build_tiny_qwen3(seed=4)
    sa, sb, sc = a.state_dict(), b.state_dict(), c.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert any(not torch.equal(sa[k], sc[k]) for k in sa)


def test_build_does_not_disturb_global_rng() -> None:
    torch.manual_seed(123)
    expected = torch.rand(4)
    torch.manual_seed(123)
    build_tiny_qwen3(seed=9)
    assert torch.equal(torch.rand(4), expected)


def test_forward_is_deterministic(
    tiny_model: torch.nn.Module, byte_tokenizer: ByteTokenizer
) -> None:
    ids = torch.tensor([byte_tokenizer.apply_chat_template([{"role": "user", "content": "x"}])])
    with torch.no_grad():
        first = tiny_model(input_ids=ids).logits
        second = tiny_model(input_ids=ids).logits
    assert first.shape == (1, ids.shape[1], ByteTokenizer.vocab_size)
    assert torch.isfinite(first).all()
    assert torch.equal(first, second)


def test_hidden_size_validation() -> None:
    with pytest.raises(ValueError):
        build_tiny_qwen3(hidden_size=30)
