"""Padding-aware token selection and batched captures vs unpadded single-sequence captures.

Finding (transformers 4.57.6, eager attention, Qwen3): with an explicit attention_mask, batched
left- and right-padded captures match unpadded captures without passing position_ids. For right
padding the real tokens already sit at positions 0..n-1; for left padding the default positions
are shifted by the pad count, but RoPE scores depend only on relative position, so the result is
unchanged up to float rounding. Both variants (default and mask-derived position_ids) are tested.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from functional_valence.activations import capture_residual, select_positions
from functional_valence.config import CaptureSpec
from functional_valence.models.tiny import ByteTokenizer

pytest_plugins = ("tests.fixtures.tiny_qwen3",)

ATOL = 1e-4

PROMPTS = ("A considerably longer prompt about grid worlds.", "Short.")


def _specs(token: str, token_index: int | None = None) -> list[CaptureSpec]:
    return [
        CaptureSpec(layer=i, boundary=b, token=token, token_index=token_index)  # type: ignore[arg-type]
        for i in range(2)
        for b in ("pre", "post")
    ]


def _capture(
    model: torch.nn.Module,
    ids: torch.Tensor,
    mask: torch.Tensor,
    specs: list[CaptureSpec],
    position_ids: torch.Tensor | None = None,
) -> list[np.ndarray]:
    kw = {} if position_ids is None else {"position_ids": position_ids}
    with torch.no_grad(), capture_residual(model, specs, mask) as session:
        model(input_ids=ids, attention_mask=mask, **kw)
    return [c.vectors for c in session.results()]


def _pad_batch(seqs: list[list[int]], pad_id: int, side: str) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(s) for s in seqs)
    ids, mask = [], []
    for s in seqs:
        pad = [pad_id] * (width - len(s))
        ids.append(pad + s if side == "left" else s + pad)
        m = [1] * len(s)
        mask.append([0] * len(pad) + m if side == "left" else m + [0] * len(pad))
    return torch.tensor(ids), torch.tensor(mask)


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("explicit_position_ids", [False, True])
@pytest.mark.parametrize(
    ("token", "token_index"), [("last", None), ("index", 0), ("index", 2), ("index", -3)]
)
def test_padded_batch_matches_unpadded(
    tiny_model: torch.nn.Module,
    byte_tokenizer: ByteTokenizer,
    side: str,
    explicit_position_ids: bool,
    token: str,
    token_index: int | None,
) -> None:
    seqs = [byte_tokenizer.apply_chat_template([{"role": "user", "content": p}]) for p in PROMPTS]
    specs = _specs(token, token_index)
    singles = []
    for s in seqs:
        ids = torch.tensor([s])
        singles.append(_capture(tiny_model, ids, torch.ones_like(ids), specs))

    ids, mask = _pad_batch(seqs, byte_tokenizer.pad_token_id, side)
    assert ids.shape[1] > len(seqs[1])  # the short prompt really is padded
    pos = (mask.cumsum(-1) - 1).clamp(min=0) if explicit_position_ids else None
    batched = _capture(tiny_model, ids, mask, specs, position_ids=pos)

    for spec_i, batch_vecs in enumerate(batched):
        assert batch_vecs.shape == (2, tiny_model.config.hidden_size)
        for row in range(2):
            ref = singles[row][spec_i][0]
            np.testing.assert_allclose(batch_vecs[row], ref, atol=ATOL, rtol=0)
            assert np.abs(ref).max() > 1e-3  # non-trivial magnitudes


def test_ignoring_mask_would_change_left_padded_capture(
    tiny_model: torch.nn.Module, byte_tokenizer: ByteTokenizer
) -> None:
    """Negative control: without the attention mask, pad tokens leak into the short row."""
    seqs = [byte_tokenizer.apply_chat_template([{"role": "user", "content": p}]) for p in PROMPTS]
    specs = [CaptureSpec(layer=-1)]
    short = torch.tensor([seqs[1]])
    single = _capture(tiny_model, short, torch.ones_like(short), specs)
    ids, mask = _pad_batch(seqs, byte_tokenizer.pad_token_id, "left")
    ones = torch.ones_like(mask)
    with torch.no_grad(), capture_residual(tiny_model, specs, mask) as session:
        tiny_model(input_ids=ids, attention_mask=ones)
    leaked = session.results()[0].vectors[1]
    assert np.abs(leaked - single[0][0]).max() > 1e-3


def test_select_positions_left_and_right() -> None:
    left = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
    right = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
    last = CaptureSpec(layer=0)
    assert select_positions(left, last).tolist() == [4, 4]  # not mask.sum() - 1 == 2
    assert select_positions(right, last).tolist() == [2, 4]
    first = CaptureSpec(layer=0, token="index", token_index=0)
    assert select_positions(left, first).tolist() == [2, 0]
    assert select_positions(right, first).tolist() == [0, 0]
    neg = CaptureSpec(layer=0, token="index", token_index=-2)
    assert select_positions(left, neg).tolist() == [3, 3]
    assert select_positions(right, neg).tolist() == [1, 3]


def test_select_positions_none_mask_and_dtype() -> None:
    pos = select_positions(None, CaptureSpec(layer=0), seq_len=7)
    assert pos.dtype == torch.long
    assert pos.tolist() == [6]
    with pytest.raises(ValueError):
        select_positions(None, CaptureSpec(layer=0))


@pytest.mark.parametrize("token_index", [3, -4, 10])
def test_select_positions_out_of_range(token_index: int) -> None:
    mask = torch.tensor([[0, 1, 1, 1]])
    spec = CaptureSpec(layer=0, token="index", token_index=token_index)
    with pytest.raises(IndexError):
        select_positions(mask, spec)


def test_select_positions_empty_row_raises() -> None:
    with pytest.raises(IndexError):
        select_positions(torch.tensor([[0, 0]]), CaptureSpec(layer=0))
