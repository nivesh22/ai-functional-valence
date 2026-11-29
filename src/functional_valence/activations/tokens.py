"""Token-position selection for residual captures (padding-aware)."""

from __future__ import annotations

import torch

from functional_valence.config import CaptureSpec


def select_positions(
    attention_mask: torch.Tensor | None,
    spec: CaptureSpec,
    seq_len: int | None = None,
) -> torch.LongTensor:
    """Return, per batch row, the absolute position (in the padded sequence) selected by ``spec``.

    ``attention_mask`` is ``[batch, seq]`` with 1 for real tokens and 0 for padding; works for
    left and right padding (and any mask whose real tokens are not contiguous, by ranking real
    tokens in order). If ``attention_mask`` is None, ``seq_len`` is required and the batch is
    treated as a single all-real row.

    - ``"last"``: position of the last real token (index of the last 1, not ``mask.sum() - 1``).
    - ``"index"``: the ``token_index``-th real token; negative values count back from the last
      real token. Raises IndexError if out of range for any row.
    """
    if attention_mask is None:
        if seq_len is None:
            raise ValueError("seq_len is required when attention_mask is None")
        attention_mask = torch.ones((1, seq_len), dtype=torch.long)
    if attention_mask.dim() != 2:
        raise ValueError(
            f"attention_mask must be 2-D [batch, seq], got {tuple(attention_mask.shape)}"
        )

    mask = attention_mask.detach().to("cpu") != 0
    batch, seq = mask.shape
    positions: list[int] = []
    for row in range(batch):
        real = torch.nonzero(mask[row], as_tuple=False).flatten()
        n_real = int(real.numel())
        if n_real == 0:
            raise IndexError(f"batch row {row} has no real (unmasked) tokens")
        if spec.token == "last":
            positions.append(int(real[-1]))
            continue
        assert spec.token_index is not None  # guaranteed by CaptureSpec validation
        idx = spec.token_index
        resolved = idx + n_real if idx < 0 else idx
        if not 0 <= resolved < n_real:
            raise IndexError(
                f"token_index {idx} out of range for row {row} with {n_real} real tokens "
                f"(padded length {seq})"
            )
        positions.append(int(real[resolved]))
    return torch.tensor(positions, dtype=torch.long)  # type: ignore[return-value]
