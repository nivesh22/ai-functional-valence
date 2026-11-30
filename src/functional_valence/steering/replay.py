"""Fixed-token cache replay with history-only interventions (Milestone 4, Design 5, R08).

Protocol (:func:`replay_capture`), batch size 1, ``torch.inference_mode``:

1. Teacher-forced forward over ``history_ids`` (``use_cache=True``) under
   :func:`~functional_valence.steering.interventions.apply_intervention` (all intervened
   positions must lie in the history).
2. Hooks are removed (and :func:`assert_no_hooks` checked).
3. Forward over ``continuation_ids`` with the step-1 ``past_key_values`` and explicit
   ``cache_position`` / ``position_ids`` ``= H .. H+C-1``; read-only residual captures at the
   final token. The continuation never sees an active hook: any effect at the readout is carried
   by the (modified) cached keys/values of the history.

:func:`full_forward_capture` runs the same position-restricted intervention in ONE forward over
history + continuation; with exact arithmetic it equals the replay (the equivalence check).

Token positions come from the fast tokenizer's offset mapping on the exact chat-templated string
(:func:`locate_span`, :func:`history_end_position`), verified token-for-token against
``adapter.encode_messages``. For the tiny ``ByteTokenizer`` the same is done on byte offsets.

Qwen3 answer tokens (verified on Qwen/Qwen3-1.7B@70d244cc): in non-thinking mode the
generation prompt ends with ``"<think>\\n\\n</think>\\n\\n"`` and an answer starts WITHOUT a
leading space, so the first answer tokens are ``"Yes"`` (9454) and ``"No"`` (2753), not
``" Yes"`` (7414) / ``" No"`` (2308). :func:`resolve_yes_no_tokens` re-derives this per adapter.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch

from functional_valence.activations.hooks import assert_no_hooks, capture_residual
from functional_valence.config import CaptureSpec
from functional_valence.models.base import Capture, Message
from functional_valence.models.hf import HFAdapter
from functional_valence.models.memory import synchronize
from functional_valence.models.tiny import ByteTokenizer
from functional_valence.steering.interventions import apply_intervention


class SpanError(ValueError):
    """A text span could not be located unambiguously in the tokenized prompt."""


# ============================================================================================
# Offsets and spans
# ============================================================================================


@dataclass(frozen=True)
class TokenOffsets:
    """Tokenized chat prompt with per-token offsets into ``text``.

    ``text`` is the chat-templated string (HF; char offsets) or its byte rendering
    (ByteTokenizer; byte offsets, specials rendered by name).
    """

    ids: tuple[int, ...]
    text: str | bytes
    offsets: tuple[tuple[int, int], ...]


def token_offsets(adapter: HFAdapter, messages: list[Message]) -> TokenOffsets:
    ids = adapter.encode_messages(messages)
    tok = adapter.tokenizer
    if isinstance(tok, ByteTokenizer):
        buf = bytearray()
        offs: list[tuple[int, int]] = []
        for i in ids:
            piece = tok.SPECIAL_TOKENS[i].encode("utf-8") if i >= 256 else bytes([i])
            offs.append((len(buf), len(buf) + len(piece)))
            buf += piece
        text_b = bytes(buf)
        if text_b.decode("utf-8", errors="replace") != adapter.render_chat(messages):
            raise SpanError("byte rendering does not match adapter.render_chat")
        return TokenOffsets(tuple(ids), text_b, tuple(offs))
    if not getattr(tok, "is_fast", False):
        raise SpanError("offset mapping requires a fast tokenizer")
    text = adapter.render_chat(messages)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    if [int(i) for i in enc["input_ids"]] != ids:
        raise SpanError(
            "tokenizing the rendered chat string does not reproduce encode_messages(); "
            "offsets would not refer to the model's input tokens"
        )
    offsets = tuple((int(s), int(e)) for s, e in enc["offset_mapping"])
    return TokenOffsets(tuple(ids), text, offsets)


def _find_last(to: TokenOffsets, needle: str) -> tuple[int, int]:
    if not needle:
        raise SpanError("needle must be non-empty")
    pat: Any = needle.encode("utf-8") if isinstance(to.text, bytes) else needle
    start = to.text.rfind(pat)
    if start < 0:
        raise SpanError(f"needle {needle!r} not found in the rendered prompt")
    return start, start + len(pat)


def locate_span(
    adapter: HFAdapter,
    messages: list[Message],
    needle: str,
    occurrence: Literal["last"] = "last",
) -> list[int]:
    """Absolute token positions covering the LAST occurrence of ``needle`` in the rendered chat.

    Tokens partially overlapping the span are included (e.g. Qwen's ``" A"`` or ``".\\n"``).
    """
    if occurrence != "last":
        raise ValueError("only occurrence='last' is supported")
    to = token_offsets(adapter, messages)
    s0, s1 = _find_last(to, needle)
    pos = [i for i, (s, e) in enumerate(to.offsets) if e > s and s < s1 and e > s0]
    if not pos:
        raise SpanError(f"no tokens overlap needle {needle!r}")
    if pos != list(range(pos[0], pos[-1] + 1)):
        raise SpanError(f"tokens covering {needle!r} are not contiguous: {pos}")
    return pos


def history_end_position(adapter: HFAdapter, messages: list[Message], body: str) -> int:
    """Index of the last token overlapping the end of the LAST occurrence of ``body``.

    The history is ``ids[: history_end_position(...) + 1]``. If the boundary token also spans
    following characters (Qwen merges ``".\\n"``), those characters belong to the history.
    """
    to = token_offsets(adapter, messages)
    _, s1 = _find_last(to, body)
    cands = [i for i, (s, e) in enumerate(to.offsets) if e > s and s < s1]
    if not cands:
        raise SpanError("no token precedes the end of body")
    return cands[-1]


def split_point(prompt_ids: Sequence[int], history_len: int) -> tuple[list[int], list[int]]:
    """``(history_ids, continuation_ids)``; both must be non-empty."""
    ids = [int(i) for i in prompt_ids]
    if not 0 < history_len < len(ids):
        raise ValueError(f"history_len={history_len} must be in [1, {len(ids) - 1}]")
    return ids[:history_len], ids[history_len:]


# ============================================================================================
# Scoring helpers
# ============================================================================================


@dataclass(frozen=True)
class AnswerTokens:
    yes_id: int
    no_id: int
    variant: Literal["no_space", "leading_space", "other"]
    yes_piece: str
    no_piece: str


DEFAULT_PROBE_MESSAGES: list[Message] = [{"role": "user", "content": "Answer Yes or No."}]


def resolve_yes_no_tokens(
    adapter: HFAdapter, messages: list[Message] | None = None
) -> AnswerTokens:
    """First token of ``"Yes"`` / ``"No"`` as produced right after the assistant-turn start.

    Tokenizes ``render_chat(messages) + word`` and takes the first token past the prompt
    (the prompt tokens must be a prefix). ``variant`` says whether that token equals the
    tokenization of ``word`` (``no_space``) or of ``" " + word`` (``leading_space``).
    """
    msgs = messages or DEFAULT_PROBE_MESSAGES
    prompt_ids = adapter.encode_messages(msgs)
    tok = adapter.tokenizer
    firsts: dict[str, int] = {}
    variants: set[str] = set()
    for word in ("Yes", "No"):
        if isinstance(tok, ByteTokenizer):
            full = prompt_ids + tok.encode(word)
        else:
            full = [int(i) for i in tok(adapter.render_chat(msgs) + word,
                                        add_special_tokens=False)["input_ids"]]  # fmt: skip
        if full[: len(prompt_ids)] != prompt_ids or len(full) <= len(prompt_ids):
            raise SpanError(f"prompt tokens are not a prefix of prompt + {word!r}")
        first = full[len(prompt_ids)]
        firsts[word] = first
        if first == adapter.encode_text(word)[0]:
            variants.add("no_space")
        elif first == adapter.encode_text(" " + word)[0]:
            variants.add("leading_space")
        else:
            variants.add("other")
    if firsts["Yes"] == firsts["No"]:
        raise SpanError("Yes and No share their first token")
    if len(variants) != 1:
        raise SpanError(f"Yes/No resolve to different variants: {variants}")
    return AnswerTokens(
        yes_id=firsts["Yes"],
        no_id=firsts["No"],
        variant=variants.pop(),  # type: ignore[arg-type]
        yes_piece=str(tok.decode([firsts["Yes"]])),
        no_piece=str(tok.decode([firsts["No"]])),
    )


def yes_no_logit_diff(
    adapter: HFAdapter, logits: np.ndarray, tokens: AnswerTokens | None = None
) -> float:
    """``logit(Yes) - logit(No)`` at one position (first answer tokens; see module doc)."""
    t = tokens or resolve_yes_no_tokens(adapter)
    v = np.asarray(logits, dtype=np.float64).reshape(-1)
    return float(v[t.yes_id] - v[t.no_id])


def token_nll(logits: torch.Tensor | np.ndarray, targets: Sequence[int]) -> np.ndarray:
    """Per-row ``-log softmax(logits[t])[targets[t]]`` in float32 (``logits``: ``[T, V]``)."""
    lg = torch.as_tensor(logits).float()
    if lg.dim() != 2 or lg.shape[0] != len(targets):
        raise ValueError(f"logits shape {tuple(lg.shape)} vs {len(targets)} targets")
    tgt = torch.as_tensor(list(targets), dtype=torch.long, device=lg.device)
    lp = torch.log_softmax(lg, dim=-1)
    return (-lp.gather(1, tgt[:, None])[:, 0]).to("cpu").numpy().astype(np.float32)


# ============================================================================================
# Replay
# ============================================================================================


@dataclass(frozen=True)
class ReplayResult:
    captures: tuple[Capture, ...]  # final token; token_positions are absolute
    intervention_log: dict[int, dict[str, Any]]
    final_logits: np.ndarray  # float32 [vocab], next-token logits at the final position
    continuation_nll: np.ndarray | None  # float32 [C]; None if not computed
    history_len: int
    total_len: int
    elapsed_ms: float


def _check_readout(specs: Sequence[CaptureSpec]) -> tuple[CaptureSpec, ...]:
    specs = tuple(specs)
    for s in specs:
        if s.token != "last":
            raise ValueError("readout specs must use token='last' (final prompt token)")
    return specs


def _absolute(caps: tuple[Capture, ...], pos: int) -> tuple[Capture, ...]:
    return tuple(dataclasses.replace(c, token_positions=(pos,)) for c in caps)


def _check_positions(positions: Sequence[int], history_len: int) -> list[int]:
    pos = [int(p) for p in positions]
    if not pos or pos != sorted(set(pos)) or pos[0] < 0:
        raise ValueError("positions must be non-empty, sorted, unique and non-negative")
    if pos[-1] >= history_len:
        raise ValueError(f"intervened position {pos[-1]} is not in the history (len {history_len})")
    return pos


def replay_capture(
    adapter: HFAdapter,
    history_ids: Sequence[int],
    continuation_ids: Sequence[int],
    deltas: Mapping[int, np.ndarray],
    positions: Sequence[int],
    readout_specs: Sequence[CaptureSpec],
    b_units_for_logging: Mapping[int, np.ndarray] | None = None,
) -> ReplayResult:
    """Intervened history pass (cache) -> hooks off -> continuation pass with captures."""
    hist = [int(i) for i in history_ids]
    cont = [int(i) for i in continuation_ids]
    if not hist or not cont:
        raise ValueError("history_ids and continuation_ids must be non-empty")
    pos = _check_positions(positions, len(hist))
    specs = _check_readout(readout_specs)
    H, C = len(hist), len(cont)
    adapter._check_context(H + C, "history + continuation")
    model = adapter._model()
    dev = adapter.device
    assert_no_hooks(model)
    synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        h_ids = torch.tensor([hist], dtype=torch.long, device=dev)
        with apply_intervention(model, deltas, pos, b_units=b_units_for_logging) as sess:
            out1 = model(
                h_ids,
                attention_mask=torch.ones_like(h_ids),
                use_cache=True,
                logits_to_keep=1,
            )
        sess.assert_applied()
        assert_no_hooks(model)
        cache = out1.past_key_values
        if cache is None or int(cache.get_seq_length()) != H:
            raise RuntimeError("history pass did not return a cache of the history length")
        hist_last = out1.logits[0, -1:].float()
        del out1

        c_ids = torch.tensor([cont], dtype=torch.long, device=dev)
        cache_pos = torch.arange(H, H + C, dtype=torch.long, device=dev)
        with capture_residual(model, specs, None) as cap:
            out2 = model(
                c_ids,
                attention_mask=torch.ones((1, H + C), dtype=torch.long, device=dev),
                past_key_values=cache,
                cache_position=cache_pos,
                position_ids=cache_pos[None, :],
                use_cache=True,
                logits_to_keep=0,
            )
        captures = _absolute(cap.results(), H + C - 1)
        assert_no_hooks(model)
        logits = out2.logits[0].float()  # [C, V]
        nll_rows = torch.cat([hist_last, logits[:-1]], dim=0)
        nll = token_nll(nll_rows, cont)
        final = logits[-1].to("cpu").numpy().astype(np.float32).copy()
        del out2, cache
    synchronize()
    return ReplayResult(
        captures=captures,
        intervention_log=sess.as_dict(),
        final_logits=final,
        continuation_nll=nll,
        history_len=H,
        total_len=H + C,
        elapsed_ms=(time.perf_counter() - start) * 1000.0,
    )


def full_forward_capture(
    adapter: HFAdapter,
    ids: Sequence[int],
    deltas: Mapping[int, np.ndarray],
    positions: Sequence[int],
    readout_specs: Sequence[CaptureSpec],
    history_len: int | None = None,
    b_units_for_logging: Mapping[int, np.ndarray] | None = None,
) -> ReplayResult:
    """One forward over all ``ids`` with the same position-restricted intervention.

    With ``history_len`` the continuation NLL (tokens ``history_len..``) is also returned and
    intervened positions must lie before ``history_len``.
    """
    all_ids = [int(i) for i in ids]
    n = len(all_ids)
    limit = history_len if history_len is not None else n
    if history_len is not None and not 0 < history_len < n:
        raise ValueError(f"history_len={history_len} must be in [1, {n - 1}]")
    pos = _check_positions(positions, limit)
    specs = _check_readout(readout_specs)
    adapter._check_context(n, "token_ids")
    model = adapter._model()
    dev = adapter.device
    assert_no_hooks(model)
    synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        x = torch.tensor([all_ids], dtype=torch.long, device=dev)
        with apply_intervention(model, deltas, pos, b_units=b_units_for_logging) as sess:
            with capture_residual(model, specs, None) as cap:
                out = model(
                    x,
                    attention_mask=torch.ones_like(x),
                    use_cache=False,
                    logits_to_keep=0 if history_len is not None else 1,
                )
            captures = _absolute(cap.results(), n - 1)
        sess.assert_applied()
        logits = out.logits[0].float()
        nll = None
        if history_len is not None:
            nll = token_nll(logits[history_len - 1 : n - 1], all_ids[history_len:])
        final = logits[-1].to("cpu").numpy().astype(np.float32).copy()
        del out
    synchronize()
    return ReplayResult(
        captures=captures,
        intervention_log=sess.as_dict(),
        final_logits=final,
        continuation_nll=nll,
        history_len=history_len if history_len is not None else n,
        total_len=n,
        elapsed_ms=(time.perf_counter() - start) * 1000.0,
    )
