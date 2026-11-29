"""Random-init tiny Qwen3 model and byte-level tokenizer for CPU tests and smoke runs.

Nothing here downloads anything. Outputs of these models are synthetic, not measurements.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from functional_valence.models.base import Message

if TYPE_CHECKING:
    from transformers import Qwen3ForCausalLM


class ByteTokenizer:
    """UTF-8 byte tokenizer with Qwen-like chat specials.

    Ids 0-255 are raw bytes; specials follow: <pad>=256, <eos>=257, <bos>=258,
    <|im_start|>=259, <|im_end|>=260.
    """

    PAD = 256
    EOS = 257
    BOS = 258
    IM_START = 259
    IM_END = 260
    SPECIAL_TOKENS: dict[int, str] = {
        256: "<pad>",
        257: "<eos>",
        258: "<bos>",
        259: "<|im_start|>",
        260: "<|im_end|>",
    }
    vocab_size = 261

    def __init__(self) -> None:
        self.pad_token_id = self.PAD
        self.eos_token_id = self.EOS
        self.bos_token_id = self.BOS
        self.name_or_path = "byte-tokenizer"

    def encode(self, text: str) -> list[int]:
        """UTF-8 bytes of ``text`` (no specials added)."""
        return list(text.encode("utf-8"))

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        """Decode ids; invalid UTF-8 is replaced. Specials are dropped or rendered by name."""
        out: list[str] = []
        buf = bytearray()
        for raw in ids:
            i = int(raw)
            if 0 <= i < 256:
                buf.append(i)
                continue
            if i not in self.SPECIAL_TOKENS:
                raise ValueError(f"token id {i} outside vocab of size {self.vocab_size}")
            if not skip_special_tokens:
                out.append(buf.decode("utf-8", errors="replace"))
                buf.clear()
                out.append(self.SPECIAL_TOKENS[i])
        out.append(buf.decode("utf-8", errors="replace"))
        return "".join(out)

    def apply_chat_template(
        self,
        messages: Sequence[Message],
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> list[int]:
        """Deterministic Qwen-like layout: ``<|im_start|>role\\ncontent<|im_end|>\\n`` per message.

        ``enable_thinking`` is accepted for API parity and ignored (no thinking block).
        """
        ids: list[int] = []
        for message in messages:
            ids.append(self.IM_START)
            ids.extend(self.encode(f"{message['role']}\n{message['content']}"))
            ids.append(self.IM_END)
            ids.extend(self.encode("\n"))
        if add_generation_prompt:
            ids.append(self.IM_START)
            ids.extend(self.encode("assistant\n"))
        return ids


def build_tiny_qwen3(
    num_layers: int = 2,
    hidden_size: int = 64,
    seed: int = 0,
    vocab_size: int = ByteTokenizer.vocab_size,
) -> Qwen3ForCausalLM:
    """Build a deterministic random-init Qwen3ForCausalLM (float32, eval, frozen, eager attn).

    Initialisation runs under ``torch.random.fork_rng`` so the caller's global RNG is untouched.
    """
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    if hidden_size % 4 != 0:
        raise ValueError(
            f"hidden_size must be divisible by 4 (num_attention_heads), got {hidden_size}"
        )
    config = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=hidden_size // 4,
        max_position_embeddings=512,
        tie_word_embeddings=True,
        pad_token_id=ByteTokenizer.PAD,
        eos_token_id=ByteTokenizer.EOS,
        bos_token_id=ByteTokenizer.BOS,
        use_sliding_window=False,
        attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = Qwen3ForCausalLM(config)
    model.to(dtype=torch.float32)
    model.eval()
    model.requires_grad_(False)
    return model
