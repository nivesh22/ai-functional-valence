"""Hugging Face causal-LM adapter (real Qwen3 on GPU) and the same code path for the tiny model.

``HFAdapter`` implements :class:`~functional_valence.models.base.ModelAdapter`. Adapter kind
``"hf"`` loads a pinned checkpoint from the local HF cache only (``local_files_only=True`` by
default: no network); kind ``"tiny"`` wraps the random-init tiny Qwen3 and ``ByteTokenizer`` so the
whole generate/capture path is testable on CPU.

Scope (Milestone 1): batch size 1, greedy decoding only. Sampling raises NotImplementedError
(rather than silently using a different RNG policy); interventions raise NotImplementedError
until Milestone 4.

Timings: ``prefill_ms`` is time-to-first-token, measured by a pass-through logits processor that
records (CUDA-synchronized) the moment the first next-token scores exist; no extra forward pass
is run. ``decode_ms = total_ms - prefill_ms`` covers the remaining ``new_tokens - 1`` steps, so
``Timings.tokens_per_second`` (``new_tokens / decode_ms``) slightly overstates decode speed for
short generations; callers wanting an end-to-end rate should use ``new_tokens / total_ms``.
"""

from __future__ import annotations

import gc
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from functional_valence.activations.hooks import capture_residual
from functional_valence.config import CaptureSpec, GenerationConfig, Limits, ModelConfig
from functional_valence.logging_utils import get_logger
from functional_valence.models.base import (
    Capture,
    ForwardResult,
    GenerationResult,
    Message,
    Timings,
)
from functional_valence.models.memory import synchronize
from functional_valence.models.tiny import ByteTokenizer, build_tiny_qwen3

log = get_logger(__name__)

_DTYPES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}

CUDA_UNAVAILABLE_MSG = (
    "Config requests device='cuda' but torch.cuda.is_available() is False "
    "(torch {torch_version}, built for CUDA {cuda_version}). Check the NVIDIA driver with "
    "`nvidia-smi` and install the CUDA PyTorch build with `uv sync --extra cu128`, or set "
    "model.device: cpu (e.g. configs/smoke.yaml)."
)


def check_cuda_available(device: str) -> None:
    """Raise RuntimeError with setup instructions if ``device == 'cuda'`` and CUDA is missing."""
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            CUDA_UNAVAILABLE_MSG.format(
                torch_version=torch.__version__, cuda_version=torch.version.cuda
            )
        )


def download_hint(model_cfg: ModelConfig) -> str:
    rev = f" --revision {model_cfg.revision}" if model_cfg.revision else ""
    cache = f" --cache-dir {model_cfg.cache_dir}" if model_cfg.cache_dir else ""
    return f"hf download {model_cfg.name}{rev}{cache}"


def cached_model_files(model_cfg: ModelConfig) -> dict[str, Any]:
    """Check whether config, tokenizer and all weight shards for the pinned revision are cached.

    Never touches the network. Returns ``{"complete": bool, "snapshot_dir": str|None,
    "missing": [...]}``.
    """
    from huggingface_hub import try_to_load_from_cache

    revision = model_cfg.revision or "main"
    found: dict[str, str] = {}
    missing: list[str] = []

    def lookup(filename: str) -> str | None:
        hit = try_to_load_from_cache(
            model_cfg.name, filename, cache_dir=model_cfg.cache_dir, revision=revision
        )
        return hit if isinstance(hit, str) else None

    for filename in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        hit = lookup(filename)
        if hit is None:
            missing.append(filename)
        else:
            found[filename] = hit
    index = lookup("model.safetensors.index.json")
    if index is not None:
        found["model.safetensors.index.json"] = index
        shards = sorted(set(json.loads(Path(index).read_text("utf-8"))["weight_map"].values()))
        for shard in shards:
            if lookup(shard) is None:
                missing.append(shard)
    elif lookup("model.safetensors") is None:
        missing.append("model.safetensors(.index.json)")
    snapshot = str(Path(found["config.json"]).parent) if "config.json" in found else None
    return {"complete": not missing, "snapshot_dir": snapshot, "missing": missing}


class _FirstTokenTimer:
    """Pass-through logits processor recording when the first next-token scores exist."""

    def __init__(self) -> None:
        self.first_ts: float | None = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.first_ts is None:
            if scores.is_cuda:
                torch.cuda.synchronize(scores.device)
            self.first_ts = time.perf_counter()
        return scores


class HFAdapter:
    """ModelAdapter over a ``transformers`` causal LM (Qwen3-style ``model.model.layers``)."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        model_cfg: ModelConfig,
        limits: Limits,
        kind: str,
    ) -> None:
        if limits.batch_size != 1:
            raise ValueError(f"HFAdapter supports batch_size=1 only, got {limits.batch_size}")
        self.model: torch.nn.Module | None = model
        self.tokenizer = tokenizer
        self.model_cfg = model_cfg
        self.limits = limits
        self.kind = kind
        self.device = torch.device(model_cfg.device)
        config = model.config
        self._num_layers = int(config.num_hidden_layers)
        self._hidden_size = int(config.hidden_size)
        self._commit = getattr(config, "_commit_hash", None)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_config(
        cls, model_cfg: ModelConfig, limits: Limits, local_files_only: bool = True, seed: int = 0
    ) -> HFAdapter:
        """Load per ``model_cfg``. ``seed`` only affects the tiny model's random init."""
        check_cuda_available(model_cfg.device)
        dtype = _DTYPES[model_cfg.dtype]
        if model_cfg.adapter == "tiny":
            model = build_tiny_qwen3(
                num_layers=model_cfg.tiny_num_layers,
                hidden_size=model_cfg.tiny_hidden_size,
                seed=seed,
            )
            model.to(device=model_cfg.device, dtype=dtype)
            tokenizer: Any = ByteTokenizer()
        elif model_cfg.adapter == "hf":
            model, tokenizer = cls._load_hf(model_cfg, dtype, local_files_only)
        else:
            raise ValueError(f"HFAdapter cannot load adapter kind {model_cfg.adapter!r}")
        model.eval()
        model.requires_grad_(False)
        return cls(model, tokenizer, model_cfg, limits, kind=model_cfg.adapter)

    @staticmethod
    def _load_hf(
        model_cfg: ModelConfig, dtype: torch.dtype, local_files_only: bool
    ) -> tuple[torch.nn.Module, Any]:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if model_cfg.revision is None:
            log.warning(
                "model.revision is not pinned; results are not reproducible across Hub updates",
                extra={"model": model_cfg.name},
            )
        if local_files_only:
            status = cached_model_files(model_cfg)
            if not status["complete"]:
                raise FileNotFoundError(
                    f"{model_cfg.name}@{model_cfg.revision or 'main'} is not fully cached in "
                    f"cache_dir={model_cfg.cache_dir!r} (missing: {status['missing']}). Loading "
                    "uses local files only (no network). Download it once with:\n  "
                    + download_hint(model_cfg)
                )
        common: dict[str, Any] = {
            "revision": model_cfg.revision,
            "cache_dir": model_cfg.cache_dir,
            "local_files_only": local_files_only,
        }
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_cfg.name, **common)
            model = AutoModelForCausalLM.from_pretrained(
                model_cfg.name,
                dtype=dtype,
                attn_implementation=model_cfg.attn_implementation,
                low_cpu_mem_usage=True,
                # Materialize weights directly on the target device: avoids a full bf16 copy
                # in host RAM (~3.4 GB) on 16 GB machines. Same tensors; numerics unchanged.
                device_map=model_cfg.device,
                **common,
            )
        except OSError as exc:
            raise FileNotFoundError(
                f"could not load {model_cfg.name}@{model_cfg.revision} from local cache "
                f"{model_cfg.cache_dir!r}: {exc}\nDownload it once with:\n  "
                + download_hint(model_cfg)
            ) from exc
        model.to(model_cfg.device)
        return model, tokenizer

    def close(self) -> None:
        """Release the model and free cached CUDA memory."""
        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ properties
    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def hidden_size(self) -> int:
        return self._hidden_size

    @property
    def synthetic(self) -> bool:
        return self.kind != "hf"

    def _model(self) -> torch.nn.Module:
        if self.model is None:
            raise RuntimeError("adapter has been closed")
        return self.model

    def metadata(self) -> dict[str, object]:
        import transformers

        return {
            "adapter": self.kind,
            "synthetic": self.synthetic,
            "model_name": self.model_cfg.name,
            "revision": self._commit or self.model_cfg.revision,
            "requested_revision": self.model_cfg.revision,
            "dtype": self.model_cfg.dtype,
            "device": self.model_cfg.device,
            "attn_implementation": self.model_cfg.attn_implementation
            if self.kind == "hf"
            else "eager",
            "enable_thinking": self.model_cfg.enable_thinking,
            "tokenizer": getattr(self.tokenizer, "name_or_path", None),
            "num_layers": self._num_layers,
            "hidden_size": self._hidden_size,
            "max_context_tokens": self.limits.max_context_tokens,
            "transformers_version": transformers.__version__,
            "torch_version": torch.__version__,
        }

    # ------------------------------------------------------------------ tokenization
    def _check_context(self, n_tokens: int, what: str) -> None:
        limit = self.limits.max_context_tokens
        if n_tokens > limit:
            raise ValueError(f"{what} length {n_tokens} exceeds max_context_tokens={limit}")

    def render_chat(self, messages: list[Message]) -> str:
        """Chat-templated prompt as a string (HF tokenizers only; for inspection/tests)."""
        if isinstance(self.tokenizer, ByteTokenizer):
            return self.tokenizer.decode(self.encode_messages(messages), skip_special_tokens=False)
        return str(
            self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                enable_thinking=self.model_cfg.enable_thinking,
                tokenize=False,
            )
        )

    def encode_messages(self, messages: list[Message]) -> list[int]:
        if isinstance(self.tokenizer, ByteTokenizer):
            ids: Any = self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, enable_thinking=self.model_cfg.enable_thinking
            )
        else:
            ids = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                enable_thinking=self.model_cfg.enable_thinking,
                tokenize=True,
            )
        if isinstance(ids, dict) or hasattr(ids, "keys"):  # dict / BatchEncoding
            ids = ids["input_ids"]
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        if ids and isinstance(ids[0], list):
            if len(ids) != 1:
                raise ValueError(f"expected one tokenized conversation, got {len(ids)}")
            ids = ids[0]
        out = [int(i) for i in ids]
        self._check_context(len(out), "prompt")
        return out

    def encode_text(self, text: str) -> list[int]:
        """Tokenize raw text without special tokens or chat template."""
        if isinstance(self.tokenizer, ByteTokenizer):
            return self.tokenizer.encode(text)
        return [int(i) for i in self.tokenizer.encode(text, add_special_tokens=False)]

    def decode(self, token_ids: Sequence[int]) -> str:
        return str(self.tokenizer.decode(list(token_ids), skip_special_tokens=True))

    # ------------------------------------------------------------------ inference
    def _inputs(self, token_ids: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
        if len(token_ids) == 0:
            raise ValueError("token_ids must be non-empty")
        input_ids = torch.tensor([list(token_ids)], dtype=torch.long, device=self.device)
        return input_ids, torch.ones_like(input_ids)

    def _eos_pad(self) -> tuple[Any, int]:
        model = self._model()
        gen_cfg = getattr(model, "generation_config", None)
        eos = getattr(gen_cfg, "eos_token_id", None)
        if eos is None:
            eos = self.tokenizer.eos_token_id
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = eos[0] if isinstance(eos, list) else eos
        return eos, int(pad)

    def generate(
        self,
        messages: list[Message],
        generation_config: GenerationConfig,
        capture_specs: tuple[CaptureSpec, ...] = (),
        intervention_spec: object | None = None,
    ) -> GenerationResult:
        if intervention_spec is not None:
            raise NotImplementedError("interventions are not implemented until Milestone 4")
        start = time.perf_counter()
        prompt = self.encode_messages(messages)
        return self.generate_from_ids(prompt, generation_config, capture_specs, _start=start)

    def generate_from_ids(
        self,
        prompt_ids: Sequence[int],
        generation_config: GenerationConfig,
        capture_specs: tuple[CaptureSpec, ...] = (),
        _start: float | None = None,
    ) -> GenerationResult:
        """Greedy generation from already-tokenized prompt ids (captures the prefill pass)."""
        if generation_config.do_sample:
            raise NotImplementedError(
                "sampling is not supported yet (Milestone 1 is greedy-only); set do_sample: false"
            )
        n_new = generation_config.max_new_tokens
        if n_new > self.limits.max_new_tokens:
            raise ValueError(
                f"max_new_tokens={n_new} exceeds limits.max_new_tokens={self.limits.max_new_tokens}"
            )
        self._check_context(len(prompt_ids), "prompt")
        self._check_context(len(prompt_ids) + n_new, "prompt + max_new_tokens")
        model = self._model()
        input_ids, attention_mask = self._inputs(prompt_ids)
        eos, pad = self._eos_pad()
        timer = _FirstTokenTimer()
        from transformers import LogitsProcessorList

        kwargs: dict[str, Any] = {
            "attention_mask": attention_mask,
            "max_new_tokens": n_new,
            "do_sample": False,
            "temperature": None,
            "top_p": None,
            "top_k": None,
            "pad_token_id": pad,
            "eos_token_id": eos,
            "logits_processor": LogitsProcessorList([timer]),
        }
        synchronize()
        start = time.perf_counter() if _start is None else _start
        gen_start = time.perf_counter()
        captures: tuple[Capture, ...] = ()
        with torch.inference_mode():
            if capture_specs:
                with capture_residual(model, capture_specs, attention_mask) as session:
                    out = model.generate(input_ids, **kwargs)
                captures = session.results()
            else:
                out = model.generate(input_ids, **kwargs)
        synchronize()
        end = time.perf_counter()
        new_ids = tuple(int(i) for i in out[0, input_ids.shape[1] :].tolist())
        total_ms = (end - start) * 1000.0
        prefill_ms = None if timer.first_ts is None else (timer.first_ts - gen_start) * 1000.0
        decode_ms = None if timer.first_ts is None else (end - timer.first_ts) * 1000.0
        return GenerationResult(
            text=self.decode(new_ids),
            prompt_token_ids=tuple(int(i) for i in prompt_ids),
            new_token_ids=new_ids,
            captures=captures,
            timings=Timings(
                total_ms=total_ms,
                prefill_ms=prefill_ms,
                decode_ms=decode_ms,
                new_tokens=len(new_ids),
            ),
        )

    def forward_capture(
        self, token_ids: list[int], capture_specs: tuple[CaptureSpec, ...]
    ) -> ForwardResult:
        """Teacher-forced single forward over fixed ids (no cache, last-position logits only)."""
        result, _ = self._forward(token_ids, capture_specs, hidden_states=False)
        return result

    def forward_with_hidden_states(
        self, token_ids: list[int], capture_specs: tuple[CaptureSpec, ...]
    ) -> tuple[ForwardResult, np.ndarray]:
        """Like :meth:`forward_capture`, also returning HF ``hidden_states`` at the last position.

        Returns float32 ``[num_layers + 1, hidden]``; entry ``-1`` is post-final-norm (HF
        convention). For layer-indexing verification only.
        """
        result, hs = self._forward(token_ids, capture_specs, hidden_states=True)
        assert hs is not None
        return result, hs

    def _forward(
        self, token_ids: list[int], capture_specs: tuple[CaptureSpec, ...], hidden_states: bool
    ) -> tuple[ForwardResult, np.ndarray | None]:
        self._check_context(len(token_ids), "token_ids")
        model = self._model()
        input_ids, attention_mask = self._inputs(token_ids)
        kwargs: dict[str, Any] = {
            "attention_mask": attention_mask,
            "use_cache": False,
            "logits_to_keep": 1,
            "output_hidden_states": hidden_states,
        }
        synchronize()
        start = time.perf_counter()
        captures: tuple[Capture, ...] = ()
        hs_last: np.ndarray | None = None
        with torch.inference_mode():
            if capture_specs:
                with capture_residual(model, capture_specs, attention_mask) as session:
                    out = model(input_ids, **kwargs)
                captures = session.results()
            else:
                out = model(input_ids, **kwargs)
            if hidden_states:
                hs_last = (
                    torch.stack([h[0, -1] for h in out.hidden_states])
                    .to("cpu", torch.float32)
                    .numpy()
                    .copy()
                )
        synchronize()
        total = (time.perf_counter() - start) * 1000.0
        result = ForwardResult(
            token_ids=tuple(int(i) for i in token_ids),
            captures=captures,
            timings=Timings(total_ms=total, prefill_ms=total),
        )
        return result, hs_last

    def final_norm(self, vector: np.ndarray) -> np.ndarray:
        """Apply the model's final RMSNorm to a captured float32 vector (in model dtype)."""
        model = self._model()
        norm = model.model.norm  # type: ignore[union-attr]
        dtype = _DTYPES[self.model_cfg.dtype]
        with torch.inference_mode():
            t = torch.as_tensor(vector, device=self.device).to(dtype)
            return norm(t).to("cpu", torch.float32).numpy().copy()
