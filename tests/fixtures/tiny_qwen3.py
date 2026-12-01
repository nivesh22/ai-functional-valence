"""Pytest fixtures for the random-init tiny Qwen3 model (CPU, no download).

Register in a test module with:
``pytest_plugins = ("tests.fixtures.tiny_qwen3",)``
"""

from __future__ import annotations

import pytest
from transformers import Qwen3ForCausalLM

from functional_valence.models.tiny import ByteTokenizer, build_tiny_qwen3


@pytest.fixture(scope="module")
def tiny_model() -> Qwen3ForCausalLM:
    """Two-layer, hidden-64 random-init Qwen3 (float32, eval, eager attention)."""
    return build_tiny_qwen3()


@pytest.fixture(scope="module")
def byte_tokenizer() -> ByteTokenizer:
    return ByteTokenizer()
