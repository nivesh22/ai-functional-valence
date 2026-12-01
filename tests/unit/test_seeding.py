from __future__ import annotations

import json
import os
import random
from collections.abc import Iterator

import numpy as np
import pytest
import torch

from functional_valence.seeding import (
    MAX_SEED,
    SeedManifest,
    build_seed_manifest,
    derive_seed,
    seed_everything,
)


def test_derive_seed_deterministic_and_in_range() -> None:
    a = derive_seed(0, "environment")
    assert a == derive_seed(0, "environment")
    assert 0 <= a <= MAX_SEED
    for root in range(20):
        s = derive_seed(root, "sampling", root)
        assert 0 <= s <= MAX_SEED


def test_derive_seed_distinct() -> None:
    seeds = {
        derive_seed(0, "environment"),
        derive_seed(0, "sampling"),
        derive_seed(0, "assignment"),
        derive_seed(1, "environment"),
        derive_seed(0, "environment", 1),
        derive_seed(0, "environment", "1"),
        derive_seed(0, "ab", "c"),
        derive_seed(0, "a", "bc"),
    }
    assert len(seeds) == 8


@pytest.fixture(autouse=True)
def _restore_torch_determinism() -> Iterator[None]:
    """seed_everything mutates process-global torch flags; restore them for other tests."""
    algos = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    cudnn_det, cudnn_bench = torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
    cublas = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    yield
    torch.use_deterministic_algorithms(algos, warn_only=warn_only)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = cudnn_det, cudnn_bench
    if cublas is None:
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
    else:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = cublas


def _draws() -> tuple[float, np.ndarray, torch.Tensor]:
    return random.random(), np.random.rand(5), torch.randn(5)


def test_seed_everything_reproduces_draws() -> None:
    m1 = seed_everything(123)
    r1, n1, t1 = _draws()
    seed_everything(123)
    r2, n2, t2 = _draws()
    assert r1 == r2
    np.testing.assert_array_equal(n1, n2)
    assert torch.equal(t1, t2)
    seed_everything(124)
    _, n3, t3 = _draws()
    assert not np.array_equal(n1, n3)
    assert not torch.equal(t1, t3)

    assert m1["seed"] == 123
    assert m1["torch"] is True
    assert m1["cudnn_deterministic"] is True
    assert m1["cudnn_benchmark"] is False
    assert m1["deterministic_algorithms"] is True
    assert m1["cublas_workspace_config"]
    assert "nondeterministic" in m1["notes"]
    json.dumps(m1)


def test_seed_everything_non_deterministic_mode() -> None:
    m = seed_everything(5, deterministic=False)
    assert m["deterministic_requested"] is False


def test_build_seed_manifest() -> None:
    m = build_seed_manifest(7, ["environment", "sampling", "assignment"])
    assert isinstance(m, SeedManifest)
    assert m.root_seed == 7
    assert m.sub_seeds["sampling"] == derive_seed(7, "sampling")
    assert len(set(m.sub_seeds.values())) == 3
    rt = SeedManifest.model_validate_json(m.model_dump_json())
    assert rt == m
