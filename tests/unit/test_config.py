from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from functional_valence.config import CaptureSpec, RunConfig, load_config

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS = REPO_ROOT / "configs"


def test_smoke_config_loads() -> None:
    cfg = load_config(CONFIGS / "smoke.yaml")
    assert cfg.synthetic is True
    assert cfg.model.adapter == "tiny"
    assert cfg.model.device == "cpu"
    assert cfg.generation.max_new_tokens <= cfg.limits.max_new_tokens


def test_local_config_loads() -> None:
    cfg = load_config(CONFIGS / "local.yaml")
    assert cfg.synthetic is False
    assert cfg.model.adapter == "hf"
    assert cfg.limits.batch_size == 1


def test_config_hash_stable_and_sensitive() -> None:
    a = load_config(CONFIGS / "smoke.yaml")
    b = load_config(CONFIGS / "smoke.yaml")
    assert a.config_hash() == b.config_hash()
    c = RunConfig.model_validate({**a.model_dump(), "seed": a.seed + 1})
    assert c.config_hash() != a.config_hash()


def test_rejects_max_new_tokens_over_limit() -> None:
    with pytest.raises(ValidationError, match="exceeds"):
        RunConfig.model_validate(
            {
                "name": "x",
                "generation": {"max_new_tokens": 64},
                "limits": {"max_new_tokens": 16},
            }
        )


@pytest.mark.parametrize("adapter", ["tiny", "mock"])
def test_rejects_synthetic_adapter_without_flag(adapter: str) -> None:
    with pytest.raises(ValidationError, match="synthetic"):
        RunConfig.model_validate({"name": "x", "model": {"adapter": adapter}})


def test_capture_spec_index_requires_token_index() -> None:
    with pytest.raises(ValidationError, match="token_index"):
        CaptureSpec(layer=0, token="index")
    with pytest.raises(ValidationError):
        CaptureSpec(layer=0, token="last", token_index=3)
    assert CaptureSpec(layer=0, token="index", token_index=2).token_index == 2


def test_rejects_unknown_keys(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        RunConfig.model_validate({"name": "x", "bogus": 1})
    with pytest.raises(ValidationError):
        RunConfig.model_validate({"name": "x", "model": {"adapterr": "hf"}})
    raw = yaml.safe_load((CONFIGS / "smoke.yaml").read_text(encoding="utf-8"))
    raw["limits"]["unknown_limit"] = 5
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(p)


@pytest.mark.parametrize("name", ["", "a b", "a/b", "a:b"])
def test_rejects_unsafe_name(name: str) -> None:
    with pytest.raises(ValidationError):
        RunConfig(name=name)
