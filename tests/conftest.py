"""Test-wide guards: no network, no GPU unless opted in."""

from __future__ import annotations

import os
import socket

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

RUN_GPU = os.environ.get("FV_RUN_GPU") == "1"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if RUN_GPU:
        return
    skip = pytest.mark.skip(reason="GPU/integration test; set FV_RUN_GPU=1 to run")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _block_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any outbound connection in unit tests (GPU tests may use the local HF cache only)."""
    if "gpu" in request.keywords:
        return

    def guard(*args: object, **kwargs: object) -> None:
        raise RuntimeError("Network access is forbidden in unit tests")

    monkeypatch.setattr(socket.socket, "connect", guard)
    monkeypatch.setattr(socket, "create_connection", guard)
