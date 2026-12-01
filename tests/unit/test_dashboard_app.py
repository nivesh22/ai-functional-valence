"""Run the Streamlit app headlessly against bundles via AppTest."""

from __future__ import annotations

import json
import shutil
import socket
from pathlib import Path

import pytest

from functional_valence.reporting import bundle_schema as bs
from functional_valence.reporting.demo import write_demo_bundle

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[2] / "dashboard" / "app.py"
TABS = ["Overview", "Directions", "Game replay", "Recurrence", "Interventions", "Choices",
        "Downloads"]


_REAL_CONNECT = socket.socket.connect
_LOOPBACK = {"127.0.0.1", "::1", "localhost"}


@pytest.fixture(autouse=True)
def _allow_loopback_only(_block_network, monkeypatch):
    """AppTest's asyncio loop needs a loopback socketpair on Windows; anything else stays
    blocked (runs after the conftest network guard and narrows it to loopback)."""

    def connect(self, address, *args):
        host = address[0] if isinstance(address, tuple) else address
        if host not in _LOOPBACK:
            raise RuntimeError("Network access is forbidden in unit tests")
        return _REAL_CONNECT(self, address, *args)

    monkeypatch.setattr(socket.socket, "connect", connect)


def _run(monkeypatch, root: Path) -> AppTest:
    monkeypatch.setenv("FV_RESULTS_ROOT", str(root))
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _all_text(at: AppTest) -> str:
    parts = []
    for kind in ("markdown", "error", "info", "warning", "success", "caption", "title",
                 "subheader"):
        parts += [str(e.value) for e in getattr(at, kind)]
    for df in at.dataframe:
        parts.append(df.value.to_string())
    return "\n".join(parts)


@pytest.fixture(scope="module")
def demo_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("results")
    write_demo_bundle(root / "synthetic-demo")
    return root


def test_app_renders_demo(monkeypatch, demo_root):
    at = _run(monkeypatch, demo_root)
    text = _all_text(at)
    assert "SYNTHETIC DATA" in text
    assert [t.label for t in at.tabs] == TABS
    for tab in at.tabs:
        assert len(tab.children) > 0, tab.label
    assert "Verified" in text
    assert len(at.get("plotly_chart")) >= 8
    at.slider(key="replay_t").set_value(3).run()
    assert not at.exception


def test_app_partial_bundle(monkeypatch, demo_root, tmp_path):
    b = Path(shutil.copytree(demo_root / "synthetic-demo", tmp_path / "partial"))
    for rel in (bs.CHOICES, bs.INTERVENTION_SUMMARY, bs.INTERVENTION_DOSE,
                bs.INTERVENTION_CHECKS, bs.INTERVENTION_COMPETENCE, bs.RECURRENCE_SUMMARY,
                bs.RECURRENCE_TRAJECTORY, bs.RECURRENCE_EPISODES, bs.HEATMAP):
        (b / rel).unlink()
    mf = b / bs.BUNDLE_MANIFEST
    raw = json.loads(mf.read_text())
    raw["synthetic"] = False
    raw["files"] = {k: v for k, v in raw["files"].items() if (b / k).exists()}
    mf.write_text(json.dumps(raw))
    at = _run(monkeypatch, tmp_path)
    text = _all_text(at)
    assert "SYNTHETIC DATA" not in text
    assert "Not run" in text
    assert "Self-regulation study (M5) not run" in text
    assert "Recurrence study (M3)" in text and "Intervention study (M4)" in text
    assert "Game episodes" in text


def test_app_no_bundles(monkeypatch, tmp_path):
    at = _run(monkeypatch, tmp_path)
    assert any("No results bundles" in w.value for w in at.warning)


def test_app_tampered_bundle_flags_verification(monkeypatch, demo_root, tmp_path):
    b = Path(shutil.copytree(demo_root / "synthetic-demo", tmp_path / "t"))
    (b / bs.DISCOVERY_ALIGNMENT).write_bytes(b"layer_a,layer_b,cosine\n0,0,1.0\n")
    at = _run(monkeypatch, tmp_path)
    assert any("Verification FAILED" in e.value for e in at.error)
