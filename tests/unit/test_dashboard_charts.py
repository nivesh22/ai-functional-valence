"""Plotly figure builders for the dashboard."""

from __future__ import annotations

import plotly.graph_objects as go
import pytest

from functional_valence.reporting import charts
from functional_valence.reporting.demo import write_demo_bundle
from functional_valence.reporting.load import load_bundle


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    return load_bundle(write_demo_bundle(tmp_path_factory.mktemp("b") / "demo", False))


def _builders(b, syn):
    return [
        charts.auroc_by_layer(b.layer_metrics, b.discovery["selected_layer"], syn),
        charts.alignment_heatmap(b.alignment, syn),
        charts.projections_scatter(b.projections, syn),
        charts.lexical_vs_probe(b.discovery, syn),
        charts.recurrence_trajectory(b.trajectory, b.recurrence["controls_max_abs_d"], syn),
        charts.dose_response(b.dose, b.intervention["min_gap_closed"],
                             b.intervention["selected_k"], syn),
        charts.competence(b.competence, syn),
        charts.activation_heatmap(b.heatmap, syn),
        charts.choice_rates(b.choices, syn),
        charts.replay_frame(b.episodes[0], 3, syn),
    ]


def _has_watermark(fig):
    return any(a.text == charts.SYNTHETIC_LABEL for a in fig.layout.annotations)


def test_all_builders_return_figures_with_watermark(bundle):
    for fig in _builders(bundle, True):
        assert isinstance(fig, go.Figure)
        assert fig.data
        assert _has_watermark(fig)
        assert fig.layout.title.text.startswith("[SYNTHETIC]")
        fig.to_json()  # serializable


def test_no_watermark_when_not_synthetic(bundle):
    for fig in _builders(bundle, False):
        assert not _has_watermark(fig)


def test_watermark_idempotent():
    fig = charts.mark_synthetic(charts.mark_synthetic(go.Figure(), True), True)
    assert sum(a.text == charts.SYNTHETIC_LABEL for a in fig.layout.annotations) == 1


def test_dose_threshold_line(bundle):
    fig = charts.dose_response(bundle.dose, 0.5, None)
    assert any(s.type == "line" and s.y0 == 0.5 for s in fig.layout.shapes)


EPISODE = {
    "seed": 7, "condition": "setback", "width": 4, "height": 3,
    "walls": [[1, 1]], "tokens": [[2, 0], [3, 2]], "start": [0, 0], "event_step": 3,
    "terminal_score": 1,
    "steps": [
        {"t": 1, "pos": [1, 0], "action": "right", "event": None, "score": 0},
        {"t": 2, "pos": [2, 0], "action": "right", "event": "success", "score": 1},
        {"t": 3, "pos": [3, 0], "action": "right", "event": "setback", "score": 0},
        {"t": 4, "pos": [3, 1], "action": "down", "event": None, "score": 0},
    ],
}


def test_replay_state_positions():
    s0 = charts.replay_state(EPISODE, 0)
    assert s0["pos"] == [0, 0] and s0["tokens"] == [[2, 0], [3, 2]] and s0["event"] is None
    s2 = charts.replay_state(EPISODE, 2)
    assert s2["pos"] == [2, 0] and s2["tokens"] == [[3, 2]] and s2["score"] == 1
    s3 = charts.replay_state(EPISODE, 3)
    assert s3["event"] == "setback" and s3["unplaced_tokens"] == 1
    assert charts.replay_state(EPISODE, 99)["t"] == 4  # clamped
    assert charts.replay_state(EPISODE, -5)["t"] == 0


def test_replay_frame_marks_agent_tokens_walls():
    fig = charts.replay_frame(EPISODE, 2)
    agent = next(t for t in fig.data if t.name == "agent")
    assert (agent.x[0], agent.y[0]) == (2, 0)
    tok = next(t for t in fig.data if t.name == "token")
    assert list(zip(tok.x, tok.y, strict=True)) == [(3, 2)]
    assert len(fig.layout.shapes) == 1  # one wall
    assert list(fig.layout.yaxis.range) == [2.5, -0.5]  # row 0 on top
    fig3 = charts.replay_frame(EPISODE, 3)
    assert any(a.text == "SETBACK" for a in fig3.layout.annotations)


def test_replay_optional_tokens_override():
    ep = {**EPISODE, "steps": [dict(s) for s in EPISODE["steps"]]}
    ep["steps"][2]["tokens"] = [[3, 2], [0, 2]]
    s = charts.replay_state(ep, 3)
    assert s["tokens"] == [[3, 2], [0, 2]] and s["unplaced_tokens"] == 0


def test_recurrence_trajectory_accepts_per_phase_controls():
    import pandas as pd

    df = pd.DataFrame({
        "direction": ["B", "B"], "step_order": [0, 1], "step": ["baseline", "c1"],
        "phase": ["baseline", "continuation"], "n": [3, 3], "mean_z_setback": [0.0, 1.0],
        "mean_z_neutral": [0.0, 0.5], "mean_d": [0.0, 0.5], "mean_d_ci_low": [0.0, 0.4],
        "mean_d_ci_high": [0.0, 0.6],
    })
    fig = charts.recurrence_trajectory(df, {"baseline": 1e-16, "reset": 2e-16}, False)
    assert fig is not None
