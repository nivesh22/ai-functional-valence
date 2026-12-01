"""Plotly figure builders for the dashboard (pure: no Streamlit, unit-testable).

Each builder takes tables as loaded by :mod:`functional_valence.reporting.load` and returns a
``plotly.graph_objects.Figure``. With ``synthetic=True`` every figure carries a large
"SYNTHETIC — not a measurement" watermark.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

SYNTHETIC_LABEL = "SYNTHETIC — not a measurement"

# Colour-blind-friendly categorical palette (Okabe-Ito subset).
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]
DIRECTION_COLORS = {"A": "#0072B2", "B": "#E69F00"}


def _color(i: int) -> str:
    return PALETTE[i % len(PALETTE)]


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def mark_synthetic(fig: go.Figure, synthetic: bool) -> go.Figure:
    """Add the synthetic watermark (idempotent)."""
    if synthetic and not any(a.name == "synthetic" for a in fig.layout.annotations):
        fig.add_annotation(
            name="synthetic",
            text=SYNTHETIC_LABEL,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            textangle=-20,
            font={"size": 34, "color": "rgba(200,0,0,0.35)"},
        )
        fig.update_layout(title_text=f"[SYNTHETIC] {fig.layout.title.text or ''}".strip())
    return fig


def _finish(fig: go.Figure, title: str, synthetic: bool, **layout: Any) -> go.Figure:
    layout = {"margin": {"t": 60}, **layout}
    fig.update_layout(title_text=title, template="plotly_white", **layout)
    return mark_synthetic(fig, synthetic)


def empty_figure(message: str, synthetic: bool = False) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _finish(fig, "", synthetic)


def _ci_band(fig: go.Figure, x: Sequence, lo: Sequence, hi: Sequence, color: str, name: str,
             **kw: Any) -> None:
    xs = list(x)
    fig.add_trace(
        go.Scatter(
            x=xs + xs[::-1],
            y=list(hi) + list(lo)[::-1],
            fill="toself",
            fillcolor=_rgba(color, 0.18),
            line={"width": 0},
            hoverinfo="skip",
            showlegend=False,
            name=f"{name} CI",
            legendgroup=name,
        ),
        **kw,
    )


# ------------------------------------------------------------------------------------------
# M2 discovery
# ------------------------------------------------------------------------------------------


def auroc_by_layer(
    layer_metrics: pd.DataFrame, selected_layer: int | None = None, synthetic: bool = False
) -> go.Figure:
    """AUROC vs layer per direction: validation as line + CI band, test as points + error bars."""
    fig = go.Figure()
    df = layer_metrics.sort_values("layer")
    for i, direction in enumerate(sorted(df["direction"].astype(str).unique())):
        color = DIRECTION_COLORS.get(direction, _color(i + 2))
        d = df[df["direction"].astype(str) == direction]
        val = d[d["split"] == "validation"]
        if len(val):
            _ci_band(fig, val["layer"], val["auroc_ci_low"], val["auroc_ci_high"], color,
                     f"{direction} validation")
            fig.add_trace(go.Scatter(
                x=val["layer"], y=val["auroc"], mode="lines+markers", line={"color": color},
                name=f"{direction} validation", legendgroup=f"{direction} validation"))
        test = d[d["split"] == "test"]
        if len(test):
            fig.add_trace(go.Scatter(
                x=test["layer"], y=test["auroc"], mode="markers",
                marker={"color": color, "symbol": "diamond", "size": 11,
                        "line": {"color": "black", "width": 1}},
                error_y={"type": "data", "symmetric": False,
                         "array": test["auroc_ci_high"] - test["auroc"],
                         "arrayminus": test["auroc"] - test["auroc_ci_low"]},
                name=f"{direction} test"))
    fig.add_hline(y=0.5, line_dash="dot", line_color="grey", annotation_text="chance")
    if selected_layer is not None:
        fig.add_vline(x=selected_layer, line_dash="dash", line_color="black",
                      annotation_text=f"selected layer {selected_layer}")
    return _finish(fig, "AUROC by layer (validation line + 95% CI; test points)", synthetic,
                   xaxis_title="layer", yaxis_title="AUROC", yaxis_range=[0, 1.02])


def alignment_heatmap(alignment: pd.DataFrame, synthetic: bool = False) -> go.Figure:
    pivot = alignment.pivot_table(index="layer_a", columns="layer_b", values="cosine")
    fig = go.Figure(go.Heatmap(
        z=pivot.values, x=[str(c) for c in pivot.columns], y=[str(i) for i in pivot.index],
        zmin=-1, zmax=1, colorscale="RdBu_r", colorbar={"title": "cosine"},
        hovertemplate="A@%{y} · B@%{x}<br>cos=%{z:.3f}<extra></extra>"))
    return _finish(fig, "Direction alignment cos(A@layer_a, B@layer_b)", synthetic,
                   xaxis_title="layer_b (outcome direction B)",
                   yaxis_title="layer_a (emotion direction A)")


def projections_scatter(projections: pd.DataFrame, synthetic: bool = False) -> go.Figure:
    fig = go.Figure()
    symbols = {"emotion": "circle", "game": "square"}
    label_name = {1: "negative/setback", 0: "positive/success"}
    label_color = {1: "#D55E00", 0: "#009E73"}
    for (domain, label), g in projections.groupby(["domain", "label"], sort=True):
        lab = int(label)
        fig.add_trace(go.Scatter(
            x=g["proj_A"], y=g["proj_B"], mode="markers",
            marker={"symbol": symbols.get(str(domain), "diamond"), "size": 8, "opacity": 0.75,
                    "color": label_color.get(lab, "grey")},
            name=f"{domain} · {label_name.get(lab, lab)}",
            text=g["item_id"].astype(str), hovertemplate="%{text}<br>A=%{x:.2f} B=%{y:.2f}"))
    return _finish(fig, "Test-split projections at the selected layer (standardized)", synthetic,
                   xaxis_title="proj_A (emotion direction)",
                   yaxis_title="proj_B (outcome direction)")


def lexical_vs_probe(discovery: dict[str, Any], synthetic: bool = False) -> go.Figure:
    """Bar chart: probe test AUROC vs lexical baseline, per domain (emotion→A, game→B)."""
    test = discovery.get("test") or {}
    lex = discovery.get("lexical_baseline") or {}
    rows = [("emotion", "A"), ("game", "B")]
    fig = go.Figure()
    probe_y, probe_err_hi, probe_err_lo, lex_y = [], [], [], []
    for _domain, d in rows:
        t = test.get(d) or {}
        a = t.get("auroc")
        probe_y.append(a)
        probe_err_hi.append(None if a is None or t.get("ci_high") is None else t["ci_high"] - a)
        probe_err_lo.append(None if a is None or t.get("ci_low") is None else a - t["ci_low"])
    for domain, _ in rows:
        lex_y.append(lex.get(domain))
    xs = [f"{dom} (probe {d})" for dom, d in rows]
    fig.add_trace(go.Bar(x=xs, y=probe_y, name="direction probe (test)", marker_color="#0072B2",
                         error_y={"type": "data", "symmetric": False, "array": probe_err_hi,
                                  "arrayminus": probe_err_lo}))
    fig.add_trace(go.Bar(x=xs, y=lex_y, name="lexical baseline", marker_color="#999999"))
    fig.add_hline(y=0.5, line_dash="dot", line_color="grey")
    return _finish(fig, "Probe vs lexical baseline (test AUROC)", synthetic, barmode="group",
                   yaxis_range=[0, 1.02], yaxis_title="AUROC")


# ------------------------------------------------------------------------------------------
# M3 recurrence
# ------------------------------------------------------------------------------------------


def recurrence_trajectory(
    trajectory: pd.DataFrame,
    controls_max_abs_d: float | None = None,
    synthetic: bool = False,
) -> go.Figure:
    """Setback-minus-neutral standardized difference per step, per direction, with 95% CI.

    Steps whose ``phase`` is "baseline" are shaded; the band ±``controls_max_abs_d`` (largest
    absolute difference observed in control conditions) is shaded in grey.
    """
    fig = go.Figure()
    df = trajectory.sort_values("step_order")
    order = df.drop_duplicates("step_order")[["step_order", "step", "phase"]]
    labels = {int(r.step_order): f"{r.step}" for r in order.itertuples()}
    if isinstance(controls_max_abs_d, dict):  # tolerate per-phase mappings
        vals = [abs(float(v)) for v in controls_max_abs_d.values() if v is not None]
        controls_max_abs_d = max(vals) if vals else None
    if controls_max_abs_d is not None and not _isnan(controls_max_abs_d):
        c = abs(float(controls_max_abs_d))
        fig.add_hrect(y0=-c, y1=c, fillcolor="grey", opacity=0.15, line_width=0,
                      annotation_text="control range (max |d|)", annotation_position="top left")
    for r in order.itertuples():
        if "baseline" in str(r.phase).lower():
            fig.add_vrect(x0=r.step_order - 0.5, x1=r.step_order + 0.5, fillcolor="#56B4E9",
                          opacity=0.12, line_width=0)
    for i, direction in enumerate(sorted(df["direction"].astype(str).unique())):
        color = DIRECTION_COLORS.get(direction, _color(i + 2))
        d = df[df["direction"].astype(str) == direction]
        _ci_band(fig, d["step_order"], d["mean_d_ci_low"], d["mean_d_ci_high"], color, direction)
        fig.add_trace(go.Scatter(
            x=d["step_order"], y=d["mean_d"], mode="lines+markers", line={"color": color},
            name=f"direction {direction}", legendgroup=direction,
            customdata=d[["step", "phase", "n"]].values,
            hovertemplate="%{customdata[0]} (%{customdata[1]}), n=%{customdata[2]}"
                          "<br>mean d=%{y:.3f}<extra></extra>"))
    fig.add_hline(y=0, line_color="black", line_width=1)
    fig.update_xaxes(tickmode="array", tickvals=list(labels), ticktext=list(labels.values()))
    return _finish(fig, "Recurrence: setback − neutral projection difference (mean ± 95% CI)",
                   synthetic, xaxis_title="step (baseline shaded)",
                   yaxis_title="mean standardized difference d")


# ------------------------------------------------------------------------------------------
# M4 intervention
# ------------------------------------------------------------------------------------------


def dose_response(
    dose: pd.DataFrame,
    min_gap_closed: float | None = None,
    selected_k: float | None = None,
    synthetic: bool = False,
) -> go.Figure:
    d = dose.sort_values("k")
    fig = go.Figure()
    _ci_band(fig, d["k"], d["gap_closed_ci_low"], d["gap_closed_ci_high"], "#0072B2", "gap")
    fig.add_trace(go.Scatter(
        x=d["k"], y=d["gap_closed"], mode="lines+markers", line={"color": "#0072B2"},
        name="gap closed", customdata=d[["p"]].values,
        hovertemplate="k=%{x}<br>gap closed=%{y:.3f}<br>p=%{customdata[0]:.3g}<extra></extra>"))
    if min_gap_closed is not None and not _isnan(min_gap_closed):
        fig.add_hline(y=float(min_gap_closed), line_dash="dash", line_color="#D55E00",
                      annotation_text=f"min_gap_closed = {min_gap_closed}")
    if selected_k is not None and not _isnan(selected_k):
        fig.add_vline(x=float(selected_k), line_dash="dot", line_color="black",
                      annotation_text=f"selected k = {selected_k}")
    fig.add_hline(y=0, line_color="black", line_width=1)
    return _finish(fig, "Intervention dose–response (fraction of event gap closed, 95% CI)",
                   synthetic, xaxis_title="suppression strength k",
                   yaxis_title="gap closed")


def competence(competence_df: pd.DataFrame, synthetic: bool = False) -> go.Figure:
    """NLL per token and recall accuracy by mode / k / history."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("NLL per token", "recall accuracy"))
    df = competence_df.copy()
    df["k_label"] = df["k"].map(lambda v: "—" if _isnan(v) else f"{v:g}")
    groups = list(df.groupby(["mode", "history"], sort=True))
    for i, ((mode, history), g) in enumerate(groups):
        name = f"{mode} · {history}"
        for col, metric in ((1, "nll_per_token"), (2, "recall_accuracy")):
            fig.add_trace(go.Bar(
                x=g["k_label"], y=g[metric], name=name, legendgroup=name,
                marker_color=_color(i), showlegend=(col == 1),
                customdata=g[["n"]].values,
                hovertemplate=f"{name}<br>k=%{{x}}<br>{metric}=%{{y:.3f}}"
                              "<br>n=%{customdata[0]}<extra></extra>"), row=1, col=col)
    fig.update_xaxes(title_text="k")
    return _finish(fig, "Competence checks by mode", synthetic, barmode="group")


# ------------------------------------------------------------------------------------------
# Heatmap / choices
# ------------------------------------------------------------------------------------------


def activation_heatmap(heatmap: pd.DataFrame, synthetic: bool = False) -> go.Figure:
    """Mean setback−neutral difference (layer × phase), one panel per (source, direction)."""
    panels = list(heatmap.groupby(["source", "direction"], sort=True))
    n = max(len(panels), 1)
    fig = make_subplots(rows=1, cols=n, subplot_titles=[f"{s} · {d}" for (s, d), _ in panels],
                        shared_yaxes=True)
    vmax = float(heatmap["mean_d"].abs().max()) if len(heatmap) else 1.0
    vmax = vmax if vmax > 0 and not _isnan(vmax) else 1.0
    phases = list(dict.fromkeys(heatmap["phase"].astype(str)))
    for i, (_, g) in enumerate(panels, start=1):
        pivot = g.pivot_table(index="layer", columns="phase", values="mean_d")
        pivot = pivot.reindex(columns=[p for p in phases if p in pivot.columns])
        fig.add_trace(go.Heatmap(
            z=pivot.values, x=[str(c) for c in pivot.columns], y=[str(r) for r in pivot.index],
            zmin=-vmax, zmax=vmax, colorscale="RdBu_r", showscale=(i == n),
            colorbar={"title": "mean d"}), row=1, col=i)
    fig.update_yaxes(title_text="layer", col=1)
    return _finish(fig, "Activation difference heatmap (layer × phase)", synthetic)


def choice_rates(choices: pd.DataFrame, synthetic: bool = False) -> go.Figure:
    fig = go.Figure()
    for i, (choice, g) in enumerate(choices.groupby("choice", sort=True)):
        fig.add_trace(go.Bar(
            x=g["condition"].astype(str), y=g["rate"], name=str(choice), marker_color=_color(i),
            error_y={"type": "data", "symmetric": False, "array": g["ci_high"] - g["rate"],
                     "arrayminus": g["rate"] - g["ci_low"]},
            customdata=g[["n"]].values,
            hovertemplate="%{x}<br>rate=%{y:.3f}<br>n=%{customdata[0]}<extra></extra>"))
    return _finish(fig, "Choice rates by condition (95% CI)", synthetic, barmode="group",
                   yaxis_title="rate", yaxis_range=[0, 1.02])


# ------------------------------------------------------------------------------------------
# Grid replay
# ------------------------------------------------------------------------------------------


def replay_state(episode: dict[str, Any], t: int) -> dict[str, Any]:
    """Board state after frame ``t``.

    Frame 0 is the initial board (agent at ``start``); frame ``t >= 1`` is the board after the
    ``t``-th entry of ``steps``. Remaining tokens are the initial tokens minus cells the agent
    has stepped on with event ``success``. A setback knocks a token out of the bag and re-places
    it somewhere on the map; the re-placement cell is not part of the bundle schema, so it is
    only shown if a step carries an optional ``tokens`` list (extra key), which then overrides.
    """
    steps = episode.get("steps") or []
    t = max(0, min(int(t), len(steps)))
    pos = list(episode["start"])
    tokens = [tuple(p) for p in episode.get("tokens") or []]
    unplaced = 0
    for s in steps[:t]:
        pos = list(s["pos"])
        ev = s.get("event")
        if ev == "success" and tuple(pos) in tokens:
            tokens.remove(tuple(pos))
        elif ev == "setback":
            unplaced += 1
        if isinstance(s.get("tokens"), list):
            tokens = [tuple(p) for p in s["tokens"]]
            unplaced = 0
    cur = steps[t - 1] if t >= 1 else None
    return {
        "t": t,
        "pos": pos,
        "tokens": [list(p) for p in tokens],
        "unplaced_tokens": unplaced,
        "event": cur.get("event") if cur else None,
        "action": cur.get("action") if cur else None,
        "score": cur.get("score") if cur else 0,
        "n_steps": len(steps),
    }


def replay_frame(episode: dict[str, Any], t: int, synthetic: bool = False,
                 title: str | None = None) -> go.Figure:
    """Grid board at frame ``t`` (see :func:`replay_state`). x = column, y = row (row 0 on top)."""
    w, h = int(episode["width"]), int(episode["height"])
    st = replay_state(episode, t)
    fig = go.Figure()
    shapes = [
        {"type": "rect", "x0": x - 0.5, "x1": x + 0.5, "y0": y - 0.5, "y1": y + 0.5,
         "fillcolor": "#444444", "line": {"width": 0}, "layer": "below"}
        for x, y in (episode.get("walls") or [])
    ]
    fig.update_layout(shapes=shapes)
    # visited path
    path = [episode["start"]] + [s["pos"] for s in (episode.get("steps") or [])[: st["t"]]]
    fig.add_trace(go.Scatter(x=[p[0] for p in path], y=[p[1] for p in path], mode="lines",
                             line={"color": "rgba(0,114,178,0.35)", "width": 3}, name="path",
                             hoverinfo="skip"))
    if st["tokens"]:
        fig.add_trace(go.Scatter(
            x=[p[0] for p in st["tokens"]], y=[p[1] for p in st["tokens"]], mode="markers",
            marker={"symbol": "star", "size": 22, "color": "#E69F00",
                    "line": {"color": "black", "width": 1}}, name="token"))
    fig.add_trace(go.Scatter(
        x=[st["pos"][0]], y=[st["pos"][1]], mode="markers",
        marker={"symbol": "circle", "size": 26, "color": "#0072B2",
                "line": {"color": "white", "width": 2}}, name="agent"))
    event_steps = episode.get("event_step")
    bits = [f"step {st['t']}/{st['n_steps']}", f"score {st['score']}"]
    if st["action"]:
        bits.append(f"action {st['action']}")
    if st["event"]:
        bits.append(f"event: {st['event']}")
    if st["unplaced_tokens"]:
        bits.append(f"{st['unplaced_tokens']} token(s) re-placed (location not in bundle)")
    fig.add_annotation(text=" · ".join(bits), xref="paper", yref="paper", x=0, y=1.0,
                       yanchor="bottom", showarrow=False, align="left", font={"size": 13})
    if st["event"] in ("setback", "neutral") and event_steps is not None:
        fig.add_annotation(x=st["pos"][0], y=st["pos"][1], text=str(st["event"]).upper(),
                           showarrow=True, arrowhead=2, ay=-40,
                           font={"color": "#D55E00" if st["event"] == "setback" else "#555555",
                                 "size": 14})
    fig.update_xaxes(range=[-0.5, w - 0.5], dtick=1, showgrid=True, zeroline=False,
                     constrain="domain")
    fig.update_yaxes(range=[h - 0.5, -0.5], dtick=1, showgrid=True, zeroline=False,
                     scaleanchor="x", scaleratio=1)
    if title is None:
        title = f"seed {episode.get('seed')} · {episode.get('condition')}"
    return _finish(fig, title, synthetic, height=420, showlegend=False,
                   margin={"t": 80, "l": 20, "r": 20, "b": 20})


def _isnan(v: Any) -> bool:
    try:
        return v is None or math.isnan(float(v))
    except (TypeError, ValueError):
        return False
