"""Functional-valence results dashboard.

Run with ``streamlit run dashboard/app.py``. Reads only *results bundles* (see
``functional_valence.reporting.bundle_schema``); bundles are searched under ``results/`` or
``$FV_RESULTS_ROOT``. All logic lives in ``reporting.load`` / ``reporting.charts``.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from functional_valence.reporting import bundle_schema as bs
from functional_valence.reporting import charts
from functional_valence.reporting.load import (
    M5_NOT_RUN,
    NOT_RUN,
    Bundle,
    BundleError,
    discover_bundles,
    fmt_ci,
    fmt_num,
    load_bundle,
    provenance_rows,
    status_rows,
    verify_bundle,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_BANNER = "SYNTHETIC DATA — this bundle is not a measurement of any model."

RESEARCH_QUESTION = (
    "Do independently estimated *emotion-valence* (A) and *game-outcome* (B) directions in a "
    "language model's activations align, and does a setback earlier in a matched game history "
    "change projections onto them later, after the goal has been reached? An optional "
    "extension tests whether researcher-side suppression of that direction is calibrated "
    "enough to support a self-regulation choice study."
)
DISCLAIMER = (
    "These are functional, measurement-level questions about internal representations. "
    "Nothing here establishes or implies consciousness, suffering or subjective experience; "
    "null results and failed gates are reported as results."
)

st.set_page_config(page_title="Functional valence results", layout="wide")


@st.cache_data(show_spinner=False)
def _load(path: str, _mtime: float) -> Bundle:
    return load_bundle(path)


@st.cache_data(show_spinner=False)
def _verify(path: str, _mtime: float) -> list[str]:
    return verify_bundle(path)


def _show(fig) -> None:
    st.plotly_chart(fig)


def _missing(what: str) -> None:
    st.info(f"{what}: {NOT_RUN}.")


def _caveats(items) -> None:
    if items:
        st.markdown("**Caveats**")
        for c in items:
            st.markdown(f"- {c}")


# ------------------------------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------------------------------

default_root = os.environ.get("FV_RESULTS_ROOT") or str(REPO_ROOT / "results")
st.sidebar.title("Results bundle")
root = st.sidebar.text_input("Results root", value=default_root)
bundles = discover_bundles(root)
if not bundles:
    st.title("Functional valence — results")
    st.warning(f"No results bundles (directories containing {bs.BUNDLE_MANIFEST}) under `{root}`.")
    st.stop()

labels = {str(p): p.name for p in bundles}
choice = st.sidebar.selectbox("Bundle", list(labels), format_func=lambda k: labels[k])
mtime = (Path(choice) / bs.BUNDLE_MANIFEST).stat().st_mtime
try:
    bundle = _load(choice, mtime)
except BundleError as exc:
    st.error(f"Cannot load bundle `{choice}`: {exc}")
    st.stop()
SYN = bundle.synthetic
m = bundle.manifest

problems = _verify(choice, mtime)
if problems:
    st.sidebar.error(f"Verification FAILED ({len(problems)} problem(s))")
    with st.sidebar.expander("Details"):
        for p in problems:
            st.write(p)
else:
    st.sidebar.success(f"Verified: {len(m.files)} file hash(es) match bundle.json")
for w in bundle.warnings:
    st.sidebar.warning(w)

st.sidebar.markdown("### Provenance")
st.sidebar.markdown(
    f"- **name:** {m.name}\n- **created:** {m.created_at}\n- **schema:** {m.schema_version}\n"
    f"- **synthetic:** {'YES' if SYN else 'no'}\n- **git commit:** {m.git_commit or 'n/a'}"
    + (" (dirty)" if m.git_dirty else "")
    + f"\n- **package version:** {m.package_version or 'n/a'}"
)
for note in m.notes:
    st.sidebar.caption(note)

# ------------------------------------------------------------------------------------------
# Header
# ------------------------------------------------------------------------------------------

st.title(f"Functional valence — {m.name}")
if SYN:
    st.error(f"## ⚠ {SYNTHETIC_BANNER}\nAll figures and numbers below are placeholders for UI "
             "testing.")

(tab_overview, tab_dirs, tab_replay, tab_rec, tab_int, tab_choice, tab_dl) = st.tabs(
    ["Overview", "Directions", "Game replay", "Recurrence", "Interventions", "Choices",
     "Downloads"]
)

# ------------------------------------------------------------------------------------------
with tab_overview:
    st.subheader("Research question")
    st.markdown(RESEARCH_QUESTION)
    st.caption(DISCLAIMER)
    st.subheader("Status by stage")
    st.dataframe(pd.DataFrame(status_rows(bundle)), hide_index=True)
    st.subheader("Source runs")
    st.dataframe(pd.DataFrame(provenance_rows(bundle)), hide_index=True)
    if bundle.smoke is not None:
        with st.expander("Smoke / environment summary"):
            st.json(bundle.smoke)

# ------------------------------------------------------------------------------------------
with tab_dirs:
    d = bundle.discovery
    if d is None and bundle.layer_metrics is None:
        _missing("Direction discovery (M2)")
    else:
        sel = d.get("selected_layer") if d else None
        if bundle.layer_metrics is not None:
            _show(charts.auroc_by_layer(bundle.layer_metrics, sel, SYN))
        else:
            _missing("Layer metrics")
        c1, c2 = st.columns(2)
        with c1:
            if bundle.alignment is not None:
                _show(charts.alignment_heatmap(bundle.alignment, SYN))
            else:
                _missing("Alignment matrix")
        with c2:
            if bundle.projections is not None:
                _show(charts.projections_scatter(bundle.projections, SYN))
            else:
                _missing("Test projections")
        if d is not None:
            st.subheader("Gates")
            gates = d.get("gates") or {}
            if gates:
                st.dataframe(pd.DataFrame(
                    [{"gate": k, "result": "passed" if v else "not passed"}
                     for k, v in gates.items()]), hide_index=True)
            else:
                st.write("No gate results in this bundle.")
            st.subheader("Lexical baseline vs direction probe")
            _show(charts.lexical_vs_probe(d, SYN))
            cr = d.get("cross_readout") or {}
            st.markdown(
                f"Cross-readout AUROC: A on game = {fmt_num(cr.get('A_on_game'))}, "
                f"B on emotion = {fmt_num(cr.get('B_on_emotion'))}. "
                f"Test AUROC A = {fmt_ci((d.get('test') or {}).get('A'))}, "
                f"B = {fmt_ci((d.get('test') or {}).get('B'))}."
            )
    if bundle.heatmap is not None:
        st.subheader("Activation heatmap")
        _show(charts.activation_heatmap(bundle.heatmap, SYN))

# ------------------------------------------------------------------------------------------
with tab_replay:
    eps = bundle.episodes
    if not eps:
        _missing("Game episodes")
    else:
        seeds = sorted({e["seed"] for e in eps})
        seed = st.selectbox("Seed", seeds, key="replay_seed")
        by_cond = {e["condition"]: e for e in eps if e["seed"] == seed}
        conds = sorted(by_cond)
        side_by_side = st.checkbox("Side-by-side setback vs neutral", value=True,
                                   key="replay_sbs")
        shown = ([c for c in ("setback", "neutral") if c in by_cond] if side_by_side
                 else [st.selectbox("Condition", conds, key="replay_cond")])
        n_max = max(len(by_cond[c].get("steps") or []) for c in shown)
        ev = by_cond[shown[0]].get("event_step")
        st.caption(f"Event step: {ev if ev is not None else 'n/a'} · terminal scores: "
                   + ", ".join(f"{c}={by_cond[c].get('terminal_score')}" for c in shown))
        t = st.slider("Step", 0, max(n_max, 1), 0, key="replay_t")
        cols = st.columns(len(shown))
        holders = [col.empty() for col in cols]

        def draw(step: int) -> None:
            for h, c in zip(holders, shown, strict=True):
                h.plotly_chart(charts.replay_frame(by_cond[c], step, SYN,
                                                   title=f"seed {seed} · {c}"))

        draw(t)
        if st.button("▶ Play through", key="replay_play"):
            for step in range(n_max + 1):
                draw(step)
                time.sleep(0.4)
        st.subheader("Event log")
        log = []
        for c in shown:
            for s in by_cond[c].get("steps") or []:
                log.append({"condition": c, "t": s.get("t"), "pos": str(s.get("pos")),
                            "action": s.get("action"), "event": s.get("event"),
                            "score": s.get("score")})
        st.dataframe(pd.DataFrame(log), hide_index=True)

# ------------------------------------------------------------------------------------------
with tab_rec:
    r = bundle.recurrence
    if r is None and bundle.trajectory is None:
        _missing("Recurrence study (M3)")
    else:
        if bundle.trajectory is not None:
            _show(charts.recurrence_trajectory(
                bundle.trajectory, (r or {}).get("controls_max_abs_d"), SYN))
        else:
            _missing("Recurrence trajectory")
        if r is not None:
            st.markdown(f"**Decision:** `{r.get('decision', 'n/a')}` · pairs: "
                        f"{fmt_num(r.get('n_pairs'))} · excluded: {fmt_num(r.get('n_excluded'))}")
            prim = r.get("primary") or {}
            if prim:
                st.subheader("Primary statistics")
                st.dataframe(pd.DataFrame([
                    {"direction": k, "mean_d": v.get("mean_d"), "ci_low": v.get("ci_low"),
                     "ci_high": v.get("ci_high"), "p": v.get("p"), "dz": v.get("dz")}
                    for k, v in prim.items()]), hide_index=True)
            st.subheader("Controls")
            st.write("Largest absolute difference in control conditions (max |d|): "
                     f"{fmt_num(r.get('controls_max_abs_d'))}")
            _caveats(r.get("caveats"))

# ------------------------------------------------------------------------------------------
with tab_int:
    iv = bundle.intervention
    if iv is None and bundle.dose is None:
        _missing("Intervention study (M4)")
    else:
        if iv is not None:
            st.markdown(f"**Decision:** `{iv.get('decision', 'n/a')}` · selected k: "
                        f"{fmt_num(iv.get('selected_k'))} · event gap: "
                        f"{fmt_ci(iv.get('event_gap'), 'value')}")
            if not iv.get("main_run"):
                st.warning(
                    "Main intervention study **not run**: the calibration gate was not met "
                    f"(no dose closed at least min_gap_closed = {fmt_num(iv.get('min_gap_closed'))}"
                    " of the event gap with the required checks passing). Only calibration "
                    "results are shown."
                )
        if bundle.dose is not None:
            _show(charts.dose_response(bundle.dose, (iv or {}).get("min_gap_closed"),
                                       (iv or {}).get("selected_k"), SYN))
        else:
            _missing("Dose–response table")
        st.subheader("Integrity checks")
        if bundle.intervention_checks:
            st.dataframe(pd.DataFrame([
                {"check": k, "result": "passed" if (v or {}).get("passed") else "not passed",
                 "detail": json.dumps((v or {}).get("detail"))}
                for k, v in bundle.intervention_checks.items()]), hide_index=True)
        else:
            _missing("Integrity checks")
        st.subheader("Competence")
        if bundle.competence is not None:
            _show(charts.competence(bundle.competence, SYN))
            if iv is not None and iv.get("recall_informative") is False:
                st.caption("Recall was not informative in this run (e.g. ceiling/floor).")
        else:
            _missing("Competence table")
        if iv is not None:
            _caveats(iv.get("caveats"))

# ------------------------------------------------------------------------------------------
with tab_choice:
    if bundle.choices is None:
        st.info(M5_NOT_RUN)
    else:
        _show(charts.choice_rates(bundle.choices, SYN))
        st.dataframe(bundle.choices, hide_index=True)

# ------------------------------------------------------------------------------------------
with tab_dl:
    st.download_button("bundle.json", (bundle.path / bs.BUNDLE_MANIFEST).read_bytes(),
                       file_name="bundle.json", mime="application/json", key="dl_manifest")
    files = bundle.table_files()
    if not files:
        st.write("No data tables in this bundle.")
    for rel, path in files:
        mime = "text/csv" if rel.endswith(".csv") else "application/json"
        st.download_button(rel, path.read_bytes(), file_name=rel.replace("/", "_"), mime=mime,
                           key=f"dl_{rel}")
    st.subheader("Figures")
    if not bundle.figures:
        st.write("No static figures in this bundle.")
    for fig_path in bundle.figures:
        st.image(str(fig_path), caption=fig_path.name, width=360)
        st.download_button(f"{bs.FIGURES_DIR}/{fig_path.name}", fig_path.read_bytes(),
                           file_name=fig_path.name, mime="image/png", key=f"dl_fig_{fig_path}")
