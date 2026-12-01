"""Export a sanitized, publishable *results bundle* from run directories (Milestone 6).

The bundle layout is fixed by :mod:`functional_valence.reporting.bundle_schema`. Every section
is optional: a stage whose run is not given, or whose source data is missing, is omitted and
the omission is recorded in ``bundle.json`` ``notes``. Values are copied or derived from what
the runs stored, with the project's own code (direction loading, standardized projections,
recurrence statistics, grid environment); nothing is invented.

Sanitization: no activation arrays or weights are copied; absolute local paths, cache
directories, host and user names are stripped from every copied string, and a final scan
refuses to publish a bundle in which an absolute path survived. Text files are written as bytes
with LF line endings (the repo's ``.gitattributes`` normalizes to LF and CI re-verifies sha256s).

The bundle is built in a temporary sibling directory and swapped into place at the end, so a
failed export never leaves a half-written bundle at ``out_dir``.
"""

from __future__ import annotations

import contextlib
import getpass
import io
import json
import math
import os
import re
import shutil
import socket
import tempfile
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from functional_valence import __version__
from functional_valence.reporting import bundle_schema as S
from functional_valence.runstore.atomic import atomic_write_bytes, sha256_file

TEXT_SUFFIXES = (".json", ".jsonl", ".csv", ".md", ".txt")
SYNTHETIC_STAMP = "SYNTHETIC — not a measurement"
COORDS = "x = column, y = row (row 0 at the top); grid positions are stored as [x, y]"

# Keys whose values are local-machine details and are never copied.
_DROP_KEYS = frozenset(
    {"cache_dir", "run_dir", "runs_dir", "hostname", "host", "user", "username", "home"}
)
_WIN_ABS = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]+[^\s\"'<>|,;)\]]*")
_UNC = re.compile(r"\\\\[A-Za-z0-9._$-]+\\[^\s\"'<>|,;)\]]*")
_POSIX_ABS = re.compile(
    r"(?<![\w.~])/(?:home|Users|users|tmp|mnt|var|root|private|opt|media|srv|scratch|data|"
    r"workspace|nfs|Volumes)/[^\s\"'<>|,;)\]]*"
)
PATH_PATTERNS = (_WIN_ABS, _UNC, _POSIX_ABS)


class ExportError(RuntimeError):
    pass


# ============================================================================================
# sanitization
# ============================================================================================


def _private_names() -> list[str]:
    names: set[str] = set()
    with contextlib.suppress(Exception):
        names.add(getpass.getuser())
    with contextlib.suppress(Exception):
        names.add(socket.gethostname())
    for var in ("USERNAME", "USER", "COMPUTERNAME", "HOSTNAME", "LOGNAME"):
        if os.environ.get(var):
            names.add(os.environ[var])
    # Short names would redact ordinary words; real user / host names are longer.
    return sorted((n for n in names if n and len(n) >= 4), key=len, reverse=True)


_PRIVATE = _private_names()


def sanitize_text(s: str) -> str:
    """Strip absolute local paths and host / user names from a string."""
    for rx in PATH_PATTERNS:
        s = rx.sub("<local-path>", s)
    for name in _PRIVATE:
        s = re.sub(rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])", "<redacted>", s)
    return s


def sanitize(obj: Any) -> Any:
    """Recursively sanitize a JSON-like object (drops local-machine keys, cleans strings)."""
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items() if str(k).lower() not in _DROP_KEYS}
    if isinstance(obj, list | tuple):
        return [sanitize(v) for v in obj]
    if isinstance(obj, str):
        return sanitize_text(obj)
    return _plain(obj)


def _plain(x: Any) -> Any:
    """numpy scalars -> Python; non-finite floats -> None (JSON has no NaN)."""
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def find_unsanitized(text: str) -> list[str]:
    """Absolute paths / private names still present in ``text`` (should be empty)."""
    hits = [m.group(0) for rx in PATH_PATTERNS for m in rx.finditer(text)]
    hits += [
        n for n in _PRIVATE if re.search(rf"(?<![A-Za-z0-9]){re.escape(n)}(?![A-Za-z0-9])", text)
    ]
    return hits


# ============================================================================================
# writing
# ============================================================================================


class _Writer:
    """Writes bundle files (bytes, LF) under ``root`` and records their relative paths."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.files: list[str] = []

    def _path(self, rel: str) -> Path:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def bytes(self, rel: str, data: bytes) -> None:
        atomic_write_bytes(self._path(rel), data)
        if rel not in self.files:
            self.files.append(rel)

    def json(self, rel: str, obj: Any) -> None:
        text = json.dumps(sanitize(obj), sort_keys=True, indent=2, ensure_ascii=False,
                          allow_nan=False)  # fmt: skip
        self.bytes(rel, (text + "\n").encode("utf-8"))

    def jsonl(self, rel: str, rows: Iterable[Any]) -> None:
        lines = [
            json.dumps(sanitize(r), sort_keys=True, ensure_ascii=False, allow_nan=False)
            for r in rows
        ]
        self.bytes(rel, ("".join(line + "\n" for line in lines)).encode("utf-8"))

    def csv(self, rel: str, df: pd.DataFrame, required: Iterable[str]) -> None:
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ExportError(f"{rel}: missing required columns {missing}")
        df = df.copy()
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].map(lambda v: sanitize_text(v) if isinstance(v, str) else v)
        text = df.to_csv(index=False, lineterminator="\n")
        self.bytes(rel, text.encode("utf-8"))


# ============================================================================================
# run loading helpers
# ============================================================================================


def _resolve(run: str | Path, runs_root: str | Path) -> Path:
    p = Path(run)
    if (p / "manifest.json").is_file():
        return p
    q = Path(runs_root) / str(run)
    if (q / "manifest.json").is_file():
        return q
    raise FileNotFoundError(f"no run found at {p} or {q}")


def _load_json(path: Path) -> Any | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _f(x: Any) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _source_run(manifest: dict[str, Any], stage: str) -> S.SourceRun:
    cfg = manifest.get("config") or {}
    model = cfg.get("model") or {}
    meta = (manifest.get("provenance") or {}).get("model_metadata") or {}
    return S.SourceRun(
        run_id=manifest["run_id"],
        stage=stage,  # type: ignore[arg-type]
        synthetic=bool(manifest.get("synthetic", False)),
        config_hash=manifest.get("config_hash"),
        model_name=meta.get("model_name") or model.get("name"),
        model_revision=meta.get("revision") or model.get("revision"),
        status=str(manifest.get("status")) if manifest.get("status") is not None else None,
    )


def _checks(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        k: {"passed": bool(v.get("passed")), "detail": v.get("detail")}
        for k, v in (manifest.get("checks") or {}).items()
    }


# ============================================================================================
# smoke (M1)
# ============================================================================================


def _export_smoke(run_dir: Path, man: dict[str, Any], w: _Writer, notes: list[str]) -> None:
    met = man.get("metrics") or {}
    model = (man.get("config") or {}).get("model") or {}
    prov = man.get("provenance") or {}
    meta = prov.get("model_metadata") or {}
    timing_keys = (
        "load_ms", "forward_ms", "gen_ttft_ms", "gen_total_ms", "gen_tokens_per_sec",
        "gen_decode_tokens_per_sec", "gen_hook_ttft_ms", "gen_hook_total_ms",
        "gen_hook_tokens_per_sec", "gen_hook_decode_tokens_per_sec", "long_ctx_tokens",
        "long_ctx_forward_ms", "long_ctx_forward_tokens_per_sec", "long_ctx_gen_ttft_ms",
        "long_ctx_gen_total_ms", "long_ctx_gen_tokens_per_sec", "short_prompt_tokens",
    )  # fmt: skip
    summary = {
        "run_id": man["run_id"],
        "status": man.get("status"),
        "synthetic": bool(man.get("synthetic", False)),
        "model_name": meta.get("model_name") or model.get("name"),
        "model_revision": meta.get("revision") or model.get("revision"),
        "adapter": model.get("adapter"),
        "device": meta.get("device") or model.get("device"),
        "dtype": meta.get("dtype") or model.get("dtype"),
        "num_layers": meta.get("num_layers"),
        "hidden_size": meta.get("hidden_size"),
        "peak_allocated_mib": _f(met.get("peak_allocated_mib_overall")),
        "peak_reserved_mib": _f(met.get("peak_reserved_mib_overall")),
        "gpu_total_mib": _f(met.get("gpu_total_mib")),
        "tokens_per_sec": _f(met.get("gen_tokens_per_sec")),
        "tokens_per_sec_definition": "gen_tokens_per_sec: new tokens / total generate() wall "
        "time incl. prefill, short prompt, no hooks",
        "timings": {k: _f(met[k]) for k in timing_keys if k in met},
        "checks": {k: v["passed"] for k, v in _checks(man).items()},
        "check_details": {k: v["detail"] for k, v in _checks(man).items()},
        "software": {
            k: prov.get(k)
            for k in (
                "torch_version",
                "transformers_version",
                "python_version",
                "gpu_name",
                "torch_cuda_version",
            )  # fmt: skip
        },
        "created_at": man.get("created_at"),
    }
    if summary["peak_allocated_mib"] is None:
        notes.append("smoke: peak memory not recorded by the run (null in summary)")
    w.json(S.SMOKE_SUMMARY, summary)


# ============================================================================================
# discovery (M2)
# ============================================================================================


def _auroc_row(split: str, d: str, layer: int, res: dict[str, Any], key: str,
               gate: dict[str, Any] | None) -> dict[str, Any]:  # fmt: skip
    dm = res.get(key) or {}
    ev = dm.get("eval") or {}
    return {
        "split": split,
        "direction": d,
        "layer": int(layer),
        "auroc": _f(ev.get("auroc")),
        "auroc_ci_low": _f(ev.get("ci_low")),
        "auroc_ci_high": _f(ev.get("ci_high")),
        "eval_permutation_p": _f(dm.get("eval_permutation_p")),
        "random_null_quantile": _f(dm.get("random_null_quantile")),
        "n_negative": dm.get("n_negative_eval"),
        "n_positive": dm.get("n_positive_eval"),
        "gate_passed": None if gate is None else bool((gate.get(key) or {}).get("passed")),
        "cosine_ab": _f(res.get("cosine_ab")),
    }


def _direction_vectors(ddir: Path) -> dict[tuple[str, int], np.ndarray]:
    """Unit vectors of every saved discovery-fit direction, sha256-verified."""
    from functional_valence.probing.directions import vectors_sha256

    out: dict[tuple[str, int], np.ndarray] = {}
    for jpath in sorted(ddir.glob("*.json")):
        meta = json.loads(jpath.read_text(encoding="utf-8"))
        name = meta.get("name")
        if name not in ("A_emotion", "B_game"):
            continue
        npz = jpath.with_suffix(".npz")
        if not npz.is_file():
            continue
        with np.load(npz, allow_pickle=False) as z:
            raw = np.array(z["raw"], dtype=np.float64)
            unit = np.array(z["unit"], dtype=np.float64)
        if vectors_sha256(raw, unit) != meta.get("vectors_sha256"):
            raise ExportError(f"direction {jpath.stem}: vector sha256 does not match its JSON")
        out[("A" if name == "A_emotion" else "B", int(meta["layer"]))] = unit
    return out


def _test_projections(run_dir: Path, layer: int, boundary: str) -> pd.DataFrame:
    """Standardized test-split projections at ``layer`` (same code path as validate/freeze)."""
    from functional_valence.experiments.discovery import (
        _load_context,
        _load_saved_directions,
        load_split_acts,
    )
    from functional_valence.probing.directions import standardized_projection
    from functional_valence.probing.validation import (
        EMOTION_NEG,
        EMOTION_POS,
        GAME_NEG,
        GAME_POS,
    )

    store, _cfg, items = _load_context(run_dir)
    a_art, a_unit, b_art, b_unit = _load_saved_directions(store, layer, boundary)
    frames = []
    for source, neg, pos in (("emotion", EMOTION_NEG, EMOTION_POS), ("game", GAME_NEG, GAME_POS)):
        seq, X, layers = load_split_acts(store, items, source, "test")
        Xl = X[:, layers.index(layer), :].astype(np.float64)
        keep = np.array(
            [
                i.label in (neg, pos)
                and (source != "emotion" or i.factors.get("wording_variant", "full") == "full")
                for i in seq
            ]
        )
        sel = [i for i, k in zip(seq, keep, strict=True) if k]
        Xk = Xl[keep]
        frames.append(
            pd.DataFrame(
                {
                    "item_id": [i.item_id for i in sel],
                    "domain": source,
                    "label": [1 if i.label == neg else 0 for i in sel],
                    "proj_A": standardized_projection(
                        Xk, a_unit, a_art.baseline_mean, a_art.baseline_sd
                    ),
                    "proj_B": standardized_projection(
                        Xk, b_unit, b_art.baseline_mean, b_art.baseline_sd
                    ),
                    "outcome": [i.label for i in sel],
                    "group_id": [i.group_id for i in sel],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _export_discovery(run_dir: Path, man: dict[str, Any], w: _Writer, notes: list[str]) -> None:
    from functional_valence.probing.metrics import auroc

    vres = _load_json(run_dir / "validation_results.json")
    if vres is None:
        notes.append(f"discovery: {man['run_id']} has no validation_results.json; section omitted")
        return
    fm = _load_json(run_dir / "freeze_manifest.json")
    met = man.get("metrics") or {}
    gates_cfg = vres.get("gates") or {}
    reports = vres.get("gate_reports") or {}

    rows = [
        _auroc_row("validation", d, int(L), res, key, reports.get(str(L)))
        for L, res in vres.get("results", {}).items()
        for d, key in (("A", "direction_a"), ("B", "direction_b"))
    ]
    test_res = (fm or {}).get("test_result")
    if test_res:
        tg = fm.get("test_gate_report")
        rows += [
            _auroc_row("test", d, int(test_res["layer"]), test_res, key, tg)
            for d, key in (("A", "direction_a"), ("B", "direction_b"))
        ]
    lm = pd.DataFrame(rows).sort_values(["split", "direction", "layer"], kind="stable")
    w.csv(S.DISCOVERY_LAYER_METRICS, lm, S.DISCOVERY_LAYER_METRICS_COLUMNS)

    # A x B alignment across layers from the saved discovery-fit vectors.
    ddir = run_dir / "directions"
    vecs = _direction_vectors(ddir) if ddir.is_dir() else {}
    a_layers = sorted(L for d, L in vecs if d == "A")
    b_layers = sorted(L for d, L in vecs if d == "B")
    if a_layers and b_layers:
        al = pd.DataFrame(
            [
                {
                    "layer_a": la,
                    "layer_b": lb,
                    "cosine": float(
                        vecs[("A", la)]
                        @ vecs[("B", lb)]
                        / (np.linalg.norm(vecs[("A", la)]) * np.linalg.norm(vecs[("B", lb)]))
                    ),
                }
                for la in a_layers
                for lb in b_layers
            ]
        )
        w.csv(S.DISCOVERY_ALIGNMENT, al, S.DISCOVERY_ALIGNMENT_COLUMNS)
        for L, res in vres.get("results", {}).items():
            c = al[(al.layer_a == int(L)) & (al.layer_b == int(L))]["cosine"]
            if (
                len(c)
                and res.get("cosine_ab") is not None
                and abs(float(c.iloc[0]) - float(res["cosine_ab"])) > 1e-9
            ):
                raise ExportError(
                    f"discovery: alignment cosine at layer {L} disagrees with the run's "
                    f"cosine_ab ({float(c.iloc[0])} vs {res['cosine_ab']})"
                )
    else:
        notes.append("discovery: no saved direction vectors; alignment.csv omitted")

    selected = vres.get("selected_layer")
    if fm is not None:
        selected = fm.get("selected_layer")
    boundary = (fm or {}).get("boundary") or ((man.get("config") or {}).get("discovery") or {}).get(
        "boundary", "post"
    )
    proj_check: dict[str, Any] | None = None
    if selected is not None and test_res:
        try:
            proj = _test_projections(run_dir, int(selected), boundary)
        except Exception as exc:  # noqa: BLE001 - missing activations: omit, never invent
            notes.append(
                f"discovery: test projections not exported ({type(exc).__name__}: "
                f"{sanitize_text(str(exc))})"
            )
        else:
            w.csv(S.DISCOVERY_PROJECTIONS, proj, S.DISCOVERY_PROJECTIONS_COLUMNS)
            em, gm = proj[proj.domain == "emotion"], proj[proj.domain == "game"]
            proj_check = {
                "A_on_emotion_auroc": auroc(em.proj_A.to_numpy(), em.label.to_numpy() == 1),
                "B_on_game_auroc": auroc(gm.proj_B.to_numpy(), gm.label.to_numpy() == 1),
            }
            for key, ref in (
                ("A_on_emotion_auroc", test_res["direction_a"]["eval"]["auroc"]),
                ("B_on_game_auroc", test_res["direction_b"]["eval"]["auroc"]),
            ):
                if abs(proj_check[key] - float(ref)) > 1e-6:
                    raise ExportError(
                        f"discovery: AUROC recomputed from exported projections ({key} = "
                        f"{proj_check[key]}) disagrees with the freeze manifest ({ref})"
                    )
            proj_check["matches_freeze_manifest"] = True
    elif selected is None:
        notes.append("discovery: no layer selected; test projections omitted")
    else:
        notes.append("discovery: run not frozen (no freeze_manifest.json); test section omitted")

    def ci(dm: dict[str, Any] | None) -> dict[str, Any] | None:
        if not dm:
            return None
        ev = dm.get("eval") or {}
        return {"auroc": _f(ev.get("auroc")), "ci_low": _f(ev.get("ci_low")),
                "ci_high": _f(ev.get("ci_high"))}  # fmt: skip

    def auc(x: dict[str, Any] | None) -> float | None:
        return None if not x else _f(x.get("auroc"))

    vsel = (vres.get("results") or {}).get(str(selected)) if selected is not None else None
    vgate = reports.get(str(selected)) if selected is not None else None
    tgate = (fm or {}).get("test_gate_report")
    h1_src = test_res or vsel or {}
    h1_gate = (tgate or vgate or {}).get("h1_alignment") or {}
    lex = met.get("lexical_baseline_test") if test_res else met.get("lexical_baseline_validation")
    gates: dict[str, bool] = {}
    for split, g in (("validation", vgate), ("test", tgate)):
        if g:
            gates[f"{split}_A"] = bool(g["direction_a"]["passed"])
            gates[f"{split}_B"] = bool(g["direction_b"]["passed"])
            gates[f"{split}_H1"] = bool(g["h1_alignment"]["passed"])
            gates[f"{split}_directions_valid"] = bool(g.get("directions_valid"))
    summary = {
        "run_id": man["run_id"],
        "synthetic": bool(man.get("synthetic", False)),
        "protocol_version": met.get("protocol_version"),
        "selected_layer": None if selected is None else int(selected),
        "selection_failed": bool(
            (fm or {}).get("selection_failed", vres.get("selection_failed", selected is None))
        ),
        "selection_rule": vres.get("selection_rule"),
        "layers": vres.get("layers"),
        "confirmatory_eligible": bool((fm or {}).get("confirmatory_eligible", False)),
        "frozen": fm is not None,
        "h1": {
            "cosine": _f(h1_src.get("cosine_ab")),
            "passed": bool(h1_gate.get("passed")) if h1_gate else None,
            "threshold": _f(gates_cfg.get("min_cosine_h1")),
            "split": "test" if test_res else "validation",
            "checks": h1_gate.get("checks"),
        },
        "test": None
        if not test_res
        else {"A": ci(test_res.get("direction_a")), "B": ci(test_res.get("direction_b"))},
        "validation_selected": None
        if not vsel
        else {"A": ci(vsel.get("direction_a")), "B": ci(vsel.get("direction_b"))},
        "cross_readout": {
            "A_on_game": auc((test_res or vsel or {}).get("cross_a_on_game")),
            "B_on_emotion": auc((test_res or vsel or {}).get("cross_b_on_emotion")),
            "split": "test" if test_res else "validation",
        },
        "lexical_baseline": {
            "emotion": auc((lex or {}).get("emotion")),
            "game": auc((lex or {}).get("game")),
            "split": "test" if test_res else "validation",
            "detail": lex,
        },
        "feature_baseline_auroc": (test_res or vsel or {}).get("feature_baseline_auroc"),
        "gates": gates,
        "gate_thresholds": gates_cfg,
        "n_eval": vres.get("n_eval"),
        "test_projection_check": proj_check,
        "projection_definition": "(x @ unit - discovery_baseline_mean) / discovery_baseline_sd "
        "at the selected layer, last token, post boundary; label 1 = negative/setback, "
        "0 = positive/success (only the two discovery classes are exported)",
        "notes": (fm or {}).get("notes", []),
        "checks": {k: v["passed"] for k, v in _checks(man).items()},
    }
    if summary["test"] is None:
        notes.append("discovery: test split not evaluated; summary.test is null")
    w.json(S.DISCOVERY_SUMMARY, summary)


# ============================================================================================
# recurrence (M3)
# ============================================================================================


def _xy(p: Any) -> list[int] | None:
    if p is None:
        return None
    r, c = p
    return [int(c), int(r)]


def _norm(o: Any) -> Any:
    return json.loads(json.dumps(o, default=list))


def _replay_episode(
    grid_cfg: Any, seed: int, cond: str, event_step: int, stored: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Replay the stored actions in a fresh GridEnv; None if any step's metadata differs."""
    from functional_valence.environments.grid import GridEnv

    env = GridEnv(grid_cfg)
    obs = env.reset(seed, forced_events={event_step: cond})
    start, walls, tokens0 = obs.position, sorted(obs.obstacles), list(obs.tokens)
    steps = []
    for m in stored:
        res = env.step(m["action"])
        if _norm(res.metadata) != _norm(m):
            return None
        steps.append(
            {
                "t": int(m["step"]),
                "pos": _xy(m["position"]),
                "action": m["action"],
                "event": m["event_kind"],
                "score": int(m["score_after"]),
                "forced": m.get("forced"),
                "tokens": [_xy(t) for t in res.observation.tokens],
                "token_replaced_at": _xy(m.get("token_replaced_at")),
            }
        )
    if not env.done:
        return None
    return {"start": _xy(start), "walls": [_xy(p) for p in walls],
            "tokens": [_xy(t) for t in tokens0], "steps": steps}  # fmt: skip


def _episodes(run_dir: Path, man: dict[str, Any], notes: list[str]) -> list[dict[str, Any]]:
    pairs = _load_json(run_dir / "recurrence_pairs.json")
    if not pairs:
        notes.append("recurrence: recurrence_pairs.json missing; episodes.jsonl omitted")
        return []
    met = man.get("metrics") or {}
    grid_cfg = None
    try:
        from functional_valence.config import GameDatasetConfig, RecurrenceConfig
        from functional_valence.environments.recurrence import recurrence_grid_config

        game = GameDatasetConfig.model_validate(met["game_config_from_directions_run"])
        rec = RecurrenceConfig.model_validate((man.get("config") or {})["recurrence"])
        grid_cfg = recurrence_grid_config(game, rec)
    except Exception as exc:  # noqa: BLE001
        notes.append(
            f"recurrence: grid config not reconstructable ({type(exc).__name__}); episodes "
            "exported from stored steps only (no walls / initial tokens)"
        )
    out: list[dict[str, Any]] = []
    n_mismatch = 0
    for pair in pairs:
        for cond in ("setback", "neutral"):
            stored = pair["steps"][cond]
            rep = None
            if grid_cfg is not None:
                rep = _replay_episode(grid_cfg, int(pair["seed"]), cond, int(pair["event_step"]),
                                      stored)  # fmt: skip
                if rep is None:
                    n_mismatch += 1
            base = {
                "seed": int(pair["seed"]),
                "condition": cond,
                "width": None if grid_cfg is None else grid_cfg.width,
                "height": None if grid_cfg is None else grid_cfg.height,
                "event_step": int(pair["event_step"]),
                "event_offset": pair.get("event_offset"),
                "terminal_score": int(pair["terminal_score"]),
                "status": (pair.get("status") or {}).get(cond),
                "coords": COORDS,
            }
            if rep is not None:
                out.append({**base, **rep, "reconstructed": True})
            else:
                out.append(
                    {
                        **base,
                        "walls": None,
                        "tokens": None,
                        "start": None,
                        "steps": [
                            {
                                "t": int(m["step"]),
                                "pos": _xy(m["position"]),
                                "action": m["action"],
                                "event": m["event_kind"],
                                "score": int(m["score_after"]),
                                "forced": m.get("forced"),
                                "token_replaced_at": _xy(m.get("token_replaced_at")),
                            }
                            for m in stored
                        ],  # fmt: skip
                        "reconstructed": False,
                    }
                )
    if n_mismatch:
        notes.append(
            f"recurrence: {n_mismatch} episode(s) could not be reproduced from the seed; exported "
            "from stored steps only (walls / tokens / start null)"
        )
    return out


def _secondary_a(run_dir: Path, man: dict[str, Any], res: dict[str, Any]) -> dict[str, Any] | None:
    """Direction A with the pre-specified primary statistic (exploratory secondary readout).

    Also re-derives B and requires it to match the stored primary result exactly, so the
    A numbers come from the same code path and inputs as the reported primary.
    """
    from functional_valence.config import RecurrenceAnalysisPlan
    from functional_valence.evaluation.recurrence_stats import primary_endpoint

    ppath = run_dir / "artifacts" / "recurrence-projections.parquet"
    if not ppath.is_file():
        return None
    if res.get("projections_sha256") and sha256_file(ppath) != res["projections_sha256"]:
        raise ExportError("recurrence: projections parquet sha256 differs from the results")
    proj = pd.read_parquet(ppath)
    plan = RecurrenceAnalysisPlan.model_validate(res["plan"])
    seed = int((res.get("primary") or {}).get("seed", 0))
    phases = res.get("control_phases") or ["baseline", "reset"]
    b = primary_endpoint(proj, plan, seed, phases)
    if (
        abs(b.estimate - float(res["primary"]["estimate"])) > 1e-12
        or abs(b.ci_low - float(res["primary"]["ci_low"])) > 1e-12
    ):
        raise ExportError("recurrence: re-derived primary B does not match the stored result")
    a = primary_endpoint(proj, plan.model_copy(update={"primary_direction": "A"}), seed, phases)
    return {
        "mean_d": a.estimate, "ci_low": a.ci_low, "ci_high": a.ci_high, "p": a.p_value,
        "dz": a.dz, "sd": a.sd, "n_seeds": a.n_seeds, "role": "secondary_exploratory",
        "source": "computed at export with the pre-specified primary statistic on the run's "
        "projections parquet (not a pre-specified test; not in the run report table)",
    }  # fmt: skip


def _export_recurrence(run_dir: Path, man: dict[str, Any], w: _Writer, notes: list[str]) -> None:
    res = _load_json(run_dir / "recurrence_results.json")
    if res is None:
        notes.append(f"recurrence: {man['run_id']} has no recurrence_results.json; section omitted")
        return
    p = res.get("primary") or {}
    meta = res.get("meta") or {}
    excl = meta.get("exclusions") or {}
    itt = (man.get("metrics") or {}).get("intention_to_treat") or {}
    primary_dir = p.get("direction", "B")
    primary = {
        primary_dir: {
            "mean_d": _f(p.get("estimate")),
            "ci_low": _f(p.get("ci_low")),
            "ci_high": _f(p.get("ci_high")),
            "p": _f(p.get("p_value")),
            "dz": _f(p.get("dz")),
            "sd": _f(p.get("sd")),
            "n_seeds": p.get("n_seeds"),
            "role": "primary",
            "decision": p.get("decision"),
        }  # fmt: skip
    }
    if primary_dir == "B":
        try:
            a = _secondary_a(run_dir, man, res)
        except ExportError:
            raise
        except Exception as exc:  # noqa: BLE001
            a = None
            notes.append(f"recurrence: secondary A statistic not computed ({type(exc).__name__})")
        if a is not None:
            primary["A"] = a
    controls = res.get("controls") or {}
    las = res.get("length_adjusted_sensitivity_exploratory") or {}
    lm = res.get("length_matched_exploratory") or {}
    caveats = [
        *res.get("exploratory_reasons", []),
        "History-text confound: setback and neutral histories differ in text (extra pickup and "
        "drop-out lines), so the continuation difference may reflect contextual re-reading of "
        "the log (contextual reconstruction), not a persisting internal state.",
        "Every capture re-reads the whole history; this shows recurrence of a readout, not "
        "continuous affect.",
        "Trajectory, secondary-direction (A) and length-adjusted / length-matched results are "
        "exploratory and uncorrected for multiplicity.",
        "Directions are frozen from Milestone 2 where H1 (A-B alignment) was not supported; A "
        "and B are separate readouts.",
    ]
    lm_res = lm.get("result") or {}
    summary = {
        "run_id": man["run_id"],
        "synthetic": bool(res.get("synthetic", man.get("synthetic", False))),
        "n_pairs": p.get("n_seeds") if p.get("n_seeds") is not None else itt.get("n_pairs"),
        "n_seeds_assigned": itt.get("n_seeds_assigned"),
        "n_excluded": itt.get("n_excluded", len([k for k in excl if k.startswith("excluded")])),
        "exclusions": itt.get("exclusions")
        or [
            {"seed": k.split()[-1], "reason": v}
            for k, v in excl.items()
            if k.startswith("excluded")
        ],
        "n_incomplete": p.get("n_incomplete"),
        "decision": p.get("decision"),
        "decision_text": p.get("decision_text"),
        "endpoint": p.get("endpoint"),
        "primary_direction": primary_dir,
        "primary": primary,
        "controls_max_abs_d": _max_abs(controls.get("max_abs_d")),
        "controls_max_abs_d_by_phase": controls.get("max_abs_d"),
        "controls_passed": controls.get("passed"),
        "controls_tolerance": controls.get("tolerance"),
        "length_adjusted_sensitivity": {
            d: {
                k: las[d].get(k)
                for k in (
                    "b0",
                    "b0_ci",
                    "b1",
                    "b1_ci",
                    "n_seeds",
                    "role",
                    "unadjusted_mean_d",
                    "note",
                )
            }  # fmt: skip
            for d in ("A", "B")
            if isinstance(las.get(d), dict)
        }
        or None,
        "length_matched": None
        if not lm
        else {
            "criterion": lm.get("criterion"),
            "direction": lm.get("direction"),
            "n_seeds_matched": lm.get("n_seeds_matched"),
            "n_seeds_total": lm.get("n_seeds_total"),
            "mean_d": _f(lm_res.get("estimate")),
            "ci_low": _f(lm_res.get("ci_low")),
            "ci_high": _f(lm_res.get("ci_high")),
            "p": _f(lm_res.get("p_value")),
            "dlines_distribution": lm.get("dlines_distribution"),
            "analysis": "exploratory",
        },
        "model": meta.get("model"),
        "directions_run": meta.get("directions_run"),
        "protocol_version": meta.get("protocol_version"),
        "plan": res.get("plan"),
        "caveats": caveats,
        "checks": {k: v["passed"] for k, v in _checks(man).items()},
    }
    w.json(S.RECURRENCE_SUMMARY, summary)

    tpath = run_dir / "recurrence_trajectory.csv"
    if tpath.is_file():
        traj = pd.read_csv(tpath)
        w.csv(S.RECURRENCE_TRAJECTORY, traj, S.RECURRENCE_TRAJECTORY_COLUMNS)
    else:
        notes.append("recurrence: recurrence_trajectory.csv missing; trajectory.csv omitted")
    eps = _episodes(run_dir, man, notes)
    if eps:
        w.jsonl(S.RECURRENCE_EPISODES, eps)


# ============================================================================================
# intervention (M4)
# ============================================================================================


def _export_intervention(run_dir: Path, man: dict[str, Any], w: _Writer, notes: list[str]) -> None:
    res = _load_json(run_dir / "intervention_results.json")
    if res is None:
        notes.append(f"intervention: {man['run_id']} has no intervention_results.json; omitted")
        return
    dose = res.get("dose") or {}
    plan = res.get("plan") or {}
    decision = res.get("decision") or {}
    eq = res.get("equivalence")
    met = man.get("metrics") or {}
    main_run = res.get("primary") is not None or met.get("main_complete") is True
    recall_inf = None
    if isinstance(eq, dict) and isinstance(eq.get("recall"), dict):
        recall_inf = eq["recall"].get("informative")
    summary = {
        "run_id": man["run_id"],
        "synthetic": bool(res.get("synthetic", man.get("synthetic", False))),
        "decision": decision.get("category"),
        "decision_interpretation": decision.get("interpretation"),
        "decision_reasons": decision.get("reasons"),
        "causal_claim_permitted": decision.get("causal_claim_permitted"),
        "dose_status": dose.get("status"),
        "dose_status_text": dose.get("status_text"),
        "selected_k": _f(dose.get("selected_k")),
        "min_gap_closed": _f(dose.get("min_gap_closed", plan.get("min_gap_closed"))),
        "event_gap": {
            "value": _f(dose.get("gap_mean")),
            "ci_low": _f(dose.get("gap_ci_low")),
            "ci_high": _f(dose.get("gap_ci_high")),
            "n_seeds": dose.get("gap_n_seeds"),
            "definition": "no-op event-phase B readout gap, setback - neutral (calibration seeds)",
        },
        "main_run": bool(main_run),
        "reason": None
        if main_run
        else (
            f"Main study not run: calibration status '{dose.get('status')}'. "
            + (dose.get("status_text") or "")
        ).strip(),
        "recall_informative": recall_inf,
        "primary": res.get("primary"),
        "equivalence": eq,
        "plan": plan,
        "amendments": res.get("amendments"),
        "exclusions": (res.get("meta") or {}).get("exclusions"),
        "model": (res.get("meta") or {}).get("model"),
        "directions_run": (res.get("meta") or {}).get("directions_run"),
        "caveats": [
            *res.get("exploratory_reasons", []),
            *(
                []
                if main_run
                else [
                    "Main stage not run (pre-specified stop rule); manipulation "
                    "checks, primary endpoint and competence equivalence are "
                    "not available."
                ]
            ),  # fmt: skip
            "The intervention is a researcher-side edit of residual activations during "
            "teacher-forced reading of a fixed history; no claim about affect or experience.",
            "Per-layer intervention directions at layers 10-14 failed the validation confound "
            "gate; only the layer-18 readout directions were validation-selected.",
        ],
    }
    w.json(S.INTERVENTION_SUMMARY, summary)

    rows = dose.get("rows") or []
    if rows:
        dd = pd.DataFrame(
            [
                {
                    "k": _f(r.get("k")),
                    "gap_closed": _f(r.get("gap_closed")),
                    "gap_closed_ci_low": _f(r.get("gap_closed_ci_low")),
                    "gap_closed_ci_high": _f(r.get("gap_closed_ci_high")),
                    "p": _f(r.get("reduction_p")),
                    "mean_reduction": _f(r.get("mean_reduction")),
                    "reduction_ci_low": _f(r.get("reduction_ci_low")),
                    "reduction_ci_high": _f(r.get("reduction_ci_high")),
                    "n_seeds": r.get("n_seeds"),
                    "meets_full": r.get("meets_full"),
                    "meets_partial": r.get("meets_partial"),
                }
                for r in rows
            ]
        ).sort_values("k")
        w.csv(S.INTERVENTION_DOSE, dd, S.INTERVENTION_DOSE_COLUMNS)
    else:
        notes.append("intervention: no dose rows; dose.csv omitted")

    checks = _checks(man)
    art = run_dir / "artifacts"
    cpath = art / "calibration-checks.parquet"
    if cpath.is_file():
        ck = pd.read_parquet(cpath)
        for metric, tol_key in (("noop_rel_l2", "noop_rel_l2_tolerance"),
                                ("sham_b_ratio", "sham_b_change_tolerance")):  # fmt: skip
            sub = ck[ck["metric"] == metric]
            if len(sub) and plan.get(tol_key) is not None:
                mx = float(sub["value"].abs().max())
                checks[f"calibration_{metric}_max"] = {
                    "passed": bool(mx <= float(plan[tol_key])),
                    "detail": {
                        "max": mx,
                        "tolerance": plan[tol_key],
                        "n": int(len(sub)),
                        "note": "descriptive, calibration seeds; the pre-specified manipulation "
                        "checks apply to main seeds",
                    },  # fmt: skip
                }
    for name, val in (("main_manipulation_checks", res.get("checks")),):
        if isinstance(val, dict):
            for k, v in val.items():
                if isinstance(v, dict) and "passed" in v:
                    checks[f"main_{k}"] = {"passed": bool(v["passed"]), "detail": v}
        elif not main_run:
            checks[name] = {"passed": False, "detail": "not run (study stopped at calibration)"}
    w.json(S.INTERVENTION_CHECKS, checks)

    comp_path = art / "calibration-comp.parquet"
    frames = []
    for stage, path in (("calibration", comp_path), ("main", art / "main-comp.parquet")):
        if path.is_file():
            frames.append(pd.read_parquet(path).assign(stage=stage))
    if frames:
        comp = pd.concat(frames, ignore_index=True)
        g = comp.groupby(["stage", "mode", "k", "history"], sort=True)
        cdf = g.agg(
            nll_per_token=("nll_per_token", "mean"),
            recall_accuracy=("recall_correct", "mean"),
            n=("seed", "nunique"),
            recall_logit_diff=("recall_logit_diff", "mean"),
            n_rows=("seed", "size"),
        ).reset_index()
        w.csv(S.INTERVENTION_COMPETENCE, cdf, S.INTERVENTION_COMPETENCE_COLUMNS)
    else:
        notes.append("intervention: no competence parquet; competence.csv omitted")


# ============================================================================================
# figures
# ============================================================================================


def _render_figures(root: Path, w: _Writer, synthetic: bool, notes: list[str]) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001 - optional dependency
        notes.append("figures: matplotlib not installed; figures omitted")
        return []

    made: list[str] = []

    def save(fig: Any, name: str) -> None:
        if synthetic:
            fig.text(0.5, 0.5, SYNTHETIC_STAMP, ha="center", va="center", fontsize=22,
                     color="red", alpha=0.35, rotation=20, weight="bold",
                     transform=fig.transFigure)  # fmt: skip
            fig.suptitle(SYNTHETIC_STAMP, color="red", weight="bold")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", metadata={"Software": None})
        plt.close(fig)
        rel = f"{S.FIGURES_DIR}/{name}.png"
        w.bytes(rel, buf.getvalue())
        made.append(rel)

    def read(rel: str) -> pd.DataFrame | None:
        p = root / rel
        return pd.read_csv(p) if p.is_file() else None

    lm = read(S.DISCOVERY_LAYER_METRICS)
    if lm is not None:
        fig, ax = plt.subplots(figsize=(7, 4))
        for d, color in (("A", "tab:blue"), ("B", "tab:orange")):
            v = lm[(lm.split == "validation") & (lm.direction == d)].sort_values("layer")
            ax.plot(v.layer, v.auroc, "o-", color=color, label=f"{d} validation")
            ax.fill_between(v.layer, v.auroc_ci_low, v.auroc_ci_high, color=color, alpha=0.15)
            t = lm[(lm.split == "test") & (lm.direction == d)]
            if len(t):
                ax.errorbar(t.layer, t.auroc, yerr=[t.auroc - t.auroc_ci_low,
                            t.auroc_ci_high - t.auroc], fmt="s", color=color, ms=8,
                            mec="black", capsize=4, label=f"{d} test (selected layer)")  # fmt: skip
        ax.axhline(0.5, color="gray", ls=":", lw=1)
        ax.set_xlabel("layer")
        ax.set_ylabel("AUROC (95% CI)")
        ax.set_ylim(0.3, 1.02)
        ax.set_title("Direction AUROC by layer: A (emotion) and B (game outcome)")
        ax.legend(fontsize=8, loc="lower right")
        save(fig, "discovery_auroc_by_layer")

    al = read(S.DISCOVERY_ALIGNMENT)
    if al is not None:
        piv = al.pivot(index="layer_a", columns="layer_b", values="cosine")
        lim = max(0.05, float(np.nanmax(np.abs(piv.to_numpy()))))
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        im = ax.imshow(piv.to_numpy(), cmap="RdBu_r", vmin=-lim, vmax=lim, origin="lower")
        ax.set_xticks(range(len(piv.columns)), [str(c) for c in piv.columns], fontsize=7)
        ax.set_yticks(range(len(piv.index)), [str(i) for i in piv.index], fontsize=7)
        ax.set_xlabel("layer of B (game outcome)")
        ax.set_ylabel("layer of A (emotion)")
        ax.set_title("Cosine between discovery-fit A and B directions")
        fig.colorbar(im, ax=ax, label="cosine")
        save(fig, "direction_alignment")

    pj = read(S.DISCOVERY_PROJECTIONS)
    if pj is not None:
        fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True)
        for ax, dom in zip(axes, ("emotion", "game"), strict=True):
            sub = pj[pj.domain == dom]
            for lab, color, txt in ((1, "tab:red", "negative/setback"),
                                    (0, "tab:green", "positive/success")):  # fmt: skip
                s = sub[sub.label == lab]
                ax.scatter(s.proj_A, s.proj_B, s=10, alpha=0.5, color=color,
                           label=f"{txt} (n={len(s)})")  # fmt: skip
            ax.axhline(0, color="gray", lw=0.6)
            ax.axvline(0, color="gray", lw=0.6)
            ax.set_title(f"{dom} test items")
            ax.set_xlabel("standardized projection on A")
            ax.legend(fontsize=7)
        axes[0].set_ylabel("standardized projection on B")
        fig.suptitle("Test-split projections at the selected layer")
        save(fig, "test_projections")

    tr = read(S.RECURRENCE_TRAJECTORY)
    if tr is not None:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for ax, d in zip(axes, ("A", "B"), strict=True):
            sub = tr[tr.direction == d].sort_values("step_order")
            x = np.arange(len(sub))
            ax.errorbar(x, sub.mean_d, yerr=[sub.mean_d - sub.mean_d_ci_low,
                        sub.mean_d_ci_high - sub.mean_d], fmt="o-", capsize=3)  # fmt: skip
            ax.axhline(0, color="gray", lw=0.8, ls=":")
            ax.set_xticks(x, sub.step.astype(str), rotation=30, fontsize=8)
            ax.set_title(f"direction {d}")
            ax.set_xlabel("capture step")
        axes[0].set_ylabel("mean d = z(setback) - z(neutral), 95% CI")
        fig.suptitle("Setback-minus-neutral readout difference by step (exploratory trajectory)")
        save(fig, "recurrence_trajectory")

    dz = read(S.INTERVENTION_DOSE)
    if dz is not None:
        sp = root / S.INTERVENTION_SUMMARY
        thr = json.loads(sp.read_text("utf-8")).get("min_gap_closed") if sp.is_file() else None
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.errorbar(dz.k, dz.gap_closed, yerr=[dz.gap_closed - dz.gap_closed_ci_low,
                    dz.gap_closed_ci_high - dz.gap_closed], fmt="o-", capsize=4,
                    label="gap closed (95% CI)")  # fmt: skip
        if thr is not None:
            ax.axhline(thr, color="tab:red", ls="--", label=f"pre-specified minimum ({thr:g})")
        ax.set_xscale("log", base=2)
        ax.set_xticks(dz.k, [f"{k:g}" for k in dz.k])
        ax.set_xlabel("dose k")
        ax.set_ylabel("fraction of event-phase B gap closed")
        ax.set_ylim(min(0.0, float(dz.gap_closed_ci_low.min())) - 0.02,
                    max(1.0, float(thr or 0)) + 0.05)  # fmt: skip
        ax.set_title("Intervention dose calibration: event-phase gap closed per dose")
        ax.legend(fontsize=8)
        save(fig, "intervention_dose")
    return made


# ============================================================================================
# entry point
# ============================================================================================


def _total_size(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def export_bundle(
    out_dir: str | Path,
    *,
    name: str,
    smoke_run: str | Path | None = None,
    discovery_run: str | Path | None = None,
    recurrence_run: str | Path | None = None,
    intervention_run: str | Path | None = None,
    runs_root: str | Path = "runs",
    figures: bool = True,
) -> S.BundleManifest:
    """Write a results bundle to ``out_dir`` (replacing a previous bundle there)."""
    from functional_valence.provenance import git_info

    out = Path(out_dir)
    if out.exists() and any(out.iterdir()) and not (out / S.BUNDLE_MANIFEST).is_file():
        raise ExportError(f"{out} exists, is not empty and is not a results bundle; refusing")
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".tmp-{out.name}-", dir=out.parent))
    try:
        w = _Writer(stage)
        notes: list[str] = []
        sources: list[S.SourceRun] = []
        exporters: dict[str, Callable[[Path, dict[str, Any], _Writer, list[str]], None]] = {
            "smoke": _export_smoke,
            "discovery": _export_discovery,
            "recurrence": _export_recurrence,
            "intervention": _export_intervention,
        }
        given = {
            "smoke": smoke_run,
            "discovery": discovery_run,
            "recurrence": recurrence_run,
            "intervention": intervention_run,
        }
        for st, run in given.items():
            if run is None:
                notes.append(f"{st}: no run given; section not exported")
                continue
            run_dir = _resolve(run, runs_root)
            man = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
            sources.append(_source_run(man, st))
            if str(man.get("status")) != "done":
                notes.append(f"{st}: source run status is {man.get('status')!r}, not 'done'")
            exporters[st](run_dir, man, w, notes)
        if not sources:
            raise ExportError("no source runs given")
        synthetic = any(s.synthetic for s in sources)
        if synthetic:
            notes.insert(
                0, "SYNTHETIC bundle: built from mock / tiny-model runs; not a measurement"
            )
        if figures:
            _render_figures(stage, w, synthetic, notes)
        notes.append("Heatmap (activations/heatmap.csv) omitted: no stage captured multiple layers "
                     "across episode phases (M2 is multi-layer but has no phases; M3/M4 read out "
                     "one layer).")  # fmt: skip
        # Final safety scan: no absolute path / private name may survive in any text file.
        for rel in w.files:
            if rel.endswith(TEXT_SUFFIXES):
                data = (stage / rel).read_bytes()
                if b"\r\n" in data:
                    raise ExportError(f"{rel}: CRLF line ending")
                hits = find_unsanitized(data.decode("utf-8"))
                if hits:
                    raise ExportError(f"{rel}: unsanitized local path / name: {hits[:3]}")
        git = git_info()
        manifest = S.BundleManifest(
            name=name,
            created_at=datetime.now(UTC).isoformat(),
            synthetic=synthetic,
            source_runs=sources,
            files={rel: sha256_file(stage / rel) for rel in sorted(w.files)},
            package_version=__version__,
            git_commit=git.get("commit"),
            git_dirty=git.get("dirty"),
            notes=notes,
        )
        w.json(S.BUNDLE_MANIFEST, manifest.model_dump(mode="json"))
        # Swap into place: old bundle (if any) -> backup, staging -> out, drop backup.
        backup = None
        if out.exists():
            backup = out.parent / f".old-{out.name}-{os.getpid()}"
            if backup.exists():
                shutil.rmtree(backup)
            os.replace(out, backup)
        os.replace(stage, out)
        if backup is not None:
            shutil.rmtree(backup, ignore_errors=True)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return manifest


def bundle_size_bytes(out_dir: str | Path) -> int:
    return _total_size(Path(out_dir))


def _max_abs(value):
    """Scalar max |d| from a number or a {phase: number} mapping (schema: scalar)."""
    if value is None:
        return None
    if isinstance(value, dict):
        vals = [abs(float(v)) for v in value.values() if v is not None]
        return max(vals) if vals else None
    return abs(float(value))
