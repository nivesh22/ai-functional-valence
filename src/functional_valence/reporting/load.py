"""Load results bundles for the dashboard (pure: no Streamlit).

Only file names, columns and keys declared in :mod:`bundle_schema` are relied upon. Every
section is optional: a missing file loads as ``None`` and the UI is expected to say "not run /
not available" rather than invent data.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from functional_valence.reporting import bundle_schema as bs


class BundleError(Exception):
    """Bundle cannot be read (missing/invalid manifest, unsupported schema, bad table)."""


class UnsupportedSchemaVersion(BundleError):
    """Bundle was written with an incompatible schema major version."""


_SUPPORTED_MAJOR = int(bs.BUNDLE_SCHEMA_VERSION.split(".")[0])

# (attribute name, relative path, required columns) for CSV tables
_CSV_TABLES: tuple[tuple[str, str, Sequence[str]], ...] = (
    ("layer_metrics", bs.DISCOVERY_LAYER_METRICS, bs.DISCOVERY_LAYER_METRICS_COLUMNS),
    ("alignment", bs.DISCOVERY_ALIGNMENT, bs.DISCOVERY_ALIGNMENT_COLUMNS),
    ("projections", bs.DISCOVERY_PROJECTIONS, bs.DISCOVERY_PROJECTIONS_COLUMNS),
    ("trajectory", bs.RECURRENCE_TRAJECTORY, bs.RECURRENCE_TRAJECTORY_COLUMNS),
    ("dose", bs.INTERVENTION_DOSE, bs.INTERVENTION_DOSE_COLUMNS),
    ("competence", bs.INTERVENTION_COMPETENCE, bs.INTERVENTION_COMPETENCE_COLUMNS),
    ("choices", bs.CHOICES, bs.CHOICES_COLUMNS),
    ("heatmap", bs.HEATMAP, bs.HEATMAP_COLUMNS),
)

# (attribute name, relative path) for JSON objects
_JSON_OBJECTS: tuple[tuple[str, str], ...] = (
    ("smoke", bs.SMOKE_SUMMARY),
    ("discovery", bs.DISCOVERY_SUMMARY),
    ("recurrence", bs.RECURRENCE_SUMMARY),
    ("intervention", bs.INTERVENTION_SUMMARY),
    ("intervention_checks", bs.INTERVENTION_CHECKS),
)


@dataclass
class Bundle:
    """A loaded bundle. Any section not present in the bundle is ``None``."""

    path: Path
    manifest: bs.BundleManifest
    smoke: dict[str, Any] | None = None
    discovery: dict[str, Any] | None = None
    layer_metrics: pd.DataFrame | None = None
    alignment: pd.DataFrame | None = None
    projections: pd.DataFrame | None = None
    recurrence: dict[str, Any] | None = None
    trajectory: pd.DataFrame | None = None
    episodes: list[dict[str, Any]] | None = None
    intervention: dict[str, Any] | None = None
    dose: pd.DataFrame | None = None
    intervention_checks: dict[str, Any] | None = None
    competence: pd.DataFrame | None = None
    choices: pd.DataFrame | None = None
    heatmap: pd.DataFrame | None = None
    figures: list[Path] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def synthetic(self) -> bool:
        return bool(self.manifest.synthetic)

    @property
    def name(self) -> str:
        return self.manifest.name

    def table_files(self) -> list[tuple[str, Path]]:
        """(relative path, absolute path) of every schema data file present in the bundle."""
        rels = [rel for _, rel, _ in _CSV_TABLES] + [rel for _, rel in _JSON_OBJECTS]
        rels.append(bs.RECURRENCE_EPISODES)
        return [(rel, self.path / rel) for rel in sorted(rels) if (self.path / rel).is_file()]


def discover_bundles(root: str | Path) -> list[Path]:
    """Directories under ``root`` (inclusive, recursive) that contain a ``bundle.json``."""
    root = Path(root)
    if not root.is_dir():
        return []
    found = {p.parent.resolve() for p in root.rglob(bs.BUNDLE_MANIFEST) if p.is_file()}
    return sorted(found, key=lambda p: str(p).lower())


def read_manifest(path: str | Path) -> bs.BundleManifest:
    path = Path(path)
    mf = path / bs.BUNDLE_MANIFEST
    if not mf.is_file():
        raise BundleError(f"{mf} not found: not a results bundle")
    try:
        raw = json.loads(mf.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BundleError(f"{mf} is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise BundleError(f"{mf} must contain a JSON object")
    version = str(raw.get("schema_version", bs.BUNDLE_SCHEMA_VERSION))
    try:
        major = int(version.split(".")[0])
    except ValueError as exc:
        raise UnsupportedSchemaVersion(f"unparseable schema_version {version!r}") from exc
    if major != _SUPPORTED_MAJOR:
        raise UnsupportedSchemaVersion(
            f"bundle schema_version {version!r} is not supported by this dashboard "
            f"(expects major version {_SUPPORTED_MAJOR}, i.e. {bs.BUNDLE_SCHEMA_VERSION})"
        )
    try:
        return bs.BundleManifest.model_validate(raw)
    except Exception as exc:  # pydantic ValidationError
        raise BundleError(f"{mf} does not match the bundle schema: {exc}") from exc


def _read_csv(path: Path, required: Sequence[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise BundleError(f"{path.name}: missing required columns {missing}")
    return df


def _read_json_object(path: Path) -> dict[str, Any]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise BundleError(f"{path.name}: expected a JSON object")
    return obj


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict):
            raise BundleError(f"{path.name}:{i}: expected a JSON object per line")
        out.append(obj)
    return out


def load_bundle(path: str | Path) -> Bundle:
    """Load a bundle. Missing sections are ``None``; malformed sections are ``None`` with a
    message in ``Bundle.warnings`` (so one bad table does not hide the rest).

    Raises :class:`BundleError` / :class:`UnsupportedSchemaVersion` for an unusable manifest.
    """
    path = Path(path)
    bundle = Bundle(path=path, manifest=read_manifest(path))

    for attr, rel, cols in _CSV_TABLES:
        f = path / rel
        if f.is_file():
            try:
                setattr(bundle, attr, _read_csv(f, cols))
            except Exception as exc:
                bundle.warnings.append(f"{rel}: could not load ({exc})")
    for attr, rel in _JSON_OBJECTS:
        f = path / rel
        if f.is_file():
            try:
                setattr(bundle, attr, _read_json_object(f))
            except Exception as exc:
                bundle.warnings.append(f"{rel}: could not load ({exc})")
    ep = path / bs.RECURRENCE_EPISODES
    if ep.is_file():
        try:
            bundle.episodes = _read_jsonl(ep)
        except Exception as exc:
            bundle.warnings.append(f"{bs.RECURRENCE_EPISODES}: could not load ({exc})")

    fig_dir = path / bs.FIGURES_DIR
    if fig_dir.is_dir():
        bundle.figures = sorted(fig_dir.glob("*.png"))
    return bundle


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_bundle(path: str | Path) -> list[str]:
    """Check every file listed in ``bundle.json`` exists and matches its sha256.

    Returns a list of human-readable problems (empty list = verified). Hashes are sha256 hex
    digests of the raw file bytes; paths are relative to the bundle root using ``/``.
    """
    path = Path(path)
    try:
        manifest = read_manifest(path)
    except BundleError as exc:
        return [str(exc)]
    problems: list[str] = []
    root = path.resolve()
    for rel, expected in sorted(manifest.files.items()):
        f = (path / rel).resolve()
        if root not in f.parents:
            problems.append(f"{rel}: path escapes the bundle directory")
            continue
        if not f.is_file():
            problems.append(f"{rel}: missing")
            continue
        actual = sha256_file(f)
        if actual.lower() != str(expected).lower():
            problems.append(
                f"{rel}: sha256 mismatch (expected {expected[:12]}…, got {actual[:12]}…)"
            )
    return problems


# --------------------------------------------------------------------------------------------
# Plain-language status summaries (pure; used by the dashboard Overview)
# --------------------------------------------------------------------------------------------

NOT_RUN = "Not run / not available in this bundle"
M5_NOT_RUN = "Self-regulation study (M5) not run — gated on intervention calibration"


def fmt_num(v: Any, digits: int = 3) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return "yes" if v else "no"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if f != f:  # NaN
        return "n/a"
    return f"{f:.{digits}g}" if abs(f) >= 1e-3 or f == 0 else f"{f:.2e}"


def fmt_ci(d: dict[str, Any] | None, key: str = "auroc") -> str:
    if not d or d.get(key) is None:
        return "n/a"
    return f"{fmt_num(d.get(key))} [{fmt_num(d.get('ci_low'))}, {fmt_num(d.get('ci_high'))}]"


def status_rows(bundle: Bundle) -> list[dict[str, str]]:
    """One row per stage / hypothesis: {stage, item, result}. Neutral wording; absent = not run."""
    rows: list[dict[str, str]] = []

    def add(stage: str, item: str, result: str) -> None:
        rows.append({"stage": stage, "item": item, "result": result})

    sm = bundle.smoke
    if sm is None:
        add("M1 smoke", "environment checks", NOT_RUN)
    else:
        checks = sm.get("checks") or {}
        failed = [k for k, v in checks.items() if not v]
        add("M1 smoke", "environment checks",
            f"{len(checks) - len(failed)}/{len(checks)} passed"
            + (f" (failed: {', '.join(failed)})" if failed else ""))

    d = bundle.discovery
    if d is None:
        add("M2 directions", "direction discovery", NOT_RUN)
    else:
        if d.get("selection_failed"):
            add("M2 directions", "layer selection", "selection failed (no layer met criteria)")
        else:
            add("M2 directions", "selected layer", fmt_num(d.get("selected_layer")))
        add("M2 directions", "confirmatory eligible", fmt_num(d.get("confirmatory_eligible")))
        h1 = d.get("h1") or {}
        if h1:
            verdict = {True: "passed", False: "not passed", None: "n/a"}.get(h1.get("passed"))
            add("M2 directions", "H1 alignment cos(A, B)",
                f"{fmt_num(h1.get('cosine'))} vs threshold {fmt_num(h1.get('threshold'))}: "
                f"{verdict}")
        test = d.get("test") or {}
        for k in ("A", "B"):
            if k in test:
                add("M2 directions", f"test AUROC {k} [95% CI]", fmt_ci(test.get(k)))
        gates = d.get("gates") or {}
        if gates:
            failed = [k for k, v in gates.items() if not v]
            add("M2 directions", "validation gates",
                f"{len(gates) - len(failed)}/{len(gates)} passed"
                + (f" (not passed: {', '.join(failed)})" if failed else ""))

    r = bundle.recurrence
    if r is None:
        add("M3 recurrence", "H2 post-goal recurrence", NOT_RUN)
    else:
        add("M3 recurrence", "decision", str(r.get("decision", "n/a")))
        add("M3 recurrence", "pairs (excluded)",
            f"{fmt_num(r.get('n_pairs'))} ({fmt_num(r.get('n_excluded'))})")
        for k, p in (r.get("primary") or {}).items():
            add("M3 recurrence", f"primary mean d, direction {k} [95% CI]",
                f"{fmt_ci(p, 'mean_d')}, p={fmt_num(p.get('p'))}")

    iv = bundle.intervention
    if iv is None:
        add("M4 intervention", "calibrated suppression", NOT_RUN)
    else:
        add("M4 intervention", "decision", str(iv.get("decision", "n/a")))
        add("M4 intervention", "selected k", fmt_num(iv.get("selected_k")))
        add("M4 intervention", "main study run",
            "yes" if iv.get("main_run") else "no (calibration gate not met)")

    if bundle.choices is None:
        add("M5 self-regulation", "H3 choice study", M5_NOT_RUN)
    else:
        add("M5 self-regulation", "H3 choice study",
            f"choice rates available ({len(bundle.choices)} rows)")
    return rows


def provenance_rows(bundle: Bundle) -> list[dict[str, Any]]:
    return [
        {
            "run_id": r.run_id,
            "stage": r.stage,
            "synthetic": r.synthetic,
            "model": r.model_name,
            "revision": r.model_revision,
            "config_hash": r.config_hash,
            "status": r.status,
        }
        for r in bundle.manifest.source_runs
    ]
