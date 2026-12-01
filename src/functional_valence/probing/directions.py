"""Mean-difference direction construction (R05) and versioned direction artifacts.

Sign convention: every direction is ``mean(h | negative) - mean(h | positive)`` (for the game
source: ``setback`` is the negative class, ``success`` the positive class). Higher projections
therefore point toward the negative / setback class.

Projections and standardized projections are *scores* along a direction. They are NOT
probabilities, calibrated likelihoods, or measurements of any subjective state.

Arrays are kept out of pydantic: :class:`DirectionArtifact` is a frozen metadata model and the
raw / unit vectors travel alongside it as float64 numpy arrays. The artifact records a sha256 of
the vectors; :func:`load_direction` recomputes it and rejects tampered files or artifacts whose
model / layer / boundary / hidden size do not match what the caller expects.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from functional_valence import SCHEMA_VERSION
from functional_valence.runstore.atomic import atomic_write_bytes, atomic_write_json
from functional_valence.runstore.schema import utc_now_iso

ZERO_NORM_TOL = 1e-8
SIGN_CONVENTION: Literal["negative_minus_positive"] = "negative_minus_positive"
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
# Fields that load_direction() requires in ``expect`` (more may be given).
REQUIRED_EXPECT_KEYS = ("model_name", "model_revision", "layer", "boundary", "hidden_size")


class DirectionError(RuntimeError):
    """Base class for direction construction / artifact errors."""


class ZeroNormDirectionError(DirectionError):
    """Mean difference has (near-)zero norm or a class is empty: no direction exists."""


class NonFiniteInputError(DirectionError, ValueError):
    """Input activations or vectors contain NaN / inf."""


class DegenerateBaselineError(DirectionError, ValueError):
    """Baseline SD is zero / non-finite, so standardized projections are undefined."""


class DirectionMismatchError(DirectionError):
    """A loaded artifact does not match the expected model / layer / boundary / size."""


class DirectionIntegrityError(DirectionError):
    """Artifact vectors do not match their recorded sha256 or are internally inconsistent."""


# --------------------------------------------------------------------------------------------
# Construction
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MeanDiff:
    """Result of :func:`fit_mean_difference` (float64)."""

    raw: np.ndarray  # mean(neg) - mean(pos), shape [d]
    norm: float
    unit: np.ndarray  # raw / norm, shape [d]
    n_negative: int
    n_positive: int


def _as_finite_2d(X: np.ndarray, name: str = "X") -> np.ndarray:
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"{name} must be 2-D [n, d], got shape {X.shape}")
    if not np.issubdtype(X.dtype, np.floating):
        raise TypeError(f"{name} must be a floating array, got {X.dtype}")
    X64 = X.astype(np.float64, copy=False)
    if not np.all(np.isfinite(X64)):
        raise NonFiniteInputError(f"{name} contains non-finite values")
    return X64


def _as_bool_mask(mask: np.ndarray, n: int, name: str = "is_negative") -> np.ndarray:
    mask = np.asarray(mask)
    if mask.dtype != np.bool_:
        raise TypeError(f"{name} must be a boolean array, got {mask.dtype}")
    if mask.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},), got {mask.shape}")
    return mask


def _as_finite_vector(v: np.ndarray, name: str) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    if v.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {v.shape}")
    if not np.all(np.isfinite(v)):
        raise NonFiniteInputError(f"{name} contains non-finite values")
    return v


def fit_mean_difference(X: np.ndarray, is_negative: np.ndarray) -> MeanDiff:
    """``mean(X[neg]) - mean(X[~neg])`` in float64.

    Raises :class:`ZeroNormDirectionError` if either class is empty or the norm is below
    ``1e-8``; :class:`NonFiniteInputError` on NaN / inf input.
    """
    X64 = _as_finite_2d(X)
    neg = _as_bool_mask(is_negative, X64.shape[0])
    n_neg = int(neg.sum())
    n_pos = int((~neg).sum())
    if n_neg == 0 or n_pos == 0:
        raise ZeroNormDirectionError(
            f"cannot fit a direction with an empty class (n_negative={n_neg}, n_positive={n_pos})"
        )
    raw = X64[neg].mean(axis=0) - X64[~neg].mean(axis=0)
    norm = float(np.linalg.norm(raw))
    if not np.isfinite(norm) or norm < ZERO_NORM_TOL:
        raise ZeroNormDirectionError(f"mean-difference norm {norm:.3e} < {ZERO_NORM_TOL:.0e}")
    unit = raw / norm
    raw.setflags(write=False)
    unit.setflags(write=False)
    return MeanDiff(raw=raw, norm=norm, unit=unit, n_negative=n_neg, n_positive=n_pos)


# --------------------------------------------------------------------------------------------
# Projections
# --------------------------------------------------------------------------------------------


def project(X: np.ndarray, unit: np.ndarray) -> np.ndarray:
    """Raw dot product ``X @ unit`` (float64). A score, not a probability."""
    X64 = _as_finite_2d(X)
    u = _as_finite_vector(unit, "unit")
    if X64.shape[1] != u.shape[0]:
        raise ValueError(f"dimension mismatch: X has d={X64.shape[1]}, unit has {u.shape[0]}")
    return X64 @ u


def baseline_stats(X_all_discovery: np.ndarray, unit: np.ndarray) -> tuple[float, float]:
    """Mean and SD (ddof=1) of raw projections over all discovery items of one source."""
    p = project(X_all_discovery, unit)
    if p.shape[0] < 2:
        raise DegenerateBaselineError("baseline needs at least 2 discovery items")
    mean = float(p.mean())
    sd = float(p.std(ddof=1))
    if not np.isfinite(sd) or sd <= 0.0:
        raise DegenerateBaselineError(f"baseline SD is {sd}; standardized projection undefined")
    return mean, sd


def standardized_projection(
    X: np.ndarray, artifact_unit: np.ndarray, baseline_mean: float, baseline_sd: float
) -> np.ndarray:
    """``(X @ unit - baseline_mean) / baseline_sd``.

    The baseline is the discovery-split distribution of raw projections for the direction's own
    source. Values are standardized *scores* (in discovery-SD units); they are NOT
    probabilities and carry no meaning outside the model / layer / boundary they came from.
    Raises :class:`DegenerateBaselineError` if ``baseline_sd`` is zero or non-finite.
    """
    if not np.isfinite(baseline_sd) or baseline_sd <= 0.0:
        raise DegenerateBaselineError(f"baseline_sd must be finite and > 0, got {baseline_sd}")
    if not np.isfinite(baseline_mean):
        raise DegenerateBaselineError(f"baseline_mean must be finite, got {baseline_mean}")
    return (project(X, artifact_unit) - baseline_mean) / baseline_sd


# --------------------------------------------------------------------------------------------
# Artifact
# --------------------------------------------------------------------------------------------


def vectors_sha256(raw: np.ndarray, unit: np.ndarray) -> str:
    """sha256 over the little-endian float64 bytes of ``raw`` then ``unit`` (with shapes)."""
    h = hashlib.sha256()
    for name, v in (("raw", raw), ("unit", unit)):
        a = np.ascontiguousarray(np.asarray(v, dtype="<f8"))
        h.update(f"{name}:{a.shape}".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def group_ids_hash(groups: Iterable[Any]) -> str:
    """Order-independent sha256 of the set of group ids (templates / game seeds)."""
    uniq = sorted({str(g) for g in groups})
    return hashlib.sha256("\n".join(uniq).encode("utf-8")).hexdigest()


class DirectionArtifact(BaseModel):
    """Frozen metadata for one direction. Vectors are stored separately (see module doc)."""

    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())

    schema_version: str = SCHEMA_VERSION
    direction_id: str
    name: str  # "A_emotion" | "B_game" | other
    sign_convention: Literal["negative_minus_positive"] = SIGN_CONVENTION
    norm: float = Field(gt=0)
    model_name: str
    model_revision: str | None
    tokenizer: str
    layer: int
    boundary: Literal["pre", "post"]
    token_selector: str
    hidden_size: int = Field(gt=0)
    n_negative: int = Field(gt=0)
    n_positive: int = Field(gt=0)
    discovery_items_hash: str
    discovery_group_ids_hash: str
    # Raw-projection baseline over ALL discovery items of this direction's source.
    baseline_mean: float
    baseline_sd: float = Field(gt=0)
    baseline_n: int = Field(ge=2)
    created_at: str = Field(default_factory=utc_now_iso)
    provenance: dict[str, Any] = Field(default_factory=dict)
    vectors_sha256: str

    @field_validator("direction_id")
    @classmethod
    def _safe_id(cls, v: str) -> str:
        if not _SAFE_ID.match(v) or ".." in v:
            raise ValueError(f"direction_id {v!r} is not filesystem-safe")
        return v


def build_direction_artifact(
    md: MeanDiff,
    X_all_discovery: np.ndarray,
    *,
    direction_id: str,
    name: str,
    model_name: str,
    model_revision: str | None,
    tokenizer: str,
    layer: int,
    boundary: Literal["pre", "post"],
    token_selector: str,
    discovery_items_hash: str,
    discovery_group_ids_hash: str,
    provenance: dict[str, Any] | None = None,
) -> DirectionArtifact:
    """Assemble an artifact from a fitted :class:`MeanDiff`.

    ``X_all_discovery`` must be ALL discovery items of the direction's source (including any
    neutral / windfall items present), used only for the projection baseline.
    """
    mean, sd = baseline_stats(X_all_discovery, md.unit)
    return DirectionArtifact(
        direction_id=direction_id,
        name=name,
        norm=md.norm,
        model_name=model_name,
        model_revision=model_revision,
        tokenizer=tokenizer,
        layer=layer,
        boundary=boundary,
        token_selector=token_selector,
        hidden_size=int(md.raw.shape[0]),
        n_negative=md.n_negative,
        n_positive=md.n_positive,
        discovery_items_hash=discovery_items_hash,
        discovery_group_ids_hash=discovery_group_ids_hash,
        baseline_mean=mean,
        baseline_sd=sd,
        baseline_n=int(np.asarray(X_all_discovery).shape[0]),
        provenance=provenance or {},
        vectors_sha256=vectors_sha256(md.raw, md.unit),
    )


def _check_vectors(artifact: DirectionArtifact, raw: np.ndarray, unit: np.ndarray) -> None:
    raw = _as_finite_vector(raw, "raw")
    unit = _as_finite_vector(unit, "unit")
    if raw.shape != (artifact.hidden_size,) or unit.shape != (artifact.hidden_size,):
        raise DirectionIntegrityError(
            f"vector shapes {raw.shape}/{unit.shape} != hidden_size {artifact.hidden_size}"
        )
    if vectors_sha256(raw, unit) != artifact.vectors_sha256:
        raise DirectionIntegrityError("vector sha256 does not match artifact.vectors_sha256")
    norm = float(np.linalg.norm(raw))
    if not np.isclose(norm, artifact.norm, rtol=1e-9, atol=0.0):
        raise DirectionIntegrityError(f"||raw||={norm} != artifact.norm={artifact.norm}")
    if not np.allclose(unit, raw / norm, rtol=1e-9, atol=1e-12):
        raise DirectionIntegrityError("unit != raw / ||raw||")


def direction_paths(directory: str | Path, direction_id: str) -> tuple[Path, Path]:
    """``(<dir>/<id>.npz, <dir>/<id>.json)``."""
    d = Path(directory)
    return d / f"{direction_id}.npz", d / f"{direction_id}.json"


def save_direction(
    artifact: DirectionArtifact,
    raw: np.ndarray,
    unit: np.ndarray,
    directory: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Write ``<direction_id>.npz`` (raw, unit) and ``<direction_id>.json`` atomically.

    Returns the JSON path. Directions are write-once: refuses to overwrite unless asked.
    The npz is written first, so a JSON file never points at a missing vector file.
    """
    _check_vectors(artifact, raw, unit)
    npz_path, json_path = direction_paths(directory, artifact.direction_id)
    if not overwrite and (npz_path.exists() or json_path.exists()):
        raise FileExistsError(f"direction {artifact.direction_id!r} already exists in {directory}")
    buf = io.BytesIO()
    np.savez(buf, raw=np.asarray(raw, dtype="<f8"), unit=np.asarray(unit, dtype="<f8"))
    atomic_write_bytes(npz_path, buf.getvalue())
    atomic_write_json(json_path, artifact.model_dump(mode="json"))
    return json_path


def load_direction(
    path: str | Path, expect: dict[str, Any]
) -> tuple[DirectionArtifact, np.ndarray, np.ndarray]:
    """Load ``(artifact, raw, unit)`` from ``<id>.json`` / ``<id>.npz`` (either path works).

    ``expect`` must contain at least ``model_name, model_revision, layer, boundary,
    hidden_size``; any artifact field may be added. A mismatch raises
    :class:`DirectionMismatchError`; a vector / sha256 problem raises
    :class:`DirectionIntegrityError`.
    """
    missing = [k for k in REQUIRED_EXPECT_KEYS if k not in expect]
    if missing:
        raise ValueError(f"expect is missing required keys: {missing}")
    unknown = [k for k in expect if k not in DirectionArtifact.model_fields]
    if unknown:
        raise ValueError(f"expect has unknown keys: {unknown}")

    p = Path(path)
    base = p.with_suffix("") if p.suffix in (".json", ".npz") else p
    json_path, npz_path = base.with_suffix(".json"), base.with_suffix(".npz")
    with json_path.open("r", encoding="utf-8") as f:
        artifact = DirectionArtifact.model_validate(json.load(f))

    mismatches = {
        k: (getattr(artifact, k), v) for k, v in expect.items() if getattr(artifact, k) != v
    }
    if mismatches:
        detail = ", ".join(
            f"{k}: artifact={a!r} expected={e!r}" for k, (a, e) in mismatches.items()
        )
        raise DirectionMismatchError(f"direction {artifact.direction_id!r} mismatch: {detail}")

    with np.load(npz_path, allow_pickle=False) as z:
        if set(z.files) != {"raw", "unit"}:
            raise DirectionIntegrityError(f"unexpected arrays in {npz_path}: {z.files}")
        raw = np.array(z["raw"], dtype=np.float64)
        unit = np.array(z["unit"], dtype=np.float64)
    _check_vectors(artifact, raw, unit)
    raw.setflags(write=False)
    unit.setflags(write=False)
    return artifact, raw, unit
