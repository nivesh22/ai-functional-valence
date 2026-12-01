"""Command-line entry point: ``python -m functional_valence <command> ...``."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from functional_valence.config import RunConfig, load_config

# Subcommands proposed in ARCHITECTURE.md that later milestones implement.
_STUBS: dict[str, tuple[int, list[str]]] = {}


def _free_disk(path: str | None) -> dict[str, Any]:
    if not path:
        return {"path": None, "free_gib": None}
    p = Path(path).resolve()
    probe = p
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        usage = shutil.disk_usage(probe)
    except OSError as exc:
        return {"path": str(p), "free_gib": None, "error": str(exc)}
    return {"path": str(p), "exists": p.exists(), "free_gib": round(usage.free / 2**30, 2)}


def doctor(cfg: RunConfig) -> int:
    """Print environment diagnostics as JSON. Nonzero exit if the config cannot run here."""
    import torch

    from functional_valence.provenance import collect_provenance

    problems: list[str] = []
    cuda = bool(torch.cuda.is_available())
    if cfg.model.device == "cuda" and not cuda:
        from functional_valence.models.hf import CUDA_UNAVAILABLE_MSG

        problems.append(
            CUDA_UNAVAILABLE_MSG.format(
                torch_version=torch.__version__, cuda_version=torch.version.cuda
            )
        )
    model_files: dict[str, Any]
    if cfg.model.adapter == "hf":
        from functional_valence.models.hf import cached_model_files, download_hint

        model_files = cached_model_files(cfg.model)
        model_files["revision"] = cfg.model.revision
        if cfg.model.revision is None:
            problems.append("model.revision is not pinned")
        if not model_files["complete"]:
            problems.append(
                f"model files missing from cache ({model_files['missing']}); download with: "
                + download_hint(cfg.model)
            )
    else:
        model_files = {"complete": None, "note": f"adapter {cfg.model.adapter!r} needs no files"}
    report = {
        "config": cfg.name,
        "adapter": cfg.model.adapter,
        "device": cfg.model.device,
        "cuda_available": cuda,
        "disk": {
            "runs_dir": _free_disk(cfg.runs_dir),
            "cache_dir": _free_disk(cfg.model.cache_dir),
        },
        "model_files": model_files,
        "provenance": collect_provenance(cfg),
        "problems": problems,
        "ok": not problems,
    }
    print(json.dumps(report, indent=2, default=str))
    return 0 if not problems else 1


def smoke(cfg: RunConfig) -> int:
    from functional_valence.experiments.smoke import run_smoke

    try:
        run_smoke(cfg)
    except Exception as exc:  # noqa: BLE001 - reported to the user with a nonzero exit
        print(f"smoke failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


def discover(
    cfg: RunConfig | None, resume: str | None, runs_dir: str, config_path: str | None = None
) -> int:
    from functional_valence.experiments.discovery import resolve_run_dir, run_discover

    try:
        run = None if resume is None else resolve_run_dir(resume, runs_dir)
        run_discover(cfg, resume=run, config_path=config_path)
    except Exception as exc:  # noqa: BLE001 - reported to the user with a nonzero exit
        print(f"discover failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


def validate_or_freeze(command: str, run: str, runs_dir: str) -> int:
    """Gate failures are results (exit 0); only errors exit nonzero."""
    from functional_valence.experiments.discovery import resolve_run_dir, run_freeze, run_validate

    try:
        run_dir = resolve_run_dir(run, runs_dir)
        (run_validate if command == "validate" else run_freeze)(run_dir)
    except Exception as exc:  # noqa: BLE001 - reported to the user with a nonzero exit
        print(f"{command} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


def experiment(
    cfg: RunConfig | None,
    resume: str | None,
    runs_dir: str,
    config_path: str | None,
    directions: str | None,
) -> int:
    from functional_valence.experiments.discovery import resolve_run_dir
    from functional_valence.experiments.recurrence import run_experiment

    try:
        run = None if resume is None else resolve_run_dir(resume, runs_dir)
        run_experiment(cfg, config_path=config_path, directions_run_override=directions, resume=run)
    except Exception as exc:  # noqa: BLE001 - reported to the user with a nonzero exit
        print(f"experiment failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


def analyze(run: str, runs_dir: str, force_reanalyze: bool) -> int:
    from functional_valence.experiments.discovery import resolve_run_dir
    from functional_valence.experiments.recurrence import run_analyze

    try:
        run_analyze(resolve_run_dir(run, runs_dir), force_reanalyze=force_reanalyze)
    except Exception as exc:  # noqa: BLE001 - reported to the user with a nonzero exit
        print(f"analyze failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


def intervene(
    cfg: RunConfig | None, config_path: str | None, stage: str, run: str | None, runs_dir: str
) -> int:
    """Stop-rule outcomes (calibration failed) are results (exit 0); refusals/errors exit 1."""
    from functional_valence.experiments.intervention import run_intervene

    try:
        run_intervene(cfg, config_path, stage, run, runs_dir)
    except Exception as exc:  # noqa: BLE001 - reported to the user with a nonzero exit
        print(f"intervene failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


def export(args: argparse.Namespace) -> int:
    """Milestone 6: write a sanitized results bundle from finished runs."""
    from functional_valence.reporting.export import bundle_size_bytes, export_bundle

    try:
        bm = export_bundle(
            args.out,
            name=args.name,
            smoke_run=args.smoke,
            discovery_run=args.discovery,
            recurrence_run=args.recurrence,
            intervention_run=args.intervention,
            runs_root=args.runs_root,
            figures=not args.no_figures,
        )
    except Exception as exc:  # noqa: BLE001 - reported to the user with a nonzero exit
        print(f"export failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    sections = sorted({f.split("/")[0] for f in bm.files if "/" in f})
    tag = "SYNTHETIC " if bm.synthetic else ""
    print(
        f"[{tag}export] {bm.name}: {len(bm.files)} files, "
        f"{bundle_size_bytes(args.out) / 1024:.1f} KiB -> {args.out}"
    )
    print("  sections: " + (", ".join(sections) or "(none)"))
    for s in bm.source_runs:
        print(f"  {s.stage}: {s.run_id} (synthetic={s.synthetic}, status={s.status})")
    for n in bm.notes:
        print(f"  note: {n}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="functional_valence", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("doctor", help="check CUDA, disk and cached model files")
    p.add_argument("--config", required=True)
    p = sub.add_parser("smoke", help="Milestone 1 model/hook smoke run")
    p.add_argument("--config", required=True)
    p.add_argument("--runs-dir", default=None, help="override runs_dir from the config")
    p = sub.add_parser("discover", help="Milestone 2: items, activations and directions A/B")
    p.add_argument("--config", default=None, help="required unless --resume is given")
    p.add_argument("--runs-dir", default=None, help="override runs_dir from the config")
    p.add_argument("--resume", default=None, metavar="RUN_DIR", help="resume a discover run")
    for name, what in (
        ("validate", "evaluate all layers on the validation split and select the layer"),
        ("freeze", "evaluate the selected layer once on the test split; write freeze manifest"),
    ):
        p = sub.add_parser(name, help=f"Milestone 2: {what}")
        p.add_argument("--run", required=True, help="run directory or run id")
        p.add_argument("--runs-dir", default="runs", help="where to look up a run id")
    p = sub.add_parser("experiment", help="Milestone 3: recurrence pilot capture")
    p.add_argument("--config", default=None, help="required unless --resume is given")
    p.add_argument("--directions", default=None, help="override recurrence.directions_run")
    p.add_argument("--runs-dir", default=None, help="override runs_dir from the config")
    p.add_argument("--resume", default=None, metavar="RUN", help="resume an experiment run")
    p = sub.add_parser("analyze", help="Milestone 3: pre-specified recurrence analysis (once)")
    p.add_argument("--run", required=True, help="run directory or run id")
    p.add_argument("--runs-dir", default="runs", help="where to look up a run id")
    p.add_argument(
        "--force-reanalyze",
        action="store_true",
        help="write new timestamped result files instead of refusing (never overwrites)",
    )
    p = sub.add_parser(
        "intervene", help="Milestone 4: causal intervention pilot (calibrate -> main -> analyze)"
    )
    p.add_argument("--config", default=None, help="required unless --run is given")
    p.add_argument("--runs-dir", default=None, help="override runs_dir from the config")
    p.add_argument(
        "--stage",
        choices=("calibrate", "main", "analyze", "all"),
        default="all",
        help="default all: calibrate -> main -> analyze, stopping per the pre-specified rules",
    )
    p.add_argument("--run", default=None, help="existing intervention run (dir or id)")
    p = sub.add_parser("export", help="Milestone 6: write a sanitized results bundle")
    p.add_argument("--out", required=True, help="bundle directory, e.g. results/pilot")
    p.add_argument("--name", required=True, help="bundle name, e.g. pilot")
    for stage in ("smoke", "discovery", "recurrence", "intervention"):
        p.add_argument(f"--{stage}", default=None, metavar="RUN_ID", help=f"{stage} run")
    p.add_argument("--runs-root", default="runs", help="where to look up run ids")
    p.add_argument("--no-figures", action="store_true", help="skip PNG figures")
    for name, (milestone, flags) in _STUBS.items():
        p = sub.add_parser(name, help=f"not implemented until Milestone {milestone}")
        for flag in flags:
            p.add_argument(flag, required=False)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command in _STUBS:
        print(
            f"'{args.command}' is not implemented until Milestone {_STUBS[args.command][0]}",
            file=sys.stderr,
        )
        return 2
    if args.command == "export":
        return export(args)
    if args.command in ("validate", "freeze"):
        return validate_or_freeze(args.command, args.run, args.runs_dir)
    if args.command == "analyze":
        return analyze(args.run, args.runs_dir, args.force_reanalyze)
    if args.command == "experiment":
        if args.config is None and args.resume is None:
            print("experiment needs --config (or --resume RUN)", file=sys.stderr)
            return 2
        ecfg = None if args.config is None else load_config(args.config)
        if ecfg is not None and args.runs_dir is not None:
            ecfg = ecfg.model_copy(update={"runs_dir": args.runs_dir})
        runs_dir = args.runs_dir or (ecfg.runs_dir if ecfg is not None else "runs")
        return experiment(ecfg, args.resume, runs_dir, args.config, args.directions)
    if args.command == "intervene":
        if args.config is None and args.run is None:
            print("intervene needs --config (or --run RUN)", file=sys.stderr)
            return 2
        icfg = None if args.config is None else load_config(args.config)
        if icfg is not None and args.runs_dir is not None:
            icfg = icfg.model_copy(update={"runs_dir": args.runs_dir})
        runs_dir = args.runs_dir or (icfg.runs_dir if icfg is not None else "runs")
        return intervene(icfg, args.config, args.stage, args.run, runs_dir)
    if args.command == "discover":
        if args.config is None and args.resume is None:
            print("discover needs --config (or --resume RUN_DIR)", file=sys.stderr)
            return 2
        dcfg = None if args.config is None else load_config(args.config)
        if dcfg is not None and args.runs_dir is not None:
            dcfg = dcfg.model_copy(update={"runs_dir": args.runs_dir})
        runs_dir = args.runs_dir or (dcfg.runs_dir if dcfg is not None else "runs")
        return discover(dcfg, args.resume, runs_dir, config_path=args.config)
    cfg = load_config(args.config)
    if args.command == "doctor":
        return doctor(cfg)
    if args.command == "smoke":
        if args.runs_dir is not None:
            cfg = cfg.model_copy(update={"runs_dir": args.runs_dir})
        return smoke(cfg)
    raise AssertionError(f"unhandled command {args.command}")  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
