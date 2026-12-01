"""Structured single-line JSON logging."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT_LOGGER = "functional_valence"
_STDERR_TAG = "_fv_stderr"
_FILE_TAG = "_fv_file"

# Attributes present on every LogRecord; anything else came from ``extra=``.
_RESERVED = set(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    """Format records as one JSON object per line: ts, level, logger, msg, plus extras."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key, value in vars(record).items():
            if key not in _RESERVED and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


def _has_tag(logger: logging.Logger, tag: str, value: Any = True) -> bool:
    return any(getattr(h, tag, None) == value for h in logger.handlers)


def configure_logging(level: str | int = "INFO", log_file: Path | None = None) -> logging.Logger:
    """Attach a JSON stderr handler (and optional JSONL file handler) to the package logger.

    Idempotent: repeated calls never add duplicate handlers.
    """
    root = logging.getLogger(ROOT_LOGGER)
    root.setLevel(level)
    root.propagate = False
    if not _has_tag(root, _STDERR_TAG):
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(JsonFormatter())
        setattr(h, _STDERR_TAG, True)
        root.addHandler(h)
    if log_file is not None:
        resolved = str(Path(log_file).resolve())
        if not _has_tag(root, _FILE_TAG, resolved):
            Path(resolved).parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(resolved, encoding="utf-8")
            fh.setFormatter(JsonFormatter())
            setattr(fh, _FILE_TAG, resolved)
            root.addHandler(fh)
    return root


def get_logger(name: str) -> logging.Logger:
    """Return a logger under the package namespace emitting JSON lines to stderr."""
    configure_logging(level=logging.getLogger(ROOT_LOGGER).level or logging.INFO)
    if name != ROOT_LOGGER and not name.startswith(ROOT_LOGGER + "."):
        name = f"{ROOT_LOGGER}.{name}"
    return logging.getLogger(name)
