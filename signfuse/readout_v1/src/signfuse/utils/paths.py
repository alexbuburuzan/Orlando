"""Repo-root path resolution, so config paths never depend on the current working directory."""

from __future__ import annotations

import os
from pathlib import Path

ROOT_ENV = "WORK_DIR_SIGNFUSE"


def repo_root() -> Path:
    """The signfuse checkout: ``$WORK_DIR_SIGNFUSE`` when set, else derived from this file."""
    env = os.environ.get(ROOT_ENV)
    return Path(env).expanduser() if env else Path(__file__).resolve().parents[3]


def resolve_path(path: str | Path) -> Path:
    """Expand ``~``/``$VAR`` and anchor a relative path under :func:`repo_root`."""
    expanded = Path(os.path.expandvars(str(path))).expanduser()
    return expanded if expanded.is_absolute() else repo_root() / expanded
