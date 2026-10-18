"""Application paths and runtime configuration for Shorts Autopilot.

All values come from environment variables with safe local defaults. No
secrets are read here, and nothing is written to disk by this module.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Environment variable names.
ENV_INCOMING_DIR = "INCOMING_VIDEO_DIR"
ENV_DATA_DIR = "DATA_DIR"
ENV_JOBS_DB_PATH = "JOBS_DB_PATH"

# Project root is derived from this file's location (the package directory is
# ``<root>/app``), so path resolution never depends on the process working
# directory. ``uvicorn`` may legitimately be started from anywhere.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Source videos are expected in ``<project root>/data/incoming``. This default
# lives under ``data/`` (already git-ignored) and matches the project layout:
# ``data/incoming``, ``data/output``, ``data/processing``.
DEFAULT_INCOMING_DIR: Path = PROJECT_ROOT / "data" / "incoming"

# Kept relative for backwards compatibility: artifacts follow the caller's
# working directory unless DATA_DIR overrides it.
DEFAULT_DATA_DIR = "data"


@dataclass(frozen=True)
class AppPaths:
    """Resolved local directories used by the video pipeline."""

    incoming_dir: Path
    data_dir: Path

    @property
    def jobs_dir(self) -> Path:
        """Directory holding per-job intermediate artifacts."""
        return self.data_dir / "jobs"

    @property
    def db_path(self) -> Path:
        """Path to the SQLite database holding persistent job records."""
        override = os.environ.get(ENV_JOBS_DB_PATH, "").strip()
        if override:
            return Path(override).expanduser()
        return self.data_dir / "jobs.db"


def resolve_paths() -> AppPaths:
    """Resolve application paths from the environment.

    Paths are expanded (``~``) but not created. Callers create directories
    lazily when they actually need them.
    """
    incoming = Path(
        os.environ.get(ENV_INCOMING_DIR, "") or DEFAULT_INCOMING_DIR
    ).expanduser()
    data = Path(os.environ.get(ENV_DATA_DIR, "") or DEFAULT_DATA_DIR).expanduser()
    return AppPaths(incoming_dir=incoming, data_dir=data)
