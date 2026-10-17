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

# Defaults are relative to the process working directory (the repo root).
DEFAULT_INCOMING_DIR = "incoming"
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
