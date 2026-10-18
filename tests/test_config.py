"""Tests for application path resolution.

Verifies that the default incoming directory is the project's
``data/incoming`` and that it resolves identically no matter which working
directory the server is started from. Filesystem access stays inside pytest's
temporary directory (except read-only checks against the real project root).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from app.config import (
    DEFAULT_INCOMING_DIR,
    ENV_DATA_DIR,
    ENV_INCOMING_DIR,
    ENV_JOBS_DB_PATH,
    PROJECT_ROOT,
    load_dotenv_if_present,
    resolve_paths,
)


def test_project_root_is_detected_from_file_location() -> None:
    """PROJECT_ROOT must be the repository root, derived from app/config.py."""
    assert PROJECT_ROOT.name != "app"
    assert (PROJECT_ROOT / "app" / "config.py").is_file()
    assert (PROJECT_ROOT / "app" / "services" / "paths.py").is_file()
    assert (PROJECT_ROOT / "requirements.txt").is_file()


def test_default_incoming_is_project_data_incoming(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With no override, the incoming dir is <project root>/data/incoming."""
    monkeypatch.delenv(ENV_INCOMING_DIR, raising=False)
    monkeypatch.chdir(tmp_path)  # simulate starting the server far away

    paths = resolve_paths()

    assert paths.incoming_dir == PROJECT_ROOT / "data" / "incoming"
    assert paths.incoming_dir == DEFAULT_INCOMING_DIR
    assert paths.incoming_dir.parent.parent == PROJECT_ROOT


def test_default_incoming_is_independent_of_working_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The same absolute default is produced from two different cwd values."""
    monkeypatch.delenv(ENV_INCOMING_DIR, raising=False)

    deep = tmp_path / "very" / "deeply" / "nested"
    deep.mkdir(parents=True)
    monkeypatch.chdir(deep)
    from_deep = resolve_paths().incoming_dir

    monkeypatch.chdir(tmp_path)
    from_tmp = resolve_paths().incoming_dir

    assert from_deep == from_tmp
    assert from_deep == PROJECT_ROOT / "data" / "incoming"
    assert from_deep.is_absolute()


def test_absolute_env_override_still_wins(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An existing INCOMING_VIDEO_DIR override is preserved (requirement 3)."""
    override = tmp_path / "custom" / "incoming"
    monkeypatch.setenv(ENV_INCOMING_DIR, str(override))
    monkeypatch.chdir(tmp_path)

    assert resolve_paths().incoming_dir == override


def test_override_wins_independently_of_cwd(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    override = tmp_path / "custom" / "incoming"
    monkeypatch.setenv(ENV_INCOMING_DIR, str(override))

    nested = tmp_path / "one" / "two"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)
    first = resolve_paths().incoming_dir

    monkeypatch.chdir(tmp_path)
    second = resolve_paths().incoming_dir

    assert first == second == override


def test_empty_env_value_falls_back_to_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An explicitly empty INCOMING_VIDEO_DIR is treated as unset."""
    monkeypatch.setenv(ENV_INCOMING_DIR, "")
    monkeypatch.chdir(tmp_path)

    assert resolve_paths().incoming_dir == DEFAULT_INCOMING_DIR


def test_data_dir_default_behavior_is_unchanged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """DATA_DIR keeps its existing relative default (not part of this change)."""
    monkeypatch.delenv(ENV_DATA_DIR, raising=False)
    monkeypatch.chdir(tmp_path)

    assert resolve_paths().data_dir == Path("data")


def test_jobs_dir_is_derived_from_data_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_DATA_DIR, raising=False)
    paths = resolve_paths()
    assert paths.jobs_dir == paths.data_dir / "jobs"


def test_db_path_is_derived_from_data_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_DATA_DIR, raising=False)
    monkeypatch.delenv(ENV_JOBS_DB_PATH, raising=False)
    paths = resolve_paths()
    assert paths.db_path == paths.data_dir / "jobs.db"


def test_db_path_env_override_wins(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    override = tmp_path / "custom" / "custom_jobs.db"
    monkeypatch.setenv(ENV_JOBS_DB_PATH, str(override))
    paths = resolve_paths()
    assert paths.db_path == override


def test_load_dotenv_if_present(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_root = tmp_path / "project"
    fake_root.mkdir()
    env_file = fake_root / ".env"
    env_file.write_text("TEST_CONFIG_FOO=bar_value\n")

    monkeypatch.setattr("app.config.PROJECT_ROOT", fake_root)
    monkeypatch.delenv("TEST_CONFIG_FOO", raising=False)

    load_dotenv_if_present()
    assert os.environ.get("TEST_CONFIG_FOO") == "bar_value"
    monkeypatch.delenv("TEST_CONFIG_FOO", raising=False)
