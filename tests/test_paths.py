"""Tests for safe incoming-directory path resolution. No I/O beyond tmp files."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config import DEFAULT_INCOMING_DIR
from app.services.paths import (
    ALLOWED_VIDEO_EXTENSIONS,
    MediaNotFoundError,
    PathSecurityError,
    UnsupportedMediaError,
    resolve_incoming_video,
)


@pytest.fixture()
def incoming(tmp_path: Path) -> Path:
    directory = tmp_path / "incoming"
    directory.mkdir()
    (directory / "clip.mp4").write_bytes(b"not really a video")
    return directory


def test_valid_relative_path_resolves(incoming: Path) -> None:
    resolved = resolve_incoming_video(incoming, "clip.mp4")
    assert resolved == (incoming / "clip.mp4").resolve()
    assert resolved.is_file()


def test_missing_file_raises(incoming: Path) -> None:
    with pytest.raises(MediaNotFoundError):
        resolve_incoming_video(incoming, "nope.mp4")


def test_absolute_path_rejected(incoming: Path) -> None:
    with pytest.raises(PathSecurityError):
        resolve_incoming_video(incoming, "/etc/passwd")


def test_parent_traversal_rejected(incoming: Path) -> None:
    with pytest.raises(PathSecurityError):
        resolve_incoming_video(incoming, "../secret.mp4")


def test_nested_traversal_rejected(incoming: Path) -> None:
    with pytest.raises(PathSecurityError):
        resolve_incoming_video(incoming, "sub/../../secret.mp4")


def test_symlink_escape_rejected(incoming: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"secret")
    link = incoming / "link.mp4"
    link.symlink_to(outside)

    with pytest.raises(PathSecurityError):
        resolve_incoming_video(incoming, "link.mp4")


def test_unsupported_extension_rejected(incoming: Path) -> None:
    (incoming / "notes.txt").write_text("hello")
    with pytest.raises(UnsupportedMediaError):
        resolve_incoming_video(incoming, "notes.txt")


def test_empty_path_rejected(incoming: Path) -> None:
    with pytest.raises(PathSecurityError):
        resolve_incoming_video(incoming, "   ")


def test_null_byte_rejected(incoming: Path) -> None:
    with pytest.raises(PathSecurityError):
        resolve_incoming_video(incoming, "clip\x00.mp4")


def test_missing_incoming_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(MediaNotFoundError):
        resolve_incoming_video(tmp_path / "does-not-exist", "clip.mp4")


def test_extension_allowlist_is_reasonable() -> None:
    assert ".mp4" in ALLOWED_VIDEO_EXTENSIONS
    assert ".txt" not in ALLOWED_VIDEO_EXTENSIONS


def test_traversal_rejected_against_project_default(monkeypatch) -> None:
    """Path validation is unchanged with the new project-root default."""
    monkeypatch.delenv("INCOMING_VIDEO_DIR", raising=False)
    with pytest.raises(PathSecurityError):
        resolve_incoming_video(DEFAULT_INCOMING_DIR, "../outside.mp4")
