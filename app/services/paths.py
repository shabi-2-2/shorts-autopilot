"""Safe resolution of user-supplied media paths.

A request may only reference a file that lives *directly inside* the
configured incoming directory. This module rejects:

* absolute paths,
* parent-directory traversal (``..``),
* symlinks that resolve outside the incoming directory,
* unsupported file extensions,
* missing files.

Nothing here opens or reads the media content.
"""

from __future__ import annotations

from pathlib import Path

# Extensions we are willing to hand to FFmpeg for probing.
ALLOWED_VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}
)


class PathSecurityError(ValueError):
    """The requested path is not safely contained in the incoming directory."""


class UnsupportedMediaError(ValueError):
    """The requested file has an extension we do not process."""


class MediaNotFoundError(FileNotFoundError):
    """The requested file does not exist inside the incoming directory."""


def resolve_incoming_video(incoming_dir: Path | str, user_path: str) -> Path:
    """Resolve ``user_path`` to a real file inside ``incoming_dir``.

    Raises:
        PathSecurityError: absolute path, traversal, or symlink escape.
        UnsupportedMediaError: extension not in ALLOWED_VIDEO_EXTENSIONS.
        MediaNotFoundError: the file does not exist or is not a regular file.
    """
    if not isinstance(user_path, str) or not user_path.strip():
        raise PathSecurityError("A relative path inside the incoming directory is required.")
    if "\x00" in user_path:
        raise PathSecurityError("Path contains a null byte.")

    raw = Path(user_path)
    if raw.is_absolute():
        raise PathSecurityError(
            "Absolute paths are not allowed; provide a path relative to the "
            "incoming directory."
        )
    if any(part == ".." for part in raw.parts):
        raise PathSecurityError(
            "Path traversal ('..') is not allowed; the file must live inside "
            "the incoming directory."
        )

    base = Path(incoming_dir).expanduser()
    try:
        base_resolved = base.resolve()
    except OSError as exc:  # pragma: no cover - defensive
        raise PathSecurityError(f"Could not resolve incoming directory: {exc}") from exc

    if not base_resolved.is_dir():
        raise MediaNotFoundError(
            f"Incoming directory does not exist: {base_resolved}. Create it and "
            f"place the source video inside (or set INCOMING_VIDEO_DIR)."
        )

    candidate = base_resolved / raw
    try:
        target = candidate.resolve()
    except OSError as exc:  # pragma: no cover - defensive
        raise PathSecurityError(f"Could not resolve path: {exc}") from exc

    # ``resolve()`` follows symlinks, so an escape via a symlink is caught here
    # just like a '..' traversal would be.
    if not target.is_relative_to(base_resolved):
        raise PathSecurityError(
            "Resolved path escapes the incoming directory; only files inside "
            "it are allowed."
        )

    if not target.is_file():
        raise MediaNotFoundError(
            f"No such file in the incoming directory: {user_path!r}"
        )

    if target.suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_VIDEO_EXTENSIONS))
        raise UnsupportedMediaError(
            f"Unsupported file type {target.suffix!r}. Allowed: {allowed}."
        )

    return target
