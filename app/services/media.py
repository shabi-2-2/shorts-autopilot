"""Thin, testable wrappers around the local ffmpeg / ffprobe binaries.

Every external command is invoked with an argument *list* and
``shell=False``. No argument is ever built from a shell string, so user
supplied values (paths, filenames) cannot be interpreted as shell syntax.

The module never downloads or installs anything.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

ENV_FFMPEG = "FFMPEG_PATH"
ENV_FFPROBE = "FFPROBE_PATH"

DEFAULT_PROBE_TIMEOUT = 30.0
DEFAULT_FILTER_TIMEOUT = 20.0


class MediaToolError(RuntimeError):
    """Base class for ffmpeg/ffprobe problems."""


class FFmpegNotFoundError(MediaToolError):
    """The ffmpeg binary could not be located."""


class FFprobeNotFoundError(MediaToolError):
    """The ffprobe binary could not be located."""


class MediaProbeError(MediaToolError):
    """ffprobe could not read the media file."""


class AudioExtractionError(MediaToolError):
    """ffmpeg failed to extract audio."""


class MediaToolTimeoutError(MediaToolError):
    """An ffmpeg/ffprobe invocation exceeded its timeout."""


@dataclass(frozen=True)
class MediaInfo:
    """Basic facts about a media file, as reported by ffprobe."""

    path: Path
    duration: float
    width: int | None
    height: int | None
    has_video: bool
    has_audio: bool


def _resolve_tool(env_var: str, binary: str, error_cls: type[MediaToolError]) -> str:
    configured = os.environ.get(env_var, "").strip()
    if configured:
        candidate = Path(configured).expanduser()
        if not candidate.exists():
            raise error_cls(
                f"{env_var} points to a missing file: {configured}. "
                f"Fix the value or unset it to auto-detect {binary}."
            )
        return str(candidate)

    found = shutil.which(binary)
    if not found:
        raise error_cls(
            f"{binary} was not found on PATH. Install FFmpeg "
            f"(for example: brew install ffmpeg) or set {env_var}."
        )
    return found


def resolve_ffmpeg() -> str:
    """Locate the ffmpeg binary (env override, then PATH)."""
    return _resolve_tool(ENV_FFMPEG, "ffmpeg", FFmpegNotFoundError)


def resolve_ffprobe() -> str:
    """Locate the ffprobe binary (env override, then PATH)."""
    return _resolve_tool(ENV_FFPROBE, "ffprobe", FFprobeNotFoundError)


def run_ffmpeg(
    args: list[str],
    *,
    timeout: float = DEFAULT_PROBE_TIMEOUT,
    ffmpeg_path: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run ffmpeg with an argument list. Never uses a shell."""
    exe = ffmpeg_path or resolve_ffmpeg()
    try:
        return subprocess.run(
            [exe, *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:  # pragma: no cover - resolve() guards this
        raise FFmpegNotFoundError(f"Could not execute ffmpeg: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise MediaToolTimeoutError(
            f"ffmpeg exceeded the {timeout:g}s timeout."
        ) from exc


def run_ffmpeg_bytes(
    args: list[str],
    *,
    timeout: float = DEFAULT_PROBE_TIMEOUT,
    ffmpeg_path: str | None = None,
) -> subprocess.CompletedProcess[bytes]:
    """Run ffmpeg and capture raw stdout bytes (for piped image frames).

    Identical guarantees to :func:`run_ffmpeg` (argument list, ``shell=False``),
    but the output is binary instead of text.
    """
    exe = ffmpeg_path or resolve_ffmpeg()
    try:
        return subprocess.run(
            [exe, *args],
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:  # pragma: no cover - resolve() guards this
        raise FFmpegNotFoundError(f"Could not execute ffmpeg: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise MediaToolTimeoutError(
            f"ffmpeg exceeded the {timeout:g}s timeout."
        ) from exc


def run_ffprobe(
    args: list[str],
    *,
    timeout: float = DEFAULT_PROBE_TIMEOUT,
    ffprobe_path: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run ffprobe with an argument list. Never uses a shell."""
    exe = ffprobe_path or resolve_ffprobe()
    try:
        return subprocess.run(
            [exe, *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:  # pragma: no cover - resolve() guards this
        raise FFprobeNotFoundError(f"Could not execute ffprobe: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise MediaToolTimeoutError(
            f"ffprobe exceeded the {timeout:g}s timeout."
        ) from exc


def probe_media(
    path: Path | str,
    *,
    timeout: float = DEFAULT_PROBE_TIMEOUT,
    ffprobe_path: str | None = None,
) -> MediaInfo:
    """Return duration and stream information for ``path``.

    Raises:
        MediaProbeError: ffprobe failed or produced unparseable output.
        MediaToolTimeoutError: ffprobe timed out.
    """
    target = Path(path)
    proc = run_ffprobe(
        [
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(target),
        ],
        timeout=timeout,
        ffprobe_path=ffprobe_path,
    )
    if proc.returncode != 0:
        detail = _tail(proc.stderr)
        raise MediaProbeError(
            f"ffprobe could not read {target.name!r} (exit {proc.returncode}). "
            f"{detail}"
        )

    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise MediaProbeError(
            f"ffprobe returned unparseable JSON for {target.name!r}."
        ) from exc

    streams = data.get("streams", [])
    has_video = any(s.get("codec_type") == "video" for s in streams)
    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    width = height = None
    for stream in streams:
        if stream.get("codec_type") == "video":
            width = _as_int(stream.get("width"))
            height = _as_int(stream.get("height"))
            break

    duration = _extract_duration(data, streams)
    if duration is None or duration <= 0:
        raise MediaProbeError(
            f"Could not determine a positive duration for {target.name!r}."
        )

    return MediaInfo(
        path=target,
        duration=duration,
        width=width,
        height=height,
        has_video=has_video,
        has_audio=has_audio,
    )


def ffmpeg_has_filter(
    name: str,
    *,
    timeout: float = DEFAULT_FILTER_TIMEOUT,
    ffmpeg_path: str | None = None,
) -> bool:
    """Return True if this ffmpeg build exposes the named filter.

    Used to detect optional capabilities (for example the ``subtitles`` filter,
    which requires libass) without guessing.
    """
    try:
        proc = run_ffmpeg(
            ["-hide_banner", "-filters"], timeout=timeout, ffmpeg_path=ffmpeg_path
        )
    except MediaToolError:
        return False
    if proc.returncode != 0:
        return False
    # NOTE: braces must be doubled inside this f-string so the regex quantifier
    # survives; a single "{2,4}" would be parsed as an f-string tuple field.
    pattern = rf"(?m)^\s*[.TSC|]{{2,4}}\s+{re.escape(name)}\s"
    return bool(re.search(pattern, proc.stdout or ""))


def extract_audio(
    source: Path | str,
    destination: Path | str,
    *,
    sample_rate: int = 16000,
    timeout: float = 600.0,
    ffmpeg_path: str | None = None,
) -> Path:
    """Extract a mono PCM WAV track suitable for whisper.cpp.

    Returns the destination path on success and raises otherwise. The source
    file is never modified.
    """
    src = Path(source)
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)

    proc = run_ffmpeg(
        [
            "-hide_banner",
            "-nostdin",
            "-y",
            "-i",
            str(src),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            str(dest),
        ],
        timeout=timeout,
        ffmpeg_path=ffmpeg_path,
    )
    if proc.returncode != 0:
        raise AudioExtractionError(
            f"ffmpeg failed to extract audio from {src.name!r} "
            f"(exit {proc.returncode}). {_tail(proc.stderr)}"
        )
    if not dest.exists() or dest.stat().st_size == 0:
        raise AudioExtractionError(
            f"ffmpeg produced no audio for {src.name!r}."
        )
    return dest


def _extract_duration(data: dict, streams: list[dict]) -> float | None:
    """Prefer container duration, fall back to the longest stream duration."""
    fmt_duration = _as_float(data.get("format", {}).get("duration"))
    if fmt_duration is not None:
        return fmt_duration

    stream_durations = [
        d for d in (_as_float(s.get("duration")) for s in streams) if d is not None
    ]
    return max(stream_durations) if stream_durations else None


def _as_int(value: object) -> int | None:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _as_float(value: object) -> float | None:
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return result


def _tail(text: str | None, limit: int = 400) -> str:
    """Return the last few lines of tool output, for safe error messages."""
    if not text:
        return ""
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    tail = " | ".join(lines[-3:])
    return tail[-limit:]
