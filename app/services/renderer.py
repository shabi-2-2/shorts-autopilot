"""Vertical short-form rendering with FFmpeg.

Guarantees:

* Output is a vertical MP4 (default 1080x1920) produced by a deterministic
  crop or scale-and-pad strategy.
* The selected time range is extracted; audio is normalized to a widely
  compatible AAC stream (or dropped cleanly when the source has none).
* Captions can optionally be burned in with FFmpeg's ``subtitles`` filter.
  Burn-in requires an ffmpeg build with libass; the capability check inspects
  the same binary that performs the render, the subtitle file is validated
  before FFmpeg runs, and a clip is never produced silently without captions.
* Every FFmpeg call is an argument list with ``shell=False``. Subtitle paths and
  filter arguments are escaped, and no shell command is ever constructed from
  untrusted input.
* The FFmpeg exit status is checked and the produced file is re-probed before
  it is returned.
* Source files are never overwritten.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from app.services.media import (
    MediaInfo,
    MediaToolError,
    ffmpeg_has_filter,
    probe_media,
    run_ffmpeg,
)
from app.services.transcription import TranscriptSegment

DEFAULT_WIDTH = 1080
DEFAULT_HEIGHT = 1920
DEFAULT_FPS = 30
DEFAULT_CRF = 23
DEFAULT_PRESET = "veryfast"
DEFAULT_AUDIO_BITRATE = "128k"
DEFAULT_RENDER_TIMEOUT = 900.0

VALID_STRATEGIES = frozenset({"crop", "pad"})


class RenderError(RuntimeError):
    """Base class for rendering problems."""


class InvalidRenderRequestError(RenderError):
    """The requested render is malformed or unsafe."""


class CaptionBurnUnsupportedError(RenderError):
    """Caption burn-in was requested but this ffmpeg lacks the filter."""


class RenderOutputError(RenderError):
    """FFmpeg ran but the resulting file failed validation."""


@dataclass(frozen=True)
class RenderOptions:
    """How to turn a slice of the source into a vertical clip."""

    width: int = DEFAULT_WIDTH
    height: int = DEFAULT_HEIGHT
    strategy: str = "crop"
    fps: int = DEFAULT_FPS
    crf: int = DEFAULT_CRF
    preset: str = DEFAULT_PRESET
    audio_bitrate: str = DEFAULT_AUDIO_BITRATE
    burn_captions: bool = False
    timeout_seconds: float = DEFAULT_RENDER_TIMEOUT


@dataclass(frozen=True)
class CaptionCue:
    """A single subtitle cue, timed relative to the start of the clip."""

    start: float
    end: float
    text: str


@dataclass(frozen=True)
class RenderResult:
    """Details about a successfully rendered clip."""

    output_path: Path
    caption_path: Path | None
    width: int
    height: int
    duration: float
    captions_burned: bool


def build_video_filter(options: RenderOptions, subtitle_path: Path | None) -> str:
    """Build the FFmpeg ``-vf`` filter chain (a single argv element).

    The chain is deterministic for a given input size and strategy.
    """
    if options.strategy not in VALID_STRATEGIES:
        raise InvalidRenderRequestError(
            f"Unknown strategy {options.strategy!r}; expected one of "
            f"{sorted(VALID_STRATEGIES)}."
        )

    width, height = options.width, options.height
    if options.strategy == "crop":
        # Scale up to cover, then center-crop to the target aspect.
        chain = (
            f"scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height}"
        )
    else:  # pad
        # Scale down to fit, then pad the remaining space.
        chain = (
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
        )

    if options.fps and options.fps > 0:
        chain += f",fps={options.fps}"

    if subtitle_path is not None:
        escaped = escape_filter_path(str(subtitle_path))
        chain += f",subtitles=filename={escaped}"

    return chain


def escape_filter_path(path: str) -> str:
    """Escape a filesystem path for use inside an FFmpeg filter argument.

    Backslash is escaped first, then filtergraph metacharacters. The result is
    passed as a single argv element (never through a shell).
    """
    escaped = path.replace("\\", "\\\\")
    for char in (":", "'", ",", "[", "]", ";", "="):
        escaped = escaped.replace(char, "\\" + char)
    return escaped


def build_caption_cues(
    segments: Sequence[TranscriptSegment], start: float, end: float
) -> list[CaptionCue]:
    """Project transcript segments into clip-relative caption cues.

    Only segments overlapping the clip are kept; times are shifted so the
    first moment of the clip is 0.0.
    """
    cues: list[CaptionCue] = []
    for seg in segments:
        seg_start = max(seg.start, start)
        seg_end = min(seg.end, end)
        if seg_end <= seg_start:
            continue
        text = seg.text.strip()
        if not text:
            continue
        cues.append(
            CaptionCue(
                start=round(seg_start - start, 3),
                end=round(seg_end - start, 3),
                text=text,
            )
        )
    return cues


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds as an SRT timestamp ``HH:MM:SS,mmm``."""
    if seconds < 0:
        seconds = 0.0
    total_ms = int(round(seconds * 1000))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def write_srt(cues: Sequence[CaptionCue], destination: Path | str) -> Path:
    """Write cues to an SRT file and return its path."""
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)

    blocks: list[str] = []
    for index, cue in enumerate(cues, start=1):
        # Subtitle text is content, not a command; only newlines must be
        # collapsed so they cannot break the SRT structure.
        text = " ".join(cue.text.split())
        end = cue.end if cue.end > cue.start else cue.start + 0.5
        blocks.append(
            f"{index}\n"
            f"{format_srt_timestamp(cue.start)} --> {format_srt_timestamp(end)}\n"
            f"{text}\n"
        )
    dest.write_text("\n".join(blocks), encoding="utf-8")
    return dest


def validate_subtitle_file(path: Path | str) -> Path:
    """Return the resolved SRT path after checking it can yield captions.

    Called before FFmpeg runs so a missing, unreadable, or cue-less subtitle
    file fails with an actionable error instead of producing a clip that looks
    successful but has no visible captions.
    """
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise InvalidRenderRequestError(
            f"Caption burn-in requested but the subtitle file is missing: {resolved}"
        )
    try:
        content = resolved.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:  # pragma: no cover - defensive
        raise InvalidRenderRequestError(
            f"Caption subtitle file could not be read: {resolved} ({exc})"
        ) from exc
    if "-->" not in content:
        raise InvalidRenderRequestError(
            f"Caption subtitle file has no usable cues: {resolved}"
        )
    return resolved


def build_ffmpeg_args(
    *,
    source: Path,
    start: float,
    end: float,
    output_path: Path,
    options: RenderOptions,
    has_audio: bool,
    subtitle_path: Path | None,
) -> list[str]:
    """Assemble the FFmpeg argument list for one clip.

    Exposed for tests so the exact argv (including escaping) can be asserted.
    """
    duration = end - start
    if duration <= 0:
        raise InvalidRenderRequestError("end must be greater than start.")

    video_filter = build_video_filter(options, subtitle_path)

    args: list[str] = [
        "-hide_banner",
        "-nostdin",
        "-y",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(source),
        "-t",
        f"{duration:.3f}",
        "-vf",
        video_filter,
        "-c:v",
        "libx264",
        "-preset",
        options.preset,
        "-crf",
        str(options.crf),
        "-pix_fmt",
        "yuv420p",
    ]

    if has_audio:
        args += ["-c:a", "aac", "-b:a", options.audio_bitrate, "-ac", "2"]
    else:
        args += ["-an"]

    args += ["-movflags", "+faststart", str(output_path)]
    return args


def render_clip(
    source: Path | str,
    start: float,
    end: float,
    output_path: Path | str,
    *,
    options: RenderOptions | None = None,
    caption_cues: Sequence[CaptionCue] | None = None,
    source_info: MediaInfo | None = None,
    ffmpeg_path: str | None = None,
) -> RenderResult:
    """Render one vertical clip and validate the result.

    Raises:
        InvalidRenderRequestError: bad range, unknown strategy, or the output
            would overwrite the source.
        CaptionBurnUnsupportedError: burn-in requested without the filter.
        RenderError / RenderOutputError: FFmpeg failed or produced bad output.
    """
    opts = options or RenderOptions()
    src = Path(source)
    out = Path(output_path)

    if str(src.resolve()) == str(out.resolve()):
        raise InvalidRenderRequestError("Refusing to overwrite the source file.")
    if not src.is_file():
        raise InvalidRenderRequestError(f"Source file not found: {src}")
    if end <= start:
        raise InvalidRenderRequestError("end must be greater than start.")

    info = source_info or probe_media(src)
    if end > info.duration + 0.05:
        raise InvalidRenderRequestError(
            f"Requested end {end:.2f}s exceeds source duration "
            f"{info.duration:.2f}s."
        )

    use_subtitles = bool(opts.burn_captions and caption_cues)
    subtitle_path: Path | None = None
    caption_path: Path | None = None

    out.parent.mkdir(parents=True, exist_ok=True)

    if caption_cues:
        caption_path = write_srt(caption_cues, out.with_suffix(".srt"))

    if opts.burn_captions:
        if not caption_cues:
            raise InvalidRenderRequestError(
                "Caption burn-in requested but no caption cues were provided."
            )
        # Inspect the same binary that will do the render: a libass-enabled
        # ffmpeg passed via ``ffmpeg_path`` (or FFMPEG_PATH) must not be
        # rejected because the default ffmpeg on PATH lacks the filter.
        if not ffmpeg_has_filter("subtitles", ffmpeg_path=ffmpeg_path):
            raise CaptionBurnUnsupportedError(
                "This ffmpeg build has no 'subtitles' filter (libass missing), "
                "so captions cannot be burned in and no clip was produced. "
                "Install a libass-enabled build (for example Homebrew's "
                "'ffmpeg-full') and point FFMPEG_PATH at it, or render with "
                "burn_captions=false and use the .srt sidecar."
            )
        # Fail before ffmpeg starts if the subtitle file is missing or empty.
        subtitle_path = validate_subtitle_file(caption_path)

    args = build_ffmpeg_args(
        source=src,
        start=start,
        end=end,
        output_path=out,
        options=opts,
        has_audio=info.has_audio,
        subtitle_path=subtitle_path,
    )

    try:
        proc = run_ffmpeg(args, timeout=opts.timeout_seconds, ffmpeg_path=ffmpeg_path)
    except MediaToolError as exc:
        raise RenderError(f"Could not run ffmpeg: {exc}") from exc

    if proc.returncode != 0:
        raise RenderError(
            f"ffmpeg failed (exit {proc.returncode}): {_tail(proc.stderr)}"
        )

    if not out.is_file() or out.stat().st_size == 0:
        raise RenderOutputError("ffmpeg reported success but produced no output file.")

    _validate_output(out, opts, expected_duration=end - start)

    return RenderResult(
        output_path=out,
        caption_path=caption_path,
        width=opts.width,
        height=opts.height,
        duration=round(end - start, 3),
        captions_burned=use_subtitles,
    )


def _validate_output(out: Path, opts: RenderOptions, *, expected_duration: float) -> None:
    """Re-probe the rendered file and check its geometry and duration."""
    try:
        info = probe_media(out)
    except MediaToolError as exc:
        raise RenderOutputError(f"Rendered file could not be probed: {exc}") from exc

    if not info.has_video:
        raise RenderOutputError("Rendered file contains no video stream.")
    if info.width != opts.width or info.height != opts.height:
        raise RenderOutputError(
            f"Rendered file is {info.width}x{info.height}; expected "
            f"{opts.width}x{opts.height}."
        )
    # Allow a little slack for container timing.
    if abs(info.duration - expected_duration) > max(1.0, expected_duration * 0.1):
        raise RenderOutputError(
            f"Rendered duration {info.duration:.2f}s does not match the "
            f"requested {expected_duration:.2f}s."
        )


def _tail(text: str | None, limit: int = 400) -> str:
    if not text:
        return ""
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    return " | ".join(lines[-3:])[-limit:]
