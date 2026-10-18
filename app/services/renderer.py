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
* Burned-in captions are styled for vertical short-form playback: they are
  scaled from the output resolution, pushed above the bottom UI safe area,
  inset from both sides, drawn as white text with a black outline and a soft
  shadow, and pre-wrapped to one or two lines. The ``.srt`` sidecar is always
  kept and carries the same line breaks.
* Every FFmpeg call is an argument list with ``shell=False``. Subtitle paths and
  filter arguments are escaped, and no shell command is ever constructed from
  untrusted input.
* The FFmpeg exit status is checked and the produced file is re-probed before
  it is returned.
* Source files are never overwritten.
"""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from app.services.framing import (
    DEFAULT_TARGET_HEIGHT,
    DEFAULT_TARGET_WIDTH,
    ClipFraming,
    CropGeometry,
    FramingValidationError,
    compute_crop_geometry,
)
from app.services.media import (
    MediaInfo,
    MediaToolError,
    ffmpeg_has_filter,
    probe_media,
    run_ffmpeg,
)
from app.services.transcription import TranscriptSegment

logger = logging.getLogger(__name__)

DEFAULT_WIDTH = DEFAULT_TARGET_WIDTH
DEFAULT_HEIGHT = DEFAULT_TARGET_HEIGHT
DEFAULT_FPS = 30
DEFAULT_CRF = 23
DEFAULT_PRESET = "veryfast"
DEFAULT_AUDIO_BITRATE = "128k"
DEFAULT_RENDER_TIMEOUT = 900.0

#: The pre-Phase-3.2 render strategies, chosen per request. They remain the
#: fallback used when the plan carries no framing for a clip.
VALID_STRATEGIES = frozenset({"crop", "pad"})

# --- Caption styling ------------------------------------------------------
#
# FFmpeg's ``subtitles`` filter hands SRT text to libass, which lays it out in
# its default 384x288 "script" space and then scales that space onto the frame.
# Measured against the libass-enabled build this project uses:
#
#     vertical:   1 script unit = output_height / 288 pixels (FontSize, MarginV)
#     horizontal: 1 script unit = output_width  / 384 pixels (MarginL, MarginR)
#
# Every value below is therefore expressed as a fraction of the frame via those
# bases. The *pixel* result then scales with the output resolution while the
# numbers stay valid at any size, so a 720x1280 render looks like the 1080x1920
# one. These are the values that put captions above the Shorts UI overlay band,
# inset them from the edges, and keep them readable on any background.
LIBASS_SCRIPT_HEIGHT = 288
LIBASS_SCRIPT_WIDTH = 384

CAPTION_FONT_NAME = "Arial"
CAPTION_FONT_EM_RATIO = 0.065  # glyph em height / frame height (~125px at 1920)
CAPTION_OUTLINE_EM_RATIO = 0.06  # outline thickness, relative to the em
CAPTION_SHADOW_EM_RATIO = 0.022  # shadow offset, relative to the em
CAPTION_MARGIN_V_RATIO = 0.18  # bottom safe margin / frame height (~346px at 1920)
CAPTION_MARGIN_H_RATIO = 0.07  # left/right safe margin / frame width (~76px at 1080)
CAPTION_SHADOW_ALPHA = "66"  # semi-transparent black shadow (ASS alpha)
CAPTION_MAX_LINES = 2  # the wrap target: cues stay at one or two lines
# Measured average glyph advance for English transcript text is ~0.40-0.45 em,
# but lines of unusually wide characters (w/m/W) run well past that. The budget
# uses the high end so a pre-wrapped line is not re-wrapped by libass, which is
# the only way a caption could grow to a third line.
CAPTION_AVG_CHAR_EM_RATIO = 0.52
CAPTION_MIN_CHARS_PER_LINE = 8  # floor for extreme aspect ratios
MIN_CAPTION_CUE_SECONDS = 0.6  # below this, chunks are merged instead of flashing

# SGR/CSS-ish colour constants for the libass style (&HAABBGGRR).
CAPTION_TEXT_COLOUR = "&H00FFFFFF"  # opaque white
CAPTION_OUTLINE_COLOUR = "&H00000000"  # solid black
CAPTION_SHADOW_COLOUR = f"&H{CAPTION_SHADOW_ALPHA}000000"  # soft black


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
    """How to turn a slice of the source into a vertical clip.

    ``strategy`` is the request-level fallback (``crop`` or ``pad``).
    ``framing`` is the per-clip, Gemini-directed decision from Phase 3.2: when
    it is set it *is* the geometry, and ``strategy`` is ignored for this clip so
    the crop is never applied twice or overridden.
    """

    width: int = DEFAULT_WIDTH
    height: int = DEFAULT_HEIGHT
    strategy: str = "crop"
    fps: int = DEFAULT_FPS
    crf: int = DEFAULT_CRF
    preset: str = DEFAULT_PRESET
    audio_bitrate: str = DEFAULT_AUDIO_BITRATE
    burn_captions: bool = False
    timeout_seconds: float = DEFAULT_RENDER_TIMEOUT
    framing: ClipFraming | None = None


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
    framing: ClipFraming | None = None
    crop_geometry: CropGeometry | None = None


def caption_style_metrics(options: RenderOptions | None = None) -> dict[str, float]:
    """Resolution-derived caption values, in libass script units.

    ``font_size``/``margin_v``/``margin_h`` are dimensionless script units that
    libass scales onto the frame (see the constants block). ``outline`` and
    ``shadow`` are relative to the font. ``max_chars_per_line`` is how many
    average characters fit between the two horizontal margins, which is what
    the SRT pre-wrapping uses. Everything here is a pure function of the output
    size, so it can be asserted without running ffmpeg.
    """
    opts = options or RenderOptions()

    font_size = max(1, round(CAPTION_FONT_EM_RATIO * LIBASS_SCRIPT_HEIGHT))
    margin_v = max(0, round(CAPTION_MARGIN_V_RATIO * LIBASS_SCRIPT_HEIGHT))
    margin_h = max(0, round(CAPTION_MARGIN_H_RATIO * LIBASS_SCRIPT_WIDTH))

    em_px = font_size * opts.height / LIBASS_SCRIPT_HEIGHT
    margin_px = margin_h * opts.width / LIBASS_SCRIPT_WIDTH
    usable_px = max(opts.width - 2 * margin_px, 1.0)
    advance_px = max(CAPTION_AVG_CHAR_EM_RATIO * em_px, 1.0)
    chars_per_line = max(CAPTION_MIN_CHARS_PER_LINE, int(usable_px / advance_px))

    return {
        "font_size": float(font_size),
        "outline": round(font_size * CAPTION_OUTLINE_EM_RATIO, 2),
        "shadow": round(font_size * CAPTION_SHADOW_EM_RATIO, 2),
        "margin_v": float(margin_v),
        "margin_h": float(margin_h),
        "max_chars_per_line": float(chars_per_line),
    }


def build_caption_style(options: RenderOptions | None = None) -> str:
    """Build the libass ``force_style`` value (unescaped, comma separated).

    Bottom-centred white text with a black outline and a soft shadow, lifted
    above the Shorts UI band and inset from both sides. Kept unescaped so it can
    be asserted directly; :func:`build_video_filter` escapes it for the graph.
    """
    metrics = caption_style_metrics(options)
    return ",".join(
        [
            f"FontName={CAPTION_FONT_NAME}",
            f"FontSize={metrics['font_size']:g}",
            f"PrimaryColour={CAPTION_TEXT_COLOUR}",
            f"SecondaryColour={CAPTION_TEXT_COLOUR}",
            f"OutlineColour={CAPTION_OUTLINE_COLOUR}",
            f"BackColour={CAPTION_SHADOW_COLOUR}",
            "BorderStyle=1",  # outline drawn from OutlineColour, shadow from BackColour
            "Bold=1",
            f"Outline={metrics['outline']:g}",
            f"Shadow={metrics['shadow']:g}",
            "Alignment=2",  # bottom, horizontally centred
            f"MarginL={metrics['margin_h']:g}",
            f"MarginR={metrics['margin_h']:g}",
            f"MarginV={metrics['margin_v']:g}",
            "Spacing=0",
            "WrapStyle=0",  # smart wrapping inside the margins
            "ScaledBorderAndShadow=1",
        ]
    )


# Derived from the default 1080x1920 output; used when no explicit width is
# passed. Resolution changes at the same 9:16 aspect give the same value.
DEFAULT_CAPTION_MAX_CHARS_PER_LINE = int(
    caption_style_metrics(RenderOptions())["max_chars_per_line"]
)


def build_video_filter(
    options: RenderOptions,
    subtitle_path: Path | None,
    *,
    source_size: tuple[int, int] | None = None,
) -> str:
    """Build the FFmpeg ``-vf`` filter chain (a single argv element).

    The chain is deterministic for a given input size and strategy. When
    ``options.framing`` is set, the Gemini-chosen framing defines the geometry
    and the request-level ``strategy`` is not applied at all, so the crop can
    never be applied twice or silently overridden.

    Raises:
        InvalidRenderRequestError: unknown legacy strategy, or a framing that
            cannot be turned into geometry (missing/invalid source size).
    """
    if options.framing is not None:
        chain = _framing_chain(options, source_size)
    else:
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
        # The style string is escaped for the filtergraph exactly like a path:
        # its commas/colons/equals signs must not be read as filter or option
        # separators (libass receives the unescaped value back).
        escaped = escape_filter_path(str(subtitle_path))
        style = escape_filter_path(build_caption_style(options))
        chain += f",subtitles=filename={escaped}:force_style={style}"

    return chain


def _framing_chain(
    options: RenderOptions, source_size: tuple[int, int] | None
) -> str:
    """Build the geometry-driven chain for a per-clip framing."""
    framing = options.framing
    assert framing is not None  # guarded by the caller

    if source_size is None:
        raise InvalidRenderRequestError(
            f"The plan requested a {framing.strategy!r} framing but the source "
            f"dimensions are unknown, so the crop geometry cannot be computed."
        )

    try:
        geometry = compute_crop_geometry(
            framing,
            source_width=source_size[0],
            source_height=source_size[1],
            target_width=options.width,
            target_height=options.height,
        )
    except FramingValidationError as exc:
        raise InvalidRenderRequestError(f"Invalid framing: {exc}") from None

    chain = geometry.filter_chain(fps=options.fps)
    logger.info("Applied clip framing: %s", geometry.describe())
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


def _group_words(text: str, max_chars: int) -> list[str]:
    """Greedily group words into pieces of at most ``max_chars`` characters.

    Shared by SRT line wrapping and by cue chunking: both need word-boundary
    pieces that fit a width budget. A single word longer than the budget is
    hard-split so a piece can never overflow the caption box. Whitespace is
    expected to be collapsed already.
    """
    limit = max(1, int(max_chars))
    pieces: list[str] = []
    current = ""
    for word in text.split():
        if len(word) > limit:
            if current:
                pieces.append(current)
                current = ""
            while len(word) > limit:
                pieces.append(word[:limit])
                word = word[limit:]
            current = word
            continue
        candidate = f"{current} {word}".strip()
        if current and len(candidate) > limit:
            pieces.append(current)
            current = word
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def wrap_caption_text(text: str, max_chars_per_line: int) -> list[str]:
    """Wrap cue text into display lines at word boundaries.

    Whitespace is collapsed first so newlines in transcript text cannot break
    the SRT structure, word order is preserved, and each returned line fits the
    budget. Returns ``[]`` for blank text.
    """
    collapsed = " ".join(text.split())
    if not collapsed:
        return []
    return _group_words(collapsed, max(1, int(max_chars_per_line)))


def _chunk_intervals(
    chunks: Sequence[str], start: float, end: float
) -> list[tuple[float, float]]:
    """Divide ``[start, end]`` between chunks in proportion to their length.

    Word-level timings are not available from Whisper, so a chunk that carries
    that share of the segment's characters gets that share of its duration. The
    chunks therefore still cover the exact interval the speaker was talking.
    """
    total = end - start
    weights = [max(len(chunk), 1) for chunk in chunks]
    weight_sum = sum(weights)

    intervals: list[tuple[float, float]] = []
    cursor = start
    for index, weight in enumerate(weights):
        if index == len(weights) - 1:
            chunk_end = end
        else:
            chunk_end = cursor + total * weight / weight_sum
        intervals.append((cursor, chunk_end))
        cursor = chunk_end
    return intervals


def _merge_short_chunks(chunks: list[str], *, total: float) -> list[str]:
    """Merge chunks that would flash by in less than the minimum duration.

    A short clip can leave a one-word chunk with almost no screen time; merging
    it into a neighbour keeps the caption readable rather than flickering. The
    text is never dropped, only regrouped.
    """
    merged = list(chunks)
    while len(merged) > 1:
        weights = [max(len(chunk), 1) for chunk in merged]
        weight_sum = sum(weights)
        too_short = next(
            (
                index
                for index, weight in enumerate(weights)
                if total * weight / weight_sum < MIN_CAPTION_CUE_SECONDS
            ),
            None,
        )
        if too_short is None:
            break
        neighbour = too_short - 1 if too_short > 0 else 1
        low, high = min(too_short, neighbour), max(too_short, neighbour)
        merged[low : high + 1] = [" ".join(merged[low : high + 1])]
    return merged


def build_caption_cues(
    segments: Sequence[TranscriptSegment],
    start: float,
    end: float,
    *,
    max_chars_per_line: int | None = None,
) -> list[CaptionCue]:
    """Project transcript segments into clip-relative caption cues.

    Only segments overlapping the clip are kept; times are shifted so the
    first moment of the clip is 0.0.

    Text is wrapped to display lines first and those lines are then grouped into
    cues of at most :data:`CAPTION_MAX_LINES`, so a burned caption can never
    grow past one or two lines. A segment that needs several cues has its time
    divided between them in proportion to their length, so the chunks still
    cover the interval the speaker was talking and stay in sync. No word is
    invented, dropped, or reordered. Pass ``max_chars_per_line`` (from
    :func:`caption_style_metrics`) to match a non-default output aspect ratio.
    """
    line_width = int(max_chars_per_line or DEFAULT_CAPTION_MAX_CHARS_PER_LINE)
    cues: list[CaptionCue] = []
    for seg in segments:
        seg_start = max(seg.start, start)
        seg_end = min(seg.end, end)
        if seg_end <= seg_start:
            continue
        text = " ".join(seg.text.split())
        if not text:
            continue

        lines = wrap_caption_text(text, line_width)
        groups = [
            lines[index : index + CAPTION_MAX_LINES]
            for index in range(0, len(lines), CAPTION_MAX_LINES)
        ]
        chunks = [" ".join(group) for group in groups]
        if len(chunks) > 1:
            chunks = _merge_short_chunks(chunks, total=seg_end - seg_start)
            times = _chunk_intervals(chunks, seg_start, seg_end)
        else:
            times = [(seg_start, seg_end)]

        for chunk, (chunk_start, chunk_end) in zip(chunks, times):
            cues.append(
                CaptionCue(
                    start=round(chunk_start - start, 3),
                    end=round(chunk_end - start, 3),
                    text=chunk,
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


def write_srt(
    cues: Sequence[CaptionCue],
    destination: Path | str,
    *,
    max_chars_per_line: int | None = None,
) -> Path:
    """Write cues to an SRT file and return its path.

    Cue text is pre-wrapped at word boundaries for the output resolution, so the
    sidecar is tidy on its own and the burned-in captions honour the same line
    breaks instead of relying on libass's fallback wrapping. The wrap width
    targets one or two lines per cue.
    """
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    line_width = int(max_chars_per_line or DEFAULT_CAPTION_MAX_CHARS_PER_LINE)

    blocks: list[str] = []
    for index, cue in enumerate(cues, start=1):
        # Subtitle text is content, not a command; whitespace is collapsed and
        # re-wrapped so it cannot break the SRT structure.
        text = "\n".join(wrap_caption_text(cue.text, line_width))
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
    source_size: tuple[int, int] | None = None,
) -> list[str]:
    """Assemble the FFmpeg argument list for one clip.

    Exposed for tests so the exact argv (including escaping) can be asserted.
    """
    duration = end - start
    if duration <= 0:
        raise InvalidRenderRequestError("end must be greater than start.")

    video_filter = build_video_filter(
        options, subtitle_path, source_size=source_size
    )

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

    source_size = _source_size(info)
    use_subtitles = bool(opts.burn_captions and caption_cues)
    subtitle_path: Path | None = None
    caption_path: Path | None = None
    crop_geometry: CropGeometry | None = None

    out.parent.mkdir(parents=True, exist_ok=True)

    if caption_cues:
        caption_path = write_srt(
            caption_cues,
            out.with_suffix(".srt"),
            max_chars_per_line=int(caption_style_metrics(opts)["max_chars_per_line"]),
        )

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
        source_size=source_size,
    )

    if opts.framing is not None and source_size is not None:
        # Record exactly what was applied so callers (and tests) can verify the
        # chosen crop reached the pixels instead of being silently dropped.
        crop_geometry = compute_crop_geometry(
            opts.framing,
            source_width=source_size[0],
            source_height=source_size[1],
            target_width=opts.width,
            target_height=opts.height,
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
        framing=opts.framing,
        crop_geometry=crop_geometry,
    )


def _source_size(info: MediaInfo) -> tuple[int, int] | None:
    """The source frame size, when ffprobe reported usable dimensions."""
    if info.width is None or info.height is None:
        return None
    if info.width < 2 or info.height < 2:
        return None
    return (int(info.width), int(info.height))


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
