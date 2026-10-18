"""Bounded, local frame sampling for the optional visual framing step.

The planner cannot judge subject placement from a transcript, so when visual
framing is enabled a few representative stills are extracted **locally** with
ffmpeg and handed to a vision-capable free-tier Gemini model. Nothing is
downloaded, and the number and size of the frames is strictly bounded so a long
source can never turn into an unbounded upload:

* at most :data:`MAX_FRAMES_PER_CLIP` stills per clip,
* never more than :data:`MAX_FRAMES_PER_JOB` stills per job,
* each still is downscaled to :data:`MAX_FRAME_WIDTH` pixels wide, and
* any still larger than :data:`MAX_FRAME_BYTES` is dropped rather than sent.

Every ffmpeg call is an argument list with ``shell=False``; the source is only
read, never modified.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from app.services.media import (
    MediaToolError,
    run_ffmpeg_bytes,
)

logger = logging.getLogger(__name__)

#: Stills sampled per clip (evenly spaced inside the clip).
MAX_FRAMES_PER_CLIP = 3
#: Hard ceiling for one job: the planner's clip cap (10) times the per-clip
#: maximum, so the natural worst case is allowed but nothing unbounded is.
MAX_FRAMES_PER_JOB = 30
#: Frames are downscaled to this width before being sent.
MAX_FRAME_WIDTH = 480
#: A still larger than this is dropped (bounds the upload payload).
MAX_FRAME_BYTES = 400_000
#: ffmpeg ``-q:v`` for the JPEG stills (2 = best, 31 = worst).
FRAME_JPEG_QUALITY = 6
DEFAULT_FRAME_TIMEOUT = 30.0

_JPEG_MAGIC = b"\xff\xd8"


@dataclass(frozen=True)
class SampledFrame:
    """One representative still from a clip."""

    jpeg: bytes
    timestamp: float


def sample_timestamps(
    start: float, end: float, *, max_frames: int = MAX_FRAMES_PER_CLIP
) -> list[float]:
    """Evenly spaced instants strictly inside ``(start, end)``.

    Sampling at ``(i + 0.5) / n`` of the clip keeps the stills away from the
    first and last frame, where a fade or cut would be unrepresentative.
    """
    duration = end - start
    if duration <= 0 or max_frames < 1:
        return []
    count = max(1, min(max_frames, int(duration) or 1))
    return [
        round(start + duration * (index + 0.5) / count, 3) for index in range(count)
    ]


def sample_clip_frames(
    source: Path | str,
    start: float,
    end: float,
    *,
    max_frames: int = MAX_FRAMES_PER_CLIP,
    max_width: int = MAX_FRAME_WIDTH,
    ffmpeg_path: str | None = None,
    timeout: float = DEFAULT_FRAME_TIMEOUT,
) -> list[SampledFrame]:
    """Extract up to ``max_frames`` stills from ``[start, end]`` of ``source``.

    Returns whatever could be sampled: a clip with no decodable frame yields an
    empty list, and the caller falls back to a deterministic framing. Individual
    frames that cannot be extracted are skipped rather than aborting the clip.
    """
    frames: list[SampledFrame] = []
    for timestamp in sample_timestamps(start, end, max_frames=max_frames):
        jpeg = _grab_frame(
            source,
            timestamp,
            max_width=max_width,
            ffmpeg_path=ffmpeg_path,
            timeout=timeout,
        )
        if jpeg is not None:
            frames.append(SampledFrame(jpeg=jpeg, timestamp=timestamp))
    return frames


def _grab_frame(
    source: Path | str,
    timestamp: float,
    *,
    max_width: int,
    ffmpeg_path: str | None,
    timeout: float,
) -> bytes | None:
    """Decode one still to JPEG bytes, or ``None`` if it cannot be used."""
    width = max(2, int(max_width))
    args = [
        "-hide_banner",
        "-nostdin",
        "-loglevel",
        "error",
        "-ss",
        f"{timestamp:.3f}",
        "-i",
        str(source),
        "-frames:v",
        "1",
        "-an",
        "-vf",
        f"scale={width}:-2",
        "-q:v",
        str(FRAME_JPEG_QUALITY),
        "-f",
        "image2",
        "-c:v",
        "mjpeg",
        "pipe:1",
    ]
    try:
        proc = run_ffmpeg_bytes(args, timeout=timeout, ffmpeg_path=ffmpeg_path)
    except MediaToolError as exc:
        logger.warning("Frame sampling failed at %.3fs: %s", timestamp, exc)
        return None

    data = proc.stdout or b""
    if proc.returncode != 0 or not data:
        logger.warning(
            "Frame sampling produced no image at %.3fs (exit %s).",
            timestamp,
            proc.returncode,
        )
        return None
    if not data.startswith(_JPEG_MAGIC):
        logger.warning("Frame sampling returned non-JPEG data at %.3fs.", timestamp)
        return None
    if len(data) > MAX_FRAME_BYTES:
        logger.warning(
            "Frame at %.3fs is %d bytes, over the %d byte limit; dropping it.",
            timestamp,
            len(data),
            MAX_FRAME_BYTES,
        )
        return None
    return data


__all__ = [
    "DEFAULT_FRAME_TIMEOUT",
    "FRAME_JPEG_QUALITY",
    "MAX_FRAMES_PER_CLIP",
    "MAX_FRAMES_PER_JOB",
    "MAX_FRAME_BYTES",
    "MAX_FRAME_WIDTH",
    "SampledFrame",
    "sample_clip_frames",
    "sample_timestamps",
]
