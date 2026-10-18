"""Local integration tests that invoke the real ffmpeg binary.

These are skipped by default. Run them explicitly with:

    pytest -m integration

They generate a tiny synthetic clip with ffmpeg, so they need no input media
and no whisper model. They never call Gemini and never touch the network.
"""

from __future__ import annotations

import os
import subprocess

import pytest

from app.services.media import ffmpeg_has_filter, probe_media
from app.services.renderer import (
    CaptionBurnUnsupportedError,
    CaptionCue,
    RenderOptions,
    render_clip,
)

pytestmark = pytest.mark.integration


def _ffmpeg_available() -> bool:
    from app.services.media import MediaToolError, resolve_ffmpeg

    try:
        resolve_ffmpeg()
    except MediaToolError:
        return False
    return True


requires_ffmpeg = pytest.mark.skipif(
    not _ffmpeg_available(), reason="ffmpeg is not installed"
)


@requires_ffmpeg
@pytest.mark.parametrize("strategy", ["crop", "pad"])
def test_render_synthetic_clip_is_vertical(tmp_path, strategy: str) -> None:
    source = tmp_path / "source.mp4"

    # 3-second 1280x720 test clip with a tone, generated locally.
    gen = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=1280x720:rate=30:duration=3",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(source),
            "-y",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert gen.returncode == 0, gen.stderr

    info = probe_media(source)
    assert info.has_video

    out = tmp_path / f"vertical_{strategy}.mp4"
    result = render_clip(
        source,
        0.5,
        2.0,
        out,
        options=RenderOptions(strategy=strategy),
        source_info=info,
    )

    assert result.output_path.exists()
    rendered = probe_media(result.output_path)
    assert (rendered.width, rendered.height) == (1080, 1920)
    assert rendered.has_video
    # Source is never modified.
    assert source.exists()


@requires_ffmpeg
def test_source_file_is_untouched(tmp_path) -> None:
    source = tmp_path / "source.mp4"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=640x480:rate=30:duration=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source), "-y",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    before = source.stat().st_mtime_ns
    info = probe_media(source)
    render_clip(source, 0.0, 1.5, tmp_path / "out.mp4", source_info=info)
    assert source.stat().st_mtime_ns == before


def test_subtitles_filter_availability_is_reported() -> None:
    """Documents whether this build can burn in captions (informational)."""
    if not _ffmpeg_available():
        pytest.skip("ffmpeg is not installed")
    # We only assert the check returns a bool; availability varies by build.
    assert isinstance(ffmpeg_has_filter("subtitles"), bool)


# --- Caption burn-in (needs a libass-enabled ffmpeg) ----------------------


def _caption_capable_ffmpeg() -> str | None:
    """Return an ffmpeg path whose build exposes the ``subtitles`` filter.

    Loads the project ``.env`` first (matching the app's own configuration
    semantics, without overriding real environment variables), then checks
    ``FFMPEG_PATH`` and finally the default binary, so a libass build installed
    alongside a plain one can be selected without changing PATH.
    """
    from app.config import load_dotenv_if_present
    from app.services.media import MediaToolError, resolve_ffmpeg

    load_dotenv_if_present()

    candidates: list[str] = []
    env_path = os.environ.get("FFMPEG_PATH")
    if env_path:
        candidates.append(env_path)
    try:
        candidates.append(resolve_ffmpeg())
    except MediaToolError:
        pass

    for candidate in candidates:
        try:
            if ffmpeg_has_filter("subtitles", ffmpeg_path=candidate):
                return candidate
        except Exception:  # pragma: no cover - defensive against odd builds
            continue
    return None


requires_caption_support = pytest.mark.skipif(
    _caption_capable_ffmpeg() is None,
    reason=(
        "no libass-enabled ffmpeg found (the 'subtitles' filter is missing); "
        "set FFMPEG_PATH to a build with libass, e.g. Homebrew's ffmpeg-full"
    ),
)


def _make_solid_source(path, ffmpeg: str, *, seconds: int = 4) -> None:
    """A static black source: every frame is pixel-identical."""
    proc = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"color=c=black:s=1280x720:r=30:d={seconds}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-y", str(path),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def _frame_md5(ffmpeg: str, clip, at: float) -> str:
    proc = subprocess.run(
        [ffmpeg, "-v", "error", "-ss", f"{at}", "-i", str(clip),
         "-frames:v", "1", "-f", "md5", "-"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


@requires_ffmpeg
@requires_caption_support
def test_burn_captions_renders_visible_subtitle(tmp_path) -> None:
    """Burned captions must actually appear in the pixels.

    Uses a static source so a frame can only change because of the caption:
    frames inside the cue window must differ from frames outside it, and the
    no-burn render must stay constant.
    """
    ffmpeg = _caption_capable_ffmpeg()
    assert ffmpeg is not None

    source = tmp_path / "solid.mp4"
    _make_solid_source(source, ffmpeg, seconds=4)
    info = probe_media(source)

    cues = [CaptionCue(start=0.5, end=2.5, text="SUBTITLE VISIBLE")]

    burned = render_clip(
        source,
        0.0,
        4.0,
        tmp_path / "burned.mp4",
        options=RenderOptions(burn_captions=True),
        caption_cues=cues,
        source_info=info,
        ffmpeg_path=ffmpeg,
    )
    plain = render_clip(
        source,
        0.0,
        4.0,
        tmp_path / "plain.mp4",
        options=RenderOptions(burn_captions=False),
        caption_cues=cues,
        source_info=info,
        ffmpeg_path=ffmpeg,
    )

    assert burned.captions_burned is True
    assert plain.captions_burned is False
    # Sidecar kept even when burned in, and geometry/audio preserved.
    assert burned.caption_path is not None and burned.caption_path.exists()
    rendered = probe_media(burned.output_path)
    assert (rendered.width, rendered.height) == (1080, 1920)
    assert rendered.has_video

    inside, outside = 1.0, 3.5
    burned_inside = _frame_md5(ffmpeg, burned.output_path, inside)
    burned_outside = _frame_md5(ffmpeg, burned.output_path, outside)
    plain_inside = _frame_md5(ffmpeg, plain.output_path, inside)
    plain_outside = _frame_md5(ffmpeg, plain.output_path, outside)

    assert plain_inside == plain_outside, "static source changed without captions"
    assert burned_inside != burned_outside, "caption not visible inside the cue"
    assert burned_inside != plain_inside, "caption pixels were not added"
    assert burned_outside == plain_outside, "caption leaked outside the cue"


@requires_ffmpeg
def test_burn_captions_fails_loudly_without_libass(tmp_path) -> None:
    """A build without the filter must fail, never render an uncaptioned clip."""
    if _caption_capable_ffmpeg() is not None:
        pytest.skip("this ffmpeg build supports caption burn-in")

    from app.services.media import resolve_ffmpeg

    source = tmp_path / "source.mp4"
    _make_solid_source(source, resolve_ffmpeg(), seconds=2)
    info = probe_media(source)
    out = tmp_path / "out.mp4"

    with pytest.raises(CaptionBurnUnsupportedError) as exc:
        render_clip(
            source,
            0.0,
            2.0,
            out,
            options=RenderOptions(burn_captions=True),
            caption_cues=[CaptionCue(start=0.0, end=1.0, text="must not appear")],
            source_info=info,
        )

    assert "subtitles" in str(exc.value)
    # No clip is produced when captions were requested but cannot be burned.
    assert not out.exists()
