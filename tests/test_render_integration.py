"""Local integration tests that invoke the real ffmpeg binary.

These are skipped by default. Run them explicitly with:

    pytest -m integration

They generate a tiny synthetic clip with ffmpeg, so they need no input media
and no whisper model. They never call Gemini and never touch the network.
"""

from __future__ import annotations

import subprocess

import pytest

from app.services.media import ffmpeg_has_filter, probe_media
from app.services.renderer import RenderOptions, render_clip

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
