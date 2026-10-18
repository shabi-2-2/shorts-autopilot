"""Local integration tests that invoke the real ffmpeg binary.

These are skipped by default. Run them explicitly with:

    pytest -m integration

They generate a tiny synthetic clip with ffmpeg, so they need no input media
and no whisper model. They never call Gemini and never touch the network.
"""

from __future__ import annotations

import os
import re
import subprocess

import pytest

from app.services.framing import (
    SOURCE_VISION,
    STRATEGY_FILL_CROP,
    STRATEGY_FIT_PAD,
    STRATEGY_SUBJECT_CROP,
    ClipFraming,
)
from app.services.media import ffmpeg_has_filter, probe_media
from app.services.renderer import (
    CAPTION_MAX_LINES,
    CaptionBurnUnsupportedError,
    CaptionCue,
    RenderOptions,
    build_caption_cues,
    render_clip,
    write_srt,
)
from app.services.transcription import TranscriptSegment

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


def _ink_box(ffmpeg: str, clip, at: float) -> tuple[int, int, int, int] | None:
    """Bounding box of the only non-black content: the caption ink.

    ``cropdetect`` reports the box of pixels brighter than ``limit``; on a solid
    black source that is exactly the burned-in text. Returns ``None`` when a
    frame carries no ink at all.
    """
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "info", "-ss", f"{at}", "-t", "0.2",
         "-i", str(clip), "-vf", "cropdetect=limit=16:round=2:reset=0",
         "-f", "null", "-"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    for line in reversed(proc.stderr.splitlines()):
        match = re.search(r"crop=(\d+):(\d+):(\d+):(\d+)", line)
        if match:
            width, height, x, y = (int(value) for value in match.groups())
            if width > 0 and height > 0:
                return width, height, x, y
    return None


def _bottom_gap(box: tuple[int, int, int, int]) -> int:
    width, height, x, y = box
    return 1920 - (y + height)


@requires_ffmpeg
@requires_caption_support
def test_burned_captions_clear_the_bottom_ui_band(tmp_path) -> None:
    """Captions must sit above the Shorts overlay, inset from both edges."""
    ffmpeg = _caption_capable_ffmpeg()
    assert ffmpeg is not None

    source = tmp_path / "solid.mp4"
    _make_solid_source(source, ffmpeg, seconds=4)
    info = probe_media(source)

    result = render_clip(
        source,
        0.0,
        4.0,
        tmp_path / "captioned.mp4",
        options=RenderOptions(burn_captions=True),
        caption_cues=[CaptionCue(start=0.5, end=2.5, text="SUBTITLE VISIBLE")],
        source_info=info,
        ffmpeg_path=ffmpeg,
    )
    assert result.captions_burned is True

    box = _ink_box(ffmpeg, result.output_path, 1.5)
    assert box is not None, "no caption ink was found inside the cue"
    width, height, x, y = box

    # The libass default style left the text ~70px above the frame edge, inside
    # the overlay band; the styled captions clear it.
    assert _bottom_gap(box) >= 300
    # Horizontal safe margins on both sides.
    assert x >= 60
    assert (1080 - (x + width)) >= 60
    # One or two readable lines, never a wall of text.
    assert 60 <= height <= 320


@requires_ffmpeg
@requires_caption_support
def test_caption_style_is_lifted_above_the_libass_default(tmp_path) -> None:
    """Regression guard for the placement root cause.

    The old code passed ``subtitles=filename=...`` with no style override, so
    libass's default placed the text at the very bottom edge. The styled filter
    must move the same cue clearly higher.
    """
    ffmpeg = _caption_capable_ffmpeg()
    assert ffmpeg is not None

    source = tmp_path / "solid.mp4"
    _make_solid_source(source, ffmpeg, seconds=3)
    info = probe_media(source)
    cues = [CaptionCue(start=0.5, end=2.5, text="SUBTITLE VISIBLE")]

    styled = render_clip(
        source,
        0.0,
        3.0,
        tmp_path / "styled.mp4",
        options=RenderOptions(burn_captions=True),
        caption_cues=cues,
        source_info=info,
        ffmpeg_path=ffmpeg,
    )

    # Reproduce the previous behaviour: the same SRT, no force_style.
    srt = write_srt(cues, tmp_path / "plain.srt")
    plain = tmp_path / "plain.mp4"
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "color=c=black:s=1080x1920:r=30:d=3",
         "-vf", f"subtitles=filename={srt}",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(plain)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    styled_box = _ink_box(ffmpeg, styled.output_path, 1.5)
    plain_box = _ink_box(ffmpeg, plain, 1.5)
    assert styled_box is not None and plain_box is not None
    assert _bottom_gap(styled_box) > _bottom_gap(plain_box) + 200


@requires_ffmpeg
@requires_caption_support
def test_captions_are_wrapped_to_at_most_two_lines(tmp_path) -> None:
    """Long speech becomes several cues, each burning in one or two lines."""
    ffmpeg = _caption_capable_ffmpeg()
    assert ffmpeg is not None

    source = tmp_path / "solid.mp4"
    _make_solid_source(source, ffmpeg, seconds=8)
    info = probe_media(source)

    segments = [
        TranscriptSegment(
            start=0.5,
            end=6.0,
            text="Well, see, I got drunk, and then got my picture taken, so that way",
        )
    ]
    cues = build_caption_cues(segments, 0.0, 8.0)
    assert len(cues) > 1, "expected the long segment to be split into chunks"

    result = render_clip(
        source,
        0.0,
        8.0,
        tmp_path / "captioned.mp4",
        options=RenderOptions(burn_captions=True),
        caption_cues=cues,
        source_info=info,
        ffmpeg_path=ffmpeg,
    )

    # The sidecar keeps the same one-or-two-line structure as the burn-in.
    assert result.caption_path is not None
    blocks = [b for b in result.caption_path.read_text().split("\n\n") if b.strip()]
    assert len(blocks) == len(cues)
    for block in blocks:
        lines = block.splitlines()[2:]
        assert 1 <= len(lines) <= CAPTION_MAX_LINES

    # And so do the burned pixels: one line of ink is ~104px, two ~230px, three
    # would be ~356px, so this rejects any re-wrapping to a third line.
    for cue in cues:
        box = _ink_box(ffmpeg, result.output_path, (cue.start + cue.end) / 2)
        assert box is not None, f"no ink for cue {cue.text!r}"
        assert box[1] <= 320, f"cue {cue.text!r} wrapped to more than two lines"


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


# --- End-to-end pipeline burn-in (the application's own render path) ------


def _srt_seconds(stamp: str) -> float:
    hours, minutes, rest = stamp.split(":")
    seconds, millis = rest.split(",")
    return int(hours) * 3600 + int(minutes) * 60 + int(seconds) + int(millis) / 1000


@requires_ffmpeg
@requires_caption_support
def test_pipeline_burns_captions_by_default(tmp_path, monkeypatch) -> None:
    """A normal pipeline run must produce captions in the rendered video.

    Regression test for the reported defect: burn-in defaulted to off, so the
    application wrote a valid ``.srt`` sidecar but returned a video without
    captions. This drives the real ``execute_pipeline`` (real ffmpeg, real
    renderer, real sidecar) with only transcription and planning faked, then
    checks the caption ink is in the *pixels* of the produced clip.
    """
    from app.config import AppPaths
    from app.services.edit_planner import ClipPlan, EditPlan
    from app.services.transcription import TranscriptionResult
    from app.services.video_pipeline import PipelineHooks, execute_pipeline

    ffmpeg = _caption_capable_ffmpeg()
    assert ffmpeg is not None
    monkeypatch.setenv("FFMPEG_PATH", ffmpeg)

    incoming = tmp_path / "incoming"
    incoming.mkdir(parents=True, exist_ok=True)
    source = incoming / "source.mp4"
    proc = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=black:s=1280x720:r=30:d=8",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=8",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
            "-y", str(source),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    segments = (
        TranscriptSegment(
            start=0.5,
            end=5.0,
            text="Well, see, I got drunk, and then got my picture taken",
        ),
    )

    def fake_transcribe(audio, config=None):
        return TranscriptionResult(language="en", segments=segments, model="fake")

    def fake_plan(segments, duration, settings=None, client=None, source_size=None):
        return EditPlan(
            clips=(
                ClipPlan(
                    start=0.0,
                    end=6.0,
                    hook="Hook",
                    title="Title",
                    rationale="Because",
                    caption="Caption",
                ),
            ),
            source_duration=8.0,
            model="fake",
        )

    paths = AppPaths(incoming_dir=incoming, data_dir=tmp_path / "data")
    result = execute_pipeline(
        "integration-default",
        source,
        paths=paths,
        hooks=PipelineHooks(
            transcribe=fake_transcribe,
            plan=fake_plan,
            # Keep the suite independent of the developer's .env: the visual
            # framing step must never reach the network from a test.
            plan_framing=lambda *args, **kwargs: None,
        ),
    )

    clip = result.clips[0]
    assert clip.caption_path is not None and clip.caption_path.exists()

    rendered = probe_media(clip.output_path)
    assert (rendered.width, rendered.height) == (1080, 1920)

    blocks = [b for b in clip.caption_path.read_text().split("\n\n") if b.strip()]
    assert blocks, "the pipeline produced no cues for a clip that has speech"

    # Ink must be present inside every cue window...
    for block in blocks:
        start_stamp = block.splitlines()[1].split(" --> ")[0]
        at = _srt_seconds(start_stamp) + 0.25
        box = _ink_box(ffmpeg, clip.output_path, at)
        assert box is not None, f"no caption ink at {start_stamp} in the clip"
        assert _bottom_gap(box) >= 300

    # ... and absent in the silence after the last cue (the source is black).
    last_end = _srt_seconds(blocks[-1].splitlines()[1].split(" --> ")[1])
    quiet = min(5.9, last_end + 0.5)
    assert _ink_box(ffmpeg, clip.output_path, quiet) is None


# --- Phase 3.2: adaptive cropping (real pixels) ---------------------------


def _make_band_source(path, ffmpeg: str, *, layout: str, seconds: int = 4) -> None:
    """A synthetic source with large, uniform coloured bands.

    The bands make the crop visible: sampling a pixel tells us *which part of the
    source* the framing decided to keep, which a plain test pattern cannot.
    """
    if layout == "landscape":
        inputs = [
            ("color=c=red:s=640x1080:r=30", "0"),
            ("color=c=green:s=640x1080:r=30", "1"),
            ("color=c=blue:s=640x1080:r=30", "2"),
        ]
        graph = "[0][1][2]hstack=inputs=3"
    elif layout == "portrait":
        inputs = [
            ("color=c=red:s=1080x200:r=30", "0"),
            ("color=c=green:s=1080x1720:r=30", "1"),
        ]
        graph = "[0][1]vstack=inputs=2"
    elif layout == "square":
        inputs = [
            ("color=c=red:s=200x1080:r=30", "0"),
            ("color=c=green:s=880x1080:r=30", "1"),
        ]
        graph = "[0][1]hstack=inputs=2"
    else:  # pragma: no cover - guard against typos in tests
        raise AssertionError(f"unknown layout {layout!r}")

    args = [ffmpeg, "-hide_banner", "-loglevel", "error"]
    for color, _ in inputs:
        args += ["-f", "lavfi", "-i", f"{color}:d={seconds}"]
    args += [
        "-filter_complex", graph,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-y", str(path),
    ]
    proc = subprocess.run(args, capture_output=True, text=True, timeout=120, check=False)
    assert proc.returncode == 0, proc.stderr


def _rgb_at(ffmpeg: str, clip, at: float, x: int, y: int) -> tuple[int, int, int]:
    """Average RGB of a small even-aligned patch of one frame of ``clip``."""
    proc = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-ss", f"{at}",
            "-i", str(clip), "-frames:v", "1",
            "-vf", f"crop=8:8:{x}:{y},scale=1:1,format=rgb24",
            "-f", "rawvideo", "-",
        ],
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert len(proc.stdout) >= 3, "no pixel data decoded"
    return proc.stdout[0], proc.stdout[1], proc.stdout[2]


def _is_red(rgb: tuple[int, int, int]) -> bool:
    r, g, b = rgb
    return r > 100 and g < 90 and b < 90


def _is_green(rgb: tuple[int, int, int]) -> bool:
    r, g, b = rgb
    return g > 70 and r < 90 and b < 90


def _is_blue(rgb: tuple[int, int, int]) -> bool:
    r, g, b = rgb
    return b > 100 and r < 90 and g < 90


def _is_black(rgb: tuple[int, int, int]) -> bool:
    return max(rgb) < 40


@pytest.mark.parametrize("layout", ["landscape", "portrait", "square"])
@requires_ffmpeg
def test_fill_crop_produces_1080x1920(tmp_path, layout: str) -> None:
    ffmpeg = "ffmpeg"
    source = tmp_path / f"{layout}.mp4"
    _make_band_source(source, ffmpeg, layout=layout)
    info = probe_media(source)

    framing = ClipFraming(strategy=STRATEGY_FILL_CROP)
    result = render_clip(
        source,
        0.0,
        3.0,
        tmp_path / f"fill_{layout}.mp4",
        options=RenderOptions(framing=framing),
        source_info=info,
    )

    rendered = probe_media(result.output_path)
    assert (rendered.width, rendered.height) == (1080, 1920)
    assert result.crop_geometry is not None
    assert result.crop_geometry.strategy == STRATEGY_FILL_CROP


@requires_ffmpeg
def test_fill_crop_keeps_the_centre_of_a_landscape_source(tmp_path) -> None:
    """The 9:16 window of a 3-band 1920x1080 source is entirely the middle band."""
    ffmpeg = "ffmpeg"
    source = tmp_path / "landscape.mp4"
    _make_band_source(source, ffmpeg, layout="landscape")
    info = probe_media(source)

    result = render_clip(
        source,
        0.0,
        3.0,
        tmp_path / "fill.mp4",
        options=RenderOptions(framing=ClipFraming(strategy=STRATEGY_FILL_CROP)),
        source_info=info,
    )

    assert result.crop_geometry is not None
    assert result.crop_geometry.to_dict()["crop"] == [608, 1080, 656, 0]
    # x=656..1264 lies inside the green band (640..1280).
    centre = _rgb_at(ffmpeg, result.output_path, 1.0, 540, 960)
    assert _is_green(centre), f"expected the green middle band, got {centre}"
    # Negative control: the other bands were cropped away.
    assert not _is_red(centre) and not _is_blue(centre)


@requires_ffmpeg
def test_subject_crop_follows_the_focal_point_in_the_pixels(tmp_path) -> None:
    """The two off-centre crops must come from opposite edges of the source."""
    ffmpeg = "ffmpeg"
    source = tmp_path / "landscape.mp4"
    _make_band_source(source, ffmpeg, layout="landscape")
    info = probe_media(source)

    left = render_clip(
        source,
        0.0,
        3.0,
        tmp_path / "left.mp4",
        options=RenderOptions(
            strategy="pad",  # must be ignored: the framing is the geometry
            framing=ClipFraming(
                strategy=STRATEGY_SUBJECT_CROP, focal_x=0.17, focal_y=0.5
            ),
        ),
        source_info=info,
    )
    right = render_clip(
        source,
        0.0,
        3.0,
        tmp_path / "right.mp4",
        options=RenderOptions(
            framing=ClipFraming(
                strategy=STRATEGY_SUBJECT_CROP, focal_x=0.83, focal_y=0.5
            )
        ),
        source_info=info,
    )

    assert left.crop_geometry is not None and right.crop_geometry is not None
    assert left.crop_geometry.to_dict()["crop"] == [608, 1080, 22, 0]
    assert right.crop_geometry.to_dict()["crop"] == [608, 1080, 1290, 0]

    left_rgb = _rgb_at(ffmpeg, left.output_path, 1.0, 540, 960)
    right_rgb = _rgb_at(ffmpeg, right.output_path, 1.0, 540, 960)

    # x=22..630 is the red band (0..640); x=1290..1898 is the blue band (1280..1920).
    assert _is_red(left_rgb), f"expected the red left band, got {left_rgb}"
    assert _is_blue(right_rgb), f"expected the blue right band, got {right_rgb}"
    # The request-level "pad" strategy was not applied on top of the crop.
    assert not _is_black(left_rgb) and not _is_black(right_rgb)


@requires_ffmpeg
def test_fit_pad_preserves_the_whole_source_and_pads_with_black(tmp_path) -> None:
    ffmpeg = "ffmpeg"
    source = tmp_path / "landscape.mp4"
    _make_band_source(source, ffmpeg, layout="landscape")
    info = probe_media(source)

    result = render_clip(
        source,
        0.0,
        3.0,
        tmp_path / "pad.mp4",
        options=RenderOptions(framing=ClipFraming(strategy=STRATEGY_FIT_PAD)),
        source_info=info,
    )

    assert result.crop_geometry is not None
    assert result.crop_geometry.to_dict() == {
        "strategy": STRATEGY_FIT_PAD,
        "source": [1920, 1080],
        "target": [1080, 1920],
        "crop": None,
        "fit": [1080, 608, 0, 656],
    }

    rendered = probe_media(result.output_path)
    assert (rendered.width, rendered.height) == (1080, 1920)

    # Padding: black above and below the fitted content.
    assert _is_black(_rgb_at(ffmpeg, result.output_path, 1.0, 540, 40))
    assert _is_black(_rgb_at(ffmpeg, result.output_path, 1.0, 540, 1880))

    # The *entire* source is preserved: all three bands survive, in order.
    middle = 656 + 304
    assert _is_red(_rgb_at(ffmpeg, result.output_path, 1.0, 180 - 8, middle))
    assert _is_green(_rgb_at(ffmpeg, result.output_path, 1.0, 540, middle))
    assert _is_blue(_rgb_at(ffmpeg, result.output_path, 1.0, 900, middle))


@requires_ffmpeg
def test_fill_crop_on_a_portrait_source_keeps_the_top_of_the_frame(tmp_path) -> None:
    ffmpeg = "ffmpeg"
    source = tmp_path / "portrait.mp4"
    _make_band_source(source, ffmpeg, layout="portrait")
    info = probe_media(source)

    result = render_clip(
        source,
        0.0,
        3.0,
        tmp_path / "portrait_fill.mp4",
        options=RenderOptions(framing=ClipFraming(strategy=STRATEGY_FILL_CROP)),
        source_info=info,
    )

    assert result.crop_geometry is not None
    assert result.crop_geometry.to_dict()["crop"] == [1080, 1920, 0, 0]
    # The red band sits at the very top of the portrait source; it must survive.
    assert _is_red(_rgb_at(ffmpeg, result.output_path, 1.0, 540, 60))
    assert _is_green(_rgb_at(ffmpeg, result.output_path, 1.0, 540, 1200))


@requires_ffmpeg
def test_fill_crop_on_a_square_source_drops_the_outer_edges(tmp_path) -> None:
    ffmpeg = "ffmpeg"
    source = tmp_path / "square.mp4"
    _make_band_source(source, ffmpeg, layout="square")
    info = probe_media(source)

    result = render_clip(
        source,
        0.0,
        3.0,
        tmp_path / "square_fill.mp4",
        options=RenderOptions(framing=ClipFraming(strategy=STRATEGY_FILL_CROP)),
        source_info=info,
    )

    assert result.crop_geometry is not None
    # 608 wide, centred: x=236..844, entirely right of the red band (0..200).
    assert result.crop_geometry.to_dict()["crop"] == [608, 1080, 236, 0]
    assert _is_green(_rgb_at(ffmpeg, result.output_path, 1.0, 8, 960))
    assert _is_green(_rgb_at(ffmpeg, result.output_path, 1.0, 540, 960))


@pytest.mark.parametrize(
    "strategy", [STRATEGY_FILL_CROP, STRATEGY_FIT_PAD, STRATEGY_SUBJECT_CROP]
)
@requires_ffmpeg
@requires_caption_support
def test_captions_remain_burned_in_after_each_crop_strategy(
    tmp_path, strategy: str
) -> None:
    """Captions must still be burned into the pixels, whatever the framing is.

    The source is solid black, so the only ink a frame can carry is the caption
    itself; that makes both "caption present" and "caption absent" checkable.
    """
    ffmpeg = _caption_capable_ffmpeg()
    assert ffmpeg is not None

    source = tmp_path / "solid.mp4"
    _make_solid_source(source, ffmpeg, seconds=5)
    info = probe_media(source)

    framing = (
        ClipFraming(strategy=STRATEGY_SUBJECT_CROP, focal_x=0.3, focal_y=0.5)
        if strategy == STRATEGY_SUBJECT_CROP
        else ClipFraming(strategy=strategy)
    )
    result = render_clip(
        source,
        0.0,
        5.0,
        tmp_path / f"captioned_{strategy}.mp4",
        options=RenderOptions(burn_captions=True, framing=framing),
        caption_cues=[CaptionCue(start=0.5, end=4.0, text="CAPTION AFTER CROP")],
        source_info=info,
        ffmpeg_path=ffmpeg,
    )

    assert result.captions_burned is True
    rendered = probe_media(result.output_path)
    assert (rendered.width, rendered.height) == (1080, 1920)
    assert result.crop_geometry is not None and result.crop_geometry.strategy == strategy

    box = _ink_box(ffmpeg, result.output_path, 1.5)
    assert box is not None, f"no caption ink found for {strategy}"
    assert _bottom_gap(box) >= 300
    width, height, x, _ = box
    assert x >= 60 and (1080 - (x + width)) >= 60

    # Nothing burns in before the cue starts: the source is black.
    assert _ink_box(ffmpeg, result.output_path, 0.2) is None


@requires_ffmpeg
def test_real_frame_sampling_returns_bounded_jpegs(tmp_path) -> None:
    """The visual step gets real stills, capped in number and size."""
    from app.services.frame_sampler import (
        MAX_FRAMES_PER_CLIP,
        MAX_FRAME_BYTES,
        sample_clip_frames,
    )

    ffmpeg = "ffmpeg"
    source = tmp_path / "landscape.mp4"
    _make_band_source(source, ffmpeg, layout="landscape")

    frames = sample_clip_frames(source, 0.0, 3.0)

    assert len(frames) == MAX_FRAMES_PER_CLIP
    for frame in frames:
        assert frame.jpeg.startswith(b"\xff\xd8")
        assert 0 < len(frame.jpeg) <= MAX_FRAME_BYTES
        assert 0.0 < frame.timestamp < 3.0


@requires_ffmpeg
def test_sampled_frames_drive_the_crop_that_reaches_the_pixels(tmp_path) -> None:
    """End-to-end (network faked): stills -> planner -> pixels.

    The frames are extracted from the *real* source with the real ffmpeg and are
    handed to the planner as inline images; the framing that comes back must be
    what the renderer actually applies. Only the Gemini transport is faked, so
    this proves the visual evidence path works without spending API quota.
    """
    from app.services.framing_planner import plan_clip_framing
    from app.services.gemini_client import GeminiSettings

    ffmpeg = "ffmpeg"
    source = tmp_path / "landscape.mp4"
    _make_band_source(source, ffmpeg, layout="landscape")
    info = probe_media(source)

    class _Models:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def generate_content(self, **kwargs):
            self.calls.append(kwargs)

            class _Response:
                text = (
                    '{"strategy": "subject_crop", "focal_x": 0.17,'
                    ' "focal_y": 0.5, "reason": "subject on the left"}'
                )
                candidates = []

            return _Response()

    client = type("_Client", (), {"models": _Models()})()

    framing = plan_clip_framing(
        source,
        0.0,
        3.0,
        source_size=(info.width, info.height),
        target_size=(1080, 1920),
        settings=GeminiSettings(api_key="test-key-not-real", model="gemini-3.5-flash"),
        client=client,
        enabled=True,
    )

    assert framing is not None
    assert framing.strategy == STRATEGY_SUBJECT_CROP
    assert framing.source == SOURCE_VISION

    # The stills really were attached to the request.
    contents = client.models.calls[0]["contents"]
    image_parts = [part for part in contents[1:] if part.inline_data is not None]
    assert len(image_parts) >= 1
    assert all(part.inline_data.data.startswith(b"\xff\xd8") for part in image_parts)

    result = render_clip(
        source,
        0.0,
        3.0,
        tmp_path / "vision_crop.mp4",
        options=RenderOptions(framing=framing),
        source_info=info,
    )

    assert result.crop_geometry is not None
    assert result.crop_geometry.to_dict()["crop"] == [608, 1080, 22, 0]
    assert _is_red(_rgb_at(ffmpeg, result.output_path, 1.0, 540, 960))
