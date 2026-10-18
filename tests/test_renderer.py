"""Tests for the renderer. No real ffmpeg/ffprobe processes are spawned."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from app.services import renderer as rd
from app.services.media import MediaInfo, MediaToolTimeoutError
from app.services.renderer import (
    CAPTION_MAX_LINES,
    CaptionBurnUnsupportedError,
    CaptionCue,
    InvalidRenderRequestError,
    RenderOptions,
    RenderOutputError,
    RenderError,
    build_caption_cues,
    build_caption_style,
    build_ffmpeg_args,
    build_video_filter,
    caption_style_metrics,
    escape_filter_path,
    format_srt_timestamp,
    render_clip,
    validate_subtitle_file,
    wrap_caption_text,
    write_srt,
)
from app.services.transcription import TranscriptSegment


def _info(duration: float = 60.0, has_audio: bool = True) -> MediaInfo:
    return MediaInfo(
        path=Path("src.mp4"),
        duration=duration,
        width=1280,
        height=720,
        has_video=True,
        has_audio=has_audio,
    )


def _completed(returncode: int = 0, stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=["ffmpeg"], returncode=returncode, stdout="", stderr=stderr)


# --- Filter construction -------------------------------------------------


def test_crop_filter_chain() -> None:
    chain = build_video_filter(RenderOptions(strategy="crop"), None)
    assert "scale=1080:1920:force_original_aspect_ratio=increase" in chain
    assert "crop=1080:1920" in chain


def test_pad_filter_chain() -> None:
    chain = build_video_filter(RenderOptions(strategy="pad"), None)
    assert "force_original_aspect_ratio=decrease" in chain
    assert "pad=1080:1920" in chain


def test_unknown_strategy_rejected() -> None:
    with pytest.raises(InvalidRenderRequestError):
        build_video_filter(RenderOptions(strategy="stretch"), None)


def test_subtitle_filter_uses_escaped_path() -> None:
    chain = build_video_filter(RenderOptions(), Path("/tmp/a b:c.srt"))
    assert "subtitles=filename=" in chain
    # Colon and space handling: colon escaped, space preserved literally.
    assert "a b\\:c.srt" in chain


def test_escape_filter_path_escapes_metacharacters() -> None:
    escaped = escape_filter_path("/x/a:b,c[d]'e")
    assert escaped == "/x/a\\:b\\,c\\[d\\]\\'e"


# --- ffmpeg argv construction --------------------------------------------


def test_build_args_is_argument_list() -> None:
    args = build_ffmpeg_args(
        source=Path("src.mp4"),
        start=1.0,
        end=11.0,
        output_path=Path("out.mp4"),
        options=RenderOptions(),
        has_audio=True,
        subtitle_path=None,
    )
    assert isinstance(args, list)
    assert "-c:v" in args and "libx264" in args
    assert args[-1] == "out.mp4"
    assert "-ss" in args and "1.000" in args
    assert "-t" in args and "10.000" in args


def test_build_args_without_audio_disables_audio() -> None:
    args = build_ffmpeg_args(
        source=Path("src.mp4"),
        start=0.0,
        end=10.0,
        output_path=Path("out.mp4"),
        options=RenderOptions(),
        has_audio=False,
        subtitle_path=None,
    )
    assert "-an" in args
    assert "-c:a" not in args


def test_build_args_invalid_range_rejected() -> None:
    with pytest.raises(InvalidRenderRequestError):
        build_ffmpeg_args(
            source=Path("src.mp4"),
            start=10.0,
            end=5.0,
            output_path=Path("out.mp4"),
            options=RenderOptions(),
            has_audio=True,
            subtitle_path=None,
        )


# --- Caption cues and SRT ------------------------------------------------


def test_build_caption_cues_projects_and_clips() -> None:
    segments = [
        TranscriptSegment(start=5.0, end=12.0, text="before and inside"),
        TranscriptSegment(start=20.0, end=25.0, text="fully inside"),
        TranscriptSegment(start=61.0, end=65.0, text="after"),
    ]
    cues = build_caption_cues(segments, 10.0, 60.0)
    assert [c.text for c in cues] == ["before and inside", "fully inside"]
    assert cues[0].start == 0.0  # clipped to clip start
    assert cues[0].end == 2.0
    assert cues[1].start == 10.0


def test_build_caption_cues_splits_long_segments_into_two_line_cues() -> None:
    """A long segment becomes several 1-2 line cues that still cover its time."""
    segments = [
        TranscriptSegment(
            start=10.0,
            end=16.0,
            text="Well, see, I got drunk, and then got my picture taken, so that way",
        )
    ]
    cues = build_caption_cues(segments, 10.0, 20.0)

    assert len(cues) > 1
    for cue in cues:
        # Every cue is at most two display lines wide.
        assert len(wrap_caption_text(cue.text, 18)) <= CAPTION_MAX_LINES
        assert 0.0 <= cue.start < cue.end <= 6.0
    # No word is invented, dropped, or reordered.
    assert " ".join(cue.text for cue in cues) == segments[0].text
    # The chunks tile the segment exactly: same start, same end, no gaps.
    assert cues[0].start == 0.0
    assert cues[-1].end == 6.0
    for previous, following in zip(cues, cues[1:]):
        assert previous.end == following.start


def test_build_caption_cues_shares_time_by_text_length() -> None:
    """Longer chunks get proportionally more of the segment's time."""
    text = "aaaa bbbb cccc dddd eeee ffff gggg hhhh"
    segments = [TranscriptSegment(start=0.0, end=6.0, text=text)]
    cues = build_caption_cues(segments, 0.0, 6.0)

    assert len(cues) == 2
    first, second = cues
    assert " ".join(cue.text for cue in cues) == text
    # One time span per chunk, sized by that chunk's share of the characters.
    assert (first.start, second.end) == (0.0, 6.0)
    assert second.start == first.end
    expected_ratio = len(first.text) / len(second.text)
    ratio = (first.end - first.start) / (second.end - second.start)
    assert ratio == pytest.approx(expected_ratio, rel=0.02)


def test_build_caption_cues_keeps_short_segments_as_one_cue() -> None:
    segments = [TranscriptSegment(start=0.0, end=2.0, text="short enough")]
    cues = build_caption_cues(segments, 0.0, 10.0)
    assert len(cues) == 1
    assert cues[0].text == "short enough"
    assert (cues[0].start, cues[0].end) == (0.0, 2.0)


def test_build_caption_cues_merges_chunks_too_short_to_read() -> None:
    """A cramped segment keeps every word and never produces flash-length cues."""
    text = "wonderfully beautifully interestingly deliciously"
    segments = [TranscriptSegment(start=0.0, end=1.2, text=text)]
    cues = build_caption_cues(segments, 0.0, 1.2)
    assert len(cues) == 1
    assert cues[0].text == text
    assert (cues[0].start, cues[0].end) == (0.0, 1.2)


def test_build_caption_cues_respects_the_wrap_width_argument() -> None:
    segments = [TranscriptSegment(start=0.0, end=4.0, text="alpha beta gamma delta")]
    wide = build_caption_cues(segments, 0.0, 4.0, max_chars_per_line=40)
    narrow = build_caption_cues(segments, 0.0, 4.0, max_chars_per_line=8)
    assert len(wide) == 1
    assert len(narrow) > 1


def test_format_srt_timestamp() -> None:
    assert format_srt_timestamp(0) == "00:00:00,000"
    assert format_srt_timestamp(3661.5) == "01:01:01,500"


def test_write_srt_roundtrip(tmp_path: Path) -> None:
    cues = [CaptionCue(start=0.0, end=2.5, text="Hello\nworld")]
    dest = write_srt(cues, tmp_path / "caps.srt")
    content = dest.read_text()
    assert "00:00:00,000 --> 00:00:02,500" in content
    # Newlines inside a cue are collapsed so SRT structure is preserved.
    assert "Hello world" in content


# --- render_clip behavior ------------------------------------------------


def test_refuses_to_overwrite_source(tmp_path: Path) -> None:
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"data")
    with pytest.raises(InvalidRenderRequestError) as exc:
        render_clip(src, 0.0, 5.0, src, source_info=_info())
    assert "overwrite" in str(exc.value).lower()


def test_missing_source_rejected(tmp_path: Path) -> None:
    with pytest.raises(InvalidRenderRequestError):
        render_clip(tmp_path / "nope.mp4", 0.0, 5.0, tmp_path / "out.mp4")


def test_end_beyond_source_rejected(tmp_path: Path) -> None:
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"data")
    with pytest.raises(InvalidRenderRequestError):
        render_clip(src, 0.0, 100.0, tmp_path / "out.mp4", source_info=_info(duration=60.0))


def test_ffmpeg_failure_raises_render_error(monkeypatch, tmp_path: Path) -> None:
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"data")
    monkeypatch.setattr(rd, "run_ffmpeg", lambda *a, **k: _completed(returncode=1, stderr="bad filter"))
    with pytest.raises(RenderError) as exc:
        render_clip(src, 1.0, 11.0, tmp_path / "out.mp4", source_info=_info())
    assert "bad filter" in str(exc.value) or "exit 1" in str(exc.value)


def test_ffmpeg_timeout_maps_to_render_error(monkeypatch, tmp_path: Path) -> None:
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"data")

    def boom(*a, **k):
        raise MediaToolTimeoutError("too slow")

    monkeypatch.setattr(rd, "run_ffmpeg", boom)
    with pytest.raises(RenderError):
        render_clip(src, 1.0, 11.0, tmp_path / "out.mp4", source_info=_info())


def test_missing_output_file_raises(monkeypatch, tmp_path: Path) -> None:
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"data")
    monkeypatch.setattr(rd, "run_ffmpeg", lambda *a, **k: _completed())
    with pytest.raises(RenderOutputError):
        render_clip(src, 1.0, 11.0, tmp_path / "out.mp4", source_info=_info())


def test_invalid_output_geometry_raises(monkeypatch, tmp_path: Path) -> None:
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"data")
    out = tmp_path / "out.mp4"

    def fake_run(*a, **k):
        out.write_bytes(b"rendered")
        return _completed()

    monkeypatch.setattr(rd, "run_ffmpeg", fake_run)
    # Wrong geometry on probe.
    monkeypatch.setattr(
        rd,
        "probe_media",
        lambda p: MediaInfo(path=Path(p), duration=10.0, width=640, height=480, has_video=True, has_audio=True),
    )
    with pytest.raises(RenderOutputError):
        render_clip(src, 1.0, 11.0, out, source_info=_info())


def test_successful_render_returns_result(monkeypatch, tmp_path: Path) -> None:
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"data")
    out = tmp_path / "out.mp4"

    def fake_run(*a, **k):
        out.write_bytes(b"rendered")
        return _completed()

    monkeypatch.setattr(rd, "run_ffmpeg", fake_run)
    monkeypatch.setattr(
        rd,
        "probe_media",
        lambda p: MediaInfo(path=Path(p), duration=10.0, width=1080, height=1920, has_video=True, has_audio=True),
    )
    result = render_clip(src, 1.0, 11.0, out, source_info=_info())
    assert result.output_path == out
    assert result.width == 1080 and result.height == 1920
    assert result.captions_burned is False


def test_burn_captions_without_support_raises(monkeypatch, tmp_path: Path) -> None:
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"data")
    monkeypatch.setattr(rd, "ffmpeg_has_filter", lambda name, **kwargs: False)
    with pytest.raises(CaptionBurnUnsupportedError):
        render_clip(
            src,
            1.0,
            11.0,
            tmp_path / "out.mp4",
            options=RenderOptions(burn_captions=True),
            caption_cues=[CaptionCue(start=0.0, end=1.0, text="hi")],
            source_info=_info(),
        )


def test_burn_captions_without_cues_raises(tmp_path: Path) -> None:
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"data")
    with pytest.raises(InvalidRenderRequestError):
        render_clip(
            src,
            1.0,
            11.0,
            tmp_path / "out.mp4",
            options=RenderOptions(burn_captions=True),
            caption_cues=[],
            source_info=_info(),
        )


def test_srt_sidecar_written_even_without_burn(monkeypatch, tmp_path: Path) -> None:
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"data")
    out = tmp_path / "out.mp4"

    def fake_run(*a, **k):
        out.write_bytes(b"rendered")
        return _completed()

    monkeypatch.setattr(rd, "run_ffmpeg", fake_run)
    monkeypatch.setattr(
        rd,
        "probe_media",
        lambda p: MediaInfo(path=Path(p), duration=10.0, width=1080, height=1920, has_video=True, has_audio=True),
    )
    result = render_clip(
        src,
        1.0,
        11.0,
        out,
        caption_cues=[CaptionCue(start=0.0, end=2.0, text="hello")],
        source_info=_info(),
    )
    assert result.caption_path is not None
    assert result.caption_path.exists()
    assert result.captions_burned is False


def test_render_uses_no_shell(monkeypatch, tmp_path: Path) -> None:
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"data")
    out = tmp_path / "out.mp4"
    captured: dict = {}

    def fake_run(args, **kwargs):
        captured["args"] = args
        captured["shell"] = kwargs.get("shell", False)
        out.write_bytes(b"rendered")
        return _completed()

    monkeypatch.setattr(rd, "run_ffmpeg", fake_run)
    monkeypatch.setattr(
        rd,
        "probe_media",
        lambda p: MediaInfo(path=Path(p), duration=10.0, width=1080, height=1920, has_video=True, has_audio=True),
    )
    render_clip(src, 1.0, 11.0, out, source_info=_info())
    assert isinstance(captured["args"], list)
    assert captured["shell"] is False


# --- Caption burn-in wiring ----------------------------------------------


def _render_env(monkeypatch, out: Path, captured: dict) -> None:
    """Capture argv and fake a successful, correctly sized render."""

    def fake_run(args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        out.write_bytes(b"rendered")
        return _completed()

    monkeypatch.setattr(rd, "run_ffmpeg", fake_run)
    monkeypatch.setattr(
        rd,
        "probe_media",
        lambda p: MediaInfo(
            path=Path(p), duration=10.0, width=1080, height=1920, has_video=True, has_audio=True
        ),
    )


def _cues() -> list[CaptionCue]:
    return [CaptionCue(start=0.0, end=2.0, text="hello")]


def test_burn_captions_invokes_subtitles_filter(monkeypatch, tmp_path: Path) -> None:
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"data")
    out = tmp_path / "out.mp4"
    captured: dict = {}
    _render_env(monkeypatch, out, captured)
    monkeypatch.setattr(rd, "ffmpeg_has_filter", lambda name, **kw: True)

    result = render_clip(
        src,
        1.0,
        11.0,
        out,
        options=RenderOptions(burn_captions=True),
        caption_cues=_cues(),
        source_info=_info(),
    )

    vf = captured["args"][captured["args"].index("-vf") + 1]
    assert "subtitles=filename=" in vf
    # The subtitles filter is appended to the vertical chain, in one argv element.
    assert vf.count("subtitles=filename=") == 1
    assert "crop=1080:1920" in vf and ",subtitles=filename=" in vf
    assert result.captions_burned is True
    # The SRT remains a separate artifact even when burned in.
    assert result.caption_path is not None and result.caption_path.exists()


def test_burn_captions_uses_resolved_subtitle_path(monkeypatch, tmp_path: Path) -> None:
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"data")
    out = tmp_path / "out.mp4"
    captured: dict = {}
    _render_env(monkeypatch, out, captured)
    monkeypatch.setattr(rd, "ffmpeg_has_filter", lambda name, **kw: True)

    render_clip(
        src,
        1.0,
        11.0,
        out,
        options=RenderOptions(burn_captions=True),
        caption_cues=_cues(),
        source_info=_info(),
    )

    vf = captured["args"][captured["args"].index("-vf") + 1]
    expected = str(out.with_suffix(".srt").resolve())
    assert expected in vf


def test_burn_captions_passes_ffmpeg_path_to_capability_check(monkeypatch, tmp_path: Path) -> None:
    """The capability check must inspect the binary that performs the render."""
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"data")
    out = tmp_path / "out.mp4"
    captured: dict = {}
    _render_env(monkeypatch, out, captured)

    seen: dict = {}

    def fake_has_filter(name, *, ffmpeg_path=None, **kwargs):
        seen["name"] = name
        seen["ffmpeg_path"] = ffmpeg_path
        return True

    monkeypatch.setattr(rd, "ffmpeg_has_filter", fake_has_filter)

    render_clip(
        src,
        1.0,
        11.0,
        out,
        options=RenderOptions(burn_captions=True),
        caption_cues=_cues(),
        source_info=_info(),
        ffmpeg_path="/opt/custom/ffmpeg",
    )

    assert seen == {"name": "subtitles", "ffmpeg_path": "/opt/custom/ffmpeg"}
    assert captured["kwargs"]["ffmpeg_path"] == "/opt/custom/ffmpeg"


def test_srt_sidecar_uses_the_resolved_wrap_width(monkeypatch, tmp_path: Path) -> None:
    """The sidecar and the burned captions must wrap at the same width."""
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"data")
    out = tmp_path / "out.mp4"
    captured: dict = {}
    _render_env(monkeypatch, out, captured)
    # The fake render reports the square geometry these options request.
    monkeypatch.setattr(
        rd,
        "probe_media",
        lambda p: MediaInfo(
            path=Path(p), duration=10.0, width=1080, height=1080, has_video=True, has_audio=True
        ),
    )

    seen: dict = {}

    def fake_write_srt(cues, dest, *, max_chars_per_line=None):
        seen["max_chars_per_line"] = max_chars_per_line
        return write_srt(cues, dest)

    monkeypatch.setattr(rd, "write_srt", fake_write_srt)

    render_clip(
        src,
        1.0,
        11.0,
        out,
        options=RenderOptions(width=1080, height=1080),
        caption_cues=_cues(),
        source_info=_info(),
    )

    assert seen["max_chars_per_line"] == caption_style_metrics(
        RenderOptions(width=1080, height=1080)
    )["max_chars_per_line"]


def test_without_burn_captions_no_subtitles_filter(monkeypatch, tmp_path: Path) -> None:
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"data")
    out = tmp_path / "out.mp4"
    captured: dict = {}
    _render_env(monkeypatch, out, captured)

    result = render_clip(
        src,
        1.0,
        11.0,
        out,
        options=RenderOptions(burn_captions=False),
        caption_cues=_cues(),
        source_info=_info(),
    )

    assert "subtitles" not in " ".join(captured["args"])
    assert result.captions_burned is False
    # Disabled burn-in still writes the sidecar.
    assert result.caption_path is not None and result.caption_path.exists()


def test_burn_captions_missing_subtitle_file_fails_safely(monkeypatch, tmp_path: Path) -> None:
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"data")
    out = tmp_path / "out.mp4"
    monkeypatch.setattr(rd, "ffmpeg_has_filter", lambda name, **kw: True)
    # Pretend the SRT was written but vanished before rendering.
    monkeypatch.setattr(rd, "write_srt", lambda cues, dest, **kwargs: Path(dest))

    def must_not_run(*args, **kwargs):
        raise AssertionError("ffmpeg must not run with a missing subtitle file")

    monkeypatch.setattr(rd, "run_ffmpeg", must_not_run)

    with pytest.raises(InvalidRenderRequestError) as exc:
        render_clip(
            src,
            1.0,
            11.0,
            out,
            options=RenderOptions(burn_captions=True),
            caption_cues=_cues(),
            source_info=_info(),
        )
    assert "missing" in str(exc.value).lower()
    assert not out.exists()


def test_burn_captions_empty_subtitle_file_fails_safely(monkeypatch, tmp_path: Path) -> None:
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"data")
    out = tmp_path / "out.mp4"
    monkeypatch.setattr(rd, "ffmpeg_has_filter", lambda name, **kw: True)

    def write_empty(cues, dest, **kwargs):
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("", encoding="utf-8")
        return dest

    monkeypatch.setattr(rd, "write_srt", write_empty)

    def must_not_run(*args, **kwargs):
        raise AssertionError("ffmpeg must not run with a cue-less subtitle file")

    monkeypatch.setattr(rd, "run_ffmpeg", must_not_run)

    with pytest.raises(InvalidRenderRequestError) as exc:
        render_clip(
            src,
            1.0,
            11.0,
            out,
            options=RenderOptions(burn_captions=True),
            caption_cues=_cues(),
            source_info=_info(),
        )
    assert "no usable cues" in str(exc.value)
    assert not out.exists()


def test_validate_subtitle_file_missing(tmp_path: Path) -> None:
    with pytest.raises(InvalidRenderRequestError):
        validate_subtitle_file(tmp_path / "nope.srt")


def test_validate_subtitle_file_empty_and_whitespace(tmp_path: Path) -> None:
    empty = tmp_path / "empty.srt"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(InvalidRenderRequestError):
        validate_subtitle_file(empty)

    blank = tmp_path / "blank.srt"
    blank.write_text("\n\n", encoding="utf-8")
    with pytest.raises(InvalidRenderRequestError):
        validate_subtitle_file(blank)


def test_validate_subtitle_file_accepts_valid_srt(tmp_path: Path) -> None:
    good = tmp_path / "good.srt"
    good.write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")
    assert validate_subtitle_file(good) == good.resolve()


def test_subtitle_filter_arg_keeps_spaces_and_escapes_specials() -> None:
    chain = build_video_filter(RenderOptions(), Path("/tmp/sub dir/a b:c.srt"))
    # Colon and space handling: colon escaped, space preserved literally.
    assert "subtitles=filename=/tmp/sub dir/a b\\:c.srt" in chain
    escaped = escape_filter_path("/tmp/sub dir/a b:c.srt")
    assert escaped == "/tmp/sub dir/a b\\:c.srt"


# --- Caption styling ------------------------------------------------------


def test_caption_metrics_are_scaled_to_the_output_resolution() -> None:
    """Style units stay constant while the pixels they map to scale."""
    default = caption_style_metrics(RenderOptions())

    # 1080x1920: libass scales 1 unit to height/288 (vertical) and width/384
    # (horizontal), so these units are the intended pixel fractions.
    assert default["font_size"] == 19
    assert default["margin_v"] == 52
    assert default["margin_h"] == 27
    assert default["max_chars_per_line"] == 14
    assert default["font_size"] * 1920 / 288 == pytest.approx(126.7, abs=0.1)
    assert default["margin_v"] * 1920 / 288 == pytest.approx(346.7, abs=0.1)
    assert default["margin_h"] * 1080 / 384 == pytest.approx(75.9, abs=0.1)

    # The same 9:16 aspect at half the resolution keeps every value, so the
    # rendered captions are proportionally identical.
    half = caption_style_metrics(RenderOptions(width=720, height=1280))
    assert half == default

    # A different aspect ratio changes how much text fits between the margins.
    square = caption_style_metrics(RenderOptions(width=1080, height=1080))
    assert square["max_chars_per_line"] > default["max_chars_per_line"]


def test_caption_metrics_fit_resolved_lines_in_the_safe_area() -> None:
    """A pre-wrapped line must fit between the horizontal margins."""
    metrics = caption_style_metrics(RenderOptions())
    margin_px = metrics["margin_h"] * 1080 / 384
    usable_px = 1080 - 2 * margin_px
    em_px = metrics["font_size"] * 1920 / 288

    # The wrap budget uses a conservative advance, so a full line of average
    # text stays inside the box (that is what keeps cues at one or two lines).
    assert metrics["max_chars_per_line"] * 0.45 * em_px < usable_px


def test_caption_style_is_readable_white_on_black_with_safe_margins() -> None:
    style = dict(
        part.split("=", 1) for part in build_caption_style(RenderOptions()).split(",")
    )

    assert style["PrimaryColour"] == "&H00FFFFFF"  # opaque white text
    assert style["OutlineColour"] == "&H00000000"  # solid black outline
    assert style["BackColour"].startswith("&H") and style["BackColour"].endswith("000000")
    assert style["BorderStyle"] == "1"
    assert float(style["Outline"]) > 0
    assert float(style["Shadow"]) > 0
    # A soft (semi-transparent) shadow rather than a hard copy of the text.
    assert style["BackColour"] not in ("&H00000000", "&HFF000000")
    # Bottom-centred, lifted off the bottom edge and inset from both sides.
    assert style["Alignment"] == "2"
    assert float(style["MarginV"]) > 0
    assert float(style["MarginL"]) > 0 and style["MarginL"] == style["MarginR"]
    assert style["WrapStyle"] == "0"


def test_caption_style_scales_with_the_output_height() -> None:
    """Doubling the output keeps the units (and so the proportions) identical."""
    small = caption_style_metrics(RenderOptions(width=1080, height=1920))
    large = caption_style_metrics(RenderOptions(width=2160, height=3840))
    assert small == large

    # The same script units resolve to twice the pixels on the larger frame:
    # that is how the styling scales to the output resolution.
    small_px = small["font_size"] * 1920 / 288
    large_px = large["font_size"] * 3840 / 288
    assert large_px == pytest.approx(small_px * 2)


def test_burn_in_filter_carries_escaped_style() -> None:
    chain = build_video_filter(RenderOptions(burn_captions=True), Path("/tmp/caps.srt"))
    assert ":force_style=" in chain

    # The graph separator must not be swallowed by the style value: every comma
    # and equals sign inside the style is escaped, and the style is present.
    head, _, style = chain.partition(":force_style=")
    assert style.replace("\\,", "").count(",") == 0  # no bare separators
    assert "FontSize\\=19" in style
    assert "MarginV\\=52" in style
    assert "MarginL\\=27" in style
    assert "PrimaryColour\\=&H00FFFFFF" in style
    assert "Alignment\\=2" in style
    # Only the filter chain's own separators remain unescaped before the filter.
    assert head.count(",") == 3  # scale, crop, fps


# --- Caption wrapping ----------------------------------------------------


def test_wrap_caption_text_keeps_short_text_on_one_line() -> None:
    assert wrap_caption_text("Hello there", 18) == ["Hello there"]


def test_wrap_caption_text_collapses_whitespace_and_newlines() -> None:
    assert wrap_caption_text("  Hello\n\n  world  ", 18) == ["Hello world"]


def test_wrap_caption_text_returns_no_lines_for_blank_text() -> None:
    assert wrap_caption_text("", 18) == []
    assert wrap_caption_text("   \n ", 18) == []


def test_wrap_caption_text_wraps_at_word_boundaries_within_budget() -> None:
    text = "Well, see, I got drunk, and then got my picture taken,"
    lines = wrap_caption_text(text, 18)
    assert len(lines) > 1
    assert all(len(line) <= 18 for line in lines)
    # Wrapping only regroups words: nothing is added, dropped, or reordered.
    assert " ".join(lines) == text
    assert all(line == line.strip() and "  " not in line for line in lines)


def test_wrap_caption_text_hard_splits_a_word_longer_than_the_budget() -> None:
    lines = wrap_caption_text("supercalifragilisticexpialidocious now", 12)
    assert lines == ["supercalifra", "gilisticexpi", "alidocious", "now"]


def test_wrap_caption_text_never_exceeds_the_budget() -> None:
    text = " ".join(["antidisestablishmentarianism"] * 3)
    for width in (5, 8, 16):
        assert all(len(line) <= width for line in wrap_caption_text(text, width))


def test_write_srt_wraps_a_cue_onto_two_lines(tmp_path: Path) -> None:
    cues = [CaptionCue(start=0.0, end=3.0, text="drunk, and then got my picture")]
    content = write_srt(
        cues, tmp_path / "caps.srt", max_chars_per_line=18
    ).read_text(encoding="utf-8")
    assert content == (
        "1\n"
        "00:00:00,000 --> 00:00:03,000\n"
        "drunk, and then\n"
        "got my picture\n"
    )


def test_write_srt_respects_an_explicit_wrap_width(tmp_path: Path) -> None:
    cues = [CaptionCue(start=0.0, end=1.0, text="one two three four five")]
    narrow = write_srt(cues, tmp_path / "narrow.srt", max_chars_per_line=7)
    assert "one two\nthree\nfour\nfive" in narrow.read_text(encoding="utf-8")

    wide = write_srt(cues, tmp_path / "wide.srt", max_chars_per_line=40)
    assert "\none two three four five\n" in wide.read_text(encoding="utf-8")



def test_srt_timestamps_are_clip_relative(tmp_path: Path) -> None:
    """A clip taken 30s into the source starts its captions at 00:00:00,000."""
    segments = [TranscriptSegment(start=30.0, end=32.5, text="mid video")]
    cues = build_caption_cues(segments, 30.0, 40.0)
    assert cues[0].start == 0.0
    dest = write_srt(cues, tmp_path / "clip.srt")
    assert dest.read_text(encoding="utf-8").startswith(
        "1\n00:00:00,000 --> 00:00:02,500\n"
    )


# --- Phase 3.2: per-clip framing -----------------------------------------


def _framing(strategy: str = "fill_crop", **overrides):
    from app.services.framing import ClipFraming

    return ClipFraming(strategy=strategy, **overrides)


def test_framing_requires_source_dimensions() -> None:
    options = RenderOptions(framing=_framing())
    with pytest.raises(InvalidRenderRequestError) as exc:
        build_video_filter(options, None)
    assert "source dimensions" in str(exc.value)


def test_fill_crop_framing_chain_crops_once_then_scales() -> None:
    chain = build_video_filter(
        RenderOptions(framing=_framing()), None, source_size=(1920, 1080)
    )
    assert chain == "crop=608:1080:656:0,scale=1080:1920,fps=30"
    assert chain.count("crop=") == 1
    assert "force_original_aspect_ratio" not in chain


def test_subject_crop_framing_chain_uses_the_focal_point() -> None:
    chain = build_video_filter(
        RenderOptions(framing=_framing("subject_crop", focal_x=0.2, focal_y=0.5)),
        None,
        source_size=(1920, 1080),
    )
    assert chain == "crop=608:1080:80:0,scale=1080:1920,fps=30"


def test_fit_pad_framing_chain_keeps_the_whole_frame() -> None:
    chain = build_video_filter(
        RenderOptions(framing=_framing("fit_pad")), None, source_size=(1920, 1080)
    )
    assert chain == "scale=1080:608,pad=1080:1920:0:656,fps=30"


def test_framing_overrides_the_request_strategy_without_double_cropping() -> None:
    """Gemini's framing is the geometry: the request strategy is not applied."""
    chain = build_video_filter(
        RenderOptions(strategy="pad", framing=_framing("subject_crop", focal_x=0.9)),
        None,
        source_size=(1920, 1080),
    )
    assert chain.startswith("crop=")
    assert "pad=" not in chain
    assert chain.count("crop=") == 1


def test_no_framing_keeps_the_documented_legacy_chains() -> None:
    crop = build_video_filter(RenderOptions(strategy="crop"), None, source_size=(1920, 1080))
    pad = build_video_filter(RenderOptions(strategy="pad"), None, source_size=(1920, 1080))
    assert crop == "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=30"
    assert pad == (
        "scale=1080:1920:force_original_aspect_ratio=decrease,"
        "pad=1080:1920:(ow-iw)/2:(oh-ih)/2,fps=30"
    )


def test_framing_chain_keeps_captions_appended_once() -> None:
    chain = build_video_filter(
        RenderOptions(burn_captions=True, framing=_framing("subject_crop", focal_x=0.3)),
        Path("/tmp/caps.srt"),
        source_size=(1920, 1080),
    )
    assert chain.count("subtitles=filename=") == 1
    assert chain.index("crop=") < chain.index("subtitles=filename=")


def test_build_args_forwards_the_framing_to_the_filter() -> None:
    args = build_ffmpeg_args(
        source=Path("src.mp4"),
        start=0.0,
        end=6.0,
        output_path=Path("out.mp4"),
        options=RenderOptions(framing=_framing("fit_pad")),
        has_audio=True,
        subtitle_path=None,
        source_size=(1080, 1080),
    )
    chain = args[args.index("-vf") + 1]
    assert chain == "scale=1080:1080,pad=1080:1920:0:420,fps=30"


def test_invalid_framing_geometry_is_rejected() -> None:
    # An odd target width cannot be encoded as yuv420p, so the chain is refused
    # rather than silently producing a misaligned crop.
    with pytest.raises(InvalidRenderRequestError):
        build_video_filter(
            RenderOptions(width=1081, framing=_framing()), None, source_size=(1920, 1080)
        )


def test_render_clip_applies_the_framing_and_reports_the_geometry(
    monkeypatch, tmp_path: Path
) -> None:
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"data")
    out = tmp_path / "out.mp4"
    captured: dict = {}
    _render_env(monkeypatch, out, captured)

    result = render_clip(
        src,
        0.0,
        10.0,
        out,
        options=RenderOptions(framing=_framing("subject_crop", focal_x=0.2, focal_y=0.5)),
        source_info=_info(),
    )

    chain = captured["args"][captured["args"].index("-vf") + 1]
    assert chain == "crop=404:720:54:0,scale=1080:1920,fps=30"
    assert result.framing is not None
    assert result.framing.strategy == "subject_crop"
    assert result.crop_geometry is not None
    assert result.crop_geometry.to_dict()["crop"] == [404, 720, 54, 0]


def test_render_clip_with_framing_needs_known_source_dimensions(
    monkeypatch, tmp_path: Path
) -> None:
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"data")
    out = tmp_path / "out.mp4"
    captured: dict = {}
    _render_env(monkeypatch, out, captured)

    unknown = MediaInfo(
        path=src, duration=60.0, width=None, height=None, has_video=True, has_audio=True
    )
    with pytest.raises(InvalidRenderRequestError):
        render_clip(
            src,
            0.0,
            10.0,
            out,
            options=RenderOptions(framing=_framing()),
            source_info=unknown,
        )


def test_render_logs_the_framing_numbers_only(monkeypatch, tmp_path: Path, caplog) -> None:
    import logging

    src = tmp_path / "clip.mp4"
    src.write_bytes(b"data")
    out = tmp_path / "out.mp4"
    captured: dict = {}
    _render_env(monkeypatch, out, captured)

    with caplog.at_level(logging.INFO, logger="app.services.renderer"):
        render_clip(
            src,
            0.0,
            10.0,
            out,
            options=RenderOptions(framing=_framing("subject_crop", focal_x=0.2)),
            source_info=_info(),
        )

    assert "Applied clip framing" in caplog.text
    assert "subject_crop" in caplog.text
    assert "crop=404x720+54+0" in caplog.text
