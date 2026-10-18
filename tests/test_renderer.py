"""Tests for the renderer. No real ffmpeg/ffprobe processes are spawned."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from app.services import renderer as rd
from app.services.media import MediaInfo, MediaToolTimeoutError
from app.services.renderer import (
    CaptionBurnUnsupportedError,
    CaptionCue,
    InvalidRenderRequestError,
    RenderOptions,
    RenderOutputError,
    RenderError,
    build_caption_cues,
    build_ffmpeg_args,
    build_video_filter,
    escape_filter_path,
    format_srt_timestamp,
    render_clip,
    validate_subtitle_file,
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
    monkeypatch.setattr(rd, "write_srt", lambda cues, dest: Path(dest))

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

    def write_empty(cues, dest):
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
    assert chain.endswith("subtitles=filename=/tmp/sub dir/a b\\:c.srt")
    escaped = escape_filter_path("/tmp/sub dir/a b:c.srt")
    assert escaped == "/tmp/sub dir/a b\\:c.srt"


def test_srt_timestamps_are_clip_relative(tmp_path: Path) -> None:
    """A clip taken 30s into the source starts its captions at 00:00:00,000."""
    segments = [TranscriptSegment(start=30.0, end=32.5, text="mid video")]
    cues = build_caption_cues(segments, 30.0, 40.0)
    assert cues[0].start == 0.0
    dest = write_srt(cues, tmp_path / "clip.srt")
    assert dest.read_text(encoding="utf-8").startswith(
        "1\n00:00:00,000 --> 00:00:02,500\n"
    )
