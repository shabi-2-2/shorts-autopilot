"""Tests for the ffmpeg/ffprobe helper layer using mocks. No real processes."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from app.services import media
from app.services.media import (
    FFmpegNotFoundError,
    FFprobeNotFoundError,
    MediaProbeError,
    MediaToolTimeoutError,
    probe_media,
    resolve_ffmpeg,
    resolve_ffprobe,
)


def _completed(
    stdout: str = "", stderr: str = "", returncode: int = 0
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        args=["ffmpeg"], returncode=returncode, stdout=stdout, stderr=stderr
    )


PROBE_JSON = json.dumps(
    {
        "streams": [
            {"codec_type": "video", "width": 1280, "height": 720},
            {"codec_type": "audio", "sample_rate": "44100"},
        ],
        "format": {"duration": "12.5"},
    }
)


# --- Tool resolution -----------------------------------------------------


def test_resolve_ffmpeg_uses_env_override(monkeypatch, tmp_path: Path) -> None:
    fake = tmp_path / "ffmpeg"
    fake.write_text("#!/bin/sh\n")
    monkeypatch.setenv("FFMPEG_PATH", str(fake))
    assert resolve_ffmpeg() == str(fake)


def test_resolve_ffmpeg_missing_override_raises(monkeypatch) -> None:
    monkeypatch.setenv("FFMPEG_PATH", "/no/such/ffmpeg")
    with pytest.raises(FFmpegNotFoundError):
        resolve_ffmpeg()


def test_resolve_ffmpeg_falls_back_to_which(monkeypatch) -> None:
    monkeypatch.delenv("FFMPEG_PATH", raising=False)
    monkeypatch.setattr(media.shutil, "which", lambda name: f"/usr/bin/{name}")
    assert resolve_ffmpeg() == "/usr/bin/ffmpeg"


def test_resolve_ffprobe_not_found_raises(monkeypatch) -> None:
    monkeypatch.delenv("FFPROBE_PATH", raising=False)
    monkeypatch.setattr(media.shutil, "which", lambda name: None)
    with pytest.raises(FFprobeNotFoundError):
        resolve_ffprobe()


# --- probe_media ---------------------------------------------------------


def test_probe_media_parses_streams(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(media, "run_ffprobe", lambda *a, **k: _completed(stdout=PROBE_JSON))
    info = probe_media(tmp_path / "clip.mp4")
    assert info.duration == 12.5
    assert (info.width, info.height) == (1280, 720)
    assert info.has_video and info.has_audio


def test_probe_media_nonzero_exit_raises(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        media, "run_ffprobe", lambda *a, **k: _completed(stderr="boom", returncode=1)
    )
    with pytest.raises(MediaProbeError):
        probe_media(tmp_path / "clip.mp4")


def test_probe_media_bad_json_raises(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(media, "run_ffprobe", lambda *a, **k: _completed(stdout="not json"))
    with pytest.raises(MediaProbeError):
        probe_media(tmp_path / "clip.mp4")


def test_probe_media_no_duration_raises(monkeypatch, tmp_path: Path) -> None:
    payload = json.dumps({"streams": [{"codec_type": "video"}], "format": {}})
    monkeypatch.setattr(media, "run_ffprobe", lambda *a, **k: _completed(stdout=payload))
    with pytest.raises(MediaProbeError):
        probe_media(tmp_path / "clip.mp4")


def test_probe_media_falls_back_to_stream_duration(monkeypatch, tmp_path: Path) -> None:
    payload = json.dumps(
        {
            "streams": [{"codec_type": "video", "duration": "7.25", "width": 100, "height": 50}],
            "format": {},
        }
    )
    monkeypatch.setattr(media, "run_ffprobe", lambda *a, **k: _completed(stdout=payload))
    info = probe_media(tmp_path / "clip.mp4")
    assert info.duration == 7.25


# --- run wrappers --------------------------------------------------------


def test_run_ffmpeg_timeout_raises(monkeypatch) -> None:
    def fake_run(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=1)

    monkeypatch.setattr(media.subprocess, "run", fake_run)
    with pytest.raises(MediaToolTimeoutError):
        media.run_ffmpeg(["-version"], timeout=1, ffmpeg_path="/usr/bin/ffmpeg")


def test_run_ffmpeg_uses_argument_list(monkeypatch) -> None:
    captured: dict = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["shell"] = kwargs.get("shell", False)
        return _completed()

    monkeypatch.setattr(media.subprocess, "run", fake_run)
    media.run_ffmpeg(["-i", "a b.mp4"], ffmpeg_path="/usr/bin/ffmpeg")
    assert isinstance(captured["cmd"], list)
    assert captured["cmd"][0] == "/usr/bin/ffmpeg"
    assert "a b.mp4" in captured["cmd"]
    # Explicitly guard against shell usage.
    assert captured["shell"] is False


# --- filter detection ----------------------------------------------------


def test_ffmpeg_has_filter_true(monkeypatch) -> None:
    listing = (
        " ... subtitles        V->V       Render text subtitles onto input video.\n"
    )
    monkeypatch.setattr(media, "run_ffmpeg", lambda *a, **k: _completed(stdout=listing))
    assert media.ffmpeg_has_filter("subtitles") is True


def test_ffmpeg_has_filter_false(monkeypatch) -> None:
    monkeypatch.setattr(media, "run_ffmpeg", lambda *a, **k: _completed(stdout=" .. scale\n"))
    assert media.ffmpeg_has_filter("subtitles") is False


# --- audio extraction ----------------------------------------------------


def test_extract_audio_success(monkeypatch, tmp_path: Path) -> None:
    dest = tmp_path / "audio.wav"

    def fake_run(args, **kwargs):
        dest.write_bytes(b"RIFF....WAVE")
        return _completed()

    monkeypatch.setattr(media, "run_ffmpeg", fake_run)
    result = media.extract_audio(tmp_path / "clip.mp4", dest)
    assert result == dest
    assert dest.stat().st_size > 0


def test_extract_audio_failure_raises(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        media, "run_ffmpeg", lambda *a, **k: _completed(stderr="err", returncode=1)
    )
    with pytest.raises(media.AudioExtractionError):
        media.extract_audio(tmp_path / "clip.mp4", tmp_path / "audio.wav")


def test_extract_audio_empty_output_raises(monkeypatch, tmp_path: Path) -> None:
    dest = tmp_path / "audio.wav"

    def fake_run(args, **kwargs):
        dest.write_bytes(b"")
        return _completed()

    monkeypatch.setattr(media, "run_ffmpeg", fake_run)
    with pytest.raises(media.AudioExtractionError):
        media.extract_audio(tmp_path / "clip.mp4", dest)
