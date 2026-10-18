"""Unit tests for the bounded frame sampler (no real ffmpeg needed)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from app.services import frame_sampler
from app.services.frame_sampler import (
    MAX_FRAME_BYTES,
    MAX_FRAMES_PER_CLIP,
    SampledFrame,
    sample_clip_frames,
    sample_timestamps,
)

JPEG = b"\xff\xd8" + b"\x00" * 64 + b"\xff\xd9"


class _Runner:
    """Records the argv of every ffmpeg call and returns canned output."""

    def __init__(self, stdout: bytes = JPEG, returncode: int = 0, error=None):
        self.stdout = stdout
        self.returncode = returncode
        self.error = error
        self.calls: list[list[str]] = []

    def __call__(self, args, *, timeout, ffmpeg_path=None):
        self.calls.append(list(args))
        if self.error is not None:
            raise self.error
        return subprocess.CompletedProcess(args=args, returncode=self.returncode,
                                           stdout=self.stdout, stderr=b"")


def _patch(monkeypatch: pytest.MonkeyPatch, runner: _Runner) -> None:
    monkeypatch.setattr(frame_sampler, "run_ffmpeg_bytes", runner)


# --- timestamps ------------------------------------------------------------


def test_timestamps_are_evenly_spaced_and_strictly_inside_the_clip() -> None:
    stamps = sample_timestamps(10.0, 20.0)
    assert len(stamps) == MAX_FRAMES_PER_CLIP
    assert all(10.0 < t < 20.0 for t in stamps)
    assert stamps == sorted(stamps)
    assert stamps == [11.667, 15.0, 18.333]


def test_timestamps_are_bounded_by_the_requested_maximum() -> None:
    assert len(sample_timestamps(0.0, 60.0, max_frames=1)) == 1
    assert len(sample_timestamps(0.0, 60.0, max_frames=2)) == 2


def test_timestamps_handle_degenerate_clips() -> None:
    assert sample_timestamps(5.0, 5.0) == []
    assert sample_timestamps(6.0, 5.0) == []
    assert sample_timestamps(0.0, 10.0, max_frames=0) == []


# --- sampling --------------------------------------------------------------


def test_sampling_extracts_one_still_per_timestamp(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = _Runner()
    _patch(monkeypatch, runner)

    frames = sample_clip_frames(Path("source.mp4"), 0.0, 9.0)

    assert len(frames) == MAX_FRAMES_PER_CLIP
    assert all(isinstance(frame, SampledFrame) for frame in frames)
    assert all(frame.jpeg == JPEG for frame in frames)
    assert [frame.timestamp for frame in frames] == sample_timestamps(0.0, 9.0)


def test_sampling_uses_a_bounded_argv(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = _Runner()
    _patch(monkeypatch, runner)

    sample_clip_frames(Path("source.mp4"), 1.0, 4.0, max_frames=1, max_width=320)

    args = runner.calls[0]
    assert args[args.index("-ss") + 1] == "2.500"
    assert args[args.index("-frames:v") + 1] == "1"
    assert args[args.index("-vf") + 1] == "scale=320:-2"
    assert args[-1] == "pipe:1"
    assert "-an" in args


def test_sampling_skips_frames_that_are_not_jpeg(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch(monkeypatch, _Runner(stdout=b"not an image"))
    assert sample_clip_frames(Path("s.mp4"), 0.0, 9.0) == []


def test_sampling_skips_a_failed_ffmpeg_run(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch(monkeypatch, _Runner(stdout=b"", returncode=1))
    assert sample_clip_frames(Path("s.mp4"), 0.0, 9.0) == []


def test_sampling_drops_oversized_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch(monkeypatch, _Runner(stdout=JPEG + b"\x00" * MAX_FRAME_BYTES))
    assert sample_clip_frames(Path("s.mp4"), 0.0, 9.0) == []


def test_sampling_never_raises_on_a_media_tool_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.services.media import MediaToolTimeoutError

    _patch(monkeypatch, _Runner(error=MediaToolTimeoutError("timed out")))
    assert sample_clip_frames(Path("s.mp4"), 0.0, 9.0) == []


def test_sampler_never_asks_for_more_than_the_frame_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _Runner()
    _patch(monkeypatch, runner)

    frames = sample_clip_frames(Path("s.mp4"), 0.0, 30.0, max_frames=2)

    assert len(frames) == 2
    assert len(runner.calls) == 2
