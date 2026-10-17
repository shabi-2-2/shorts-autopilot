"""Pipeline orchestration tests using injected fakes. No real I/O processes."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config import AppPaths
from app.services.edit_planner import ClipPlan, EditPlan, EditPlanValidationError
from app.services.media import MediaInfo
from app.services.renderer import CaptionCue, RenderResult
from app.services.transcription import TranscriptSegment, TranscriptionResult
from app.services.video_pipeline import (
    STAGE_DONE,
    STAGE_PLANNING,
    STAGE_RENDERING,
    STAGE_TRANSCRIBING,
    STATUS_FAILED,
    STATUS_SUCCEEDED,
    JOB_STORE,
    JobStore,
    PipelineError,
    PipelineHooks,
    execute_pipeline,
    run_job,
)


def _paths(tmp_path: Path) -> AppPaths:
    return AppPaths(incoming_dir=tmp_path / "incoming", data_dir=tmp_path / "data")


def _source(tmp_path: Path) -> Path:
    src = tmp_path / "incoming" / "clip.mp4"
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_bytes(b"video-bytes")
    return src


def _transcript() -> TranscriptionResult:
    return TranscriptionResult(
        language="en",
        segments=(
            TranscriptSegment(start=0.0, end=10.0, text="Hello there"),
            TranscriptSegment(start=10.0, end=20.0, text="Second part"),
        ),
        model="ggml-base.en.bin",
    )


def _plan() -> EditPlan:
    return EditPlan(
        clips=(
            ClipPlan(
                start=1.0,
                end=11.0,
                hook="Hook A",
                title="Title A",
                rationale="Rationale A",
                caption="Caption A",
            ),
        ),
        source_duration=60.0,
        model="gemini-2.0-flash",
    )


def _hooks(
    tmp_path: Path,
    *,
    transcript: TranscriptionResult | None = None,
    plan_error: Exception | None = None,
    transcribe_error: Exception | None = None,
    render_error: Exception | None = None,
) -> PipelineHooks:
    def probe(source):
        return MediaInfo(
            path=Path(source), duration=60.0, width=1280, height=720, has_video=True, has_audio=True
        )

    def extract_audio(source, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"RIFF")
        return Path(dest)

    def transcribe(audio, config=None):
        if transcribe_error:
            raise transcribe_error
        return transcript or _transcript()

    def plan(segments, duration, settings=None, client=None):
        if plan_error:
            raise plan_error
        return _plan()

    def render(source, start, end, output, options=None, caption_cues=None, source_info=None):
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"clip")
        caption_path = output.with_suffix(".srt")
        caption_path.write_text("1\n", encoding="utf-8")
        return RenderResult(
            output_path=Path(output),
            caption_path=caption_path,
            width=1080,
            height=1920,
            duration=end - start,
            captions_burned=False,
        )

    if render_error:
        def render(source, start, end, output, options=None, caption_cues=None, source_info=None):
            raise render_error

    return PipelineHooks(
        probe=probe,
        extract_audio=extract_audio,
        transcribe=transcribe,
        plan=plan,
        render=render,
    )


# --- execute_pipeline ----------------------------------------------------


def test_pipeline_happy_path_writes_artifacts(tmp_path: Path) -> None:
    src = _source(tmp_path)
    paths = _paths(tmp_path)
    result = execute_pipeline("job1", src, paths=paths, hooks=_hooks(tmp_path))

    assert result.job_id == "job1"
    assert len(result.clips) == 1
    assert result.clips[0].title == "Title A"
    assert result.transcript_path.exists()
    assert result.plan_path.exists()
    assert result.clips[0].output_path.exists()


def test_pipeline_creates_caption_cues(tmp_path: Path) -> None:
    src = _source(tmp_path)
    captured: dict = {}

    hooks = _hooks(tmp_path)

    def render(source, start, end, output, options=None, caption_cues=None, source_info=None):
        captured["cues"] = caption_cues
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"clip")
        return RenderResult(
            output_path=Path(output),
            caption_path=None,
            width=1080,
            height=1920,
            duration=end - start,
            captions_burned=False,
        )

    hooks = PipelineHooks(
        probe=hooks.probe,
        extract_audio=hooks.extract_audio,
        transcribe=hooks.transcribe,
        plan=hooks.plan,
        render=render,
    )

    execute_pipeline("job2", src, paths=_paths(tmp_path), hooks=hooks)
    cues = captured["cues"]
    assert cues and isinstance(cues[0], CaptionCue)


def test_pipeline_probe_failure_recorded(tmp_path: Path) -> None:
    src = _source(tmp_path)

    def bad_probe(source):
        raise RuntimeError("cannot read")

    hooks = _hooks(tmp_path)
    hooks = PipelineHooks(
        probe=bad_probe,
        extract_audio=hooks.extract_audio,
        transcribe=hooks.transcribe,
        plan=hooks.plan,
        render=hooks.render,
    )
    with pytest.raises(PipelineError) as exc:
        execute_pipeline("job3", src, paths=_paths(tmp_path), hooks=hooks)
    assert exc.value.stage == "probing"


def test_pipeline_transcription_failure_stage(tmp_path: Path) -> None:
    src = _source(tmp_path)
    hooks = _hooks(tmp_path, transcribe_error=RuntimeError("no model"))
    with pytest.raises(PipelineError) as exc:
        execute_pipeline("job4", src, paths=_paths(tmp_path), hooks=hooks)
    assert exc.value.stage == STAGE_TRANSCRIBING


def test_pipeline_planning_failure_stage(tmp_path: Path) -> None:
    src = _source(tmp_path)
    hooks = _hooks(tmp_path, plan_error=EditPlanValidationError("bad plan"))
    with pytest.raises(PipelineError) as exc:
        execute_pipeline("job5", src, paths=_paths(tmp_path), hooks=hooks)
    assert exc.value.stage == STAGE_PLANNING


def test_pipeline_render_failure_stage(tmp_path: Path) -> None:
    src = _source(tmp_path)
    hooks = _hooks(tmp_path, render_error=RuntimeError("ffmpeg died"))
    with pytest.raises(PipelineError) as exc:
        execute_pipeline("job6", src, paths=_paths(tmp_path), hooks=hooks)
    assert exc.value.stage == STAGE_RENDERING


def test_pipeline_missing_source_stage_probing(tmp_path: Path) -> None:
    with pytest.raises(PipelineError) as exc:
        execute_pipeline(
            "job7", tmp_path / "nope.mp4", paths=_paths(tmp_path), hooks=_hooks(tmp_path)
        )
    assert exc.value.stage == "probing"


def test_pipeline_stage_callback_order(tmp_path: Path) -> None:
    src = _source(tmp_path)
    seen: list[str] = []
    execute_pipeline(
        "job8",
        src,
        paths=_paths(tmp_path),
        hooks=_hooks(tmp_path),
        on_stage=seen.append,
    )
    assert seen[0] == "probing"
    assert seen[-1] == STAGE_DONE


# --- run_job + JobStore --------------------------------------------------


def test_job_store_create_get_and_update() -> None:
    store = JobStore()
    job = store.create("clip.mp4", Path("/tmp/clip.mp4"))
    assert store.get(job.id) is job
    updated = store.update(job.id, status=STATUS_SUCCEEDED)
    assert updated.status == STATUS_SUCCEEDED


def test_run_job_success_marks_succeeded(tmp_path: Path) -> None:
    src = _source(tmp_path)
    store = JobStore()
    job = store.create("clip.mp4", src)

    record = run_job(job.id, paths=_paths(tmp_path), store=store, hooks=_hooks(tmp_path))
    assert record.status == STATUS_SUCCEEDED
    assert record.stage == STAGE_DONE
    assert len(record.clips) == 1
    assert record.error is None


def test_run_job_failure_is_recorded_not_raised(tmp_path: Path) -> None:
    src = _source(tmp_path)
    store = JobStore()
    job = store.create("clip.mp4", src)

    record = run_job(
        job.id,
        paths=_paths(tmp_path),
        store=store,
        hooks=_hooks(tmp_path, transcribe_error=RuntimeError("whisper missing")),
    )
    assert record.status == STATUS_FAILED
    assert record.stage == STAGE_TRANSCRIBING
    assert "whisper missing" in (record.error or "")


def test_run_job_unknown_job_raises(tmp_path: Path) -> None:
    store = JobStore()
    with pytest.raises(KeyError):
        run_job("missing", paths=_paths(tmp_path), store=store)


def test_module_level_job_store_is_shared() -> None:
    assert isinstance(JOB_STORE, JobStore)
