"""Pipeline orchestration tests using injected fakes. No real I/O processes."""

from __future__ import annotations

import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from app.config import AppPaths
from app.services.edit_planner import (
    ClipPlan,
    EditPlan,
    EditPlanValidationError,
    plan_edits,
)
from app.services.gemini_client import GeminiSettings
from app.services.media import MediaInfo
from app.services.renderer import (
    CaptionBurnUnsupportedError,
    CaptionCue,
    RenderOptions,
    RenderResult,
    escape_filter_path,
    render_clip,
)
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

    def plan(segments, duration, settings=None, client=None, source_size=None):
        if plan_error:
            raise plan_error
        return _plan()

    def plan_framing(*args, **kwargs):
        # Tests never touch the network: the visual framing step is stubbed out
        # and simply reports "no visual decision".
        return None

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
        plan_framing=plan_framing,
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
        plan_framing=hooks.plan_framing,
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
        plan_framing=hooks.plan_framing,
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


def test_run_job_notifies_and_creates_no_approvals_by_default(tmp_path: Path) -> None:
    src = _source(tmp_path)
    store = JobStore()
    job = store.create("clip.mp4", src)
    seen: list[str] = []

    def notifier(record, **kwargs):
        seen.append(record.id)

    record = run_job(
        job.id,
        paths=_paths(tmp_path),
        store=store,
        hooks=_hooks(tmp_path),
        notifier=notifier,
    )

    assert record.status == STATUS_SUCCEEDED
    assert seen == [job.id]
    # Approval is off by default: not even a row is created.
    assert store.list_approvals(job.id) == []


def test_run_job_ignores_notifier_failure(tmp_path: Path) -> None:
    src = _source(tmp_path)
    store = JobStore()
    job = store.create("clip.mp4", src)

    def notifier(record, **kwargs):
        raise RuntimeError("smtp down")

    record = run_job(
        job.id,
        paths=_paths(tmp_path),
        store=store,
        hooks=_hooks(tmp_path),
        notifier=notifier,
    )

    assert record.status == STATUS_SUCCEEDED
    assert record.error is None


def test_run_job_does_not_notify_failed_jobs(tmp_path: Path) -> None:
    src = _source(tmp_path)
    store = JobStore()
    job = store.create("clip.mp4", src)
    seen: list[str] = []

    def notifier(record, **kwargs):
        seen.append(record.id)

    record = run_job(
        job.id,
        paths=_paths(tmp_path),
        store=store,
        hooks=_hooks(tmp_path, transcribe_error=RuntimeError("boom")),
        notifier=notifier,
    )

    assert record.status == STATUS_FAILED
    assert seen == []


def test_module_level_job_store_is_shared() -> None:
    assert isinstance(JOB_STORE, JobStore)


# --- caption burn-in plumbing --------------------------------------------


def test_execute_pipeline_forwards_burn_captions_to_renderer(tmp_path: Path) -> None:
    """burn_captions must reach the renderer even when RenderOptions omits it."""
    src = _source(tmp_path)
    captured: dict = {}

    def render(source, start, end, output, options=None, caption_cues=None, source_info=None):
        captured["burn"] = options.burn_captions
        captured["cues"] = list(caption_cues or [])
        out = Path(output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"clip")
        srt = out.with_suffix(".srt")
        srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nx\n", encoding="utf-8")
        return RenderResult(
            output_path=out,
            caption_path=srt,
            width=1080,
            height=1920,
            duration=end - start,
            captions_burned=options.burn_captions,
        )

    hooks = replace(_hooks(tmp_path), render=render)
    result = execute_pipeline(
        "job-burn",
        src,
        paths=_paths(tmp_path),
        hooks=hooks,
        # Route-like input: RenderOptions without burn_captions + the flag.
        render_options=RenderOptions(strategy="crop"),
        burn_captions=True,
    )

    assert captured["burn"] is True
    # Clip-relative cues reach the renderer and start at 0.0 for the clip.
    assert captured["cues"]
    assert captured["cues"][0].start == 0.0
    assert result.clips[0].caption_path is not None


def test_run_job_records_caption_burn_failure(tmp_path: Path) -> None:
    """A caption burn failure fails the job with an actionable error."""
    src = _source(tmp_path)
    store = JobStore()
    job = store.create("clip.mp4", src)

    record = run_job(
        job.id,
        paths=_paths(tmp_path),
        store=store,
        hooks=_hooks(
            tmp_path,
            render_error=CaptionBurnUnsupportedError(
                "This ffmpeg build has no 'subtitles' filter (libass missing)"
            ),
        ),
        burn_captions=True,
    )

    assert record.status == STATUS_FAILED
    assert record.stage == STAGE_RENDERING
    assert "libass" in (record.error or "")


def _wire_real_renderer(tmp_path: Path, monkeypatch, captured: dict) -> PipelineHooks:
    """Hooks that keep the real renderer but fake the ffmpeg process itself.

    Lets a test assert the exact ``-vf`` argument the application builds
    (including the resolved subtitle path) without spawning ffmpeg.
    """
    import app.services.renderer as renderer_module

    monkeypatch.setattr(renderer_module, "ffmpeg_has_filter", lambda *a, **k: True)

    def fake_probe(path):
        return MediaInfo(
            path=Path(path),
            duration=10.0,
            width=1080,
            height=1920,
            has_video=True,
            has_audio=True,
        )

    monkeypatch.setattr(renderer_module, "probe_media", fake_probe)

    def fake_run_ffmpeg(args, *, timeout=0.0, ffmpeg_path=None):
        captured["args"] = list(args)
        captured["ffmpeg_path"] = ffmpeg_path
        out = Path(args[-1])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"rendered")
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    monkeypatch.setattr(renderer_module, "run_ffmpeg", fake_run_ffmpeg)

    return replace(_hooks(tmp_path), render=render_clip)


def test_pipeline_burns_captions_into_ffmpeg_by_default(
    tmp_path: Path, monkeypatch
) -> None:
    """A plain pipeline run must hand ffmpeg a subtitles filter.

    Regression test for the reported defect: burn-in defaulted to off, so a
    normal run produced an MP4 together with a valid ``.srt`` sidecar but no
    captions in the video (a direct ffmpeg call using the same two files
    worked). Drives the real renderer and only fakes the ffmpeg process, then
    asserts the exact filter and the resolved subtitle path.
    """
    src = _source(tmp_path)
    captured: dict = {}
    hooks = _wire_real_renderer(tmp_path, monkeypatch, captured)

    result = execute_pipeline(
        "job-default-burn", src, paths=_paths(tmp_path), hooks=hooks
    )

    args = captured["args"]
    video_filter = args[args.index("-vf") + 1]
    sidecar = result.clips[0].caption_path

    assert sidecar is not None and sidecar.exists()
    # The filter names the resolved sidecar, escaped for the filtergraph.
    assert f"subtitles=filename={escape_filter_path(str(sidecar))}" in video_filter
    # Unescaped, it still carries the Phase 3 styling: bold white text, a black
    # outline, and the bottom/left/right safe margins.
    unescaped = video_filter.replace("\\", "")
    for token in (
        "force_style=",
        "FontName=Arial",
        "FontSize=",
        "PrimaryColour=&H00FFFFFF",
        "OutlineColour=&H00000000",
        "Bold=1",
        "Alignment=2",
        "MarginL=",
        "MarginR=",
        "MarginV=",
    ):
        assert token in unescaped
    assert str(sidecar).startswith(str(tmp_path))
    # The clip is the planned range, not the whole source.
    assert args[args.index("-ss") + 1] == "1.000"
    assert args[args.index("-t") + 1] == "10.000"


def test_pipeline_can_opt_out_of_burn_in(tmp_path: Path, monkeypatch) -> None:
    """``burn_captions=False`` must still render a clean clip plus sidecar."""
    src = _source(tmp_path)
    captured: dict = {}
    hooks = _wire_real_renderer(tmp_path, monkeypatch, captured)

    result = execute_pipeline(
        "job-no-burn",
        src,
        paths=_paths(tmp_path),
        hooks=hooks,
        burn_captions=False,
    )

    video_filter = captured["args"][captured["args"].index("-vf") + 1]
    assert "subtitles=" not in video_filter
    # The sidecar is still written for use elsewhere.
    assert result.clips[0].caption_path is not None
    assert result.clips[0].caption_path.exists()


def test_pipeline_skips_burn_in_for_a_clip_with_no_speech(tmp_path: Path) -> None:
    """Burn-in on by default must not fail a clip whose range has no speech."""
    src = _source(tmp_path)
    captured: dict = {}

    def render(source, start, end, output, options=None, caption_cues=None, source_info=None):
        captured["burn"] = options.burn_captions
        captured["cues"] = list(caption_cues or [])
        out = Path(output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"clip")
        return RenderResult(
            output_path=out,
            caption_path=None,
            width=1080,
            height=1920,
            duration=end - start,
            captions_burned=False,
        )

    # The planned clip (1.0-11.0) covers silence; the only speech is much later.
    transcript = TranscriptionResult(
        language="en",
        segments=(TranscriptSegment(start=30.0, end=40.0, text="Later speech"),),
        model="ggml-base.en.bin",
    )
    hooks = replace(_hooks(tmp_path, transcript=transcript), render=render)

    result = execute_pipeline(
        "job-silent-clip", src, paths=_paths(tmp_path), hooks=hooks
    )

    assert captured["burn"] is False
    assert captured["cues"] == []
    assert result.clips[0].caption_path is None


def test_run_job_fails_loudly_when_default_burn_in_is_unsupported(
    tmp_path: Path, monkeypatch
) -> None:
    """Default burn-in must never silently fall back to an uncaptioned clip."""
    import app.services.renderer as renderer_module

    src = _source(tmp_path)
    store = JobStore()
    job = store.create("clip.mp4", src)

    monkeypatch.setattr(renderer_module, "ffmpeg_has_filter", lambda *a, **k: False)
    monkeypatch.setattr(
        renderer_module,
        "run_ffmpeg",
        lambda *a, **k: pytest.fail("ffmpeg must not run without the filter"),
    )

    record = run_job(
        job.id,
        paths=_paths(tmp_path),
        store=store,
        hooks=replace(_hooks(tmp_path), render=render_clip),
    )

    assert record.status == STATUS_FAILED
    assert record.stage == STAGE_RENDERING
    assert "libass" in (record.error or "")


# --- edit-planning failures ----------------------------------------------


class _TruncatingGeminiClient:
    """Real planner, fake transport: Gemini stops at the output-token cap."""

    class _Models:
        def generate_content(self, **kwargs):
            from google.genai import types

            class _Response:
                text = '{"clips": [{"start": 1.0, "end": 9.0'
                candidates = [
                    type("_Candidate", (), {"finish_reason": types.FinishReason.MAX_TOKENS})()
                ]

            return _Response()

    models = _Models()


def test_run_job_records_truncated_plan_response(tmp_path: Path) -> None:
    """A truncated Gemini reply fails planning with a specific error.

    Regression test for the real failure: a plan JSON cut off by the output
    token cap used to surface as the generic "not valid JSON".
    """
    src = _source(tmp_path)
    store = JobStore()
    job = store.create("clip.mp4", src)
    hooks = replace(_hooks(tmp_path), plan=plan_edits)

    record = run_job(
        job.id,
        paths=_paths(tmp_path),
        store=store,
        hooks=hooks,
        gemini_settings=GeminiSettings(
            api_key="test-key-not-real", model="gemini-2.0-flash"
        ),
        gemini_client=_TruncatingGeminiClient(),
    )

    assert record.status == STATUS_FAILED
    assert record.stage == STAGE_PLANNING
    error = record.error or ""
    assert "output-token" in error
    assert "not valid JSON" not in error


class _UnavailableGeminiClient:
    """Real planner, fake transport: Gemini answers 503 Service Unavailable."""

    class _Models:
        def generate_content(self, **kwargs):
            from google.genai import errors as genai_errors

            raise genai_errors.ServerError(
                503,
                {
                    "error": {
                        "code": 503,
                        "message": "The model is overloaded. Please try again later.",
                        "status": "UNAVAILABLE",
                    }
                },
            )

    models = _Models()


def test_run_job_records_503_as_a_planning_failure(tmp_path: Path) -> None:
    """A 503 fails planning with an accurate, non-misleading error."""
    src = _source(tmp_path)
    store = JobStore()
    job = store.create("clip.mp4", src)
    hooks = replace(_hooks(tmp_path), plan=plan_edits)

    record = run_job(
        job.id,
        paths=_paths(tmp_path),
        store=store,
        hooks=hooks,
        gemini_settings=GeminiSettings(
            api_key="test-key-not-real", model="gemini-3.5-flash"
        ),
        gemini_client=_UnavailableGeminiClient(),
    )

    assert record.status == STATUS_FAILED
    assert record.stage == STAGE_PLANNING
    error = record.error or ""
    assert "503" in error
    assert "temporary" in error
    # The message must not imply a model-name or configuration problem.
    assert "not found" not in error.lower()
    assert "allowlist" not in error.lower()


# --- Phase 3.2: framing resolution ---------------------------------------

from app.services.frame_sampler import MAX_FRAMES_PER_CLIP, MAX_FRAMES_PER_JOB
from app.services.framing import (
    SOURCE_PLAN,
    SOURCE_VISION,
    STRATEGY_FIT_PAD,
    STRATEGY_SUBJECT_CROP,
    ClipFraming,
)
from app.services.framing_planner import MAX_FRAMING_REQUESTS_PER_JOB
from app.services.video_pipeline import STAGE_FRAMING


def _framing_hooks(
    tmp_path: Path,
    *,
    plan: EditPlan | None = None,
    framing_result: ClipFraming | None = None,
    framing_error: Exception | None = None,
    probe_size: tuple[int, int] = (1280, 720),
):
    """Hooks whose framing step is recorded instead of executed."""
    captured: dict = {"render_options": [], "framing_calls": 0, "plan_source_size": None}
    base = _hooks(tmp_path)

    def probe(source):
        return MediaInfo(
            path=Path(source),
            duration=60.0,
            width=probe_size[0],
            height=probe_size[1],
            has_video=True,
            has_audio=True,
        )

    def planner(segments, duration, settings=None, client=None, source_size=None):
        captured["plan_source_size"] = source_size
        return plan if plan is not None else _plan()

    def plan_framing(*args, **kwargs):
        captured["framing_calls"] += 1
        captured["framing_kwargs"] = kwargs
        if framing_error is not None:
            raise framing_error
        return framing_result

    def render(source, start, end, output, options=None, caption_cues=None, source_info=None):
        captured["render_options"].append(options)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"clip")
        return RenderResult(
            output_path=Path(output),
            caption_path=None,
            width=1080,
            height=1920,
            duration=end - start,
            captions_burned=False,
            framing=options.framing if options else None,
        )

    hooks = PipelineHooks(
        probe=probe,
        extract_audio=base.extract_audio,
        transcribe=base.transcribe,
        plan=planner,
        render=render,
        plan_framing=plan_framing,
    )
    return hooks, captured


def test_pipeline_passes_the_source_size_to_the_planner(tmp_path: Path) -> None:
    src = _source(tmp_path)
    hooks, captured = _framing_hooks(tmp_path)
    execute_pipeline("job-size", src, paths=_paths(tmp_path), hooks=hooks)
    assert captured["plan_source_size"] == (1280, 720)


def test_visual_framing_is_applied_to_the_render(tmp_path: Path) -> None:
    src = _source(tmp_path)
    vision = ClipFraming(
        strategy=STRATEGY_SUBJECT_CROP, focal_x=0.2, focal_y=0.5, source=SOURCE_VISION
    )
    hooks, captured = _framing_hooks(tmp_path, framing_result=vision)

    result = execute_pipeline("job-vision", src, paths=_paths(tmp_path), hooks=hooks)

    assert captured["framing_calls"] == 1
    assert captured["render_options"][0].framing is vision
    assert result.clips[0].framing is vision


def test_framing_is_none_when_no_decision_was_made(tmp_path: Path) -> None:
    """Backward compatibility: no framing means the request strategy is used."""
    src = _source(tmp_path)
    hooks, captured = _framing_hooks(tmp_path, framing_result=None)

    result = execute_pipeline("job-none", src, paths=_paths(tmp_path), hooks=hooks)

    assert captured["render_options"][0].framing is None
    assert result.clips[0].framing is None


def test_visual_framing_overrides_the_plan_framing(tmp_path: Path) -> None:
    src = _source(tmp_path)
    plan = replace(
        _plan(),
        clips=(replace(_plan().clips[0], framing=ClipFraming(strategy=STRATEGY_FIT_PAD, source=SOURCE_PLAN)),),
    )
    vision = ClipFraming(
        strategy=STRATEGY_SUBJECT_CROP, focal_x=0.9, source=SOURCE_VISION
    )
    hooks, captured = _framing_hooks(tmp_path, plan=plan, framing_result=vision)

    result = execute_pipeline("job-both", src, paths=_paths(tmp_path), hooks=hooks)

    assert captured["render_options"][0].framing is vision
    assert result.clips[0].framing.source == SOURCE_VISION


def test_plan_framing_is_kept_when_visual_analysis_fails(tmp_path: Path) -> None:
    src = _source(tmp_path)
    planned = ClipFraming(strategy=STRATEGY_FIT_PAD, source=SOURCE_PLAN)
    plan = replace(
        _plan(), clips=(replace(_plan().clips[0], framing=planned),)
    )
    hooks, captured = _framing_hooks(
        tmp_path, plan=plan, framing_error=RuntimeError("no API key")
    )

    result = execute_pipeline("job-fail", src, paths=_paths(tmp_path), hooks=hooks)

    assert result.clips[0].framing is planned
    assert captured["render_options"][0].framing is planned


def test_framing_budget_is_bounded_per_job(tmp_path: Path) -> None:
    src = _source(tmp_path)
    clips = tuple(
        replace(_plan().clips[0], start=float(i) * 11.0, end=float(i) * 11.0 + 10.0)
        for i in range(MAX_FRAMING_REQUESTS_PER_JOB)
    )
    plan = replace(_plan(), clips=clips, source_duration=200.0)
    hooks, captured = _framing_hooks(tmp_path, plan=plan)

    execute_pipeline("job-budget", src, paths=_paths(tmp_path), hooks=hooks)

    assert captured["framing_calls"] == MAX_FRAMING_REQUESTS_PER_JOB
    requested = [
        min(MAX_FRAMES_PER_CLIP, MAX_FRAMES_PER_JOB - index * MAX_FRAMES_PER_CLIP)
        for index in range(MAX_FRAMING_REQUESTS_PER_JOB)
    ]
    assert captured["framing_kwargs"]["max_frames"] == requested[-1]
    assert sum(requested) <= MAX_FRAMES_PER_JOB


def test_run_job_records_framing_and_crop_metadata(tmp_path: Path) -> None:
    src = _source(tmp_path)
    store = JobStore()
    job = store.create("clip.mp4", src)
    vision = ClipFraming(
        strategy=STRATEGY_SUBJECT_CROP, focal_x=0.2, focal_y=0.5, source=SOURCE_VISION
    )
    hooks, _ = _framing_hooks(tmp_path, framing_result=vision)

    record = run_job(job.id, paths=_paths(tmp_path), store=store, hooks=hooks)

    assert record.status == STATUS_SUCCEEDED
    assert record.clips and record.clips[0]["framing"]["strategy"] == STRATEGY_SUBJECT_CROP
    assert record.clips[0]["framing"]["source"] == SOURCE_VISION
    assert record.clips[0]["crop"] is None  # the fake renderer reports no geometry


def test_framing_stage_is_reported_and_ordered_before_rendering(tmp_path: Path) -> None:
    src = _source(tmp_path)
    hooks, _ = _framing_hooks(tmp_path)
    seen: list[str] = []

    execute_pipeline(
        "job-stage", src, paths=_paths(tmp_path), hooks=hooks, on_stage=seen.append
    )

    assert STAGE_FRAMING == "framing"
    assert STAGE_FRAMING in seen
    assert seen.index(STAGE_FRAMING) < seen.index("rendering")
