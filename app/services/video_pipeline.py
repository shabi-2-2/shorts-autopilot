"""End-to-end video pipeline orchestration.

Coordinates local transcription, Gemini edit planning, and FFmpeg rendering.
Intermediate artifacts (extracted audio, transcript JSON, plan JSON, rendered
clips, SRT sidecars) are written under an ignored local data directory.

This phase never uploads a video and never sends email. The only outbound
network traffic is the small transcript/metadata text sent to Gemini by the
edit planner.
"""

from __future__ import annotations

import json
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from app.config import AppPaths
from app.services.edit_planner import EditPlan, plan_edits
from app.services.media import MediaInfo, extract_audio, probe_media
from app.services.renderer import (
    CaptionCue,
    RenderOptions,
    RenderResult,
    build_caption_cues,
    render_clip,
)
from app.services.transcription import (
    TranscriptionResult,
    WhisperConfig,
    transcribe,
)

# Job lifecycle states.
STATUS_QUEUED = "queued"
STATUS_RUNNING = "running"
STATUS_SUCCEEDED = "succeeded"
STATUS_FAILED = "failed"

# Pipeline stages, reported for progress and diagnostics.
STAGE_PROBING = "probing"
STAGE_EXTRACTING_AUDIO = "extracting_audio"
STAGE_TRANSCRIBING = "transcribing"
STAGE_PLANNING = "planning"
STAGE_RENDERING = "rendering"
STAGE_DONE = "done"


class PipelineError(RuntimeError):
    """A pipeline stage failed. Carries the stage name for context."""

    def __init__(self, message: str, *, stage: str) -> None:
        super().__init__(message)
        self.stage = stage


@dataclass(frozen=True)
class PipelineHooks:
    """Optional overrides for the pipeline's external collaborators.

    Defaults point at the real implementations. Tests supply fakes here so no
    network, whisper, or ffmpeg process is spawned.
    """

    probe: Callable[..., MediaInfo] = probe_media
    extract_audio: Callable[..., Path] = extract_audio
    transcribe: Callable[..., TranscriptionResult] = transcribe
    plan: Callable[..., EditPlan] = plan_edits
    render: Callable[..., RenderResult] = render_clip


@dataclass(frozen=True)
class RenderedClip:
    """One rendered clip plus the plan metadata that produced it."""

    index: int
    start: float
    end: float
    title: str
    hook: str
    rationale: str
    caption: str
    output_path: Path
    caption_path: Path | None


@dataclass(frozen=True)
class PipelineResult:
    """Everything produced for a single source video."""

    job_id: str
    source: Path
    duration: float
    language: str | None
    clips: tuple[RenderedClip, ...]
    artifacts_dir: Path
    transcript_path: Path
    plan_path: Path


@dataclass
class JobRecord:
    """Mutable job state held by the in-memory store."""

    id: str
    source_name: str
    source_path: str
    status: str = STATUS_QUEUED
    stage: str = ""
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    artifacts_dir: str | None = None
    clips: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.id,
            "source": self.source_name,
            "status": self.status,
            "stage": self.stage,
            "error": self.error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "artifacts_dir": self.artifacts_dir,
            "clips": list(self.clips),
        }


class JobStore:
    """Thread-safe, in-memory job store.

    State is deliberately not persisted yet; a later phase can back this with
    SQLite. Nothing here performs I/O or network access.
    """

    def __init__(self) -> None:
        self._jobs: dict[str, JobRecord] = {}
        self._lock = threading.Lock()

    def create(self, source_name: str, source_path: Path) -> JobRecord:
        job = JobRecord(
            id=uuid.uuid4().hex,
            source_name=source_name,
            source_path=str(source_path),
        )
        with self._lock:
            self._jobs[job.id] = job
        return job

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def update(self, job_id: str, **changes: Any) -> JobRecord:
        with self._lock:
            job = self._jobs[job_id]
            for key, value in changes.items():
                setattr(job, key, value)
            job.updated_at = time.time()
            return job

    def all(self) -> list[JobRecord]:
        with self._lock:
            return list(self._jobs.values())


# Process-wide store shared by the API layer. The instance is stashed on the
# ``app.services`` package module instead of living only in this module's
# namespace: re-importing this module (``importlib.reload`` by dev tooling or
# tests) would otherwise execute ``JobStore()`` again and silently fork the
# registry into two stores, so a job submitted through one could no longer be
# found through the other. Tests construct their own stores.
_PACKAGE_NAME = __name__.rpartition(".")[0]


def get_job_store() -> JobStore:
    """Return the single process-wide job store, creating it on first use."""
    package = sys.modules[_PACKAGE_NAME]
    store = getattr(package, "_job_store", None)
    if store is None:
        store = JobStore()
        setattr(package, "_job_store", store)
    return store


JOB_STORE = get_job_store()


def execute_pipeline(
    job_id: str,
    source_path: Path,
    *,
    paths: AppPaths,
    hooks: PipelineHooks | None = None,
    render_options: RenderOptions | None = None,
    burn_captions: bool = False,
    whisper_config: WhisperConfig | None = None,
    gemini_settings: Any | None = None,
    gemini_client: Any | None = None,
    on_stage: Callable[[str], None] | None = None,
) -> PipelineResult:
    """Run the full pipeline and return the result.

    Raises PipelineError with the failing ``stage`` set on any failure.
    """
    deps = hooks or PipelineHooks()
    opts = render_options or RenderOptions(burn_captions=burn_captions)
    if burn_captions and not opts.burn_captions:
        opts = RenderOptions(
            width=opts.width,
            height=opts.height,
            strategy=opts.strategy,
            fps=opts.fps,
            crf=opts.crf,
            preset=opts.preset,
            audio_bitrate=opts.audio_bitrate,
            burn_captions=True,
            timeout_seconds=opts.timeout_seconds,
        )

    source = Path(source_path)
    if not source.is_file():
        raise PipelineError(f"Source file not found: {source}", stage=STAGE_PROBING)

    artifacts_dir = paths.jobs_dir / job_id
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    def stage(name: str) -> None:
        if on_stage is not None:
            on_stage(name)

    # 1. Probe the source.
    stage(STAGE_PROBING)
    try:
        info = deps.probe(source)
    except Exception as exc:  # noqa: BLE001 - normalized into PipelineError
        raise PipelineError(
            f"Could not read the source video: {exc}", stage=STAGE_PROBING
        ) from exc
    if not info.has_video:
        raise PipelineError(
            "The source has no video stream.", stage=STAGE_PROBING
        )

    # 2. Extract audio locally for whisper.cpp.
    stage(STAGE_EXTRACTING_AUDIO)
    audio_path = artifacts_dir / "audio.wav"
    try:
        deps.extract_audio(source, audio_path)
    except Exception as exc:  # noqa: BLE001
        raise PipelineError(
            f"Audio extraction failed: {exc}", stage=STAGE_EXTRACTING_AUDIO
        ) from exc

    # 3. Transcribe locally.
    stage(STAGE_TRANSCRIBING)
    try:
        transcript = deps.transcribe(audio_path, config=whisper_config)
    except Exception as exc:  # noqa: BLE001
        raise PipelineError(
            f"Transcription failed: {exc}", stage=STAGE_TRANSCRIBING
        ) from exc

    transcript_path = artifacts_dir / "transcript.json"
    transcript_path.write_text(
        json.dumps(_transcript_to_dict(transcript), indent=2), encoding="utf-8"
    )

    # 4. Ask Gemini for a validated edit plan.
    stage(STAGE_PLANNING)
    try:
        plan = deps.plan(
            transcript.segments,
            info.duration,
            settings=gemini_settings,
            client=gemini_client,
        )
    except Exception as exc:  # noqa: BLE001
        raise PipelineError(
            f"Edit planning failed: {exc}", stage=STAGE_PLANNING
        ) from exc

    plan_path = artifacts_dir / "plan.json"
    plan_path.write_text(
        json.dumps(_plan_to_dict(plan), indent=2), encoding="utf-8"
    )

    # 5. Render each clip.
    stage(STAGE_RENDERING)
    rendered: list[RenderedClip] = []
    for index, clip in enumerate(plan.clips):
        cues: list[CaptionCue] = build_caption_cues(
            transcript.segments, clip.start, clip.end
        )
        output_path = artifacts_dir / f"clip_{index:02d}.mp4"
        try:
            result = deps.render(
                source,
                clip.start,
                clip.end,
                output_path,
                options=opts,
                caption_cues=cues,
                source_info=info,
            )
        except Exception as exc:  # noqa: BLE001
            raise PipelineError(
                f"Rendering clip {index} failed: {exc}", stage=STAGE_RENDERING
            ) from exc

        rendered.append(
            RenderedClip(
                index=index,
                start=clip.start,
                end=clip.end,
                title=clip.title,
                hook=clip.hook,
                rationale=clip.rationale,
                caption=clip.caption,
                output_path=result.output_path,
                caption_path=result.caption_path,
            )
        )

    stage(STAGE_DONE)
    return PipelineResult(
        job_id=job_id,
        source=source,
        duration=info.duration,
        language=transcript.language,
        clips=tuple(rendered),
        artifacts_dir=artifacts_dir,
        transcript_path=transcript_path,
        plan_path=plan_path,
    )


def run_job(
    job_id: str,
    *,
    paths: AppPaths,
    store: JobStore,
    hooks: PipelineHooks | None = None,
    render_options: RenderOptions | None = None,
    burn_captions: bool = False,
    whisper_config: WhisperConfig | None = None,
    gemini_settings: Any | None = None,
    gemini_client: Any | None = None,
) -> JobRecord:
    """Execute a queued job, recording success or a actionable failure.

    Never raises: failures are captured in the JobRecord so the API can report
    them. This is the function handed to the background task runner.
    """
    job = store.get(job_id)
    if job is None:
        raise KeyError(f"Unknown job: {job_id}")

    def on_stage(name: str) -> None:
        store.update(job_id, status=STATUS_RUNNING, stage=name)

    store.update(job_id, status=STATUS_RUNNING, stage=STAGE_PROBING, error=None)
    try:
        result = execute_pipeline(
            job_id,
            Path(job.source_path),
            paths=paths,
            hooks=hooks,
            render_options=render_options,
            burn_captions=burn_captions,
            whisper_config=whisper_config,
            gemini_settings=gemini_settings,
            gemini_client=gemini_client,
            on_stage=on_stage,
        )
    except PipelineError as exc:
        return store.update(
            job_id,
            status=STATUS_FAILED,
            stage=exc.stage,
            error=str(exc),
        )
    except Exception as exc:  # noqa: BLE001 - never let a job crash the worker
        return store.update(
            job_id,
            status=STATUS_FAILED,
            stage="unknown",
            error=f"Unexpected error: {exc}",
        )

    return store.update(
        job_id,
        status=STATUS_SUCCEEDED,
        stage=STAGE_DONE,
        error=None,
        artifacts_dir=str(result.artifacts_dir),
        clips=[
            {
                "index": clip.index,
                "start": clip.start,
                "end": clip.end,
                "title": clip.title,
                "hook": clip.hook,
                "rationale": clip.rationale,
                "caption": clip.caption,
                "output": str(clip.output_path),
                "captions": str(clip.caption_path) if clip.caption_path else None,
            }
            for clip in result.clips
        ],
    )


def _transcript_to_dict(transcript: TranscriptionResult) -> dict[str, Any]:
    return {
        "language": transcript.language,
        "model": transcript.model,
        "segments": [
            {
                "start": seg.start,
                "end": seg.end,
                "text": seg.text,
                "words": [
                    {"start": w.start, "end": w.end, "text": w.text}
                    for w in seg.words
                ],
            }
            for seg in transcript.segments
        ],
    }


def _plan_to_dict(plan: EditPlan) -> dict[str, Any]:
    return {
        "model": plan.model,
        "source_duration": plan.source_duration,
        "clips": [
            {
                "start": clip.start,
                "end": clip.end,
                "hook": clip.hook,
                "title": clip.title,
                "rationale": clip.rationale,
                "caption": clip.caption,
                "justification": clip.justification,
            }
            for clip in plan.clips
        ],
    }
