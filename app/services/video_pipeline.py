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
import sqlite3
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

from app.config import AppPaths, resolve_paths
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
STATUS_INTERRUPTED = "interrupted"

# Pipeline stages, reported for progress and diagnostics.
STAGE_PROBING = "probing"
STAGE_EXTRACTING_AUDIO = "extracting_audio"
STAGE_TRANSCRIBING = "transcribing"
STAGE_PLANNING = "planning"
STAGE_RENDERING = "rendering"
STAGE_DONE = "done"


class JobStoreError(RuntimeError):
    """Base error for job store operations."""


class JobStoreCorruptError(JobStoreError):
    """Raised when the SQLite database file is corrupted or not a valid database."""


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
    """Thread-safe persistent job store backed by SQLite standard library.

    Uses SQLite with write-ahead logging (WAL) mode for concurrency and safety.
    Preserves job state across application and worker restarts. Missing
    databases are created safely, and corrupt databases are detected without
    silently deleting job records.

    Note: Interrupted jobs (e.g. from server restarts) remain in their persisted
    state and do not automatically resume execution. Auto-recovery is planned for
    a subsequent phase.
    """

    def __init__(self, db_path: Path | str | None = None) -> None:
        if db_path is None:
            db_path = resolve_paths().db_path
        self._db_path = Path(db_path) if str(db_path) != ":memory:" else ":memory:"
        self._lock = threading.RLock()
        self._local = threading.local()
        self._connections: set[sqlite3.Connection] = set()
        self._cache: dict[str, JobRecord] = {}

        self._anchor_conn: sqlite3.Connection | None = None
        if self._db_path == ":memory:":
            self._mem_uri = f"file:mem_{id(self)}?mode=memory&cache=shared"
            self._anchor_conn = sqlite3.connect(self._mem_uri, uri=True, timeout=10.0)

        self._init_db()

    def _create_connection(self) -> sqlite3.Connection:
        if self._db_path == ":memory:":
            conn = sqlite3.connect(
                self._mem_uri,
                uri=True,
                timeout=10.0,
                check_same_thread=False,
            )
        else:
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                str(self._db_path),
                timeout=10.0,
                check_same_thread=False,
            )

        conn.row_factory = sqlite3.Row

        try:
            if self._db_path != ":memory:":
                conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
        except sqlite3.DatabaseError as exc:
            raise JobStoreCorruptError(
                f"Failed to configure database at '{self._db_path}': {exc}"
            ) from exc

        with self._lock:
            self._connections.add(conn)
        return conn

    def _get_connection(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._create_connection()
            self._local.conn = conn
        return conn

    def _init_db(self) -> None:
        if self._db_path != ":memory:":
            path = Path(self._db_path)
            if path.is_file() and path.stat().st_size > 0:
                try:
                    conn = self._get_connection()
                    rows = conn.execute("PRAGMA integrity_check;").fetchall()
                    if not rows or rows[0][0] != "ok":
                        details = "; ".join(str(r[0]) for r in rows)
                        raise JobStoreCorruptError(
                            f"Database at '{self._db_path}' failed integrity check: {details}"
                        )
                except sqlite3.DatabaseError as exc:
                    raise JobStoreCorruptError(
                        f"Database at '{self._db_path}' is corrupt or unreadable: {exc}"
                    ) from exc

        conn = self._get_connection()
        try:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS jobs (
                        id TEXT PRIMARY KEY,
                        source_name TEXT NOT NULL,
                        source_path TEXT NOT NULL,
                        status TEXT NOT NULL,
                        stage TEXT NOT NULL DEFAULT '',
                        error TEXT,
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL,
                        artifacts_dir TEXT,
                        clips TEXT NOT NULL DEFAULT '[]'
                    );
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_jobs_created_at ON jobs(created_at);"
                )
        except sqlite3.DatabaseError as exc:
            raise JobStoreCorruptError(
                f"Failed to initialize schema in database at '{self._db_path}': {exc}"
            ) from exc

    def _row_to_record(self, row: sqlite3.Row) -> JobRecord:
        clips_data = row["clips"]
        if clips_data:
            try:
                clips = json.loads(clips_data)
            except json.JSONDecodeError:
                clips = []
        else:
            clips = []

        job_id = row["id"]
        with self._lock:
            cached = self._cache.get(job_id)
            if cached is not None:
                cached.source_name = row["source_name"]
                cached.source_path = row["source_path"]
                cached.status = row["status"]
                cached.stage = row["stage"]
                cached.error = row["error"]
                cached.created_at = row["created_at"]
                cached.updated_at = row["updated_at"]
                cached.artifacts_dir = row["artifacts_dir"]
                cached.clips = clips
                return cached

            record = JobRecord(
                id=job_id,
                source_name=row["source_name"],
                source_path=row["source_path"],
                status=row["status"],
                stage=row["stage"],
                error=row["error"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                artifacts_dir=row["artifacts_dir"],
                clips=clips,
            )
            self._cache[job_id] = record
            return record

    def create(self, source_name: str, source_path: Path | str) -> JobRecord:
        job = JobRecord(
            id=uuid.uuid4().hex,
            source_name=source_name,
            source_path=str(source_path),
        )
        conn = self._get_connection()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO jobs (
                        id, source_name, source_path, status, stage, error,
                        created_at, updated_at, artifacts_dir, clips
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        job.id,
                        job.source_name,
                        job.source_path,
                        job.status,
                        job.stage,
                        job.error,
                        job.created_at,
                        job.updated_at,
                        job.artifacts_dir,
                        json.dumps(job.clips),
                    ),
                )
        except sqlite3.DatabaseError as exc:
            raise JobStoreError(f"Failed to persist job {job.id}: {exc}") from exc

        with self._lock:
            self._cache[job.id] = job
        return job

    def get(self, job_id: str) -> JobRecord | None:
        conn = self._get_connection()
        try:
            cursor = conn.execute(
                """
                SELECT id, source_name, source_path, status, stage, error,
                       created_at, updated_at, artifacts_dir, clips
                FROM jobs WHERE id = ?;
                """,
                (job_id,),
            )
            row = cursor.fetchone()
        except sqlite3.DatabaseError as exc:
            raise JobStoreError(f"Failed to query job {job_id}: {exc}") from exc

        if row is None:
            return None
        return self._row_to_record(row)

    def update(self, job_id: str, **changes: Any) -> JobRecord:
        conn = self._get_connection()
        try:
            cursor = conn.execute("SELECT id FROM jobs WHERE id = ?;", (job_id,))
            if cursor.fetchone() is None:
                raise KeyError(f"Unknown job: {job_id}")
        except sqlite3.DatabaseError as exc:
            raise JobStoreError(f"Failed to check job {job_id}: {exc}") from exc

        allowed_fields = {
            "source_name",
            "source_path",
            "status",
            "stage",
            "error",
            "created_at",
            "updated_at",
            "artifacts_dir",
            "clips",
        }

        updated_at = changes.pop("updated_at", time.time())
        update_dict: dict[str, Any] = {"updated_at": updated_at}

        for k, v in changes.items():
            if k not in allowed_fields:
                continue
            if k == "clips":
                update_dict["clips"] = json.dumps(v)
            elif k == "source_path":
                update_dict["source_path"] = str(v)
            else:
                update_dict[k] = v

        set_clause = ", ".join(f"{col} = ?" for col in update_dict)
        params = list(update_dict.values()) + [job_id]

        try:
            with conn:
                conn.execute(
                    f"UPDATE jobs SET {set_clause} WHERE id = ?;",
                    params,
                )
        except sqlite3.DatabaseError as exc:
            raise JobStoreError(f"Failed to update job {job_id}: {exc}") from exc

        updated_job = self.get(job_id)
        if updated_job is None:
            raise KeyError(f"Unknown job: {job_id}")
        return updated_job

    def all(self) -> list[JobRecord]:
        conn = self._get_connection()
        try:
            cursor = conn.execute(
                """
                SELECT id, source_name, source_path, status, stage, error,
                       created_at, updated_at, artifacts_dir, clips
                FROM jobs ORDER BY created_at ASC;
                """
            )
            rows = cursor.fetchall()
        except sqlite3.DatabaseError as exc:
            raise JobStoreError(f"Failed to fetch jobs: {exc}") from exc

        return [self._row_to_record(row) for row in rows]

    def record_interrupted(
        self, job_id: str, *, reason: str = "Interrupted by server restart"
    ) -> JobRecord:
        """Explicitly record an interrupted state for an unfinished job.

        Interrupted jobs do not automatically resume execution. Recovery of
        interrupted jobs is planned for a subsequent phase.
        """
        return self.update(job_id, status=STATUS_INTERRUPTED, error=reason)

    def recover_interrupted_jobs(
        self,
        *,
        running_reason: str = "Interrupted by server restart while running",
        queued_reason: str = "Interrupted by server restart while queued before execution began",
    ) -> list[JobRecord]:
        """Identify jobs left in queued/running states by an aborted process and mark them interrupted.

        Completed and failed jobs remain unchanged. No jobs are automatically
        resumed or rerun. Intermediate artifacts are preserved on disk.
        """
        conn = self._get_connection()
        try:
            cursor = conn.execute(
                """
                SELECT id, stage, status
                FROM jobs
                WHERE status IN (?, ?);
                """,
                (STATUS_QUEUED, STATUS_RUNNING),
            )
            stale_rows = cursor.fetchall()
        except sqlite3.DatabaseError as exc:
            raise JobStoreError(f"Failed to scan for interrupted jobs: {exc}") from exc

        if not stale_rows:
            return []

        recovered: list[JobRecord] = []
        now = time.time()
        for row in stale_rows:
            job_id = row["id"]
            old_status = row["status"]
            stage = row["stage"]
            if old_status == STATUS_RUNNING:
                stage_str = f" (stage: {stage})" if stage else ""
                error = f"{running_reason}{stage_str}"
            else:
                error = queued_reason

            try:
                with conn:
                    conn.execute(
                        """
                        UPDATE jobs
                        SET status = ?, error = ?, updated_at = ?
                        WHERE id = ?;
                        """,
                        (STATUS_INTERRUPTED, error, now, job_id),
                    )
            except sqlite3.DatabaseError as exc:
                raise JobStoreError(f"Failed to mark job {job_id} as interrupted: {exc}") from exc

            rec = self.get(job_id)
            if rec is not None:
                recovered.append(rec)

        return recovered

    def close(self) -> None:
        """Close connections associated with this store."""
        with self._lock:
            for c in list(self._connections):
                try:
                    c.close()
                except Exception:
                    pass
            self._connections.clear()
            if self._anchor_conn is not None:
                try:
                    self._anchor_conn.close()
                except Exception:
                    pass
                self._anchor_conn = None
        self._local.conn = None


# Process-wide store shared by the API layer. The instance is stashed on the
# ``app.services`` package module instead of living only in this module's
# namespace: re-importing this module (``importlib.reload`` by dev tooling or
# tests) would otherwise execute ``JobStore()`` again and silently fork the
# registry into two stores, so a job submitted through one could no longer be
# found through the other. Tests construct their own stores.
_PACKAGE_NAME = __name__.rpartition(".")[0]


def get_job_store(db_path: Path | str | None = None) -> JobStore:
    """Return the single process-wide job store, creating it on first use."""
    package = sys.modules[_PACKAGE_NAME]
    store = getattr(package, "_job_store", None)
    target_path = Path(db_path) if db_path is not None and str(db_path) != ":memory:" else db_path
    if store is None or (target_path is not None and getattr(store, "_db_path", None) != target_path):
        store = JobStore(db_path=db_path)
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
    burn_captions: bool = True,
    whisper_config: WhisperConfig | None = None,
    gemini_settings: Any | None = None,
    gemini_client: Any | None = None,
    on_stage: Callable[[str], None] | None = None,
) -> PipelineResult:
    """Run the full pipeline and return the result.

    ``burn_captions`` defaults to on: the pipeline transcribes and writes .srt
    sidecars anyway, so rendering without the burned-in text produced clips that
    looked unsubtitled. Pass ``False`` to render clean clips plus sidecars.

    Raises PipelineError with the failing ``stage`` set on any failure.
    """
    deps = hooks or PipelineHooks()
    opts = render_options or RenderOptions(burn_captions=burn_captions)
    if burn_captions and not opts.burn_captions:
        # Route-like input: RenderOptions built without the flag. Copy rather
        # than rebuild so a new RenderOptions field can never be dropped here.
        opts = replace(opts, burn_captions=True)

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
        # Burn-in is on by default, but this clip may cover a stretch with no
        # speech. Asking the renderer to burn without cues is an error there (it
        # must never produce an uncaptioned clip silently), so only request it
        # when this clip actually has captions.
        clip_options = opts if cues else replace(opts, burn_captions=False)
        output_path = artifacts_dir / f"clip_{index:02d}.mp4"
        try:
            result = deps.render(
                source,
                clip.start,
                clip.end,
                output_path,
                options=clip_options,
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
    burn_captions: bool = True,
    whisper_config: WhisperConfig | None = None,
    gemini_settings: Any | None = None,
    gemini_client: Any | None = None,
) -> JobRecord:
    """Execute a queued job, recording success or a actionable failure.

    ``burn_captions`` defaults to on, matching :func:`execute_pipeline`.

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
