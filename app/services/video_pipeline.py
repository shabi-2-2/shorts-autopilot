"""End-to-end video pipeline orchestration.

Coordinates local transcription, Gemini edit planning, and FFmpeg rendering.
Intermediate artifacts (extracted audio, transcript JSON, plan JSON, rendered
clips, SRT sidecars) are written under an ignored local data directory.

This module never uploads a video anywhere. The only outbound traffic is the
small transcript/metadata text (and, when explicitly opted into, a few
downscaled stills) sent to Gemini by the edit planner, plus a single approval
email per rendered clip when the Phase 4 approval workflow is enabled. The
approval workflow is off by default, so an unconfigured install sends nothing.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

from app.config import AppPaths, resolve_paths
from app.services.approvals import (
    DECISION_APPROVED,
    DECISION_PENDING,
    DECISION_REJECTED,
    EMAIL_PENDING,
    OUTCOME_ALREADY_DECIDED,
    OUTCOME_EXPIRED,
    OUTCOME_INVALID,
    OUTCOME_OK,
    OUTCOME_USED,
    ClipApproval,
    DecisionResult,
    notify_job,
)
from app.services.edit_planner import EditPlan, plan_edits
from app.services.frame_sampler import MAX_FRAMES_PER_CLIP, MAX_FRAMES_PER_JOB
from app.services.framing import ClipFraming, CropGeometry
from app.services.framing_planner import (
    MAX_FRAMING_REQUESTS_PER_JOB,
    plan_clip_framing,
)
from app.services.media import MediaInfo, extract_audio, probe_media
from app.services.metadata import (
    ClipMetadata,
    build_clip_context,
    fallback_metadata,
    generate_clip_metadata,
    metadata_enabled,
)
from app.services.publishing import (
    QUEUE_CANCELLED,
    QUEUE_FAILED,
    QUEUE_PUBLISHED,
    QUEUE_PUBLISHING,
    QUEUE_QUEUED,
    QUEUE_SCHEDULED,
    InvalidQueueTransition,
    NotApprovedError,
    PublishQueueItem,
    QueueItemNotFoundError,
)
from app.services.renderer import (
    CaptionCue,
    RenderOptions,
    RenderResult,
    build_caption_cues,
    render_clip,
)

logger = logging.getLogger(__name__)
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
STAGE_FRAMING = "framing"
STAGE_RENDERING = "rendering"
STAGE_METADATA = "generating_metadata"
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
    plan_framing: Callable[..., ClipFraming | None] = plan_clip_framing
    metadata: Callable[..., ClipMetadata] = generate_clip_metadata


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
    framing: ClipFraming | None = None
    crop_geometry: CropGeometry | None = None
    metadata: ClipMetadata | None = None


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
            # A shared-cache in-memory database needs a unique name so its
            # connections (one anchor plus one per thread) all resolve to the
            # same private database. The name must NOT be derived from id(self):
            # CPython recycles object ids, and a named in-memory database can
            # outlive the store that created it, so a recycled id would let a
            # brand-new store silently attach to a stale database. A random name
            # makes that impossible while keeping a single store's connections
            # shared.
            self._mem_uri = f"file:mem_{uuid.uuid4().hex}?mode=memory&cache=shared"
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
                # Phase 4: per-clip human approval records. Additive and
                # independent of the job lifecycle above, so existing databases
                # and jobs are untouched. Only the token *hash* is stored.
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS clip_approvals (
                        job_id TEXT NOT NULL,
                        clip_index INTEGER NOT NULL,
                        status TEXT NOT NULL DEFAULT 'pending',
                        email_status TEXT NOT NULL DEFAULT 'pending',
                        email_error TEXT,
                        email_sent_at REAL,
                        message_id TEXT,
                        token_hash TEXT NOT NULL,
                        token_expires_at REAL NOT NULL,
                        token_used_at REAL,
                        token_issued_at REAL NOT NULL,
                        decided_at REAL,
                        decided_by TEXT,
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL,
                        PRIMARY KEY (job_id, clip_index)
                    );
                    """
                )
                conn.execute(
                    "CREATE UNIQUE INDEX IF NOT EXISTS idx_clip_approvals_token "
                    "ON clip_approvals(token_hash);"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_clip_approvals_job "
                    "ON clip_approvals(job_id);"
                )
                # Phase 5: the local publishing queue. Additive and independent
                # of jobs/clip_approvals, so existing databases are untouched.
                # The absolute artifact path is stored only for the future
                # uploader; the API never returns it. UNIQUE(job_id, clip_index)
                # makes enqueueing idempotent.
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS publishing_queue (
                        id TEXT PRIMARY KEY,
                        job_id TEXT NOT NULL,
                        clip_index INTEGER NOT NULL,
                        output_path TEXT NOT NULL,
                        title TEXT NOT NULL DEFAULT '',
                        description TEXT,
                        hashtags TEXT,
                        status TEXT NOT NULL DEFAULT 'queued',
                        scheduled_for REAL,
                        attempt_count INTEGER NOT NULL DEFAULT 0,
                        last_error TEXT,
                        claimed_at REAL,
                        claimed_by TEXT,
                        claim_token TEXT,
                        lease_expires_at REAL,
                        published_at REAL,
                        youtube_video_id TEXT,
                        upload_status TEXT,
                        upload_error TEXT,
                        uploaded_at REAL,
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL,
                        UNIQUE (job_id, clip_index)
                    );
                    """
                )
                # Migration-compatible: a database created by an earlier build of
                # this (unreleased) phase may have the table without the internal
                # claim token. Adding it is safe and idempotent.
                self._ensure_column(conn, "publishing_queue", "claim_token", "TEXT")
                # Phase 6: upload metadata (YouTube video id and upload outcome).
                # Additive/nullable so a Phase 5 database upgrades in place.
                self._ensure_column(conn, "publishing_queue", "youtube_video_id", "TEXT")
                self._ensure_column(conn, "publishing_queue", "upload_status", "TEXT")
                self._ensure_column(conn, "publishing_queue", "upload_error", "TEXT")
                self._ensure_column(conn, "publishing_queue", "uploaded_at", "REAL")
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_publishing_queue_status "
                    "ON publishing_queue(status);"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_publishing_queue_due "
                    "ON publishing_queue(status, scheduled_for);"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_publishing_queue_job "
                    "ON publishing_queue(job_id);"
                )
        except sqlite3.DatabaseError as exc:
            raise JobStoreCorruptError(
                f"Failed to initialize schema in database at '{self._db_path}': {exc}"
            ) from exc

    @staticmethod
    def _ensure_column(
        conn: sqlite3.Connection, table: str, column: str, ddl_type: str
    ) -> None:
        """Add ``column`` to ``table`` when an older schema lacks it.

        Kept deliberately tiny: only additive, nullable columns are handled, so
        an existing database is never rewritten or dropped.
        """
        try:
            existing = {
                row[1] for row in conn.execute(f"PRAGMA table_info({table});")
            }
        except sqlite3.DatabaseError:
            return
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl_type};")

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

    # --- Phase 4: approval persistence ------------------------------------
    #
    # Approval is deliberately a separate table and a separate dimension: it
    # never mutates ``jobs`` and never changes the job lifecycle. This keeps
    # every existing job row and artifact byte-compatible.

    _APPROVAL_COLUMNS = (
        "job_id, clip_index, status, email_status, email_error, email_sent_at, "
        "message_id, token_hash, token_expires_at, token_used_at, token_issued_at, "
        "decided_at, decided_by, created_at, updated_at"
    )

    @staticmethod
    def _row_to_approval(row: sqlite3.Row) -> ClipApproval:
        return ClipApproval(
            job_id=row["job_id"],
            clip_index=int(row["clip_index"]),
            status=row["status"],
            email_status=row["email_status"],
            email_error=row["email_error"],
            email_sent_at=row["email_sent_at"],
            message_id=row["message_id"],
            token_hash=row["token_hash"],
            token_expires_at=row["token_expires_at"],
            token_used_at=row["token_used_at"],
            token_issued_at=row["token_issued_at"],
            decided_at=row["decided_at"],
            decided_by=row["decided_by"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def create_pending_approval(
        self,
        job_id: str,
        clip_index: int,
        *,
        token_hash: str,
        token_expires_at: float,
        token_issued_at: float,
        now: float | None = None,
    ) -> ClipApproval:
        """Insert a fresh pending approval row and return it."""
        moment = time.time() if now is None else now
        conn = self._get_connection()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO clip_approvals (
                        job_id, clip_index, status, email_status, email_error,
                        email_sent_at, message_id, token_hash, token_expires_at,
                        token_used_at, token_issued_at, decided_at, decided_by,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        job_id,
                        int(clip_index),
                        DECISION_PENDING,
                        EMAIL_PENDING,
                        None,
                        None,
                        None,
                        token_hash,
                        token_expires_at,
                        None,
                        token_issued_at,
                        None,
                        None,
                        moment,
                        moment,
                    ),
                )
        except sqlite3.DatabaseError as exc:
            raise JobStoreError(
                f"Failed to create approval for job {job_id} clip {clip_index}: {exc}"
            ) from exc

        approval = self.get_approval(job_id, int(clip_index))
        if approval is None:
            raise JobStoreError(
                f"Approval row for job {job_id} clip {clip_index} vanished after insert"
            )
        return approval

    def get_approval(self, job_id: str, clip_index: int) -> ClipApproval | None:
        conn = self._get_connection()
        try:
            row = conn.execute(
                f"SELECT {self._APPROVAL_COLUMNS} FROM clip_approvals "
                "WHERE job_id = ? AND clip_index = ?;",
                (job_id, int(clip_index)),
            ).fetchone()
        except sqlite3.DatabaseError as exc:
            raise JobStoreError(
                f"Failed to read approval for job {job_id}: {exc}"
            ) from exc
        return self._row_to_approval(row) if row is not None else None

    def find_approval_by_token(self, token_hash: str) -> ClipApproval | None:
        """Look up an approval by token hash. An unknown hash returns ``None``."""
        conn = self._get_connection()
        try:
            row = conn.execute(
                f"SELECT {self._APPROVAL_COLUMNS} FROM clip_approvals "
                "WHERE token_hash = ?;",
                (token_hash,),
            ).fetchone()
        except sqlite3.DatabaseError as exc:
            raise JobStoreError(f"Failed to look up approval token: {exc}") from exc
        return self._row_to_approval(row) if row is not None else None

    def list_approvals(self, job_id: str) -> list[ClipApproval]:
        conn = self._get_connection()
        try:
            rows = conn.execute(
                f"SELECT {self._APPROVAL_COLUMNS} FROM clip_approvals "
                "WHERE job_id = ? ORDER BY clip_index ASC;",
                (job_id,),
            ).fetchall()
        except sqlite3.DatabaseError as exc:
            raise JobStoreError(
                f"Failed to list approvals for job {job_id}: {exc}"
            ) from exc
        return [self._row_to_approval(row) for row in rows]

    def rotate_approval_token(
        self,
        job_id: str,
        clip_index: int,
        *,
        token_hash: str,
        token_expires_at: float,
        token_issued_at: float,
        now: float | None = None,
    ) -> ClipApproval:
        """Replace a pending row's token, invalidating the previous link."""
        moment = time.time() if now is None else now
        conn = self._get_connection()
        try:
            with conn:
                conn.execute(
                    """
                    UPDATE clip_approvals
                    SET token_hash = ?, token_expires_at = ?, token_issued_at = ?,
                        token_used_at = NULL, email_status = ?, email_error = NULL,
                        updated_at = ?
                    WHERE job_id = ? AND clip_index = ?;
                    """,
                    (
                        token_hash,
                        token_expires_at,
                        token_issued_at,
                        EMAIL_PENDING,
                        moment,
                        job_id,
                        int(clip_index),
                    ),
                )
        except sqlite3.DatabaseError as exc:
            raise JobStoreError(
                f"Failed to rotate approval token for job {job_id}: {exc}"
            ) from exc

        approval = self.get_approval(job_id, int(clip_index))
        if approval is None:
            raise KeyError(f"Unknown approval: {job_id}/{clip_index}")
        return approval

    def record_email_result(
        self,
        job_id: str,
        clip_index: int,
        *,
        email_status: str,
        error: str | None,
        message_id: str | None,
        sent_at: float | None,
        now: float | None = None,
    ) -> None:
        """Record delivery success/failure without touching the decision state."""
        moment = time.time() if now is None else now
        conn = self._get_connection()
        try:
            with conn:
                conn.execute(
                    """
                    UPDATE clip_approvals
                    SET email_status = ?, email_error = ?, message_id = ?,
                        email_sent_at = ?, updated_at = ?
                    WHERE job_id = ? AND clip_index = ?;
                    """,
                    (
                        email_status,
                        error,
                        message_id,
                        sent_at,
                        moment,
                        job_id,
                        int(clip_index),
                    ),
                )
        except sqlite3.DatabaseError as exc:
            raise JobStoreError(
                f"Failed to record email result for job {job_id}: {exc}"
            ) from exc

    def decide_approval(
        self,
        token_hash: str,
        *,
        decision: str,
        decided_by: str = "email",
        now: float | None = None,
    ) -> DecisionResult:
        """Apply an approve/reject decision atomically, then classify.

        The decision point is a single conditional ``UPDATE``. Exactly one
        concurrent caller can move a row out of ``pending``; every other caller
        (duplicate click, replay, conflicting decision) observes the winner and
        changes nothing.
        """
        if decision not in (DECISION_APPROVED, DECISION_REJECTED):
            raise ValueError(f"Unsupported decision: {decision!r}")

        moment = time.time() if now is None else now
        conn = self._get_connection()
        try:
            with conn:
                cursor = conn.execute(
                    """
                    UPDATE clip_approvals
                    SET status = ?, decided_at = ?, decided_by = ?,
                        token_used_at = ?, updated_at = ?
                    WHERE token_hash = ?
                      AND status = ?
                      AND token_used_at IS NULL
                      AND token_expires_at > ?;
                    """,
                    (
                        decision,
                        moment,
                        decided_by,
                        moment,
                        moment,
                        token_hash,
                        DECISION_PENDING,
                        moment,
                    ),
                )
                changed = cursor.rowcount
        except sqlite3.DatabaseError as exc:
            raise JobStoreError(f"Failed to apply approval decision: {exc}") from exc

        approval = self.find_approval_by_token(token_hash)

        if changed == 1:
            verb = "approved" if decision == DECISION_APPROVED else "rejected"
            return DecisionResult(OUTCOME_OK, approval, f"Clip {verb}.")

        if approval is None:
            return DecisionResult(
                OUTCOME_INVALID, None, "Unknown or superseded approval link."
            )
        if approval.token_used_at is not None:
            return DecisionResult(
                OUTCOME_USED, approval, "This approval link has already been used."
            )
        if approval.status != DECISION_PENDING:
            return DecisionResult(
                OUTCOME_ALREADY_DECIDED,
                approval,
                f"This clip was already {approval.status}.",
            )
        if approval.token_expires_at <= moment:
            return DecisionResult(
                OUTCOME_EXPIRED, approval, "This approval link has expired."
            )
        return DecisionResult(
            OUTCOME_ALREADY_DECIDED,
            approval,
            "This approval link is no longer valid.",
        )

    # --- Phase 5: publishing queue ----------------------------------------
    #
    # A separate table and a separate dimension, exactly like ``clip_approvals``:
    # nothing here ever writes to ``jobs`` or ``clip_approvals``. Every state
    # change is a single conditional ``UPDATE`` (or a gated ``INSERT ... SELECT``)
    # so concurrent workers can never claim the same item and duplicate enqueues
    # can never create a second row.

    _PUBLISH_COLUMNS = (
        "id, job_id, clip_index, output_path, title, description, hashtags, "
        "status, scheduled_for, attempt_count, last_error, claimed_at, claimed_by, "
        "claim_token, lease_expires_at, published_at, youtube_video_id, "
        "upload_status, upload_error, uploaded_at, created_at, updated_at"
    )

    @staticmethod
    def _row_to_publish_item(row: sqlite3.Row) -> PublishQueueItem:
        hashtags: tuple[str, ...] = ()
        raw_tags = row["hashtags"]
        if raw_tags:
            try:
                decoded = json.loads(raw_tags)
            except (json.JSONDecodeError, TypeError):
                decoded = []
            if isinstance(decoded, list):
                hashtags = tuple(str(tag) for tag in decoded)
        return PublishQueueItem(
            item_id=row["id"],
            job_id=row["job_id"],
            clip_index=int(row["clip_index"]),
            output_path=row["output_path"],
            title=row["title"],
            description=row["description"],
            hashtags=hashtags,
            status=row["status"],
            scheduled_for=row["scheduled_for"],
            attempt_count=int(row["attempt_count"]),
            last_error=row["last_error"],
            claimed_at=row["claimed_at"],
            claimed_by=row["claimed_by"],
            claim_token=row["claim_token"],
            lease_expires_at=row["lease_expires_at"],
            published_at=row["published_at"],
            youtube_video_id=row["youtube_video_id"],
            upload_status=row["upload_status"],
            upload_error=row["upload_error"],
            uploaded_at=row["uploaded_at"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def enqueue_publish_item(
        self,
        *,
        job_id: str,
        clip_index: int,
        output_path: str,
        title: str,
        description: str | None,
        hashtags: Any,
        status: str,
        scheduled_for: float | None,
        now: float | None = None,
    ) -> tuple[PublishQueueItem, bool]:
        """Insert one queue item, gated on an approved approval row.

        The ``INSERT ... SELECT ... WHERE EXISTS(...)`` makes "is it approved?"
        and "insert it once" a single atomic statement, and the
        ``ON CONFLICT(job_id, clip_index) DO NOTHING`` makes a repeat request a
        no-op. Returns ``(item, created)``.
        """
        if status not in (QUEUE_QUEUED, QUEUE_SCHEDULED):
            raise ValueError(f"Cannot enqueue directly into status {status!r}")

        moment = time.time() if now is None else now
        item_id = uuid.uuid4().hex
        tags_json = json.dumps(list(hashtags)) if hashtags else None
        conn = self._get_connection()
        try:
            with conn:
                cursor = conn.execute(
                    """
                    INSERT INTO publishing_queue (
                        id, job_id, clip_index, output_path, title, description,
                        hashtags, status, scheduled_for, attempt_count,
                        last_error, claimed_at, claimed_by, claim_token,
                        lease_expires_at, published_at, created_at, updated_at
                    )
                    SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, NULL, NULL,
                           NULL, NULL, NULL, ?, ?
                    WHERE EXISTS (
                        SELECT 1 FROM clip_approvals
                        WHERE job_id = ? AND clip_index = ? AND status = ?
                    )
                    ON CONFLICT(job_id, clip_index) DO NOTHING;
                    """,
                    (
                        item_id,
                        job_id,
                        int(clip_index),
                        output_path,
                        title,
                        description,
                        tags_json,
                        status,
                        scheduled_for,
                        moment,
                        moment,
                        job_id,
                        int(clip_index),
                        DECISION_APPROVED,
                    ),
                )
                created = cursor.rowcount == 1
        except sqlite3.DatabaseError as exc:
            raise JobStoreError(
                f"Failed to enqueue job {job_id} clip {clip_index}: {exc}"
            ) from exc

        item = self.get_publish_item_by_clip(job_id, int(clip_index))
        if item is None:
            # No row and no insert: the approval was not (or no longer) present.
            raise NotApprovedError(
                f"Clip {clip_index} of job {job_id} is not approved; refusing to enqueue."
            )
        return item, created

    def fill_publish_item_metadata(
        self,
        item_id: str,
        *,
        title: str,
        description: str | None,
        hashtags: Any,
        now: float | None = None,
    ) -> PublishQueueItem:
        """Fill *blank* snapshot fields on a mutable queue item.

        Never overwrites a non-empty title/description/hashtags, so a deliberate
        human edit survives. Published and cancelled items are left untouched;
        a claimed/publishing item may be filled by the worker that owns its
        claim (which is how legacy rows are repaired immediately before upload).
        Additive and safe on an existing database.
        """
        moment = time.time() if now is None else now
        tags_json = json.dumps(list(hashtags)) if hashtags else None
        conn = self._get_connection()
        try:
            with conn:
                conn.execute(
                    """
                    UPDATE publishing_queue
                    SET title = CASE
                            WHEN TRIM(COALESCE(title, '')) = '' THEN ? ELSE title
                        END,
                        description = CASE
                            WHEN TRIM(COALESCE(description, '')) = '' THEN ?
                            ELSE description
                        END,
                        hashtags = CASE
                            WHEN hashtags IS NULL OR hashtags IN ('', '[]') THEN ?
                            ELSE hashtags
                        END,
                        updated_at = ?
                    WHERE id = ? AND status IN (?, ?, ?, ?)
                      AND (
                        TRIM(COALESCE(title, '')) = ''
                        OR TRIM(COALESCE(description, '')) = ''
                        OR hashtags IS NULL OR hashtags IN ('', '[]')
                      );
                    """,
                    (
                        title,
                        description,
                        tags_json,
                        moment,
                        item_id,
                        QUEUE_QUEUED,
                        QUEUE_SCHEDULED,
                        QUEUE_FAILED,
                        QUEUE_PUBLISHING,
                    ),
                )
        except sqlite3.DatabaseError as exc:
            raise JobStoreError(
                f"Failed to backfill metadata for queue item {item_id}: {exc}"
            ) from exc

        item = self.get_publish_item(item_id)
        if item is None:
            raise QueueItemNotFoundError(f"Unknown queue item: {item_id}")
        return item

    def get_publish_item(self, item_id: str) -> PublishQueueItem | None:
        conn = self._get_connection()
        try:
            row = conn.execute(
                f"SELECT {self._PUBLISH_COLUMNS} FROM publishing_queue WHERE id = ?;",
                (item_id,),
            ).fetchone()
        except sqlite3.DatabaseError as exc:
            raise JobStoreError(f"Failed to read queue item {item_id}: {exc}") from exc
        return self._row_to_publish_item(row) if row is not None else None

    def get_publish_item_by_clip(
        self, job_id: str, clip_index: int
    ) -> PublishQueueItem | None:
        conn = self._get_connection()
        try:
            row = conn.execute(
                f"SELECT {self._PUBLISH_COLUMNS} FROM publishing_queue "
                "WHERE job_id = ? AND clip_index = ?;",
                (job_id, int(clip_index)),
            ).fetchone()
        except sqlite3.DatabaseError as exc:
            raise JobStoreError(
                f"Failed to read queue item for job {job_id}: {exc}"
            ) from exc
        return self._row_to_publish_item(row) if row is not None else None

    def list_publish_items(
        self,
        *,
        status: str | None = None,
        job_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[PublishQueueItem]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if job_id is not None:
            clauses.append("job_id = ?")
            params.append(job_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        conn = self._get_connection()
        try:
            rows = conn.execute(
                f"SELECT {self._PUBLISH_COLUMNS} FROM publishing_queue {where} "
                "ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?;",
                (*params, int(limit), int(offset)),
            ).fetchall()
        except sqlite3.DatabaseError as exc:
            raise JobStoreError(f"Failed to list queue items: {exc}") from exc
        return [self._row_to_publish_item(row) for row in rows]

    def count_publish_items(
        self, *, status: str | None = None, job_id: str | None = None
    ) -> int:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if job_id is not None:
            clauses.append("job_id = ?")
            params.append(job_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        conn = self._get_connection()
        try:
            row = conn.execute(
                f"SELECT COUNT(*) FROM publishing_queue {where};", tuple(params)
            ).fetchone()
        except sqlite3.DatabaseError as exc:
            raise JobStoreError(f"Failed to count queue items: {exc}") from exc
        return int(row[0]) if row is not None else 0

    def schedule_publish_item(
        self,
        item_id: str,
        *,
        scheduled_for: float | None,
        now: float | None = None,
    ) -> PublishQueueItem:
        """Atomically move a queued/scheduled item to scheduled or queued."""
        moment = time.time() if now is None else now
        target = QUEUE_SCHEDULED if scheduled_for is not None else QUEUE_QUEUED
        conn = self._get_connection()
        try:
            with conn:
                cursor = conn.execute(
                    """
                    UPDATE publishing_queue
                    SET status = ?, scheduled_for = ?, updated_at = ?
                    WHERE id = ? AND status IN (?, ?);
                    """,
                    (
                        target,
                        scheduled_for,
                        moment,
                        item_id,
                        QUEUE_QUEUED,
                        QUEUE_SCHEDULED,
                    ),
                )
                changed = cursor.rowcount
        except sqlite3.DatabaseError as exc:
            raise JobStoreError(f"Failed to schedule queue item {item_id}: {exc}") from exc

        item = self.get_publish_item(item_id)
        if item is None:
            raise QueueItemNotFoundError(f"Unknown queue item: {item_id}")
        if changed == 0:
            raise InvalidQueueTransition(
                f"Cannot schedule a {item.status!r} queue item."
            )
        return item

    def cancel_publish_item(
        self, item_id: str, *, now: float | None = None
    ) -> PublishQueueItem:
        """Atomically cancel a queued, scheduled, or failed item."""
        moment = time.time() if now is None else now
        conn = self._get_connection()
        try:
            with conn:
                cursor = conn.execute(
                    """
                    UPDATE publishing_queue
                    SET status = ?, updated_at = ?
                    WHERE id = ? AND status IN (?, ?, ?);
                    """,
                    (
                        QUEUE_CANCELLED,
                        moment,
                        item_id,
                        QUEUE_QUEUED,
                        QUEUE_SCHEDULED,
                        QUEUE_FAILED,
                    ),
                )
                changed = cursor.rowcount
        except sqlite3.DatabaseError as exc:
            raise JobStoreError(f"Failed to cancel queue item {item_id}: {exc}") from exc

        item = self.get_publish_item(item_id)
        if item is None:
            raise QueueItemNotFoundError(f"Unknown queue item: {item_id}")
        if changed == 0:
            raise InvalidQueueTransition(f"Cannot cancel a {item.status!r} queue item.")
        return item

    def retry_publish_item(
        self, item_id: str, *, now: float | None = None
    ) -> PublishQueueItem:
        """Atomically return a failed item to queued/scheduled and clear the claim."""
        moment = time.time() if now is None else now
        existing = self.get_publish_item(item_id)
        if existing is None:
            raise QueueItemNotFoundError(f"Unknown queue item: {item_id}")
        target = (
            QUEUE_SCHEDULED
            if existing.scheduled_for is not None and existing.scheduled_for > moment
            else QUEUE_QUEUED
        )
        conn = self._get_connection()
        try:
            with conn:
                cursor = conn.execute(
                    """
                    UPDATE publishing_queue
                    SET status = ?, last_error = NULL, claimed_at = NULL,
                        claimed_by = NULL, claim_token = NULL,
                        lease_expires_at = NULL, updated_at = ?
                    WHERE id = ? AND status = ?;
                    """,
                    (target, moment, item_id, QUEUE_FAILED),
                )
                changed = cursor.rowcount
        except sqlite3.DatabaseError as exc:
            raise JobStoreError(f"Failed to retry queue item {item_id}: {exc}") from exc

        if changed == 0:
            raise InvalidQueueTransition(
                f"Cannot retry a {existing.status!r} queue item."
            )
        item = self.get_publish_item(item_id)
        if item is None:  # pragma: no cover - row cannot vanish mid-statement
            raise JobStoreError(f"Queue item {item_id} vanished after retry")
        return item

    def _claim_publish_item(
        self,
        *,
        item_id: str | None,
        worker: str,
        lease_seconds: int,
        now: float,
    ) -> PublishQueueItem | None:
        """Shared atomic claim. One conditional UPDATE, one unique claim token.

        ``claimed_by`` records the *worker name* (safe to expose); the separate
        ``claim_token`` is the internal capability that later gates
        ``complete``/``fail``. The row is re-read by its unique token.
        """
        claim_token = uuid.uuid4().hex
        lease_expires_at = now + max(1, int(lease_seconds))

        if item_id is None:
            selector = (
                "id = ("
                "SELECT id FROM publishing_queue "
                "WHERE status IN (?, ?) "
                "AND (scheduled_for IS NULL OR scheduled_for <= ?) "
                "ORDER BY COALESCE(scheduled_for, created_at) ASC, created_at ASC "
                "LIMIT 1)"
            )
            where_params: tuple[Any, ...] = (QUEUE_QUEUED, QUEUE_SCHEDULED, now)
        else:
            selector = "id = ?"
            where_params = (item_id,)

        conn = self._get_connection()
        try:
            with conn:
                cursor = conn.execute(
                    f"""
                    UPDATE publishing_queue
                    SET status = ?, claimed_at = ?, claimed_by = ?,
                        claim_token = ?, lease_expires_at = ?,
                        attempt_count = attempt_count + 1,
                        last_error = NULL, updated_at = ?
                    WHERE {selector} AND status IN (?, ?)
                      AND (scheduled_for IS NULL OR scheduled_for <= ?);
                    """,
                    (
                        QUEUE_PUBLISHING,
                        now,
                        worker,
                        claim_token,
                        lease_expires_at,
                        now,
                        *where_params,
                        QUEUE_QUEUED,
                        QUEUE_SCHEDULED,
                        now,
                    ),
                )
                changed = cursor.rowcount
        except sqlite3.DatabaseError as exc:
            raise JobStoreError(f"Failed to claim queue item: {exc}") from exc

        if changed == 0:
            return None
        row = conn.execute(
            f"SELECT {self._PUBLISH_COLUMNS} FROM publishing_queue WHERE claim_token = ?;",
            (claim_token,),
        ).fetchone()
        return self._row_to_publish_item(row) if row is not None else None

    def claim_publish_item(
        self,
        item_id: str,
        *,
        worker: str,
        lease_seconds: int = 900,
        now: float | None = None,
    ) -> PublishQueueItem | None:
        return self._claim_publish_item(
            item_id=item_id,
            worker=worker,
            lease_seconds=lease_seconds,
            now=time.time() if now is None else now,
        )

    def claim_next_publish_item(
        self,
        *,
        worker: str,
        lease_seconds: int = 900,
        now: float | None = None,
    ) -> PublishQueueItem | None:
        return self._claim_publish_item(
            item_id=None,
            worker=worker,
            lease_seconds=lease_seconds,
            now=time.time() if now is None else now,
        )

    def complete_publish_item(
        self,
        item_id: str,
        *,
        claim_token: str,
        video_id: str | None = None,
        upload_status: str | None = None,
        now: float | None = None,
    ) -> PublishQueueItem:
        """Mark a claimed item published. Gated on the owning ``claim_token``.

        A worker that lost its lease (the item was released and perhaps
        re-claimed by another worker) has a stale token and is refused, so it
        can never complete an item owned by someone else.

        Phase 6: when ``video_id`` is supplied the YouTube video id and upload
        outcome are persisted in the same atomic statement, so an item can never
        be marked published without the video id it was published as.
        """
        moment = time.time() if now is None else now
        resolved_upload_status = upload_status
        if resolved_upload_status is None and video_id is not None:
            resolved_upload_status = "succeeded"
        conn = self._get_connection()
        try:
            with conn:
                cursor = conn.execute(
                    """
                    UPDATE publishing_queue
                    SET status = ?, published_at = ?, claimed_at = NULL,
                        claimed_by = NULL, claim_token = NULL,
                        lease_expires_at = NULL, last_error = NULL,
                        youtube_video_id = COALESCE(?, youtube_video_id),
                        upload_status = COALESCE(?, upload_status),
                        upload_error = NULL,
                        uploaded_at = CASE WHEN ? IS NULL THEN uploaded_at ELSE ? END,
                        updated_at = ?
                    WHERE id = ? AND status = ? AND claim_token = ?;
                    """,
                    (
                        QUEUE_PUBLISHED,
                        moment,
                        video_id,
                        resolved_upload_status,
                        video_id,
                        moment,
                        moment,
                        item_id,
                        QUEUE_PUBLISHING,
                        claim_token,
                    ),
                )
                changed = cursor.rowcount
        except sqlite3.DatabaseError as exc:
            raise JobStoreError(
                f"Failed to complete queue item {item_id}: {exc}"
            ) from exc

        if changed == 0:
            raise InvalidQueueTransition(
                "Only the worker holding the current claim can complete this "
                "queue item."
            )
        item = self.get_publish_item(item_id)
        if item is None:  # pragma: no cover
            raise JobStoreError(f"Queue item {item_id} vanished after completion")
        return item

    def fail_publish_item(
        self,
        item_id: str,
        *,
        error: str,
        claim_token: str,
        upload_status: str | None = None,
        now: float | None = None,
    ) -> PublishQueueItem:
        """Mark a claimed item failed. Gated on the owning ``claim_token``.

        Like :meth:`complete_publish_item`, a stale worker cannot fail (and thus
        disturb) an item it no longer owns. Phase 6 records the upload outcome
        (e.g. ``failed`` or ``ambiguous``) alongside the sanitized reason.
        """
        moment = time.time() if now is None else now
        conn = self._get_connection()
        try:
            with conn:
                cursor = conn.execute(
                    """
                    UPDATE publishing_queue
                    SET status = ?, last_error = ?, claimed_at = NULL,
                        claimed_by = NULL, claim_token = NULL,
                        lease_expires_at = NULL,
                        upload_status = COALESCE(?, upload_status),
                        upload_error = ?,
                        updated_at = ?
                    WHERE id = ? AND status = ? AND claim_token = ?;
                    """,
                    (
                        QUEUE_FAILED,
                        error,
                        upload_status,
                        error,
                        moment,
                        item_id,
                        QUEUE_PUBLISHING,
                        claim_token,
                    ),
                )
                changed = cursor.rowcount
        except sqlite3.DatabaseError as exc:
            raise JobStoreError(f"Failed to fail queue item {item_id}: {exc}") from exc

        item = self.get_publish_item(item_id)
        if item is None:
            raise QueueItemNotFoundError(f"Unknown queue item: {item_id}")
        if changed == 0:
            raise InvalidQueueTransition(
                "Only the worker holding the current claim can fail this queue "
                "item."
            )
        return item

    def release_stale_publish_claims(self, *, now: float | None = None) -> int:
        """Fail items whose publishing lease has expired; return the count.

        Mirrors job recovery: an interrupted worker's item does not silently
        resume. It becomes ``failed`` and needs an explicit retry.
        """
        moment = time.time() if now is None else now
        conn = self._get_connection()
        try:
            with conn:
                cursor = conn.execute(
                    """
                    UPDATE publishing_queue
                    SET status = ?, claimed_at = NULL, claimed_by = NULL,
                        claim_token = NULL, lease_expires_at = NULL,
                        last_error = COALESCE(
                            last_error,
                            'Publishing lease expired before the worker finished.'
                        ),
                        updated_at = ?
                    WHERE status = ? AND lease_expires_at IS NOT NULL
                      AND lease_expires_at <= ?;
                    """,
                    (QUEUE_FAILED, moment, QUEUE_PUBLISHING, moment),
                )
                return cursor.rowcount
        except sqlite3.DatabaseError as exc:
            raise JobStoreError(f"Failed to release stale queue claims: {exc}") from exc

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

    def __del__(self) -> None:
        """Best-effort cleanup so a dropped store releases its database.

        ``close()`` is idempotent, so an explicit close followed by
        finalization is safe. A store may be finalized without ever being
        closed (e.g. a local variable going out of scope), and for an in-memory
        store that is what releases the shared-cache database instead of letting
        it linger for the life of the process.
        """
        try:
            self.close()
        except Exception:  # noqa: BLE001 - finalizers must never raise
            pass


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
    source_size = _source_size(info)
    try:
        plan = deps.plan(
            transcript.segments,
            info.duration,
            settings=gemini_settings,
            client=gemini_client,
            source_size=source_size,
        )
    except Exception as exc:  # noqa: BLE001
        raise PipelineError(
            f"Edit planning failed: {exc}", stage=STAGE_PLANNING
        ) from exc

    plan_path = artifacts_dir / "plan.json"
    plan_path.write_text(
        json.dumps(_plan_to_dict(plan), indent=2), encoding="utf-8"
    )

    # 5. Resolve the framing for every clip (bounded, optional visual step).
    stage(STAGE_FRAMING)
    framings = _resolve_framings(
        deps,
        plan,
        source,
        source_size=source_size,
        target_size=(opts.width, opts.height),
        gemini_settings=gemini_settings,
        gemini_client=gemini_client,
    )

    # 6. Render each clip.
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
        if framings[index] is not None:
            # The framing is the geometry; the request-level strategy is not
            # applied for this clip, so the crop cannot happen twice.
            clip_options = replace(clip_options, framing=framings[index])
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
                framing=framings[index],
                crop_geometry=result.crop_geometry,
            )
        )

    # 7. Generate publishing metadata for every clip (best-effort, bounded).
    #
    # This runs after rendering and before the job is marked done, so the
    # approval email and the publishing queue both see the final title and
    # description. A failure here is converted into deterministic fallback
    # metadata; it must never fail an otherwise complete job. When the feature
    # is disabled the rendered clips are returned unchanged, so pre-Phase-7
    # behaviour (and records) stay byte-for-byte compatible.
    if metadata_enabled():
        stage(STAGE_METADATA)
        rendered = _attach_metadata(
            rendered,
            transcript.segments,
            gemini_settings=gemini_settings,
            gemini_client=gemini_client,
            metadata_fn=deps.metadata,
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


def _attach_metadata(
    rendered: list[RenderedClip],
    segments: Any,
    *,
    gemini_settings: Any | None,
    gemini_client: Any | None,
    metadata_fn: Callable[..., ClipMetadata],
) -> list[RenderedClip]:
    """Attach validated metadata to every rendered clip, never raising.

    The transcript window is passed as a plain string so the metadata service
    has no dependency on the transcription layer. A custom hook that raises or
    returns the wrong type is treated exactly like a Gemini failure.
    """
    enriched: list[RenderedClip] = []
    for clip in rendered:
        try:
            context = build_clip_context(segments, clip.start, clip.end)
            metadata = metadata_fn(
                title=clip.title,
                hook=clip.hook,
                caption=clip.caption,
                rationale=clip.rationale,
                transcript=context,
                start=clip.start,
                end=clip.end,
                settings=gemini_settings,
                client=gemini_client,
            )
        except Exception as exc:  # noqa: BLE001 - metadata is best-effort
            logger.warning(
                "Metadata generation failed for clip %d: %s", clip.index, exc
            )
            metadata = fallback_metadata(
                title=clip.title,
                hook=clip.hook,
                caption=clip.caption,
                rationale=clip.rationale,
                error=f"{type(exc).__name__}: {str(exc)[:300]}",
            )
        if not isinstance(metadata, ClipMetadata):
            logger.warning(
                "Metadata hook returned %s for clip %d; using fallback.",
                type(metadata).__name__,
                clip.index,
            )
            metadata = fallback_metadata(
                title=clip.title,
                hook=clip.hook,
                caption=clip.caption,
                rationale=clip.rationale,
                error="The metadata hook returned an unexpected value.",
            )
        enriched.append(replace(clip, metadata=metadata))
    return enriched


def _source_size(info: MediaInfo) -> tuple[int, int] | None:
    """The source frame size, when ffprobe reported usable dimensions."""
    if info.width is None or info.height is None:
        return None
    if info.width < 2 or info.height < 2:
        return None
    return (int(info.width), int(info.height))


def _resolve_framings(
    deps: PipelineHooks,
    plan: EditPlan,
    source: Path,
    *,
    source_size: tuple[int, int] | None,
    target_size: tuple[int, int],
    gemini_settings: Any | None,
    gemini_client: Any | None,
) -> list[ClipFraming | None]:
    """Resolve the effective framing for every clip, in plan order.

    Precedence, so a decision is never silently replaced by a coincidence:

    1. the bounded visual-analysis step (sampled stills), when enabled and
       successful — it has the best evidence for subject placement;
    2. the framing the text-only plan chose;
    3. ``None``, meaning the renderer keeps the request-level strategy, which is
       the pre-Phase-3.2 behaviour for a plan that carries no framing.

    Framing is an enhancement, so this never fails the job: an unavailable
    model, a rejected request or an unreadable source simply leaves the
    previous decision in place. Requests and sampled frames are capped per job
    and this layer performs no retries of its own (the Gemini client applies
    only its bounded transient retry, once per request).
    """
    framings: list[ClipFraming | None] = []
    requests_left = MAX_FRAMING_REQUESTS_PER_JOB
    frames_left = MAX_FRAMES_PER_JOB

    for index, clip in enumerate(plan.clips):
        framing = clip.framing
        if requests_left > 0 and frames_left > 0:
            max_frames = min(MAX_FRAMES_PER_CLIP, frames_left)
            requests_left -= 1
            frames_left -= max_frames
            try:
                analysed = deps.plan_framing(
                    source,
                    clip.start,
                    clip.end,
                    source_size=source_size,
                    target_size=target_size,
                    settings=gemini_settings,
                    client=gemini_client,
                    context=clip.hook,
                    max_frames=max_frames,
                )
            except Exception as exc:  # noqa: BLE001 - framing is best-effort
                logger.warning(
                    "Framing analysis failed for clip %d: %s", index, exc
                )
                analysed = None
            if analysed is not None:
                framing = analysed
        framings.append(framing)

    return framings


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
    notifier: Callable[..., Any] | None = None,
) -> JobRecord:
    """Execute a queued job, recording success or a actionable failure.

    ``burn_captions`` defaults to on, matching :func:`execute_pipeline`.

    ``notifier`` is the Phase 4 approval-email hook, called best-effort once a
    job succeeds. It defaults to the real, opt-in implementation
    (:func:`app.services.approvals.notify_job`), which is a no-op unless
    approval is enabled in the environment. Tests inject a fake here so no
    email is ever sent.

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

    record = store.update(
        job_id,
        status=STATUS_SUCCEEDED,
        stage=STAGE_DONE,
        error=None,
        artifacts_dir=str(result.artifacts_dir),
        clips=[_clip_to_record(clip) for clip in result.clips],
    )

    # Phase 4: make the clips eligible for human review. Best-effort: a
    # delivery or configuration problem must never turn a completed job into a
    # failed one, and nothing is ever marked as emailed when it was not.
    _notify_approvals(store, record, notifier)
    return record


def _clip_to_record(clip: RenderedClip) -> dict[str, Any]:
    """Serialize one rendered clip for the job record.

    The publishing fields are only added when metadata generation ran. With
    ``METADATA_ENABLED=false`` the record keeps exactly its pre-Phase-7 shape
    (the planner title and the caption remain the effective values).
    """
    record: dict[str, Any] = {
        "index": clip.index,
        "start": clip.start,
        "end": clip.end,
        "title": clip.title,
        "hook": clip.hook,
        "rationale": clip.rationale,
        "caption": clip.caption,
        "output": str(clip.output_path),
        "captions": str(clip.caption_path) if clip.caption_path else None,
        "framing": clip.framing.to_dict() if clip.framing else None,
        "crop": clip.crop_geometry.to_dict() if clip.crop_geometry else None,
    }
    if clip.metadata is not None:
        record.update(
            {
                # ``title`` above stays the planner's title only when metadata
                # is unavailable; the effective publishing title is this one.
                "title": clip.metadata.title,
                "description": clip.metadata.description,
                "hashtags": list(clip.metadata.hashtags),
                "metadata": clip.metadata.to_dict(),
            }
        )
    return record


def _notify_approvals(
    store: JobStore, record: JobRecord, notifier: Callable[..., Any] | None
) -> None:
    """Run the approval notifier, swallowing every failure."""
    if record.status != STATUS_SUCCEEDED:
        return
    fn = notifier or notify_job
    try:
        fn(record, store=store)
    except Exception as exc:  # noqa: BLE001 - approval must never fail a job
        logger.warning(
            "Approval notification failed for job %s: %s", record.id, exc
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
        "source_width": plan.source_width,
        "source_height": plan.source_height,
        "source_aspect_ratio": plan.source_aspect_ratio,
        "clips": [
            {
                "start": clip.start,
                "end": clip.end,
                "hook": clip.hook,
                "title": clip.title,
                "rationale": clip.rationale,
                "caption": clip.caption,
                "justification": clip.justification,
                "framing": clip.framing.to_dict() if clip.framing else None,
            }
            for clip in plan.clips
        ],
    }
