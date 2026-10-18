"""Tests for Phase 2.1 persistent SQLite job store.

Verifies:
1. Persistence across store recreation (re-opening SQLite preserves status,
   error, stage, timestamps, artifacts_dir, and clips).
2. SQLite WAL mode and concurrency configuration.
3. Concurrent reads and updates within the single-process deployment.
4. Safe handling of missing and corrupted databases without deleting job records.
5. Clear recording of interrupted states (no automatic resume claims).
6. Compatibility with existing API response schemas.
"""

from __future__ import annotations

import concurrent.futures
from pathlib import Path
import sqlite3
import threading
import time

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.video_pipeline import (
    STAGE_DONE,
    STAGE_PROBING,
    STAGE_TRANSCRIBING,
    STATUS_FAILED,
    STATUS_INTERRUPTED,
    STATUS_QUEUED,
    STATUS_RUNNING,
    STATUS_SUCCEEDED,
    JobRecord,
    JobStore,
    JobStoreCorruptError,
    JobStoreError,
)
import app.services.video_pipeline as pipeline_module


def test_job_persists_across_store_recreation(tmp_path: Path) -> None:
    """A job created and updated in store 1 must be queryable in recreated store 2."""
    db_path = tmp_path / "jobs.db"
    store1 = JobStore(db_path=db_path)

    job = store1.create("source.mp4", Path("/media/incoming/source.mp4"))
    assert job.status == STATUS_QUEUED
    assert job.stage == ""
    assert job.error is None

    # Update job with failure state and error message
    store1.update(
        job.id,
        status=STATUS_FAILED,
        stage=STAGE_TRANSCRIBING,
        error="Whisper transcription timed out after 30s",
    )
    store1.close()

    # Recreate the store from the same SQLite database file
    store2 = JobStore(db_path=db_path)
    retrieved = store2.get(job.id)

    assert retrieved is not None
    assert retrieved.id == job.id
    assert retrieved.source_name == "source.mp4"
    assert retrieved.source_path == "/media/incoming/source.mp4"
    assert retrieved.status == STATUS_FAILED
    assert retrieved.stage == STAGE_TRANSCRIBING
    assert retrieved.error == "Whisper transcription timed out after 30s"
    assert retrieved.created_at == pytest.approx(job.created_at, abs=1e-3)
    assert retrieved.updated_at >= retrieved.created_at
    store2.close()


def test_job_store_recreation_preserves_succeeded_job_and_clips(tmp_path: Path) -> None:
    """A succeeded job with artifacts and clips is preserved across store recreation."""
    db_path = tmp_path / "jobs.db"
    store1 = JobStore(db_path=db_path)

    job = store1.create("video.mp4", "/incoming/video.mp4")
    clips = [
        {
            "index": 0,
            "start": 1.0,
            "end": 12.5,
            "title": "Opening Hook",
            "hook": "Did you know this?",
            "rationale": "High energy intro",
            "caption": "Captioned text",
            "output": "/data/jobs/out_0.mp4",
            "captions": "/data/jobs/out_0.srt",
        },
        {
            "index": 1,
            "start": 15.0,
            "end": 28.0,
            "title": "Core Segment",
            "hook": "Here is the key insight",
            "rationale": "Most engaging point",
            "caption": "More text",
            "output": "/data/jobs/out_1.mp4",
            "captions": None,
        },
    ]

    store1.update(
        job.id,
        status=STATUS_SUCCEEDED,
        stage=STAGE_DONE,
        error=None,
        artifacts_dir="/data/jobs/artifacts_123",
        clips=clips,
    )
    store1.close()

    store2 = JobStore(db_path=db_path)
    retrieved = store2.get(job.id)

    assert retrieved is not None
    assert retrieved.status == STATUS_SUCCEEDED
    assert retrieved.stage == STAGE_DONE
    assert retrieved.error is None
    assert retrieved.artifacts_dir == "/data/jobs/artifacts_123"
    assert retrieved.clips == clips

    # Verify to_dict compatibility with API schema
    data = retrieved.to_dict()
    assert data["job_id"] == job.id
    assert data["source"] == "video.mp4"
    assert data["status"] == STATUS_SUCCEEDED
    assert data["stage"] == STAGE_DONE
    assert data["artifacts_dir"] == "/data/jobs/artifacts_123"
    assert len(data["clips"]) == 2
    store2.close()


def test_wal_mode_and_pragmas_enabled(tmp_path: Path) -> None:
    """Store database must have WAL mode and busy timeout configured."""
    db_path = tmp_path / "jobs.db"
    store = JobStore(db_path=db_path)

    # Inspect SQLite database file directly for persistent journal mode
    raw_conn = sqlite3.connect(db_path)
    try:
        journal_mode = raw_conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert journal_mode.lower() == "wal"
    finally:
        raw_conn.close()

    # Inspect the store's connection for per-connection pragmas
    conn = store._get_connection()
    busy_timeout = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
    assert busy_timeout >= 5000

    foreign_keys = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
    assert foreign_keys == 1

    store.close()


def test_concurrent_reads_and_updates(tmp_path: Path) -> None:
    """Concurrent readers and writers within a single process must not error or corrupt data."""
    db_path = tmp_path / "concurrent_jobs.db"
    store = JobStore(db_path=db_path)

    # Pre-create 10 jobs
    job_ids = [store.create(f"clip_{i}.mp4", f"/path/clip_{i}.mp4").id for i in range(10)]

    errors: list[Exception] = []

    def reader_task(worker_id: int) -> None:
        try:
            for _ in range(25):
                for jid in job_ids:
                    record = store.get(jid)
                    assert record is not None
                    assert record.id == jid
                    assert record.source_name.startswith("clip_")
                all_jobs = store.all()
                assert len(all_jobs) == len(job_ids)
        except Exception as exc:
            errors.append(exc)

    def writer_task(worker_id: int) -> None:
        try:
            for iteration in range(20):
                jid = job_ids[(worker_id + iteration) % len(job_ids)]
                store.update(
                    jid,
                    status=STATUS_RUNNING,
                    stage=f"worker_{worker_id}_stage_{iteration}",
                )
        except Exception as exc:
            errors.append(exc)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = []
        for w in range(4):
            futures.append(executor.submit(writer_task, w))
            futures.append(executor.submit(reader_task, w))
        for f in futures:
            f.result()

    store.close()

    assert not errors, f"Concurrent operations encountered errors: {errors}"


def test_missing_database_creates_safely(tmp_path: Path) -> None:
    """Creating a store pointing to a missing path safely creates parent dirs and schema."""
    db_path = tmp_path / "deep" / "nested" / "dir" / "jobs.db"
    assert not db_path.exists()

    store = JobStore(db_path=db_path)
    assert db_path.is_file()

    job = store.create("test.mp4", "/path/test.mp4")
    assert store.get(job.id) is not None
    store.close()


def test_corrupt_database_raises_safely_without_deleting_records(tmp_path: Path) -> None:
    """Corrupted database must raise JobStoreCorruptError and preserve the file on disk."""
    db_path = tmp_path / "corrupt_jobs.db"
    corrupt_content = b"This is invalid garbage data simulating a corrupted SQLite database header."
    db_path.write_bytes(corrupt_content)

    with pytest.raises(JobStoreCorruptError) as exc_info:
        JobStore(db_path=db_path)

    # Must explain the error with the database path
    assert str(db_path) in str(exc_info.value)

    # CRITICAL: Corrupted file must NOT be deleted or overwritten
    assert db_path.exists()
    assert db_path.read_bytes() == corrupt_content


def test_interrupted_job_state_recorded_clearly(tmp_path: Path) -> None:
    """An interrupted job is explicitly recorded with status and reason, not resumed."""
    db_path = tmp_path / "jobs.db"
    store1 = JobStore(db_path=db_path)

    job = store1.create("interrupted_video.mp4", "/incoming/interrupted_video.mp4")
    store1.update(job.id, status=STATUS_RUNNING, stage=STAGE_PROBING)

    # Simulate process shutdown recording interrupted state
    interrupted_job = store1.record_interrupted(
        job.id, reason="Worker interrupted by server restart"
    )
    assert interrupted_job.status == STATUS_INTERRUPTED
    assert interrupted_job.error == "Worker interrupted by server restart"
    store1.close()

    # Recreate store; verify interrupted state remains without claiming auto-resumption
    store2 = JobStore(db_path=db_path)
    retrieved = store2.get(job.id)
    assert retrieved is not None
    assert retrieved.status == STATUS_INTERRUPTED
    assert retrieved.error == "Worker interrupted by server restart"
    store2.close()


def test_update_unknown_job_raises_keyerror(tmp_path: Path) -> None:
    """Updating a non-existent job must raise KeyError."""
    store = JobStore(db_path=tmp_path / "jobs.db")
    with pytest.raises(KeyError, match="Unknown job: non_existent_id"):
        store.update("non_existent_id", status=STATUS_FAILED)
    store.close()


def test_all_jobs_ordering_and_persistence(tmp_path: Path) -> None:
    """store.all() returns all jobs ordered by creation timestamp."""
    db_path = tmp_path / "jobs.db"
    store1 = JobStore(db_path=db_path)

    j1 = store1.create("first.mp4", "/path/first.mp4")
    time.sleep(0.01)
    j2 = store1.create("second.mp4", "/path/second.mp4")
    time.sleep(0.01)
    j3 = store1.create("third.mp4", "/path/third.mp4")
    store1.close()

    store2 = JobStore(db_path=db_path)
    jobs = store2.all()
    assert len(jobs) == 3
    assert [j.id for j in jobs] == [j1.id, j2.id, j3.id]
    store2.close()


def test_identity_caching_within_same_store(tmp_path: Path) -> None:
    """Within a single store instance, get() returns the cached JobRecord identity."""
    store = JobStore(db_path=tmp_path / "jobs.db")
    job = store.create("source.mp4", "/path/source.mp4")

    # Identity check matches contract expected by existing test suite
    assert store.get(job.id) is job

    updated = store.update(job.id, status=STATUS_RUNNING)
    assert updated is job
    assert job.status == STATUS_RUNNING
    store.close()


def test_in_memory_mode_shared_across_connections() -> None:
    """db_path=':memory:' works in-memory and shares state across store calls."""
    store = JobStore(db_path=":memory:")
    job = store.create("mem.mp4", "/path/mem.mp4")
    assert store.get(job.id) is not None
    assert store.get(job.id).source_name == "mem.mp4"
    store.close()


# --- in-memory database isolation (Phase 4 finalization) ----------------------


def test_in_memory_stores_have_isolated_databases() -> None:
    """Two simultaneously-live in-memory stores must not share data."""
    store_a = JobStore(db_path=":memory:")
    store_b = JobStore(db_path=":memory:")

    job_a = store_a.create("a.mp4", "/path/a.mp4")
    job_b = store_b.create("b.mp4", "/path/b.mp4")

    assert [j.id for j in store_a.all()] == [job_a.id]
    assert [j.id for j in store_b.all()] == [job_b.id]
    assert store_a.get(job_b.id) is None
    assert store_b.get(job_a.id) is None

    store_a.close()
    store_b.close()


def test_mutating_one_in_memory_store_does_not_affect_another() -> None:
    """Writes in one in-memory store must be invisible to another."""
    store_a = JobStore(db_path=":memory:")
    store_b = JobStore(db_path=":memory:")

    job = store_a.create("a.mp4", "/path/a.mp4")
    store_a.update(job.id, status=STATUS_SUCCEEDED, stage=STAGE_DONE)

    assert store_a.get(job.id).status == STATUS_SUCCEEDED
    assert store_b.get(job.id) is None
    assert store_b.all() == []
    # A store with no rows of its own has nothing to recover.
    assert store_b.recover_interrupted_jobs() == []

    store_a.close()
    store_b.close()


def test_dropping_in_memory_store_releases_its_database() -> None:
    """Dropping an in-memory store must release its database.

    No ``gc.collect()`` is forced: a store that goes out of scope must release
    its connections immediately, otherwise a named in-memory database lingers
    and a later store whose ``id`` is recycled can attach to stale data.
    """
    store = JobStore(db_path=":memory:")
    store.create("a.mp4", "/path/a.mp4")
    uri = store._mem_uri

    del store

    conn = sqlite3.connect(uri, uri=True)
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("SELECT id FROM jobs").fetchone()
    finally:
        conn.close()


def test_single_in_memory_store_shares_state_across_threads() -> None:
    """One in-memory store must still share its database across its connections."""
    store = JobStore(db_path=":memory:")
    job = store.create("mem.mp4", "/path/mem.mp4")

    results: list[bool] = []

    def worker() -> None:
        results.append(store.get(job.id) is not None)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert results == [True, True, True, True]
    store.close()


def test_sequential_in_memory_stores_never_inherit_data() -> None:
    """Creating many in-memory stores in turn must never leak data between them.

    Each store is dropped without an explicit ``close()`` so that finalization
    (not a manual close) is what has to keep them isolated.
    """
    for index in range(60):
        store = JobStore(db_path=":memory:")
        assert store.all() == []
        job = store.create(f"clip_{index}.mp4", f"/path/clip_{index}.mp4")
        assert [j.id for j in store.all()] == [job.id]


def test_in_memory_close_releases_database_and_is_idempotent() -> None:
    """An explicit close releases the database and may be called repeatedly."""
    store = JobStore(db_path=":memory:")
    store.create("a.mp4", "/path/a.mp4")
    uri = store._mem_uri

    store.close()
    store.close()  # must not raise

    conn = sqlite3.connect(uri, uri=True)
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("SELECT id FROM jobs").fetchone()
    finally:
        conn.close()


def test_api_compatibility_after_store_recreation(tmp_path: Path, monkeypatch) -> None:
    """HTTP API GET /videos/jobs/{id} returns 200 with schema matching after store recreation."""
    db_path = tmp_path / "jobs.db"
    store1 = JobStore(db_path=db_path)

    # Create job in store 1
    job = store1.create("api_test.mp4", "/path/api_test.mp4")
    store1.update(
        job.id,
        status=STATUS_SUCCEEDED,
        stage=STAGE_DONE,
        error=None,
        artifacts_dir="/data/jobs/artifacts",
        clips=[
            {
                "index": 0,
                "start": 0.0,
                "end": 10.0,
                "title": "Clip 0",
                "hook": "Hook",
                "rationale": "Rationale",
                "caption": "Caption",
                "output": "/data/jobs/out.mp4",
                "captions": None,
            }
        ],
    )
    store1.close()

    # Recreate store (simulating Uvicorn restart)
    recreated_store = JobStore(db_path=db_path)
    monkeypatch.setattr(pipeline_module, "get_job_store", lambda: recreated_store)

    client = TestClient(app)
    response = client.get(f"/videos/jobs/{job.id}")
    assert response.status_code == 200
    body = response.json()

    assert body["job_id"] == job.id
    assert body["source"] == "api_test.mp4"
    assert body["status"] == STATUS_SUCCEEDED
    assert body["stage"] == STAGE_DONE
    assert body["error"] is None
    assert body["artifacts_dir"] == "/data/jobs/artifacts"
    assert len(body["clips"]) == 1
    assert body["clips"][0]["title"] == "Clip 0"
    assert isinstance(body["created_at"], float)
    assert isinstance(body["updated_at"], float)

    recreated_store.close()
