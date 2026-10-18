"""Tests for Phase 2.2 safe interrupted-job recovery.

Verifies:
1. Application startup identifies jobs left in queued/running states by an aborted process.
2. Stale running and queued jobs are marked as interrupted with clear diagnostic reasons.
3. Jobs are not automatically resumed or rerun.
4. Job records are not duplicated and completed outputs/artifacts are not overwritten.
5. Completed and failed jobs remain unchanged.
6. Simulates server restart cycles using the same persistent SQLite database.
7. Existing API response schemas remain fully compatible.
"""

from __future__ import annotations

from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.video_pipeline import (
    STAGE_DONE,
    STAGE_PLANNING,
    STAGE_RENDERING,
    STAGE_TRANSCRIBING,
    STATUS_FAILED,
    STATUS_INTERRUPTED,
    STATUS_QUEUED,
    STATUS_RUNNING,
    STATUS_SUCCEEDED,
    JobStore,
)
import app.services.video_pipeline as pipeline_module


def test_recover_interrupted_jobs_marks_running_and_queued_states(tmp_path: Path) -> None:
    """Only queued and running jobs are marked interrupted on recovery; others remain unchanged."""
    db_path = tmp_path / "jobs.db"
    store1 = JobStore(db_path=db_path)

    # 1. Job that crashed while running in the transcribing stage
    j_running = store1.create("running.mp4", "/incoming/running.mp4")
    store1.update(
        j_running.id,
        status=STATUS_RUNNING,
        stage=STAGE_TRANSCRIBING,
        error=None,
    )

    # 2. Job that was queued when process crashed before starting
    j_queued = store1.create("queued.mp4", "/incoming/queued.mp4")

    # 3. Completed job with rendered clips and artifacts
    j_succeeded = store1.create("succeeded.mp4", "/incoming/succeeded.mp4")
    clips = [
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
    ]
    store1.update(
        j_succeeded.id,
        status=STATUS_SUCCEEDED,
        stage=STAGE_DONE,
        error=None,
        artifacts_dir="/data/jobs/succeeded_artifacts",
        clips=clips,
    )

    # 4. Previously failed job
    j_failed = store1.create("failed.mp4", "/incoming/failed.mp4")
    store1.update(
        j_failed.id,
        status=STATUS_FAILED,
        stage=STAGE_PLANNING,
        error="Gemini 429 quota exceeded",
    )

    # 5. Previously interrupted job
    j_interrupted = store1.create("prev_interrupted.mp4", "/incoming/prev.mp4")
    store1.update(
        j_interrupted.id,
        status=STATUS_INTERRUPTED,
        stage="probing",
        error="Previous crash",
    )

    store1.close()

    # Simulate server restart: new JobStore instance connects to the same SQLite database
    store2 = JobStore(db_path=db_path)
    recovered = store2.recover_interrupted_jobs()

    # Only the 2 orphaned in-flight jobs should be recovered
    assert len(recovered) == 2
    recovered_ids = {job.id for job in recovered}
    assert recovered_ids == {j_running.id, j_queued.id}

    # Stale running job verification: status is interrupted, stage is preserved, error is clear
    rec_running = store2.get(j_running.id)
    assert rec_running is not None
    assert rec_running.status == STATUS_INTERRUPTED
    assert rec_running.stage == STAGE_TRANSCRIBING
    assert "stage: transcribing" in (rec_running.error or "")
    assert "server restart" in (rec_running.error or "").lower()

    # Stale queued job verification: status is interrupted, error is clear
    rec_queued = store2.get(j_queued.id)
    assert rec_queued is not None
    assert rec_queued.status == STATUS_INTERRUPTED
    assert "queued before execution began" in (rec_queued.error or "")

    # Completed job must remain completely untouched
    rec_succeeded = store2.get(j_succeeded.id)
    assert rec_succeeded is not None
    assert rec_succeeded.status == STATUS_SUCCEEDED
    assert rec_succeeded.stage == STAGE_DONE
    assert rec_succeeded.error is None
    assert rec_succeeded.artifacts_dir == "/data/jobs/succeeded_artifacts"
    assert rec_succeeded.clips == clips

    # Failed job must remain completely untouched
    rec_failed = store2.get(j_failed.id)
    assert rec_failed is not None
    assert rec_failed.status == STATUS_FAILED
    assert rec_failed.stage == STAGE_PLANNING
    assert rec_failed.error == "Gemini 429 quota exceeded"

    # Pre-existing interrupted job must remain untouched
    rec_interrupted = store2.get(j_interrupted.id)
    assert rec_interrupted is not None
    assert rec_interrupted.status == STATUS_INTERRUPTED
    assert rec_interrupted.stage == "probing"
    assert rec_interrupted.error == "Previous crash"

    # Total record count is unchanged (no duplicates created)
    all_jobs = store2.all()
    assert len(all_jobs) == 5

    # Subsequent recovery call is idempotent
    second_recovery = store2.recover_interrupted_jobs()
    assert second_recovery == []

    store2.close()


def test_app_lifespan_startup_recovers_interrupted_jobs(tmp_path: Path, monkeypatch) -> None:
    """FastAPI startup lifespan marks stale jobs as interrupted on application start."""
    db_path = tmp_path / "jobs.db"
    store1 = JobStore(db_path=db_path)

    # Create job that crashed while in rendering stage
    job = store1.create("crashed_render.mp4", "/path/crashed_render.mp4")
    store1.update(job.id, status=STATUS_RUNNING, stage=STAGE_RENDERING)
    store1.close()

    # New store instance pointing to same database
    store2 = JobStore(db_path=db_path)
    monkeypatch.setattr(pipeline_module, "get_job_store", lambda db_path=None: store2)

    # Entering TestClient context executes the application lifespan startup
    with TestClient(app) as client:
        response = client.get(f"/videos/jobs/{job.id}")
        assert response.status_code == 200
        body = response.json()

        assert body["job_id"] == job.id
        assert body["source"] == "crashed_render.mp4"
        assert body["status"] == STATUS_INTERRUPTED
        assert body["stage"] == STAGE_RENDERING
        assert "stage: rendering" in body["error"]
        assert "server restart" in body["error"].lower()

    store2.close()


def test_recovery_does_not_automatically_rerun(tmp_path: Path) -> None:
    """Recovery must only update the job record; it does not launch execution or background tasks."""
    db_path = tmp_path / "jobs.db"
    store = JobStore(db_path=db_path)

    job = store.create("job.mp4", "/incoming/job.mp4")
    store.update(job.id, status=STATUS_RUNNING, stage=STAGE_PLANNING)

    # Call recovery
    recovered = store.recover_interrupted_jobs()
    assert len(recovered) == 1

    # Verify status is interrupted, NOT queued or running
    updated = store.get(job.id)
    assert updated is not None
    assert updated.status == STATUS_INTERRUPTED
    assert updated.stage == STAGE_PLANNING

    store.close()


def test_recovery_on_empty_store_returns_empty_list(tmp_path: Path) -> None:
    """Calling recovery on a store with no in-flight jobs returns an empty list safely."""
    store = JobStore(db_path=tmp_path / "jobs.db")
    assert store.recover_interrupted_jobs() == []
    store.close()
