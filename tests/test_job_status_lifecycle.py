"""Regression tests for job status queryability (job-status 404 debugging).

Guards the contract behind ``GET /videos/jobs/{id}``: a job submitted through
``POST /videos/preview`` stays queryable while it is processing, after it
succeeds, and after it fails — and both routes provably share one store.

No real footage, no Gemini call, and no ffmpeg/whisper process runs here: the
background runner is stubbed, so only store and routing semantics are
exercised.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import ENV_DATA_DIR, ENV_INCOMING_DIR
from app.main import app
from app.services.video_pipeline import (
    STATUS_FAILED,
    STATUS_RUNNING,
    STATUS_SUCCEEDED,
    STAGE_TRANSCRIBING,
    JobStore,
)

import app.services.video_pipeline as pipeline_module


@pytest.fixture()
def env(monkeypatch, tmp_path: Path) -> None:
    """Point incoming/data dirs at a scratch tree holding one fake clip."""
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    (incoming / "clip.mp4").write_bytes(b"fake video")
    monkeypatch.setenv(ENV_INCOMING_DIR, str(incoming))
    monkeypatch.setenv(ENV_DATA_DIR, str(tmp_path / "data"))


def _submit(client: TestClient) -> str:
    response = client.post("/videos/preview", json={"path": "clip.mp4"})
    assert response.status_code == 202
    return response.json()["job_id"]


def test_job_is_queryable_while_processing(env, monkeypatch) -> None:
    """An in-flight job (status running) must be visible to the status route."""
    fresh_store = JobStore()

    def stub_run_job(job_id: str, **kwargs: Any):
        # Simulate a job that is still mid-pipeline when the client polls.
        return kwargs["store"].update(
            job_id, status=STATUS_RUNNING, stage=STAGE_TRANSCRIBING
        )

    monkeypatch.setattr(pipeline_module, "get_job_store", lambda: fresh_store)
    monkeypatch.setattr(pipeline_module, "run_job", stub_run_job)

    client = TestClient(app)
    job_id = _submit(client)

    response = client.get(f"/videos/jobs/{job_id}")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == STATUS_RUNNING
    assert body["stage"] == STAGE_TRANSCRIBING


def test_job_is_queryable_after_success(env, monkeypatch) -> None:
    fresh_store = JobStore()

    def stub_run_job(job_id: str, **kwargs: Any):
        return kwargs["store"].update(
            job_id, status=STATUS_SUCCEEDED, stage="done"
        )

    monkeypatch.setattr(pipeline_module, "get_job_store", lambda: fresh_store)
    monkeypatch.setattr(pipeline_module, "run_job", stub_run_job)

    client = TestClient(app)
    job_id = _submit(client)

    response = client.get(f"/videos/jobs/{job_id}")
    assert response.status_code == 200
    assert response.json()["status"] == STATUS_SUCCEEDED


def test_job_is_queryable_after_failure(env, monkeypatch) -> None:
    """A failed job keeps its record (with the error) instead of vanishing."""
    fresh_store = JobStore()

    def stub_run_job(job_id: str, **kwargs: Any):
        return kwargs["store"].update(
            job_id,
            status=STATUS_FAILED,
            stage="transcribing",
            error="whisper model missing",
        )

    monkeypatch.setattr(pipeline_module, "get_job_store", lambda: fresh_store)
    monkeypatch.setattr(pipeline_module, "run_job", stub_run_job)

    client = TestClient(app)
    job_id = _submit(client)

    response = client.get(f"/videos/jobs/{job_id}")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == STATUS_FAILED
    assert body["error"] == "whisper model missing"

    # Polling is read-only: a second lookup still finds the same record.
    again = client.get(f"/videos/jobs/{job_id}")
    assert again.status_code == 200
    assert again.json()["job_id"] == job_id


def test_post_and_get_share_the_single_store_instance(env, monkeypatch) -> None:
    """Submission and status lookup must resolve one shared registry."""
    fresh_store = JobStore()
    monkeypatch.setattr(pipeline_module, "get_job_store", lambda: fresh_store)
    monkeypatch.setattr(
        pipeline_module,
        "run_job",
        lambda job_id, **kwargs: kwargs["store"].update(
            job_id, status=STATUS_SUCCEEDED, stage="done"
        ),
    )

    client = TestClient(app)
    job_id = _submit(client)

    # The record lives in the store the status route resolves through the
    # pipeline module: same accessor, same instance, no second registry.
    assert pipeline_module.get_job_store() is fresh_store
    assert fresh_store.get(job_id) is not None
    assert client.get(f"/videos/jobs/{job_id}").status_code == 200

    # The router reaches the pipeline through the module (late binding), so
    # both routes always observe the same store instance.
    import app.routers.videos as videos_module

    assert videos_module.video_pipeline is pipeline_module


def test_job_survives_in_process_module_reload(env, monkeypatch) -> None:
    """Reloading the pipeline module must not fork or wipe the registry.

    This is the in-process variant of the observed production bug: uvicorn's
    auto-reload restarts the worker (fresh process, fresh store -> 404 for
    pre-restart jobs). Within one process, a module re-import must re-attach
    to the same store instead of creating a second empty one.
    """
    def stub_run_job(job_id: str, **kwargs: Any):
        return kwargs["store"].update(
            job_id, status=STATUS_SUCCEEDED, stage="done"
        )

    # Snapshot the module namespace first: pytest bound the original classes
    # (PipelineError, JobRecord, ...) at collection time, and a reload
    # re-creates them, which would leak changed class identities into later
    # tests. The registry lives on the package module, so restoring this
    # namespace undoes the reload's side effects while keeping the store.
    saved_namespace = dict(pipeline_module.__dict__)
    monkeypatch.setattr(pipeline_module, "run_job", stub_run_job)

    try:
        client = TestClient(app)
        job_id = _submit(client)  # record is created via the real shared store

        importlib.reload(pipeline_module)

        response = client.get(f"/videos/jobs/{job_id}")
        assert response.status_code == 200
        assert response.json()["status"] == STATUS_SUCCEEDED
    finally:
        pipeline_module.__dict__.clear()
        pipeline_module.__dict__.update(saved_namespace)
