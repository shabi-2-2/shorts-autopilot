"""API tests for POST /videos/preview and GET /videos/jobs/{id}.

The background runner is patched so no transcription, Gemini call, or ffmpeg
process is ever started. These tests only exercise HTTP validation and the
job lifecycle surface.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import ENV_DATA_DIR, ENV_INCOMING_DIR, PROJECT_ROOT
from app.main import app
from app.services.video_pipeline import JobStore, STATUS_SUCCEEDED


@pytest.fixture()
def client(monkeypatch, tmp_path: Path) -> TestClient:
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    (incoming / "clip.mp4").write_bytes(b"fake video")
    (incoming / "notes.txt").write_text("not a video")

    monkeypatch.setenv(ENV_INCOMING_DIR, str(incoming))
    monkeypatch.setenv(ENV_DATA_DIR, str(tmp_path / "data"))

    # Patch the store accessor and the background runner so nothing heavy
    # executes and each test gets an isolated registry.
    import app.services.video_pipeline as pipeline_module

    fresh_store = JobStore()

    def fake_run_job(job_id: str, **kwargs: Any):
        # Simulate an immediate successful completion.
        return fresh_store.update(job_id, status=STATUS_SUCCEEDED, stage="done")

    monkeypatch.setattr(pipeline_module, "get_job_store", lambda: fresh_store)
    monkeypatch.setattr(pipeline_module, "run_job", fake_run_job)

    return TestClient(app)


def test_health_still_works(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_preview_accepts_valid_file(client: TestClient) -> None:
    response = client.post("/videos/preview", json={"path": "clip.mp4"})
    assert response.status_code == 202
    body = response.json()
    assert body["job_id"]
    assert body["status"] in {"queued", "running", "succeeded"}


def test_preview_rejects_traversal(client: TestClient) -> None:
    response = client.post("/videos/preview", json={"path": "../secret.mp4"})
    assert response.status_code == 400


def test_preview_rejects_absolute_path(client: TestClient) -> None:
    response = client.post("/videos/preview", json={"path": "/etc/passwd"})
    assert response.status_code == 400


def test_preview_rejects_missing_file(client: TestClient) -> None:
    response = client.post("/videos/preview", json={"path": "nope.mp4"})
    assert response.status_code == 404


def test_preview_rejects_unsupported_extension(client: TestClient) -> None:
    response = client.post("/videos/preview", json={"path": "notes.txt"})
    assert response.status_code == 415


def test_preview_rejects_unknown_strategy(client: TestClient) -> None:
    response = client.post(
        "/videos/preview", json={"path": "clip.mp4", "strategy": "stretch"}
    )
    assert response.status_code == 422


def test_preview_requires_path_field(client: TestClient) -> None:
    response = client.post("/videos/preview", json={})
    assert response.status_code == 422


def test_job_status_lookup(client: TestClient) -> None:
    created = client.post("/videos/preview", json={"path": "clip.mp4"}).json()
    job_id = created["job_id"]

    response = client.get(f"/videos/jobs/{job_id}")
    assert response.status_code == 200
    body = response.json()
    assert body["job_id"] == job_id
    assert body["source"] == "clip.mp4"
    assert "status" in body


def test_job_status_unknown_id(client: TestClient) -> None:
    response = client.get("/videos/jobs/does-not-exist")
    assert response.status_code == 404


def test_preview_route_uses_project_data_incoming_by_default(
    client: TestClient, monkeypatch
) -> None:
    """With no INCOMING_VIDEO_DIR override, the route consults <root>/data/incoming.

    Read-only: it probes the real default directory but never creates or moves
    anything there. The request deliberately targets a file that cannot exist,
    so the job never runs regardless of what is in the directory.
    """
    import app.routers.videos as videos_module

    # Drop the override that the `client` fixture installs.
    monkeypatch.delenv(ENV_INCOMING_DIR, raising=False)

    seen: dict = {}
    real_resolve_paths = videos_module.resolve_paths

    def spy():
        paths = real_resolve_paths()
        seen["incoming_dir"] = paths.incoming_dir
        return paths

    monkeypatch.setattr(videos_module, "resolve_paths", spy)

    response = client.post("/videos/preview", json={"path": "not-there.mp4"})
    assert response.status_code == 404

    # The spy proves the route actually consulted the resolved config.
    assert seen["incoming_dir"] == PROJECT_ROOT / "data" / "incoming"


def test_preview_forwards_burn_captions_to_job(
    client: TestClient, monkeypatch
) -> None:
    """The API must pass burn_captions through to the background job.

    Regression guard: a dropped flag here silently produced clips with no
    visible captions while the job still reported success.
    """
    import app.services.video_pipeline as pipeline_module

    captured: dict = {}

    def recording_run_job(job_id: str, **kwargs: Any):
        captured.update(kwargs)
        return kwargs["store"].get(job_id)

    monkeypatch.setattr(pipeline_module, "run_job", recording_run_job)

    response = client.post(
        "/videos/preview",
        json={"path": "clip.mp4", "burn_captions": True, "strategy": "pad"},
    )
    assert response.status_code == 202
    assert captured["burn_captions"] is True
    assert captured["render_options"].strategy == "pad"


def test_preview_burns_captions_by_default(
    client: TestClient, monkeypatch
) -> None:
    """Regression guard: the application burns captions unless told otherwise.

    Burn-in used to default to off, so a plain request produced clips with valid
    .srt sidecars but no captions in the video, while the job still reported
    success.
    """
    import app.services.video_pipeline as pipeline_module

    captured: dict = {}

    def recording_run_job(job_id: str, **kwargs: Any):
        captured.update(kwargs)
        return kwargs["store"].get(job_id)

    monkeypatch.setattr(pipeline_module, "run_job", recording_run_job)

    response = client.post("/videos/preview", json={"path": "clip.mp4"})
    assert response.status_code == 202
    assert captured["burn_captions"] is True


def test_preview_can_disable_burn_captions(
    client: TestClient, monkeypatch
) -> None:
    import app.services.video_pipeline as pipeline_module

    captured: dict = {}

    def recording_run_job(job_id: str, **kwargs: Any):
        captured.update(kwargs)
        return kwargs["store"].get(job_id)

    monkeypatch.setattr(pipeline_module, "run_job", recording_run_job)

    response = client.post(
        "/videos/preview", json={"path": "clip.mp4", "burn_captions": False}
    )
    assert response.status_code == 202
    assert captured["burn_captions"] is False
