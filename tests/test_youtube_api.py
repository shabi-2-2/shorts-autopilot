"""Phase 6: HTTP tests for the YouTube OAuth/upload operator endpoints.

The pipeline store is patched to a fresh file-backed store and the uploader is
injected, so no test contacts Google, SMTP, or any network service.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, NamedTuple

import pytest
from fastapi.testclient import TestClient

from app.config import ENV_DATA_DIR, ENV_INCOMING_DIR
from app.main import app
from app.services import approvals, publishing, upload_worker, video_pipeline, youtube_auth
from app.services.publishing import QUEUE_PUBLISHING
from app.services.video_pipeline import STATUS_SUCCEEDED, JobStore
from app.services.youtube_auth import (
    ENV_OAUTH_CLIENT_FILE,
    ENV_TOKEN_FILE,
    AuthStatus,
    OAuthStateError,
    YouTubeDependencyError,
    YouTubeNotConfiguredError,
)
from app.services.youtube_upload import AuthExpiredError, UploadResult


class Api(NamedTuple):
    client: TestClient
    store: JobStore
    tmp: Path


class _FakeUploader:
    def __init__(self, video_id: str = "yt-api-1") -> None:
        self.video_id = video_id
        self.requests: list[Any] = []

    def upload(self, request: Any) -> UploadResult:
        self.requests.append(request)
        return UploadResult(
            video_id=self.video_id,
            title=request.title,
            privacy_status=request.privacy_status,
        )


def _seed_job(api: Api, *, index: int = 0):
    output = api.tmp / f"clip_{index:02d}.mp4"
    output.write_bytes(b"clip-bytes")
    job = api.store.create("clip.mp4", str(api.tmp / "incoming" / "clip.mp4"))
    clip = {
        "index": index,
        "start": 0.0,
        "end": 5.0,
        "title": f"Title {index}",
        "hook": "Hook",
        "rationale": "Because.",
        "caption": f"Caption {index}",
        "output": str(output),
        "captions": None,
        "framing": None,
        "crop": None,
    }
    api.store.update(job.id, status=STATUS_SUCCEEDED, stage="done", clips=[clip])
    token = approvals.mint_token()
    api.store.create_pending_approval(
        job.id,
        index,
        token_hash=approvals.hash_token(token),
        token_expires_at=time.time() + 3600,
        token_issued_at=time.time(),
    )
    api.store.decide_approval(
        approvals.hash_token(token), decision=approvals.DECISION_APPROVED
    )
    item, _ = publishing.enqueue_approved_clip(api.store, job_id=job.id, clip_index=index)
    return job, item, output


@pytest.fixture()
def api(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Api:
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    (incoming / "clip.mp4").write_bytes(b"fake video")
    monkeypatch.setenv(ENV_INCOMING_DIR, str(incoming))
    monkeypatch.setenv(ENV_DATA_DIR, str(tmp_path / "data"))

    store = JobStore(str(tmp_path / "jobs.db"))
    monkeypatch.setattr(video_pipeline, "get_job_store", lambda: store)
    return Api(TestClient(app), store, tmp_path)


def _status(**overrides: Any) -> AuthStatus:
    base: dict[str, Any] = {
        "configured": True,
        "client_secrets_present": True,
        "token_present": True,
        "authorized": True,
        "scopes": (youtube_auth.YOUTUBE_UPLOAD_SCOPE,),
        "required_scopes": (youtube_auth.YOUTUBE_UPLOAD_SCOPE,),
        "scopes_satisfied": True,
        "has_refresh_token": True,
        "expired": False,
        "token_expires_at": None,
        "redirect_uri": youtube_auth.DEFAULT_REDIRECT_URI,
        "dependencies_installed": True,
        "detail": "Authorized and ready to upload.",
    }
    base.update(overrides)
    return AuthStatus(**base)


# --- OAuth status --------------------------------------------------------------


def test_status_unconfigured(api: Api) -> None:
    response = api.client.get("/youtube/status")
    assert response.status_code == 200
    body = response.json()
    assert body["configured"] is False
    assert body["authorized"] is False
    assert "required_scopes" in body and "redirect_uri" in body


def test_status_never_leaks_secrets(
    api: Api, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    token = tmp_path / "token.json"
    token.write_text(
        json.dumps(
            {
                "token": "SECRET-ACCESS",
                "refresh_token": "SECRET-REFRESH",
                "client_secret": "SECRET-CLIENT",
                "scopes": [youtube_auth.YOUTUBE_UPLOAD_SCOPE],
                "expiry": "2030-01-01T00:00:00Z",
            }
        )
    )
    secrets = tmp_path / "client_secret.json"
    secrets.write_text("{}")
    monkeypatch.setenv(ENV_TOKEN_FILE, str(token))
    monkeypatch.setenv(ENV_OAUTH_CLIENT_FILE, str(secrets))

    response = api.client.get("/youtube/status")
    assert response.status_code == 200
    text = response.text
    for secret in ("SECRET-ACCESS", "SECRET-REFRESH", "SECRET-CLIENT"):
        assert secret not in text
    assert response.json()["authorized"] is True


# --- OAuth start ---------------------------------------------------------------


def test_oauth_start_requires_configuration(api: Api) -> None:
    response = api.client.post("/youtube/oauth/start")
    assert response.status_code == 409
    assert ENV_OAUTH_CLIENT_FILE in response.json()["detail"]


def test_oauth_start_returns_url(api: Api, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        youtube_auth,
        "build_authorization_url",
        lambda: ("https://accounts.google.com/o/oauth2/auth?state=xyz", "xyz"),
    )
    response = api.client.post("/youtube/oauth/start")
    assert response.status_code == 200
    assert response.json() == {
        "authorization_url": "https://accounts.google.com/o/oauth2/auth?state=xyz",
        "state": "xyz",
    }


def test_oauth_start_dependency_error(api: Api, monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom() -> Any:
        raise YouTubeDependencyError("libs missing")

    monkeypatch.setattr(youtube_auth, "build_authorization_url", _boom)
    response = api.client.post("/youtube/oauth/start")
    assert response.status_code == 503


# --- OAuth callback ------------------------------------------------------------


def test_oauth_callback_success(api: Api, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(youtube_auth, "exchange_code", lambda code, state: _status())
    response = api.client.get(
        "/youtube/oauth/callback", params={"code": "c", "state": "s"}
    )
    assert response.status_code == 200
    assert "authorization complete" in response.text.lower()


def test_oauth_callback_denied(api: Api) -> None:
    response = api.client.get(
        "/youtube/oauth/callback", params={"error": "access_denied"}
    )
    assert response.status_code == 400
    assert "access_denied" in response.text


def test_oauth_callback_missing_params(api: Api) -> None:
    response = api.client.get("/youtube/oauth/callback")
    assert response.status_code == 400


def test_oauth_callback_bad_state(api: Api, monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(code: str, state: str) -> Any:
        raise OAuthStateError("bad state")

    monkeypatch.setattr(youtube_auth, "exchange_code", _boom)
    response = api.client.get(
        "/youtube/oauth/callback", params={"code": "c", "state": "bad"}
    )
    assert response.status_code == 400
    assert "bad state" in response.text


# --- upload --------------------------------------------------------------------


def test_upload_returns_video_id(api: Api, monkeypatch: pytest.MonkeyPatch) -> None:
    _, item, _ = _seed_job(api)
    uploader = _FakeUploader(video_id="yt-api-9")
    monkeypatch.setattr(upload_worker, "default_uploader", lambda: uploader)

    response = api.client.post(f"/youtube/uploads/{item.item_id}")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "published"
    assert body["video_id"] == "yt-api-9"
    assert body["item"]["youtube_video_id"] == "yt-api-9"
    assert body["item"]["upload_status"] == "succeeded"
    assert uploader.requests[0].privacy_status == "private"


def test_upload_accepts_explicit_privacy(
    api: Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, item, _ = _seed_job(api)
    uploader = _FakeUploader()
    monkeypatch.setattr(upload_worker, "default_uploader", lambda: uploader)

    response = api.client.post(
        f"/youtube/uploads/{item.item_id}", json={"privacy_status": "unlisted"}
    )

    assert response.status_code == 200
    assert uploader.requests[0].privacy_status == "unlisted"


def test_upload_rejects_public_privacy(
    api: Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, item, _ = _seed_job(api)
    monkeypatch.setattr(upload_worker, "default_uploader", lambda: _FakeUploader())

    response = api.client.post(
        f"/youtube/uploads/{item.item_id}", json={"privacy_status": "public"}
    )

    assert response.status_code == 422


def test_upload_not_claimable_returns_409(
    api: Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, item, _ = _seed_job(api)
    publishing.claim_item(api.store, item.item_id, worker="other")
    monkeypatch.setattr(upload_worker, "default_uploader", lambda: _FakeUploader())

    response = api.client.post(f"/youtube/uploads/{item.item_id}")
    assert response.status_code == 409


def test_upload_unknown_item_returns_404(
    api: Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(upload_worker, "default_uploader", lambda: _FakeUploader())
    response = api.client.post("/youtube/uploads/missing-item")
    assert response.status_code == 404


def test_upload_not_configured_returns_409(api: Api, monkeypatch: pytest.MonkeyPatch) -> None:
    _, item, _ = _seed_job(api)

    def _boom() -> Any:
        raise YouTubeNotConfiguredError("no token")

    monkeypatch.setattr(upload_worker, "default_uploader", _boom)
    response = api.client.post(f"/youtube/uploads/{item.item_id}")
    assert response.status_code == 409


def test_upload_dependency_error_returns_503(
    api: Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, item, _ = _seed_job(api)

    def _boom() -> Any:
        raise YouTubeDependencyError("no libs")

    monkeypatch.setattr(upload_worker, "default_uploader", _boom)
    response = api.client.post(f"/youtube/uploads/{item.item_id}")
    assert response.status_code == 503


def test_upload_expired_credentials_returns_409(
    api: Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, item, _ = _seed_job(api)

    def _boom() -> Any:
        raise AuthExpiredError("expired")

    monkeypatch.setattr(upload_worker, "default_uploader", _boom)
    response = api.client.post(f"/youtube/uploads/{item.item_id}")
    assert response.status_code == 409
    assert "expired" in response.json()["detail"].lower()


def test_upload_response_never_exposes_paths_or_tokens(
    api: Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, item, output = _seed_job(api)
    monkeypatch.setattr(upload_worker, "default_uploader", lambda: _FakeUploader())

    response = api.client.post(f"/youtube/uploads/{item.item_id}")

    text = response.text
    assert str(output) not in text
    assert str(api.tmp) not in text
    assert "claim_token" not in text
    assert "output_path" not in text


def test_get_upload_status(api: Api, monkeypatch: pytest.MonkeyPatch) -> None:
    _, item, _ = _seed_job(api)
    monkeypatch.setattr(upload_worker, "default_uploader", lambda: _FakeUploader("yt-q"))
    api.client.post(f"/youtube/uploads/{item.item_id}")

    response = api.client.get(f"/youtube/uploads/{item.item_id}")
    assert response.status_code == 200
    body = response.json()
    assert body["youtube_video_id"] == "yt-q"
    assert body["upload_status"] == "succeeded"


def test_queue_item_endpoint_includes_upload_metadata(
    api: Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, item, _ = _seed_job(api)
    monkeypatch.setattr(upload_worker, "default_uploader", lambda: _FakeUploader("yt-z"))
    api.client.post(f"/youtube/uploads/{item.item_id}")

    response = api.client.get(f"/publishing/queue/{item.item_id}")
    assert response.status_code == 200
    assert response.json()["youtube_video_id"] == "yt-z"


def test_get_upload_unknown_item_returns_404(api: Api) -> None:
    assert api.client.get("/youtube/uploads/nope").status_code == 404


# --- route safety --------------------------------------------------------------


def test_no_public_release_or_scheduling_routes() -> None:
    paths = set(app.openapi()["paths"])
    forbidden = ("/youtube/publish", "/youtube/schedule", "/youtube/release")
    for path in forbidden:
        assert path not in paths
    # The only upload route is explicit and takes one item id.
    assert "/youtube/uploads/{item_id}" in paths
