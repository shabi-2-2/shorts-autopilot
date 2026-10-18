"""Phase 6: YouTube OAuth configuration/flow tests.

No real OAuth call is ever made: the flow is injected. The stored token is a
fake JSON document written under ``tmp_path``.
"""

from __future__ import annotations

import json
import stat
import time
from pathlib import Path
from typing import Any

import pytest

from app.services import youtube_auth
from app.services.youtube_auth import (
    ENV_OAUTH_CLIENT_FILE,
    ENV_OAUTH_REDIRECT_URI,
    ENV_TOKEN_FILE,
    OAUTH_STATE_TTL_SECONDS,
    OAuthStateError,
    YouTubeAuthConfig,
    YouTubeNotConfiguredError,
    auth_status,
    build_authorization_url,
    clear_token,
    dependencies_installed,
    exchange_code,
    load_config,
    load_credentials,
    save_credentials,
)


# --- fakes ---------------------------------------------------------------------


class _FakeCredentials:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def to_json(self) -> str:
        return json.dumps(self._payload)


class _FakeFlow:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.credentials = _FakeCredentials(payload)
        self.authorization_kwargs: dict[str, Any] = {}
        self.fetched_code: str | None = None

    def authorization_url(self, **kwargs: Any) -> tuple[str, str]:
        self.authorization_kwargs = kwargs
        state = str(kwargs.get("state", ""))
        return f"https://accounts.google.com/o/oauth2/auth?state={state}", state

    def fetch_token(self, **kwargs: Any) -> None:
        self.fetched_code = str(kwargs.get("code", ""))


def _flow_factory(flow: _FakeFlow):
    def factory(
        client_secrets_file: Path, scopes: tuple[str, ...], redirect_uri: str
    ) -> _FakeFlow:
        assert client_secrets_file.is_file()
        assert redirect_uri
        assert youtube_auth.YOUTUBE_UPLOAD_SCOPE in scopes
        return flow

    return factory


def _write_client_secrets(tmp_path: Path) -> Path:
    path = tmp_path / "client_secret.json"
    path.write_text(json.dumps({"installed": {"client_id": "x", "client_secret": "y"}}))
    return path


def _write_token(tmp_path: Path, **overrides: Any) -> Path:
    payload = {
        "token": "access-token-value",
        "refresh_token": "refresh-token-value",
        "client_id": "client-id-value",
        "client_secret": "client-secret-value",
        "scopes": [youtube_auth.YOUTUBE_UPLOAD_SCOPE],
        "expiry": "2030-01-01T00:00:00Z",
    }
    payload.update(overrides)
    path = tmp_path / "token.json"
    path.write_text(json.dumps(payload))
    return path


def _config(tmp_path: Path, *, secrets: bool = True, token: bool = True) -> YouTubeAuthConfig:
    return YouTubeAuthConfig(
        client_secrets_file=_write_client_secrets(tmp_path) if secrets else None,
        token_file=_write_token(tmp_path) if token else None,
        redirect_uri="http://127.0.0.1:8000/youtube/oauth/callback",
    )


# --- configuration -------------------------------------------------------------


def test_load_config_defaults_when_unset() -> None:
    cfg = load_config()
    assert cfg.client_secrets_file is None
    assert cfg.token_file is None
    assert cfg.redirect_uri == youtube_auth.DEFAULT_REDIRECT_URI
    assert cfg.scopes == (youtube_auth.YOUTUBE_UPLOAD_SCOPE,)


def test_load_config_reads_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(ENV_OAUTH_CLIENT_FILE, str(tmp_path / "c.json"))
    monkeypatch.setenv(ENV_TOKEN_FILE, str(tmp_path / "t.json"))
    monkeypatch.setenv(ENV_OAUTH_REDIRECT_URI, "http://127.0.0.1:9999/cb")
    cfg = load_config()
    assert cfg.client_secrets_file == tmp_path / "c.json"
    assert cfg.token_file == tmp_path / "t.json"
    assert cfg.redirect_uri == "http://127.0.0.1:9999/cb"


# --- status --------------------------------------------------------------------


def test_status_not_configured() -> None:
    status = auth_status()
    assert status.configured is False
    assert status.token_present is False
    assert status.authorized is False
    assert ENV_OAUTH_CLIENT_FILE in status.detail


def test_status_configured_without_token(tmp_path: Path) -> None:
    status = auth_status(_config(tmp_path, token=False))
    assert status.configured is True
    assert status.token_present is False
    assert status.authorized is False
    assert "not authorized" in status.detail.lower()


def test_status_authorized_with_scope(tmp_path: Path) -> None:
    status = auth_status(_config(tmp_path))
    assert status.token_present is True
    assert status.authorized is True
    assert status.scopes_satisfied is True
    assert status.has_refresh_token is True
    assert status.expired is False


def test_status_token_missing_required_scope(tmp_path: Path) -> None:
    token = _write_token(tmp_path, scopes=["https://www.googleapis.com/auth/userinfo.email"])
    cfg = YouTubeAuthConfig(
        client_secrets_file=_write_client_secrets(tmp_path),
        token_file=token,
        redirect_uri=youtube_auth.DEFAULT_REDIRECT_URI,
    )
    status = auth_status(cfg)
    assert status.scopes_satisfied is False
    assert "upload scope" in status.detail


def test_status_expired_without_refresh_is_not_authorized(tmp_path: Path) -> None:
    token = _write_token(
        tmp_path, refresh_token="", expiry="2000-01-01T00:00:00Z"
    )
    cfg = YouTubeAuthConfig(
        client_secrets_file=_write_client_secrets(tmp_path),
        token_file=token,
        redirect_uri=youtube_auth.DEFAULT_REDIRECT_URI,
    )
    status = auth_status(cfg)
    assert status.expired is True
    assert status.authorized is False


def test_status_expired_with_refresh_is_still_authorized(tmp_path: Path) -> None:
    token = _write_token(tmp_path, expiry="2000-01-01T00:00:00Z")
    cfg = YouTubeAuthConfig(
        client_secrets_file=_write_client_secrets(tmp_path),
        token_file=token,
        redirect_uri=youtube_auth.DEFAULT_REDIRECT_URI,
    )
    status = auth_status(cfg)
    assert status.expired is True
    assert status.authorized is True


def test_status_never_exposes_secrets(tmp_path: Path) -> None:
    status = auth_status(_config(tmp_path))
    blob = json.dumps(status.to_dict())
    for secret in (
        "access-token-value",
        "refresh-token-value",
        "client-secret-value",
        "client-id-value",
    ):
        assert secret not in blob
    assert "token" not in status.to_dict()  # raw token field is never copied


def test_dependencies_installed_is_boolean() -> None:
    assert isinstance(dependencies_installed(), bool)


# --- authorization flow --------------------------------------------------------


def test_build_authorization_url_requires_config() -> None:
    with pytest.raises(YouTubeNotConfiguredError):
        build_authorization_url()


def test_build_authorization_url_returns_url_and_state(tmp_path: Path) -> None:
    flow = _FakeFlow({})
    url, state = build_authorization_url(
        _config(tmp_path), flow_factory=_flow_factory(flow)
    )
    assert state and state in url
    # PKCE is disabled for the multi-request web flow; offline access is requested.
    assert flow.authorization_kwargs["access_type"] == "offline"
    assert flow.authorization_kwargs["state"] == state


def test_exchange_code_stores_token_with_restrictive_permissions(tmp_path: Path) -> None:
    payload = {
        "token": "new-access",
        "refresh_token": "new-refresh",
        "scopes": [youtube_auth.YOUTUBE_UPLOAD_SCOPE],
        "expiry": "2030-01-01T00:00:00Z",
    }
    flow = _FakeFlow(payload)
    secrets = _write_client_secrets(tmp_path)
    token = tmp_path / "sub" / "token.json"  # parent must be created
    cfg = YouTubeAuthConfig(
        client_secrets_file=secrets,
        token_file=token,
        redirect_uri=youtube_auth.DEFAULT_REDIRECT_URI,
    )

    _, state = build_authorization_url(cfg, flow_factory=_flow_factory(flow))
    status = exchange_code(
        "auth-code", state=state, config=cfg, flow_factory=_flow_factory(flow)
    )

    assert flow.fetched_code == "auth-code"
    assert token.is_file()
    assert status.authorized is True
    mode = stat.S_IMODE(token.stat().st_mode)
    assert mode == 0o600
    assert json.loads(token.read_text())["refresh_token"] == "new-refresh"


def test_exchange_code_rejects_unknown_state(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    with pytest.raises(OAuthStateError):
        exchange_code(
            "auth-code",
            state="never-issued",
            config=cfg,
            flow_factory=_flow_factory(_FakeFlow({})),
        )


def test_exchange_code_rejects_empty_code(tmp_path: Path) -> None:
    flow = _FakeFlow({})
    cfg = _config(tmp_path)
    _, state = build_authorization_url(cfg, flow_factory=_flow_factory(flow))
    with pytest.raises(OAuthStateError):
        exchange_code(
            "", state=state, config=cfg, flow_factory=_flow_factory(flow)
        )


def test_oauth_state_expires() -> None:
    store = youtube_auth._PendingOAuthStates(ttl=0.0)
    state = store.issue()
    # A zero TTL means it is already expired when consumed.
    assert store.consume(state) is False
    assert OAUTH_STATE_TTL_SECONDS > 0


# --- credentials ---------------------------------------------------------------


def test_load_credentials_requires_token() -> None:
    with pytest.raises(YouTubeNotConfiguredError):
        load_credentials()


def test_load_credentials_uses_injected_loader(tmp_path: Path) -> None:
    sentinel = object()
    got = load_credentials(_config(tmp_path), credentials_loader=lambda cfg: sentinel)
    assert got is sentinel


def test_save_credentials_without_token_file_raises() -> None:
    with pytest.raises(YouTubeNotConfiguredError):
        save_credentials(_FakeCredentials({}), None)


def test_clear_token(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    assert clear_token(cfg) is True
    assert clear_token(cfg) is False  # already gone
    assert auth_status(cfg).token_present is False


def test_status_after_save_round_trip(tmp_path: Path) -> None:
    token = tmp_path / "token.json"
    cfg = YouTubeAuthConfig(
        client_secrets_file=_write_client_secrets(tmp_path),
        token_file=token,
        redirect_uri=youtube_auth.DEFAULT_REDIRECT_URI,
    )
    save_credentials(
        _FakeCredentials(
            {
                "token": "a",
                "refresh_token": "r",
                "scopes": [youtube_auth.YOUTUBE_UPLOAD_SCOPE],
                "expiry": "2030-01-01T00:00:00Z",
            }
        ),
        token,
    )
    status = auth_status(cfg)
    assert status.token_present and status.authorized and status.scopes_satisfied


def test_token_expiry_is_parsed(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    status = auth_status(cfg)
    assert status.token_expires_at is not None
    assert status.token_expires_at > time.time()
