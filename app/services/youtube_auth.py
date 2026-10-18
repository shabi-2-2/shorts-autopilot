"""Phase 6: official YouTube OAuth 2.0 for a local (installed) application.

Only the single scope needed to *upload* is requested. Nothing in this module
ever logs, prints, or returns a client secret, access token, or refresh token:

* the token is written to a local file with owner-only permissions (``0600``),
* :func:`auth_status` reports only booleans, scope names, and an expiry time.

The Google OAuth libraries are imported **lazily** inside the default factories,
so the rest of the application (and the whole test suite) runs without them. A
clear :class:`YouTubeDependencyError` is raised only when an OAuth step is
actually attempted and the libraries are missing.

The flow is the supported loopback redirect for a local app: the operator is
sent to Google's consent screen and Google redirects back to
``YOUTUBE_OAUTH_REDIRECT_URI`` with an authorization ``code``. A random ``state``
protects the callback (PKCE is disabled so the start and callback requests can
be handled independently by the web server).
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import secrets
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Protocol

logger = logging.getLogger(__name__)

# Environment variable names.
ENV_OAUTH_CLIENT_FILE = "GOOGLE_OAUTH_CLIENT_FILE"
ENV_TOKEN_FILE = "YOUTUBE_TOKEN_FILE"
ENV_OAUTH_REDIRECT_URI = "YOUTUBE_OAUTH_REDIRECT_URI"

#: The only scope this phase requests: upload videos to the channel.
YOUTUBE_UPLOAD_SCOPE = "https://www.googleapis.com/auth/youtube.upload"
DEFAULT_SCOPES: tuple[str, ...] = (YOUTUBE_UPLOAD_SCOPE,)

#: Where Google sends the operator back. This exact URI must be registered as an
#: authorized redirect URI on the OAuth client in Google Cloud Console.
DEFAULT_REDIRECT_URI = "http://127.0.0.1:8000/youtube/oauth/callback"

#: How long a pending authorization ``state`` stays valid.
OAUTH_STATE_TTL_SECONDS = 600

#: Owner read/write only, for the stored token.
TOKEN_FILE_MODE = 0o600

#: Libraries that must be present before a real upload can happen.
_REQUIRED_MODULES = ("google_auth_oauthlib.flow", "googleapiclient.discovery")


# --- Errors --------------------------------------------------------------------


class YouTubeAuthError(RuntimeError):
    """Base class for YouTube OAuth problems."""


class YouTubeNotConfiguredError(YouTubeAuthError):
    """No client-secrets file or no stored token is available (HTTP 409)."""


class YouTubeDependencyError(YouTubeAuthError):
    """The official Google upload libraries are not installed (HTTP 503)."""


class OAuthStateError(YouTubeAuthError):
    """The callback carried an unknown or expired ``state`` (HTTP 400)."""


# --- Configuration -------------------------------------------------------------


def _env_str(name: str, default: str = "") -> str:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip()


@dataclass(frozen=True)
class YouTubeAuthConfig:
    """Resolved OAuth configuration (paths only; never read from the request)."""

    client_secrets_file: Path | None = None
    token_file: Path | None = None
    redirect_uri: str = DEFAULT_REDIRECT_URI
    scopes: tuple[str, ...] = DEFAULT_SCOPES


def load_config() -> YouTubeAuthConfig:
    """Resolve OAuth configuration from the environment (safe defaults)."""
    client = _env_str(ENV_OAUTH_CLIENT_FILE)
    token = _env_str(ENV_TOKEN_FILE)
    redirect = _env_str(ENV_OAUTH_REDIRECT_URI) or DEFAULT_REDIRECT_URI
    return YouTubeAuthConfig(
        client_secrets_file=Path(client).expanduser() if client else None,
        token_file=Path(token).expanduser() if token else None,
        redirect_uri=redirect,
        scopes=DEFAULT_SCOPES,
    )


# --- Status --------------------------------------------------------------------


@dataclass(frozen=True)
class AuthStatus:
    """A credential-free snapshot of the OAuth setup."""

    configured: bool
    client_secrets_present: bool
    token_present: bool
    authorized: bool
    scopes: tuple[str, ...]
    required_scopes: tuple[str, ...]
    scopes_satisfied: bool
    has_refresh_token: bool
    expired: bool
    token_expires_at: float | None
    redirect_uri: str
    dependencies_installed: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "configured": self.configured,
            "client_secrets_present": self.client_secrets_present,
            "token_present": self.token_present,
            "authorized": self.authorized,
            "scopes": list(self.scopes),
            "required_scopes": list(self.required_scopes),
            "scopes_satisfied": self.scopes_satisfied,
            "has_refresh_token": self.has_refresh_token,
            "expired": self.expired,
            "token_expires_at": self.token_expires_at,
            "redirect_uri": self.redirect_uri,
            "dependencies_installed": self.dependencies_installed,
            "detail": self.detail,
        }


def dependencies_installed() -> bool:
    """True when the official Google upload libraries can be imported."""
    for module in _REQUIRED_MODULES:
        try:
            if importlib.util.find_spec(module) is None:
                return False
        except (ImportError, ValueError):  # pragma: no cover - defensive
            return False
    return True


def _read_token_file(path: Path | None) -> dict[str, Any] | None:
    """Parse the stored token file defensively; never raise, never log values."""
    if path is None or not path.is_file():
        return None
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return data


def _parse_expiry(value: Any) -> float | None:
    if not isinstance(value, str) or not value:
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


def auth_status(config: YouTubeAuthConfig | None = None) -> AuthStatus:
    """Report the OAuth setup without ever exposing a secret."""
    cfg = config or load_config()
    client_present = bool(
        cfg.client_secrets_file and cfg.client_secrets_file.is_file()
    )
    token = _read_token_file(cfg.token_file)

    scopes: tuple[str, ...] = ()
    has_refresh = False
    expires_at: float | None = None
    token_present = token is not None
    if token is not None:
        raw_scopes = token.get("scopes")
        if isinstance(raw_scopes, list):
            scopes = tuple(str(s) for s in raw_scopes)
        has_refresh = bool(str(token.get("refresh_token") or "").strip())
        expires_at = _parse_expiry(token.get("expiry"))

    now = time.time()
    expired = expires_at is not None and expires_at <= now
    # A refresh token lets the token be renewed; a still-valid access token works
    # directly. Both count as "authorized" for status purposes (a refresh may
    # still fail at call time, which surfaces as an explicit error).
    access_token = bool(str((token or {}).get("token") or "").strip())
    authorized = token_present and (has_refresh or (access_token and not expired))

    required = set(cfg.scopes)
    scopes_satisfied = token_present and required.issubset(set(scopes))

    deps = dependencies_installed()

    if not client_present:
        detail = (
            f"Not configured: set {ENV_OAUTH_CLIENT_FILE} to the OAuth client "
            "secrets JSON downloaded from Google Cloud Console."
        )
    elif not token_present:
        detail = (
            "Configured, but not authorized yet. Start the OAuth flow to grant "
            "the upload scope."
        )
    elif not scopes_satisfied:
        detail = (
            "Authorized, but the stored token is missing the upload scope; "
            "re-run the OAuth flow."
        )
    elif not deps:
        detail = (
            "Authorized. The official upload libraries are not installed; run "
            "`pip install -r requirements.txt` before uploading."
        )
    elif expired and not has_refresh:
        detail = (
            "The stored access token has expired and there is no refresh token; "
            "re-run the OAuth flow."
        )
    else:
        detail = "Authorized and ready to upload."

    return AuthStatus(
        configured=client_present,
        client_secrets_present=client_present,
        token_present=token_present,
        authorized=authorized,
        scopes=scopes,
        required_scopes=tuple(cfg.scopes),
        scopes_satisfied=scopes_satisfied,
        has_refresh_token=has_refresh,
        expired=expired,
        token_expires_at=expires_at,
        redirect_uri=cfg.redirect_uri,
        dependencies_installed=deps,
        detail=detail,
    )


# --- OAuth flow ----------------------------------------------------------------


class FlowLike(Protocol):
    """The subset of ``google_auth_oauthlib.flow.Flow`` this module relies on."""

    credentials: Any

    def authorization_url(self, **kwargs: Any) -> tuple[str, str]: ...

    def fetch_token(self, **kwargs: Any) -> None: ...


FlowFactory = Callable[[Path, tuple[str, ...], str], FlowLike]


class _PendingOAuthStates:
    """Short-lived, single-use CSRF states held in memory (one process)."""

    def __init__(self, ttl: float = OAUTH_STATE_TTL_SECONDS) -> None:
        self._ttl = ttl
        self._lock = threading.Lock()
        self._items: dict[str, float] = {}

    def issue(self) -> str:
        state = secrets.token_urlsafe(24)
        with self._lock:
            self._purge()
            self._items[state] = time.time() + self._ttl
        return state

    def consume(self, state: str) -> bool:
        with self._lock:
            self._purge()
            return self._items.pop(state, None) is not None

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def _purge(self) -> None:
        now = time.time()
        for key in [k for k, exp in self._items.items() if exp <= now]:
            self._items.pop(key, None)


_PENDING_STATES = _PendingOAuthStates()


def _default_flow_factory(
    client_secrets_file: Path, scopes: tuple[str, ...], redirect_uri: str
) -> FlowLike:
    try:
        from google_auth_oauthlib.flow import Flow
    except ImportError as exc:  # pragma: no cover - exercised via dependency error
        raise YouTubeDependencyError(
            "The Google OAuth libraries are not installed. Run "
            "`pip install -r requirements.txt` (google-auth-oauthlib)."
        ) from exc

    # PKCE is disabled so the authorization request and the redirect callback can
    # be handled by two independent HTTP requests; a random ``state`` still
    # protects the callback against CSRF.
    return Flow.from_client_secrets_file(
        str(client_secrets_file),
        scopes=list(scopes),
        redirect_uri=redirect_uri,
        autogenerate_code_verifier=False,
    )


def _require_client_secrets(cfg: YouTubeAuthConfig) -> Path:
    path = cfg.client_secrets_file
    if path is None or not path.is_file():
        raise YouTubeNotConfiguredError(
            f"OAuth client secrets are not configured. Set {ENV_OAUTH_CLIENT_FILE} "
            "to the client secrets JSON downloaded from Google Cloud Console."
        )
    return path


def build_authorization_url(
    config: YouTubeAuthConfig | None = None,
    *,
    flow_factory: FlowFactory | None = None,
) -> tuple[str, str]:
    """Return ``(authorization_url, state)`` for the operator to visit."""
    cfg = config or load_config()
    secrets_path = _require_client_secrets(cfg)
    factory = flow_factory or _default_flow_factory
    flow = factory(secrets_path, cfg.scopes, cfg.redirect_uri)
    state = _PENDING_STATES.issue()
    url, _ = flow.authorization_url(
        access_type="offline",
        include_granted_scopes="true",
        prompt="consent",
        state=state,
    )
    return url, state


def _default_credentials_loader(cfg: YouTubeAuthConfig) -> Any:
    try:
        from google.oauth2.credentials import Credentials
    except ImportError as exc:  # pragma: no cover - exercised via dependency error
        raise YouTubeDependencyError(
            "The Google auth libraries are not installed. Run "
            "`pip install -r requirements.txt` (google-auth)."
        ) from exc

    token_file = cfg.token_file
    if token_file is None or not token_file.is_file():
        raise YouTubeNotConfiguredError(
            f"No stored YouTube token. Set {ENV_TOKEN_FILE} and complete the "
            "OAuth flow first."
        )
    return Credentials.from_authorized_user_file(str(token_file), list(cfg.scopes))


def load_credentials(
    config: YouTubeAuthConfig | None = None,
    *,
    credentials_loader: Callable[[YouTubeAuthConfig], Any] | None = None,
) -> Any:
    """Load stored credentials, raising a clear error when unavailable.

    The returned object may be expired; the official API client refreshes it on
    first use (and a revoked/expired refresh surfaces as an explicit upload
    error).
    """
    cfg = config or load_config()
    loader = credentials_loader or _default_credentials_loader
    return loader(cfg)


def save_credentials(credentials: Any, token_file: Path | None) -> Path:
    """Persist credentials atomically with owner-only permissions."""
    if token_file is None:
        raise YouTubeNotConfiguredError(
            f"Cannot store the YouTube token: {ENV_TOKEN_FILE} is not set."
        )
    path = Path(token_file)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise YouTubeAuthError(
            "Could not create the directory for the YouTube token file."
        ) from exc

    try:
        payload = credentials.to_json()
    except AttributeError as exc:  # pragma: no cover - defensive
        raise YouTubeAuthError("Credentials object cannot be serialized.") from exc

    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, TOKEN_FILE_MODE)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.replace(tmp, path)
    except OSError as exc:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:  # pragma: no cover - best effort
            pass
        raise YouTubeAuthError("Could not write the YouTube token file.") from exc
    try:
        os.chmod(path, TOKEN_FILE_MODE)
    except OSError:  # pragma: no cover - non-POSIX best effort
        pass
    return path


def exchange_code(
    code: str,
    *,
    state: str,
    config: YouTubeAuthConfig | None = None,
    flow_factory: FlowFactory | None = None,
) -> AuthStatus:
    """Exchange the callback ``code`` for a token and store it locally."""
    cfg = config or load_config()
    secrets_path = _require_client_secrets(cfg)
    if not state or not _PENDING_STATES.consume(state):
        raise OAuthStateError(
            "Unknown or expired OAuth state; start the authorization flow again."
        )
    if not code:
        raise OAuthStateError("The authorization callback did not include a code.")

    factory = flow_factory or _default_flow_factory
    flow = factory(secrets_path, cfg.scopes, cfg.redirect_uri)
    flow.fetch_token(code=code)
    save_credentials(flow.credentials, cfg.token_file)
    return auth_status(cfg)


def clear_token(config: YouTubeAuthConfig | None = None) -> bool:
    """Delete the local token file. Returns True when a file was removed."""
    cfg = config or load_config()
    path = cfg.token_file
    if path is None or not path.is_file():
        return False
    try:
        path.unlink()
    except OSError as exc:
        raise YouTubeAuthError("Could not remove the YouTube token file.") from exc
    return True
