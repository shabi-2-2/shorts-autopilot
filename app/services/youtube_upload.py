"""Phase 6: official YouTube Data API v3 upload client.

This module wraps the *official* ``google-api-python-client`` resumable-upload
mechanism. It never uses an unofficial endpoint, browser automation, or scrape.

Safety properties
-----------------

* **Private by default.** The privacy status defaults to ``private`` and only
  ``private``/``unlisted`` are accepted here; a public release is never produced
  automatically in this phase.
* **Resumable, single-session.** A resumable ``MediaFileUpload`` is used so large
  files upload in chunks. Transient transport/5xx failures are retried *within
  the same session* (which resumes, so it cannot create a second video).
* **No duplicate creation.** If a failure happens after bytes have been accepted
  (the final chunk may already have committed server-side), the upload is
  reported as :class:`AmbiguousUploadOutcome` and is **never** blindly retried.

The Google client libraries are imported lazily so the application and test
suite run without them.
"""

from __future__ import annotations

import json
import logging
import os
import re
import socket
import ssl
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from app.services.youtube_auth import YouTubeDependencyError

logger = logging.getLogger(__name__)

# Environment variable names.
ENV_PRIVACY_STATUS = "YOUTUBE_PRIVACY_STATUS"
ENV_CATEGORY_ID = "YOUTUBE_CATEGORY_ID"
ENV_MADE_FOR_KIDS = "YOUTUBE_MADE_FOR_KIDS"

# Privacy statuses. ``public`` is deliberately NOT allowed in this phase: a
# public release must never be produced automatically.
PRIVACY_PRIVATE = "private"
PRIVACY_UNLISTED = "unlisted"
ALLOWED_PRIVACY_STATUSES: tuple[str, ...] = (PRIVACY_PRIVATE, PRIVACY_UNLISTED)
DEFAULT_PRIVACY_STATUS = PRIVACY_PRIVATE

# YouTube field limits (a little conservative).
MAX_TITLE_LENGTH = 100
MAX_DESCRIPTION_LENGTH = 5000
MAX_TAGS = 30
MAX_TAG_LENGTH = 100
MAX_TAGS_TOTAL_CHARS = 500

#: "People & Blogs" is a safe, generic default category.
DEFAULT_CATEGORY_ID = "22"
#: 8 MiB is a good resumable chunk size for a local connection.
DEFAULT_CHUNK_SIZE = 8 * 1024 * 1024
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BACKOFF_SECONDS = 1.5


# --- Errors --------------------------------------------------------------------


class YouTubeUploadError(RuntimeError):
    """A clean upload failure: no video was created."""


class QuotaExceededError(YouTubeUploadError):
    """The channel's API quota is exhausted (or rate-limited)."""


class AuthExpiredError(YouTubeUploadError):
    """Credentials are missing, expired, or revoked."""


class AmbiguousUploadOutcome(YouTubeUploadError):
    """The outcome is unknown: the video may or may not have been created.

    The caller must never blindly retry an upload that ended this way.
    """


# --- Configuration -------------------------------------------------------------


def _env_str(name: str, default: str = "") -> str:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip()


def _env_bool(name: str, default: bool = False) -> bool:
    raw = _env_str(name)
    if raw == "":
        return default
    return raw.lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class UploadConfig:
    """Upload defaults resolved from the environment."""

    privacy_status: str = DEFAULT_PRIVACY_STATUS
    category_id: str = DEFAULT_CATEGORY_ID
    made_for_kids: bool = False


def load_upload_config() -> UploadConfig:
    privacy = (_env_str(ENV_PRIVACY_STATUS) or DEFAULT_PRIVACY_STATUS).lower()
    if privacy not in ALLOWED_PRIVACY_STATUSES:
        logger.warning(
            "Ignoring %s=%r; only %s are allowed in this phase (defaulting to %s).",
            ENV_PRIVACY_STATUS,
            privacy,
            "/".join(ALLOWED_PRIVACY_STATUSES),
            DEFAULT_PRIVACY_STATUS,
        )
        privacy = DEFAULT_PRIVACY_STATUS
    category = _env_str(ENV_CATEGORY_ID) or DEFAULT_CATEGORY_ID
    return UploadConfig(
        privacy_status=privacy,
        category_id=category,
        made_for_kids=_env_bool(ENV_MADE_FOR_KIDS, False),
    )


# --- Records -------------------------------------------------------------------


@dataclass(frozen=True)
class UploadRequest:
    """Everything the uploader needs, already validated and capped."""

    file_path: str
    title: str
    description: str
    tags: tuple[str, ...]
    privacy_status: str = DEFAULT_PRIVACY_STATUS
    category_id: str = DEFAULT_CATEGORY_ID
    made_for_kids: bool = False


@dataclass(frozen=True)
class UploadResult:
    """The outcome of a successful upload."""

    video_id: str
    title: str
    privacy_status: str
    upload_status: str = "uploaded"
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "title": self.title,
            "privacy_status": self.privacy_status,
            "upload_status": self.upload_status,
        }


class YouTubeUploader(Protocol):
    """The seam the worker depends on; tests inject a fake implementation."""

    def upload(self, request: UploadRequest) -> UploadResult: ...


# --- Request construction ------------------------------------------------------


def _normalize_tags(hashtags: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    tags: list[str] = []
    seen: set[str] = set()
    total = 0
    for raw in hashtags or ():
        tag = str(raw).strip().lstrip("#").strip()
        if not tag:
            continue
        tag = tag[:MAX_TAG_LENGTH]
        key = tag.lower()
        if key in seen:
            continue
        # +1 for the comma YouTube uses between tags.
        if tags and total + len(tag) + 1 > MAX_TAGS_TOTAL_CHARS:
            break
        seen.add(key)
        tags.append(tag)
        total += len(tag) + 1
        if len(tags) >= MAX_TAGS:
            break
    return tuple(tags)


def _description_has_hashtag(description: str, tag: str) -> bool:
    """True when ``description`` already contains ``#tag`` as a whole word."""
    bare = str(tag).strip().lstrip("#").strip()
    if not bare:
        return True
    pattern = r"(?<![\w])#" + re.escape(bare) + r"(?![\w])"
    return re.search(pattern, description or "", re.IGNORECASE) is not None


def _compose_description(description: str | None, hashtags: tuple[str, ...]) -> str:
    base = (description or "").strip()
    # A generated description already ends with its hashtags. Never append a
    # second copy at upload time: that would turn a clean two-sentence
    # description into a duplicated tag block.
    missing = [tag for tag in hashtags if not _description_has_hashtag(base, tag)]
    tag_line = " ".join(
        tag if tag.startswith("#") else f"#{tag}" for tag in missing
    )
    if tag_line:
        base = f"{base}\n\n{tag_line}".strip() if base else tag_line
    return base[:MAX_DESCRIPTION_LENGTH]


def build_upload_request(
    item: Any,
    *,
    privacy_status: str | None = None,
    config: UploadConfig | None = None,
) -> UploadRequest:
    """Turn a queue item into a validated :class:`UploadRequest`.

    Both a non-empty title and a non-empty description are required. A blank
    queue snapshot is refused rather than silently uploading a generic
    ``Clip N`` title with no description: the worker first backfills blank
    fields from the job's generated metadata, and this guard catches anything
    that is still unusable. Hashtags are sent both as ``snippet.tags`` keywords
    and appended to the description so they render as hashtags on YouTube.
    """
    cfg = config or load_upload_config()
    resolved_privacy = (privacy_status or cfg.privacy_status).strip().lower()
    if resolved_privacy not in ALLOWED_PRIVACY_STATUSES:
        raise YouTubeUploadError(
            f"Privacy status {resolved_privacy!r} is not allowed; use one of "
            f"{'/'.join(ALLOWED_PRIVACY_STATUSES)}."
        )

    hashtags = tuple(str(t) for t in getattr(item, "hashtags", ()) or ())
    title = (getattr(item, "title", "") or "").strip()
    if not title:
        raise YouTubeUploadError(
            "Refusing to upload: the queue item has no title. Enqueue the clip "
            "again so its generated metadata is snapshotted, or set an explicit "
            "title on the queue item."
        )
    title = title[:MAX_TITLE_LENGTH]

    raw_description = (getattr(item, "description", "") or "").strip()
    if not raw_description:
        raise YouTubeUploadError(
            "Refusing to upload: the queue item has no description. Enqueue the "
            "clip again so its generated metadata is snapshotted, or set an "
            "explicit description on the queue item."
        )
    description = _compose_description(raw_description, hashtags)

    return UploadRequest(
        file_path=str(item.output_path),
        title=title,
        description=description,
        tags=_normalize_tags(hashtags),
        privacy_status=resolved_privacy,
        category_id=cfg.category_id,
        made_for_kids=cfg.made_for_kids,
    )


# --- Error classification ------------------------------------------------------

_QUOTA_REASONS = frozenset(
    {
        "quotaExceeded",
        "dailyLimitExceeded",
        "rateLimitExceeded",
        "userRateLimitExceeded",
        "uploadRateLimitExceeded",
    }
)
_AUTH_REASONS = frozenset(
    {"authError", "invalidCredentials", "insufficientPermissions", "unauthorized"}
)
_AUTH_EXC_NAMES = frozenset({"RefreshError", "ReauthFailError", "GoogleAuthError", "GoogleAuthError"})
_TRANSPORT_EXC_NAMES = frozenset(
    {
        "TransportError",
        "ServerNotFoundError",
        "ResponseNotReady",
        "IncompleteRead",
        "ConnectionResetError",
        "RemoteDisconnected",
        "ProtocolError",
    }
)


def _http_status(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    resp = getattr(exc, "resp", None)
    status = getattr(resp, "status", None)
    if isinstance(status, int):
        return status
    return None


def _error_reason(exc: BaseException) -> str:
    details = getattr(exc, "error_details", None)
    if isinstance(details, list):
        for entry in details:
            if isinstance(entry, dict) and entry.get("reason"):
                return str(entry["reason"])
    content = getattr(exc, "content", None)
    if isinstance(content, bytes):
        content = content.decode("utf-8", "replace")
    if isinstance(content, str) and content.lstrip().startswith("{"):
        try:
            payload = json.loads(content)
            errors = payload.get("error", {}).get("errors", [])
            if errors and isinstance(errors[0], dict) and errors[0].get("reason"):
                return str(errors[0]["reason"])
        except (ValueError, AttributeError, TypeError):
            pass
    return ""


def _is_transport_error(exc: BaseException) -> bool:
    if isinstance(exc, (ConnectionError, TimeoutError, socket.timeout, ssl.SSLError)):
        return True
    if isinstance(exc, OSError) and _http_status(exc) is None:
        return True
    return type(exc).__name__ in _TRANSPORT_EXC_NAMES


def classify_upload_error(exc: BaseException) -> str:
    """Classify an exception as ``quota``/``auth``/``retriable``/``permanent``."""
    name = type(exc).__name__
    status = _http_status(exc)
    reason = _error_reason(exc)

    if name in _AUTH_EXC_NAMES:
        return "auth"
    if status == 401:
        return "auth"
    if status == 403:
        if reason in _QUOTA_REASONS:
            return "quota"
        if reason in _AUTH_REASONS:
            return "auth"
        return "permanent"
    if status == 429:
        return "quota"
    if status in (500, 502, 503, 504):
        return "retriable"
    if _is_transport_error(exc):
        return "retriable"
    return "permanent"


# --- The official client -------------------------------------------------------


def _default_media_factory(file_path: str, chunk_size: int) -> Any:
    try:
        from googleapiclient.http import MediaFileUpload
    except ImportError as exc:  # pragma: no cover - exercised via dependency error
        raise YouTubeDependencyError(
            "The official YouTube client is not installed. Run "
            "`pip install -r requirements.txt` (google-api-python-client)."
        ) from exc
    return MediaFileUpload(file_path, chunksize=chunk_size, resumable=True)


def build_youtube_service(
    credentials: Any, *, service_factory: Callable[[Any], Any] | None = None
) -> Any:
    """Build a YouTube Data API v3 service, or use an injected factory."""
    if service_factory is not None:
        return service_factory(credentials)
    try:
        from googleapiclient.discovery import build
    except ImportError as exc:  # pragma: no cover - exercised via dependency error
        raise YouTubeDependencyError(
            "The official YouTube client is not installed. Run "
            "`pip install -r requirements.txt` (google-api-python-client)."
        ) from exc
    return build("youtube", "v3", credentials=credentials, cache_discovery=False)


class GoogleYouTubeUploader:
    """Resumable upload using the official API client.

    ``service`` and ``media_factory`` are injectable so the resumable/error
    handling can be exercised without importing the Google libraries.
    """

    def __init__(
        self,
        service: Any,
        *,
        media_factory: Callable[[str, int], Any] | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._service = service
        self._media_factory = media_factory or _default_media_factory
        self._chunk_size = chunk_size
        self._max_retries = max(0, int(max_retries))
        self._retry_backoff_seconds = retry_backoff_seconds
        self._sleep = sleep

    def upload(self, request: UploadRequest) -> UploadResult:
        if request.privacy_status not in ALLOWED_PRIVACY_STATUSES:
            raise YouTubeUploadError(
                f"Refusing to upload with privacy status {request.privacy_status!r}."
            )
        if not Path(request.file_path).is_file():
            raise YouTubeUploadError("The rendered artifact is missing.")

        media = self._media_factory(request.file_path, self._chunk_size)
        body = {
            "snippet": {
                "title": request.title,
                "description": request.description,
                "tags": list(request.tags),
                "categoryId": request.category_id,
            },
            "status": {
                "privacyStatus": request.privacy_status,
                "selfDeclaredMadeForKids": bool(request.made_for_kids),
            },
        }
        insert = self._service.videos().insert(
            part="snippet,status", body=body, media_body=media
        )
        return self._run(insert, request)

    def _run(self, insert: Any, request: UploadRequest) -> UploadResult:
        response: dict[str, Any] | None = None
        attempts = 0
        progress_seen = 0.0

        while response is None:
            try:
                status, response = insert.next_chunk()
            except Exception as exc:  # noqa: BLE001 - translated below
                kind = classify_upload_error(exc)
                if kind == "auth":
                    raise AuthExpiredError(
                        "YouTube authorization failed or expired."
                    ) from exc
                if kind == "quota":
                    raise QuotaExceededError(
                        "YouTube API quota exceeded or rate limited."
                    ) from exc
                if kind == "retriable" and attempts < self._max_retries:
                    # Resuming the same session cannot create a second video.
                    attempts += 1
                    self._sleep(self._retry_backoff_seconds * attempts)
                    continue
                if progress_seen > 0.0:
                    # Bytes were accepted: the video may already exist. Never
                    # retry blindly; let the operator verify on YouTube.
                    raise AmbiguousUploadOutcome(
                        "The upload failed after data was sent; the video may or "
                        "may not have been created."
                    ) from exc
                raise YouTubeUploadError(
                    "The upload failed before any data was accepted."
                ) from exc

            if status is not None:
                try:
                    progress_seen = max(progress_seen, float(status.progress()))
                except (AttributeError, TypeError, ValueError):  # pragma: no cover
                    progress_seen = max(progress_seen, 1.0)

        video_id = ""
        if isinstance(response, dict):
            video_id = str(response.get("id") or "")
        if not video_id:
            # The API responded but without an id we cannot record anything.
            raise AmbiguousUploadOutcome(
                "YouTube accepted the request but returned no video id."
            )
        return UploadResult(
            video_id=video_id,
            title=request.title,
            privacy_status=request.privacy_status,
            upload_status=str((response or {}).get("status", {}).get("uploadStatus", "uploaded")),
        )
