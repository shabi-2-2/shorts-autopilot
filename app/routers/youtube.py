"""Phase 6: minimal operator controls for YouTube OAuth and uploads.

Everything here is local-only, matching the rest of the API: the server binds to
``127.0.0.1`` and there is no authentication layer, so any local process that can
reach the port can call these endpoints. No endpoint ever returns a client
secret, access token, or refresh token, and none of them is invoked
automatically -- an operator must explicitly ask for an OAuth start or an upload
of one specific, already-approved queue item.

Routes
------

* ``GET  /youtube/status``            -- OAuth configuration/authorization status
* ``POST /youtube/oauth/start``       -- begin the OAuth flow (returns a URL)
* ``GET  /youtube/oauth/callback``    -- Google redirect target that stores the token
* ``POST /youtube/uploads/{item_id}`` -- explicitly process one eligible queue item
* ``GET  /youtube/uploads/{item_id}`` -- inspect upload status and video id
"""

from __future__ import annotations

import html
import logging

from fastapi import APIRouter, Body, HTTPException, Query, status
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app.routers.queue import QueueItemResponse
from app.services import publishing, upload_worker, video_pipeline, youtube_auth, youtube_upload
from app.services.youtube_auth import (
    OAuthStateError,
    YouTubeAuthError,
    YouTubeDependencyError,
    YouTubeNotConfiguredError,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/youtube", tags=["youtube"])


class YouTubeStatusResponse(BaseModel):
    """Credential-free snapshot of the OAuth setup."""

    configured: bool
    client_secrets_present: bool
    token_present: bool
    authorized: bool
    scopes: list[str] = Field(default_factory=list)
    required_scopes: list[str] = Field(default_factory=list)
    scopes_satisfied: bool = False
    has_refresh_token: bool = False
    expired: bool = False
    token_expires_at: float | None = None
    redirect_uri: str
    dependencies_installed: bool = False
    detail: str = ""


class OAuthStartResponse(BaseModel):
    """The URL the operator opens in a browser to grant upload access."""

    authorization_url: str
    state: str


class UploadRequestModel(BaseModel):
    """Optional per-request overrides for one upload."""

    privacy_status: str | None = Field(
        default=None,
        description=(
            "'private' (default) or 'unlisted'. 'public' is rejected in this phase; "
            "a public release is never produced automatically."
        ),
    )


class UploadResponse(BaseModel):
    """The result of processing one queue item."""

    status: str
    detail: str = ""
    video_id: str | None = None
    item: QueueItemResponse | None = None


def _auth_error(exc: YouTubeAuthError) -> HTTPException:
    if isinstance(exc, YouTubeNotConfiguredError):
        code = status.HTTP_409_CONFLICT
    elif isinstance(exc, YouTubeDependencyError):
        code = status.HTTP_503_SERVICE_UNAVAILABLE
    elif isinstance(exc, OAuthStateError):
        code = status.HTTP_400_BAD_REQUEST
    else:  # pragma: no cover - other auth errors are configuration problems
        code = status.HTTP_409_CONFLICT
    return HTTPException(status_code=code, detail=str(exc))


def _publishing_error(exc: publishing.PublishingError) -> HTTPException:
    code = status.HTTP_400_BAD_REQUEST
    if isinstance(exc, (publishing.QueueItemNotFoundError, publishing.JobNotFoundError)):
        code = status.HTTP_404_NOT_FOUND
    elif isinstance(exc, publishing.PublishingError):
        code = status.HTTP_409_CONFLICT
    return HTTPException(status_code=code, detail=str(exc))


@router.get("/status", response_model=YouTubeStatusResponse)
def youtube_status() -> YouTubeStatusResponse:
    """Report whether OAuth is configured and authorized. Never exposes secrets."""
    return YouTubeStatusResponse(**youtube_auth.auth_status().to_dict())


@router.post("/oauth/start", response_model=OAuthStartResponse)
def oauth_start() -> OAuthStartResponse:
    """Begin the OAuth flow and return the consent URL for the operator."""
    try:
        url, state = youtube_auth.build_authorization_url()
    except YouTubeAuthError as exc:
        raise _auth_error(exc) from exc
    return OAuthStartResponse(authorization_url=url, state=state)


def _callback_page(title: str, message: str, *, ok: bool) -> HTMLResponse:
    colour = "#137333" if ok else "#a50e0e"
    body = (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        f"<title>{html.escape(title)}</title></head>"
        "<body style=\"font-family: system-ui, sans-serif; margin: 3rem auto; "
        "max-width: 40rem; padding: 0 1rem; line-height: 1.5;\">"
        f"<h1 style=\"color: {colour};\">{html.escape(title)}</h1>"
        f"<p>{html.escape(message)}</p>"
        "</body></html>"
    )
    return HTMLResponse(content=body, status_code=200 if ok else 400)


@router.get("/oauth/callback", response_class=HTMLResponse)
def oauth_callback(
    code: str | None = Query(default=None),
    state: str | None = Query(default=None),
    error: str | None = Query(default=None),
) -> HTMLResponse:
    """Google's redirect target: exchange the code and store the token locally."""
    if error:
        return _callback_page(
            "Authorization denied",
            f"Google reported: {error}. You can close this window and try again.",
            ok=False,
        )
    if not code or not state:
        return _callback_page(
            "Authorization failed",
            "The callback did not include a code and state. Start the flow again.",
            ok=False,
        )
    try:
        result = youtube_auth.exchange_code(code, state=state)
    except YouTubeAuthError as exc:
        return _callback_page("Authorization failed", str(exc), ok=False)
    return _callback_page(
        "YouTube authorization complete",
        result.detail + " You can close this window and return to the terminal.",
        ok=True,
    )


@router.post("/uploads/{item_id}", response_model=UploadResponse)
def process_upload(
    item_id: str,
    request: UploadRequestModel | None = Body(default=None),
) -> UploadResponse:
    """Explicitly process one eligible, approved queue item.

    Returns ``status="published"|"failed"|"ambiguous"`` for an operation that
    ran (a failed/ambiguous upload is a completed operation, not an HTTP error).
    A non-claimable or claim-lost item returns HTTP 409.
    """
    privacy: str | None = None
    if request is not None and request.privacy_status is not None:
        privacy = request.privacy_status.strip().lower()
        if privacy not in youtube_upload.ALLOWED_PRIVACY_STATUSES:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    f"Privacy status {privacy!r} is not allowed; use one of "
                    f"{'/'.join(youtube_upload.ALLOWED_PRIVACY_STATUSES)}."
                ),
            )

    try:
        uploader = upload_worker.default_uploader()
    except YouTubeAuthError as exc:
        raise _auth_error(exc) from exc
    except youtube_upload.YouTubeUploadError as exc:
        # e.g. credentials expired while building the client.
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(exc)
        ) from exc

    store = video_pipeline.get_job_store()
    try:
        outcome = upload_worker.process_queue_item(
            store,
            item_id=item_id,
            uploader=uploader,
            privacy_status=privacy,
        )
    except publishing.PublishingError as exc:
        raise _publishing_error(exc) from exc

    if outcome.status in (
        upload_worker.OUTCOME_NOT_CLAIMABLE,
        upload_worker.OUTCOME_CLAIM_LOST,
    ):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=outcome.detail)

    item = outcome.item.to_dict() if outcome.item is not None else None
    return UploadResponse(
        status=outcome.status,
        detail=outcome.detail,
        video_id=outcome.video_id,
        item=QueueItemResponse(**item) if item is not None else None,
    )


@router.get("/uploads/{item_id}", response_model=QueueItemResponse)
def get_upload(item_id: str) -> QueueItemResponse:
    """Inspect the upload status and (when present) the YouTube video id."""
    store = video_pipeline.get_job_store()
    try:
        item = publishing.get_item(store, item_id)
    except publishing.PublishingError as exc:
        raise _publishing_error(exc) from exc
    return QueueItemResponse(**item.to_dict())
