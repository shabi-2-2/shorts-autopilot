"""Phase 6: the YouTube upload worker.

The worker is the only place that combines the Phase 5 queue with the Phase 6
upload client. It is deliberately *not* a background service in this phase: an
operator (or a later n8n step) explicitly asks for one queue item to be processed.

Safety contract
---------------

1. The item is claimed atomically and its unique ``claim_token`` is retained for
   the whole operation.
2. Immediately before the upload the worker re-validates the queue state, that
   the clip is still ``approved``, and that the rendered artifact still exists.
3. Only explicitly approved clips are uploaded.
4. The item is completed or failed **only if the claim token still matches**, so
   a worker that lost its lease can never finish someone else's item. The token
   is never returned by the API.
5. An ambiguous outcome (the connection dropped after data was sent) is recorded
   as ``failed`` with ``upload_status='ambiguous'`` and is **never** retried
   automatically — a blind retry could create a duplicate video.
6. Nothing here makes a video public: the privacy status defaults to ``private``
   and this phase refuses ``public`` entirely.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.services import publishing, youtube_auth, youtube_upload
from app.services.approvals import DECISION_APPROVED
from app.services.publishing import InvalidQueueTransition
from app.services.youtube_upload import (
    AmbiguousUploadOutcome,
    AuthExpiredError,
    QuotaExceededError,
    UploadResult,
    YouTubeUploader,
    YouTubeUploadError,
)

logger = logging.getLogger(__name__)

DEFAULT_WORKER_NAME = "upload-worker"

#: Recorded in ``upload_status``.
UPLOAD_SUCCEEDED = "succeeded"
UPLOAD_FAILED = "failed"
UPLOAD_AMBIGUOUS = "ambiguous"

# Outcome labels for :class:`UploadOutcome`.
OUTCOME_PUBLISHED = "published"
OUTCOME_FAILED = "failed"
OUTCOME_AMBIGUOUS = "ambiguous"
OUTCOME_NOT_CLAIMABLE = "not_claimable"
OUTCOME_CLAIM_LOST = "claim_lost"

AMBIGUOUS_MESSAGE = (
    "Upload outcome is unknown: the connection failed after data was sent. The "
    "video may or may not have been created. Check the channel on YouTube before "
    "retrying; this item was NOT retried automatically."
)


@dataclass(frozen=True)
class UploadOutcome:
    """The result of processing one queue item."""

    status: str
    item: Any
    video_id: str | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "item": self.item.to_dict() if self.item is not None else None,
            "video_id": self.video_id,
            "detail": self.detail,
        }


def revalidate_for_upload(store: Any, item: Any) -> str | None:
    """Return a failure reason, or ``None`` when the item may be uploaded.

    Checked immediately before the upload: queue state, approval status, and
    artifact existence.
    """
    if getattr(item, "status", None) != publishing.QUEUE_PUBLISHING:
        return "Queue state changed before the upload could start."
    approval = store.get_approval(item.job_id, item.clip_index)
    if approval is None or getattr(approval, "status", None) != DECISION_APPROVED:
        return "The clip is no longer approved; refusing to upload."
    if not Path(item.output_path).is_file():
        return "The rendered artifact is missing; refusing to upload."
    return None


def _safe_fail(
    store: Any,
    item: Any,
    *,
    claim_token: str,
    reason: str,
    upload_status: str,
    now: float,
) -> UploadOutcome:
    """Fail the item, tolerating a lost claim without corrupting state."""
    try:
        failed = publishing.fail_item(
            store,
            item.item_id,
            error=reason,
            claim_token=claim_token,
            upload_status=upload_status,
            now=now,
        )
    except InvalidQueueTransition:
        return UploadOutcome(
            OUTCOME_CLAIM_LOST,
            publishing.get_item(store, item.item_id),
            detail=(
                "The claim was lost before the item could be failed; no state "
                "was changed by this worker."
            ),
        )
    outcome = OUTCOME_AMBIGUOUS if upload_status == UPLOAD_AMBIGUOUS else OUTCOME_FAILED
    return UploadOutcome(outcome, failed, detail=reason)


def _safe_complete(
    store: Any,
    item: Any,
    *,
    claim_token: str,
    result: UploadResult,
    now: float,
) -> UploadOutcome:
    """Complete the item, tolerating a lost claim without marking it published."""
    try:
        completed = publishing.complete_item(
            store,
            item.item_id,
            claim_token=claim_token,
            video_id=result.video_id,
            upload_status=UPLOAD_SUCCEEDED,
            now=now,
        )
    except InvalidQueueTransition:
        return UploadOutcome(
            OUTCOME_CLAIM_LOST,
            publishing.get_item(store, item.item_id),
            detail=(
                "The claim was lost before the upload result could be recorded. "
                "The upload may have succeeded; verify on YouTube before retrying."
            ),
        )
    return UploadOutcome(
        OUTCOME_PUBLISHED,
        completed,
        video_id=result.video_id,
        detail="Uploaded and the YouTube video id was recorded.",
    )


def process_queue_item(
    store: Any,
    *,
    item_id: str,
    uploader: YouTubeUploader,
    config: youtube_upload.UploadConfig | None = None,
    privacy_status: str | None = None,
    worker: str = DEFAULT_WORKER_NAME,
    lease_seconds: int = publishing.DEFAULT_LEASE_SECONDS,
    now: float | None = None,
) -> UploadOutcome:
    """Claim, revalidate, upload, and (token-gated) complete one queue item."""
    moment = time.time() if now is None else now

    claimed = publishing.claim_item(
        store,
        item_id,
        worker=worker,
        lease_seconds=lease_seconds,
        now=moment,
    )
    if claimed is None:
        item = publishing.get_item(store, item_id)
        return UploadOutcome(
            OUTCOME_NOT_CLAIMABLE,
            item,
            detail=(
                "Item is not eligible to be claimed (wrong state, already being "
                "published, or scheduled for the future)."
            ),
        )

    # ``claim_item`` fails and returns an item whose artifact vanished. Treat any
    # non-publishing result as "nothing was uploaded".
    if claimed.status != publishing.QUEUE_PUBLISHING:
        return UploadOutcome(
            OUTCOME_FAILED,
            claimed,
            detail=claimed.last_error or "Item was not claimable for upload.",
        )

    claim_token = claimed.claim_token
    if not claim_token:  # pragma: no cover - defensive; a claim always sets one
        return _safe_fail(
            store,
            claimed,
            claim_token="",
            reason="Claim token missing; refusing to upload.",
            upload_status=UPLOAD_FAILED,
            now=moment,
        )

    reason = revalidate_for_upload(store, claimed)
    if reason is not None:
        return _safe_fail(
            store,
            claimed,
            claim_token=claim_token,
            reason=reason,
            upload_status=UPLOAD_FAILED,
            now=moment,
        )

    # A queue item created before Phase 7 (or with blank overrides) may have an
    # empty snapshot even though the job record has valid generated metadata.
    # Fill only the blank fields, then refuse to upload if the item is still
    # unusable: never silently publish "Clip N" with an empty description.
    claimed = publishing.backfill_item_metadata(store, claimed, now=moment)
    missing = [
        label
        for label, value in (
            ("title", claimed.title),
            ("description", claimed.description),
        )
        if not (value or "").strip()
    ]
    if missing:
        return _safe_fail(
            store,
            claimed,
            claim_token=claim_token,
            reason=(
                "Queue item has no publishing "
                + " or ".join(missing)
                + "; refusing to upload a generic placeholder. Regenerate/enqueue "
                "the clip after setting METADATA_ENABLED=true, or provide explicit "
                "metadata on the queue item."
            ),
            upload_status=UPLOAD_FAILED,
            now=moment,
        )

    try:
        request = youtube_upload.build_upload_request(
            claimed, privacy_status=privacy_status, config=config
        )
    except YouTubeUploadError as exc:
        return _safe_fail(
            store,
            claimed,
            claim_token=claim_token,
            reason=publishing.safe_error_message(exc),
            upload_status=UPLOAD_FAILED,
            now=moment,
        )

    try:
        result = uploader.upload(request)
    except AmbiguousUploadOutcome:
        return _safe_fail(
            store,
            claimed,
            claim_token=claim_token,
            reason=AMBIGUOUS_MESSAGE,
            upload_status=UPLOAD_AMBIGUOUS,
            now=moment,
        )
    except QuotaExceededError:
        return _safe_fail(
            store,
            claimed,
            claim_token=claim_token,
            reason=(
                "YouTube API quota exceeded or rate limited. Retry later; the "
                "item was not uploaded."
            ),
            upload_status=UPLOAD_FAILED,
            now=moment,
        )
    except AuthExpiredError:
        return _safe_fail(
            store,
            claimed,
            claim_token=claim_token,
            reason=(
                "YouTube authorization failed or expired. Re-run the OAuth flow, "
                "then retry; the item was not uploaded."
            ),
            upload_status=UPLOAD_FAILED,
            now=moment,
        )
    except YouTubeUploadError as exc:
        return _safe_fail(
            store,
            claimed,
            claim_token=claim_token,
            reason=publishing.safe_error_message(exc),
            upload_status=UPLOAD_FAILED,
            now=moment,
        )
    except Exception:  # noqa: BLE001 - unknown outcome must not be auto-retried
        logger.exception("Unexpected error while uploading queue item %s", item_id)
        return _safe_fail(
            store,
            claimed,
            claim_token=claim_token,
            reason=AMBIGUOUS_MESSAGE,
            upload_status=UPLOAD_AMBIGUOUS,
            now=moment,
        )

    if not getattr(result, "video_id", ""):
        # A success without a video id is not something we can record safely.
        return _safe_fail(
            store,
            claimed,
            claim_token=claim_token,
            reason=AMBIGUOUS_MESSAGE,
            upload_status=UPLOAD_AMBIGUOUS,
            now=moment,
        )

    return _safe_complete(store, claimed, claim_token=claim_token, result=result, now=moment)


def default_uploader(
    auth_config: youtube_auth.YouTubeAuthConfig | None = None,
) -> YouTubeUploader:
    """Build the real uploader from stored credentials.

    Kept in one small function so tests can inject a fake uploader instead of
    importing the Google client libraries. Building the API client can itself
    touch the network (discovery) and refresh credentials, so authorization
    failures are translated here into a clear, typed error instead of leaking a
    Google exception to the caller.
    """
    credentials = youtube_auth.load_credentials(auth_config)
    try:
        service = youtube_upload.build_youtube_service(credentials)
    except (youtube_auth.YouTubeAuthError, youtube_upload.YouTubeUploadError):
        raise
    except Exception as exc:  # noqa: BLE001 - translated into a typed error
        if youtube_upload.classify_upload_error(exc) == "auth":
            raise AuthExpiredError(
                "YouTube authorization failed or expired. Re-run the OAuth flow."
            ) from exc
        raise YouTubeUploadError(
            "Could not initialize the YouTube client."
        ) from exc
    return youtube_upload.GoogleYouTubeUploader(service)
