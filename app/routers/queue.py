"""Phase 5: FastAPI surface for the local publishing queue.

This router only *schedules and inspects* approved clips. There is deliberately
no endpoint that uploads, publishes, or talks to YouTube; a future phase (and
n8n) will claim items from this queue and do that work.

The queue is a strictly separate concern from approval: entering the queue is an
explicit request, requires an existing ``approved`` decision, and never mutates
job or approval state.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Response, status
from pydantic import BaseModel, Field

from app.services import publishing, video_pipeline
from app.services.publishing import (
    ArtifactMissingError,
    ClipNotFoundError,
    InvalidQueueTransition,
    JobNotFoundError,
    NotApprovedError,
    PublishingError,
    QueueItemNotFoundError,
    ScheduleValidationError,
)

router = APIRouter(prefix="/publishing", tags=["publishing-queue"])

#: Publishing-queue errors mapped onto HTTP status codes.
_ERROR_HTTP_STATUS: dict[type[PublishingError], int] = {
    JobNotFoundError: status.HTTP_404_NOT_FOUND,
    ClipNotFoundError: status.HTTP_404_NOT_FOUND,
    QueueItemNotFoundError: status.HTTP_404_NOT_FOUND,
    NotApprovedError: status.HTTP_409_CONFLICT,
    ArtifactMissingError: status.HTTP_409_CONFLICT,
    InvalidQueueTransition: status.HTTP_409_CONFLICT,
    ScheduleValidationError: status.HTTP_400_BAD_REQUEST,
}


class QueueItemResponse(BaseModel):
    """Public view of one queue item. Never exposes a filesystem path."""

    item_id: str
    job_id: str
    clip_index: int
    status: str
    title: str
    description: str | None = None
    hashtags: list[str] = Field(default_factory=list)
    artifact: str
    artifact_present: bool
    scheduled_for: float | None = None
    attempt_count: int = 0
    last_error: str | None = None
    claimed_at: float | None = None
    claimed_by: str | None = None
    published_at: float | None = None
    # Phase 6 upload metadata (video id is a public identifier; no paths/tokens).
    youtube_video_id: str | None = None
    upload_status: str | None = None
    upload_error: str | None = None
    uploaded_at: float | None = None
    created_at: float
    updated_at: float


class QueueListResponse(BaseModel):
    """A filtered, paginated slice of the queue."""

    items: list[QueueItemResponse]
    total: int
    limit: int
    offset: int


class EnqueueRequest(BaseModel):
    """Ask for an approved clip to be queued."""

    job_id: str = Field(..., min_length=1)
    clip_index: int = Field(..., ge=0)
    scheduled_for: float | None = Field(
        default=None,
        description=(
            "Optional future epoch-seconds time. When set, the item starts as "
            "'scheduled'; otherwise it starts as 'queued'."
        ),
    )
    title: str | None = Field(
        default=None,
        max_length=200,
        description=(
            "Optional non-empty title override. Omitted or blank values use the "
            "clip's generated title."
        ),
    )
    description: str | None = Field(
        default=None,
        max_length=2000,
        description=(
            "Optional non-empty description override. Omitted or blank values "
            "use the clip's generated description."
        ),
    )
    hashtags: list[str] | None = Field(
        default=None,
        max_length=30,
        description=(
            "Optional non-empty hashtag override. Omitted or empty values use "
            "the clip's generated hashtags."
        ),
    )


class EnqueueResponse(BaseModel):
    item: QueueItemResponse
    created: bool


class ScheduleRequest(BaseModel):
    """Schedule a future time, reschedule, or unschedule (``null``)."""

    scheduled_for: float | None = None


def _ok(exc: PublishingError) -> HTTPException:
    return HTTPException(
        status_code=_ERROR_HTTP_STATUS.get(type(exc), status.HTTP_400_BAD_REQUEST),
        detail=str(exc),
    )


@router.get("/queue", response_model=QueueListResponse)
def list_queue(
    status_filter: str | None = Query(
        default=None, alias="status", description="Filter by queue status."
    ),
    job_id: str | None = Query(default=None, description="Filter by job id."),
    limit: int = Query(default=publishing.DEFAULT_LIST_LIMIT, ge=1, le=publishing.MAX_LIST_LIMIT),
    offset: int = Query(default=0, ge=0),
) -> QueueListResponse:
    """List queue items, newest first, with filtering and pagination."""
    if status_filter is not None and status_filter not in publishing.QUEUE_STATUSES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Unknown status {status_filter!r}. Allowed: "
                f"{', '.join(publishing.QUEUE_STATUSES)}."
            ),
        )

    store = video_pipeline.get_job_store()
    items, total = publishing.list_items(
        store,
        status=status_filter,
        job_id=job_id,
        limit=limit,
        offset=offset,
    )
    return QueueListResponse(
        items=[QueueItemResponse(**item.to_dict()) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post(
    "/queue",
    response_model=EnqueueResponse,
    status_code=status.HTTP_201_CREATED,
)
def enqueue_clip(
    request: EnqueueRequest, response: Response
) -> EnqueueResponse:
    """Queue an explicitly approved clip's rendered artifact.

    Idempotent: re-enqueueing the same clip returns the existing item with
    ``created=false`` (HTTP 200) instead of creating a duplicate.
    """
    store = video_pipeline.get_job_store()
    try:
        item, created = publishing.enqueue_approved_clip(
            store,
            job_id=request.job_id,
            clip_index=request.clip_index,
            title=request.title,
            description=request.description,
            hashtags=request.hashtags,
            scheduled_for=request.scheduled_for,
        )
    except PublishingError as exc:
        raise _ok(exc) from exc

    if not created:
        response.status_code = status.HTTP_200_OK
    return EnqueueResponse(item=QueueItemResponse(**item.to_dict()), created=created)


@router.get("/queue/{item_id}", response_model=QueueItemResponse)
def get_queue_item(item_id: str) -> QueueItemResponse:
    """Return one queue item."""
    store = video_pipeline.get_job_store()
    try:
        item = publishing.get_item(store, item_id)
    except PublishingError as exc:
        raise _ok(exc) from exc
    return QueueItemResponse(**item.to_dict())


@router.post("/queue/{item_id}/schedule", response_model=QueueItemResponse)
def schedule_queue_item(item_id: str, request: ScheduleRequest) -> QueueItemResponse:
    """Schedule or reschedule a queued item (``scheduled_for: null`` to unschedule)."""
    store = video_pipeline.get_job_store()
    try:
        item = publishing.schedule_item(
            store, item_id, scheduled_for=request.scheduled_for
        )
    except PublishingError as exc:
        raise _ok(exc) from exc
    return QueueItemResponse(**item.to_dict())


@router.post("/queue/{item_id}/cancel", response_model=QueueItemResponse)
def cancel_queue_item(item_id: str) -> QueueItemResponse:
    """Cancel a queued, scheduled, or failed item."""
    store = video_pipeline.get_job_store()
    try:
        item = publishing.cancel_item(store, item_id)
    except PublishingError as exc:
        raise _ok(exc) from exc
    return QueueItemResponse(**item.to_dict())


@router.post("/queue/{item_id}/retry", response_model=QueueItemResponse)
def retry_queue_item(item_id: str) -> QueueItemResponse:
    """Return a failed item to the queue for another attempt."""
    store = video_pipeline.get_job_store()
    try:
        item = publishing.retry_item(store, item_id)
    except PublishingError as exc:
        raise _ok(exc) from exc
    return QueueItemResponse(**item.to_dict())
