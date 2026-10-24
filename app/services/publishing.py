"""Phase 5: durable, local publishing queue for approved clips.

This module is intentionally transport-free. It records *which* approved clip
should be published and *when*, and it enforces the rules that keep that list
honest. It never talks to YouTube, never uploads, and never opens a network
connection.

Design notes
------------

* **Approval stays separate from publishing.** Enqueueing is an explicit,
  separate request. A clip enters the queue only when an ``approved``
  ``clip_approvals`` row exists; approval itself never enqueues anything, and a
  valid decision is enough even if the review email failed to send.
* **One entry per clip.** The queue table has ``UNIQUE(job_id, clip_index)``, so
  repeated enqueue requests are idempotent and can never duplicate an item.
* **The clip's rendered artifact must exist** both when it is enqueued and again
  before a future publishing step claims it; the path is resolved server-side
  from the job's own clip metadata and is never taken from the request.
* **Paths stay private.** The absolute artifact path is stored for the future
  uploader, but the public view (:meth:`PublishQueueItem.to_dict`) exposes only
  the file's name and whether it is present.
* **Failures are contained.** Every queue operation touches only the queue
  table, so a queue problem can never mutate a job or an approval.

State model
-----------

``queued``      ready to publish (no future scheduled time)
``scheduled``   pending, with a future ``scheduled_for``
``publishing``  claimed by a worker; a lease guards it
``published``   terminal success
``failed``      needs an explicit retry; carries ``attempt_count``/``last_error``
``cancelled``   terminal; a human withdrew it

Allowed transitions (see :data:`ALLOWED_TRANSITIONS`)::

    (enqueue)        -> queued | scheduled
    queued           -> scheduled | publishing | cancelled
    scheduled        -> queued | scheduled | publishing | cancelled
    publishing       -> published | failed | queued   (queued = lease released)
    failed           -> queued | scheduled | cancelled
    published        -> (none)
    cancelled        -> (none)

Anything else is rejected with :class:`InvalidQueueTransition`.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from app.services.approvals import DECISION_APPROVED

# --- Queue states --------------------------------------------------------------

QUEUE_QUEUED = "queued"
QUEUE_SCHEDULED = "scheduled"
QUEUE_PUBLISHING = "publishing"
QUEUE_PUBLISHED = "published"
QUEUE_FAILED = "failed"
QUEUE_CANCELLED = "cancelled"

QUEUE_STATUSES: tuple[str, ...] = (
    QUEUE_QUEUED,
    QUEUE_SCHEDULED,
    QUEUE_PUBLISHING,
    QUEUE_PUBLISHED,
    QUEUE_FAILED,
    QUEUE_CANCELLED,
)

#: States that are still waiting to be published (eligible once due).
PENDING_STATUSES: frozenset[str] = frozenset({QUEUE_QUEUED, QUEUE_SCHEDULED})
#: The in-flight state.
ACTIVE_STATUSES: frozenset[str] = frozenset({QUEUE_PUBLISHING})
#: States from which nothing may move again.
TERMINAL_STATUSES: frozenset[str] = frozenset({QUEUE_PUBLISHED, QUEUE_CANCELLED})

#: Explicit, validated transition map. ``queued``<->``scheduled`` is
#: schedule/unschedule; ``publishing -> queued`` is a released stale lease.
ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    QUEUE_QUEUED: frozenset({QUEUE_SCHEDULED, QUEUE_PUBLISHING, QUEUE_CANCELLED}),
    QUEUE_SCHEDULED: frozenset(
        {QUEUE_QUEUED, QUEUE_SCHEDULED, QUEUE_PUBLISHING, QUEUE_CANCELLED}
    ),
    QUEUE_PUBLISHING: frozenset({QUEUE_PUBLISHED, QUEUE_FAILED, QUEUE_QUEUED}),
    QUEUE_FAILED: frozenset({QUEUE_QUEUED, QUEUE_SCHEDULED, QUEUE_CANCELLED}),
    QUEUE_PUBLISHED: frozenset(),
    QUEUE_CANCELLED: frozenset(),
}

#: Deliverable window knobs.
DEFAULT_LIST_LIMIT = 50
MAX_LIST_LIMIT = 200
DEFAULT_LEASE_SECONDS = 900
MAX_HASHTAGS = 30
MAX_HASHTAG_LENGTH = 100


# --- Errors --------------------------------------------------------------------


class PublishingError(RuntimeError):
    """Base class for publishing-queue problems."""


class JobNotFoundError(PublishingError):
    """No job with the requested id exists (HTTP 404)."""


class ClipNotFoundError(PublishingError):
    """The job has no clip with that index (HTTP 404)."""


class QueueItemNotFoundError(PublishingError):
    """No queue item with the requested id exists (HTTP 404)."""


class NotApprovedError(PublishingError):
    """The clip has no *approved* decision, so it may not be queued (HTTP 409)."""


class ArtifactMissingError(PublishingError):
    """The rendered clip file is absent, so it may not be queued (HTTP 409)."""


class InvalidQueueTransition(PublishingError):
    """The requested state change is not allowed (HTTP 409)."""


class ScheduleValidationError(PublishingError):
    """A scheduling timestamp was rejected (HTTP 400)."""


def can_transition(current: str, target: str) -> bool:
    """True when ``current -> target`` is one of the documented transitions."""
    return target in ALLOWED_TRANSITIONS.get(current, frozenset())


def require_transition(current: str, target: str) -> None:
    if not can_transition(current, target):
        raise InvalidQueueTransition(
            f"Cannot move a {current!r} queue item to {target!r}."
        )


# --- Records -------------------------------------------------------------------

_ABS_PATH_RE = re.compile(r"/[^\s'\"]+")


def safe_error_message(exc: BaseException | str, *, redact: Iterable[str] = ()) -> str:
    """Return a short, log-safe error string for ``last_error``.

    Absolute filesystem paths are replaced with ``<path>`` and any supplied
    secret is redacted, so a recorded failure never leaks a local path or a
    credential into the API/database.
    """
    text = exc if isinstance(exc, str) else f"{type(exc).__name__}: {exc}"
    for secret in redact:
        if secret:
            text = text.replace(secret, "***")
    text = _ABS_PATH_RE.sub("<path>", text)
    return " ".join(text.split())[:500]


@dataclass(frozen=True)
class PublishQueueItem:
    """One approved clip waiting to be published."""

    item_id: str
    job_id: str
    clip_index: int
    output_path: str
    title: str = ""
    description: str | None = None
    hashtags: tuple[str, ...] = ()
    status: str = QUEUE_QUEUED
    scheduled_for: float | None = None
    attempt_count: int = 0
    last_error: str | None = None
    claimed_at: float | None = None
    claimed_by: str | None = None
    #: Capability token for the current claim. Internal only: it gates
    #: ``complete``/``fail`` so a worker that has lost its lease (its item was
    #: released and possibly re-claimed by someone else) cannot finish or fail
    #: an item it no longer owns. Never serialized by :meth:`to_dict`.
    claim_token: str | None = None
    lease_expires_at: float | None = None
    published_at: float | None = None
    #: Phase 6: the YouTube video id returned by a confirmed upload, plus the
    #: upload outcome. The video id is a public identifier (safe to expose); the
    #: upload error is a sanitized, credential-free reason.
    youtube_video_id: str | None = None
    upload_status: str | None = None
    upload_error: str | None = None
    uploaded_at: float | None = None
    created_at: float = 0.0
    updated_at: float = 0.0

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES

    def is_due(self, now: float) -> bool:
        """True when a pending item may be claimed at ``now``."""
        if self.status not in PENDING_STATUSES:
            return False
        return self.scheduled_for is None or self.scheduled_for <= now

    def artifact_present(self) -> bool:
        """Whether the rendered file still exists on disk."""
        try:
            return Path(self.output_path).is_file()
        except OSError:  # pragma: no cover - defensive
            return False

    def to_dict(self) -> dict[str, Any]:
        """Public/API view.

        Deliberately omits ``output_path``: the caller sees the artifact's
        *name* and whether it is present, never a filesystem location.
        """
        return {
            "item_id": self.item_id,
            "job_id": self.job_id,
            "clip_index": self.clip_index,
            "status": self.status,
            "title": self.title,
            "description": self.description,
            "hashtags": list(self.hashtags),
            "artifact": Path(self.output_path).name,
            "artifact_present": self.artifact_present(),
            "scheduled_for": self.scheduled_for,
            "attempt_count": self.attempt_count,
            "last_error": self.last_error,
            "claimed_at": self.claimed_at,
            "claimed_by": self.claimed_by,
            "published_at": self.published_at,
            "youtube_video_id": self.youtube_video_id,
            "upload_status": self.upload_status,
            "upload_error": self.upload_error,
            "uploaded_at": self.uploaded_at,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


# --- Helpers -------------------------------------------------------------------


def _now(now: float | None) -> float:
    return time.time() if now is None else now


def find_clip(job: Any, clip_index: int) -> dict[str, Any] | None:
    """Return the clip dict with that index, or ``None``."""
    for clip in getattr(job, "clips", []) or []:
        if clip.get("index") == clip_index:
            return clip
    return None


def normalize_hashtags(values: Iterable[str] | None) -> tuple[str, ...]:
    """Trim, drop blanks, de-duplicate (order preserved), and cap the count."""
    if not values:
        return ()
    seen: dict[str, None] = {}
    for raw in values:
        tag = str(raw).strip()
        if not tag:
            continue
        if len(tag) > MAX_HASHTAG_LENGTH:
            tag = tag[:MAX_HASHTAG_LENGTH]
        seen.setdefault(tag, None)
        if len(seen) >= MAX_HASHTAGS:
            break
    return tuple(seen)


def _clean_override(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def resolve_publishing_fields(
    clip: dict[str, Any] | None,
    *,
    title: str | None = None,
    description: str | None = None,
    hashtags: Iterable[str] | None = None,
) -> tuple[str, str | None, tuple[str, ...]]:
    """Resolve the effective queue metadata for one clip.

    Semantics (Phase 7 regression fix):

    * non-empty ``title``/``description`` overrides win, so intentional human
      edits are preserved;
    * an omitted (*or blank*) override falls back to the generated metadata on
      the clip record, so an automation that sends empty optional form fields
      can never erase a valid generated title/description;
    * an empty hashtag override is treated as omitted for the same reason;
    * when no generated description exists, the older caption remains the
      fallback, preserving pre-Phase-7 jobs.
    """
    data = clip or {}
    generated_title = _clean_override(data.get("title"))
    generated_description = _clean_override(data.get("description")) or _clean_override(
        data.get("caption")
    )
    generated_tags = normalize_hashtags(data.get("hashtags"))

    resolved_title = _clean_override(title) or generated_title
    resolved_description = _clean_override(description) or generated_description
    resolved_tags = normalize_hashtags(hashtags) or generated_tags
    return resolved_title, (resolved_description or None), resolved_tags


# --- Service operations --------------------------------------------------------
#
# ``store`` is the shared :class:`~app.services.video_pipeline.JobStore`. It is
# duck-typed here (exactly like ``approvals.notify_job``) so this module stays
# free of an import cycle with the pipeline module.


def enqueue_approved_clip(
    store: Any,
    *,
    job_id: str,
    clip_index: int,
    title: str | None = None,
    description: str | None = None,
    hashtags: Iterable[str] | None = None,
    scheduled_for: float | None = None,
    now: float | None = None,
) -> tuple[PublishQueueItem, bool]:
    """Add an approved clip to the queue; return ``(item, created)``.

    Idempotent: re-enqueueing the same clip returns the existing item with
    ``created=False``. Raises a :class:`PublishingError` subclass when the job,
    clip, approval, or artifact is not eligible.
    """
    moment = _now(now)
    job = store.get(job_id)
    if job is None:
        raise JobNotFoundError(f"Unknown job: {job_id}")
    clip = find_clip(job, clip_index)
    if clip is None:
        raise ClipNotFoundError(f"Job {job_id} has no clip {clip_index}")

    approval = store.get_approval(job_id, clip_index)
    if approval is None or approval.status != DECISION_APPROVED:
        raise NotApprovedError(
            f"Clip {clip_index} of job {job_id} is not approved; only explicitly "
            f"approved clips may be queued."
        )

    output = clip.get("output")
    if not output or not Path(str(output)).is_file():
        raise ArtifactMissingError(
            f"The rendered clip for job {job_id} clip {clip_index} is missing."
        )

    status = QUEUE_QUEUED
    if scheduled_for is not None:
        if scheduled_for <= moment:
            raise ScheduleValidationError("scheduled_for must be in the future.")
        status = QUEUE_SCHEDULED

    resolved_title, resolved_description, resolved_tags = resolve_publishing_fields(
        clip,
        title=title,
        description=description,
        hashtags=hashtags,
    )

    item, created = store.enqueue_publish_item(
        job_id=job_id,
        clip_index=clip_index,
        output_path=str(output),
        title=str(resolved_title or ""),
        description=resolved_description,
        hashtags=resolved_tags,
        status=status,
        scheduled_for=scheduled_for,
        now=moment,
    )

    if not created:
        # An older queue row (for example one created before Phase 7, or by a
        # caller that sent empty overrides) may have a blank snapshot. Fill only
        # its blank fields from the clip's effective metadata; never overwrite a
        # non-empty human edit, and leave published items untouched.
        item = store.fill_publish_item_metadata(
            item.item_id,
            title=resolved_title,
            description=resolved_description,
            hashtags=resolved_tags,
            now=moment,
        )
    return item, created


def backfill_item_metadata(
    store: Any,
    item: PublishQueueItem,
    *,
    now: float | None = None,
) -> PublishQueueItem:
    """Fill a queue item's blank metadata from its job clip, if possible.

    This is the legacy-item safety net: a queue row created before Phase 7 (or
    with blank overrides) may carry an empty title/description even though the
    job record has valid generated metadata. Only blank fields are filled, so a
    deliberate human edit on the queue item is never replaced. The caller must
    still validate that the result is uploadable.
    """
    job = store.get(item.job_id)
    clip = find_clip(job, item.clip_index)
    title, description, tags = resolve_publishing_fields(clip)

    current_title = (item.title or "").strip()
    current_description = (item.description or "").strip()
    current_tags = tuple(item.hashtags or ())

    merged_title = current_title or title
    merged_description = current_description or (description or "")
    merged_tags = current_tags or tags

    if (merged_title, merged_description, merged_tags) == (
        current_title,
        current_description,
        current_tags,
    ):
        return item

    store.fill_publish_item_metadata(
        item.item_id,
        title=merged_title,
        description=merged_description or None,
        hashtags=merged_tags,
        now=_now(now),
    )
    return get_item(store, item.item_id)


def get_item(store: Any, item_id: str) -> PublishQueueItem:
    item = store.get_publish_item(item_id)
    if item is None:
        raise QueueItemNotFoundError(f"Unknown queue item: {item_id}")
    return item


def list_items(
    store: Any,
    *,
    status: str | None = None,
    job_id: str | None = None,
    limit: int = DEFAULT_LIST_LIMIT,
    offset: int = 0,
) -> tuple[list[PublishQueueItem], int]:
    """Return ``(items, total)`` for the given filter, newest first."""
    if status is not None and status not in QUEUE_STATUSES:
        raise ValueError(f"Unknown queue status: {status!r}")
    bounded_limit = max(1, min(int(limit), MAX_LIST_LIMIT))
    bounded_offset = max(0, int(offset))
    items = store.list_publish_items(
        status=status, job_id=job_id, limit=bounded_limit, offset=bounded_offset
    )
    total = store.count_publish_items(status=status, job_id=job_id)
    return items, total


def schedule_item(
    store: Any, item_id: str, *, scheduled_for: float | None, now: float | None = None
) -> PublishQueueItem:
    """Schedule (future time), reschedule, or unschedule (``None``) an item."""
    moment = _now(now)
    if scheduled_for is not None and scheduled_for <= moment:
        raise ScheduleValidationError("scheduled_for must be in the future.")
    existing = get_item(store, item_id)
    target = QUEUE_SCHEDULED if scheduled_for is not None else QUEUE_QUEUED
    require_transition(existing.status, target)
    return store.schedule_publish_item(
        item_id, scheduled_for=scheduled_for, now=moment
    )


def cancel_item(
    store: Any, item_id: str, *, now: float | None = None
) -> PublishQueueItem:
    """Withdraw a queued, scheduled, or failed item."""
    moment = _now(now)
    existing = get_item(store, item_id)
    require_transition(existing.status, QUEUE_CANCELLED)
    return store.cancel_publish_item(item_id, now=moment)


def retry_item(
    store: Any, item_id: str, *, now: float | None = None
) -> PublishQueueItem:
    """Return a failed item to the queue (or to ``scheduled`` if still future)."""
    moment = _now(now)
    existing = get_item(store, item_id)
    require_transition(existing.status, QUEUE_QUEUED)
    return store.retry_publish_item(item_id, now=moment)


def claim_next_item(
    store: Any,
    *,
    worker: str,
    lease_seconds: int = DEFAULT_LEASE_SECONDS,
    now: float | None = None,
) -> PublishQueueItem | None:
    """Atomically claim the next due item, or ``None`` if there is none.

    Re-validates that the claimed clip's artifact still exists; if it vanished,
    the item is failed (never silently published) and the failed item is
    returned so the caller can see why.
    """
    moment = _now(now)
    item = store.claim_next_publish_item(
        worker=worker, lease_seconds=lease_seconds, now=moment
    )
    if item is None:
        return None
    if not item.artifact_present():
        return fail_item(
            store,
            item.item_id,
            error="Rendered artifact is missing; refusing to publish.",
            claim_token=item.claim_token,
            now=moment,
        )
    return item


def claim_item(
    store: Any,
    item_id: str,
    *,
    worker: str,
    lease_seconds: int = DEFAULT_LEASE_SECONDS,
    now: float | None = None,
) -> PublishQueueItem | None:
    """Atomically claim one specific item, or ``None`` if it is not claimable.

    Like :func:`claim_next_item`, a claimed item whose artifact has vanished is
    failed and that failed item is returned.
    """
    moment = _now(now)
    item = store.claim_publish_item(
        item_id, worker=worker, lease_seconds=lease_seconds, now=moment
    )
    if item is None:
        return None
    if not item.artifact_present():
        return fail_item(
            store,
            item.item_id,
            error="Rendered artifact is missing; refusing to publish.",
            claim_token=item.claim_token,
            now=moment,
        )
    return item


def complete_item(
    store: Any,
    item_id: str,
    *,
    claim_token: str,
    video_id: str | None = None,
    upload_status: str | None = None,
    now: float | None = None,
) -> PublishQueueItem:
    """Mark a claimed item as published.

    ``claim_token`` must be the token from the claim that owns the item. A
    worker whose lease has been released (and whose item may have been claimed
    by someone else) is refused instead of clobbering the live claim.

    Phase 6: ``video_id`` (the YouTube video id from a confirmed upload) and the
    upload outcome are persisted atomically with the status change.
    """
    return store.complete_publish_item(
        item_id,
        claim_token=claim_token,
        video_id=video_id,
        upload_status=upload_status,
        now=_now(now),
    )


def fail_item(
    store: Any,
    item_id: str,
    *,
    error: BaseException | str,
    claim_token: str,
    upload_status: str | None = None,
    now: float | None = None,
    redact: Iterable[str] = (),
) -> PublishQueueItem:
    """Mark a claimed item as failed, recording only a sanitized reason.

    Like :func:`complete_item`, this is gated on the owning ``claim_token``.
    Phase 6 records the upload outcome (e.g. ``failed`` or ``ambiguous``).
    """
    return store.fail_publish_item(
        item_id,
        error=safe_error_message(error, redact=redact),
        claim_token=claim_token,
        upload_status=upload_status,
        now=_now(now),
    )


def release_stale_claims(store: Any, *, now: float | None = None) -> int:
    """Fail items whose publishing lease expired (e.g. after a crash/restart)."""
    return store.release_stale_publish_claims(now=_now(now))
