"""Phase 5: publishing-queue unit tests (store, service, state machine).

No network, no YouTube, no email. Everything runs against a file-backed (or
in-memory) SQLite store under ``tmp_path``.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

import pytest

from app.services import approvals, publishing
from app.services.publishing import (
    ArtifactMissingError,
    ClipNotFoundError,
    InvalidQueueTransition,
    JobNotFoundError,
    NotApprovedError,
    QueueItemNotFoundError,
    ScheduleValidationError,
)
from app.services.video_pipeline import STATUS_SUCCEEDED, JobStore


# --- helpers -------------------------------------------------------------------


def _store(tmp_path: Path) -> JobStore:
    return JobStore(str(tmp_path / "jobs.db"))


def _decide(store: JobStore, job_id: str, index: int, decision: str) -> None:
    if decision == "missing":
        return
    token = approvals.mint_token()
    store.create_pending_approval(
        job_id,
        index,
        token_hash=approvals.hash_token(token),
        token_expires_at=time.time() + 3600,
        token_issued_at=time.time(),
    )
    if decision == "pending":
        return
    result = store.decide_approval(
        approvals.hash_token(token),
        decision=(
            approvals.DECISION_APPROVED
            if decision == "approved"
            else approvals.DECISION_REJECTED
        ),
    )
    assert result.ok


def _make_job(
    store: JobStore,
    tmp_path: Path,
    *,
    decision: str = "approved",
    output_exists: bool = True,
    index: int = 0,
):
    """Create a succeeded job with one clip and an approval decision."""
    output = tmp_path / f"clip_{index:02d}.mp4"
    if output_exists:
        output.write_bytes(b"clip-bytes")
    job = store.create("clip.mp4", str(tmp_path / "incoming" / "clip.mp4"))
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
    store.update(job.id, status=STATUS_SUCCEEDED, stage="done", clips=[clip])
    _decide(store, job.id, index, decision)
    return store.get(job.id), output


def _enqueue(store: JobStore, job_id: str, index: int = 0, **kwargs):
    return publishing.enqueue_approved_clip(
        store, job_id=job_id, clip_index=index, **kwargs
    )


# --- enqueue -------------------------------------------------------------------


def test_approved_clip_is_queued(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)

    item, created = _enqueue(store, job.id)

    assert created is True
    assert item.status == publishing.QUEUE_QUEUED
    assert item.job_id == job.id and item.clip_index == 0
    assert item.attempt_count == 0
    assert item.scheduled_for is None
    assert item.is_due(time.time()) is True


def test_enqueue_snapshots_metadata_without_leaking_paths(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, output = _make_job(store, tmp_path)

    item, _ = _enqueue(store, job.id)

    assert item.title == "Title 0"
    assert item.description == "Caption 0"  # falls back to the clip caption
    payload = item.to_dict()
    assert payload["artifact"] == output.name
    assert payload["artifact_present"] is True
    # The absolute path never appears anywhere in the public view.
    assert str(tmp_path) not in json.dumps(payload)
    assert "output_path" not in payload


def test_enqueue_with_future_schedule_starts_scheduled(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    future = time.time() + 3600

    item, _ = _enqueue(store, job.id, scheduled_for=future)

    assert item.status == publishing.QUEUE_SCHEDULED
    assert item.scheduled_for == pytest.approx(future)
    assert item.is_due(time.time()) is False


def test_enqueue_rejects_past_schedule(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)

    with pytest.raises(ScheduleValidationError):
        _enqueue(store, job.id, scheduled_for=time.time() - 5)

    assert store.count_publish_items() == 0


def test_rejected_clip_cannot_be_queued(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path, decision="rejected")

    with pytest.raises(NotApprovedError):
        _enqueue(store, job.id)

    assert store.count_publish_items() == 0


def test_pending_clip_cannot_be_queued(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path, decision="pending")

    with pytest.raises(NotApprovedError):
        _enqueue(store, job.id)

    assert store.count_publish_items() == 0


def test_clip_without_any_approval_cannot_be_queued(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path, decision="missing")

    with pytest.raises(NotApprovedError):
        _enqueue(store, job.id)


def test_missing_artifact_cannot_be_queued(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path, decision="approved")

    # The approval was granted but the file is gone.
    Path(job.clips[0]["output"]).unlink()

    with pytest.raises(ArtifactMissingError):
        _enqueue(store, job.id)

    assert store.count_publish_items() == 0


def test_unknown_job_is_rejected(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(JobNotFoundError):
        _enqueue(store, "does-not-exist")


def test_unknown_clip_is_rejected(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    with pytest.raises(ClipNotFoundError):
        _enqueue(store, job.id, index=7)


def test_duplicate_enqueue_is_idempotent(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)

    first, created_first = _enqueue(store, job.id)
    second, created_second = _enqueue(store, job.id)

    assert created_first is True and created_second is False
    assert first.item_id == second.item_id
    assert store.count_publish_items() == 1


def test_enqueue_does_not_touch_job_or_approval_state(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)

    _enqueue(store, job.id)

    job_after = store.get(job.id)
    assert job_after.status == STATUS_SUCCEEDED
    assert job_after.clips == job.clips
    approval = store.get_approval(job.id, 0)
    assert approval is not None and approval.status == approvals.DECISION_APPROVED


# --- listing -------------------------------------------------------------------


def test_list_filters_and_pagination(tmp_path: Path) -> None:
    store = _store(tmp_path)
    first, _ = _make_job(store, tmp_path, index=0)
    second, _ = _make_job(store, tmp_path, index=1)
    third, _ = _make_job(store, tmp_path, index=2)
    _enqueue(store, first.id, index=0)
    _enqueue(store, second.id, index=1)
    cancelled_item, _ = _enqueue(store, third.id, index=2)
    publishing.cancel_item(store, cancelled_item.item_id)

    all_items, total = publishing.list_items(store)
    assert total == 3 and len(all_items) == 3

    queued, queued_total = publishing.list_items(store, status=publishing.QUEUE_QUEUED)
    assert queued_total == 2
    cancelled, cancelled_total = publishing.list_items(
        store, status=publishing.QUEUE_CANCELLED
    )
    assert cancelled_total == 1 and cancelled[0].item_id == cancelled_item.item_id

    page, page_total = publishing.list_items(store, limit=1, offset=0)
    assert len(page) == 1 and page_total == 3

    by_job, job_total = publishing.list_items(store, job_id=second.id)
    assert job_total == 1 and by_job[0].job_id == second.id

    # An over-large limit is clamped, not rejected.
    assert publishing.list_items(store, limit=999)[1] == 3


def test_list_rejects_unknown_status(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(ValueError):
        publishing.list_items(store, status="bogus")


# --- scheduling / cancelling / retrying ----------------------------------------


def test_schedule_reschedule_and_unschedule(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    item, _ = _enqueue(store, job.id)
    assert item.status == publishing.QUEUE_QUEUED

    future_a = time.time() + 60
    scheduled = publishing.schedule_item(store, item.item_id, scheduled_for=future_a)
    assert scheduled.status == publishing.QUEUE_SCHEDULED

    future_b = time.time() + 120
    rescheduled = publishing.schedule_item(
        store, item.item_id, scheduled_for=future_b
    )
    assert rescheduled.scheduled_for == pytest.approx(future_b)

    unscheduled = publishing.schedule_item(store, item.item_id, scheduled_for=None)
    assert unscheduled.status == publishing.QUEUE_QUEUED
    assert unscheduled.scheduled_for is None


def test_schedule_rejects_past_time(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    item, _ = _enqueue(store, job.id)
    with pytest.raises(ScheduleValidationError):
        publishing.schedule_item(store, item.item_id, scheduled_for=time.time() - 1)


def test_scheduled_item_is_claimable_exactly_at_its_due_time(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    due = 1_000_000.0
    item, _ = _enqueue(store, job.id, scheduled_for=due, now=due - 100)

    # Just before the due instant -> not claimable.
    assert publishing.claim_next_item(store, worker="w", now=due - 0.001) is None
    assert item.status == publishing.QUEUE_SCHEDULED

    # Exactly at (and after) the due instant -> claimable.
    claimed = publishing.claim_next_item(store, worker="w", now=due)
    assert claimed is not None and claimed.item_id == item.item_id
    assert claimed.status == publishing.QUEUE_PUBLISHING


def test_scheduling_is_timezone_agnostic_epoch_seconds(tmp_path: Path) -> None:
    """Timestamps are UTC epoch seconds, so local zone never matters."""
    from datetime import datetime, timedelta, timezone

    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)

    aware_utc = datetime.now(timezone.utc) + timedelta(hours=2)
    naive_local = datetime.now() + timedelta(hours=2)
    # Both describe the same absolute instant; `.timestamp()` is epoch-based.
    assert abs(aware_utc.timestamp() - naive_local.timestamp()) < 1.0

    _enqueue(store, job.id, scheduled_for=aware_utc.timestamp())

    # Using the *local-naive* conversion for "now" gives the same verdict.
    assert (
        publishing.claim_next_item(
            store, worker="w", now=naive_local.timestamp() - 1
        )
        is None
    )
    claimed = publishing.claim_next_item(store, worker="w", now=naive_local.timestamp())
    assert claimed is not None and claimed.status == publishing.QUEUE_PUBLISHING


def test_cancel_only_from_eligible_states(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    item, _ = _enqueue(store, job.id)

    cancelled = publishing.cancel_item(store, item.item_id)
    assert cancelled.status == publishing.QUEUE_CANCELLED
    # Cancelling again (terminal) is refused.
    with pytest.raises(InvalidQueueTransition):
        publishing.cancel_item(store, item.item_id)


def test_retry_failed_item_clears_error_and_requeues(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    item, _ = _enqueue(store, job.id)

    claimed = publishing.claim_item(store, item.item_id, worker="w1")
    assert claimed is not None and claimed.claim_token
    failed = publishing.fail_item(
        store, item.item_id, error="boom", claim_token=claimed.claim_token
    )
    assert failed.status == publishing.QUEUE_FAILED and failed.last_error == "boom"

    retried = publishing.retry_item(store, item.item_id)
    assert retried.status == publishing.QUEUE_QUEUED
    assert retried.last_error is None
    assert retried.claimed_at is None and retried.claimed_by is None
    assert retried.attempt_count == 1  # the failed attempt is remembered


def test_retry_refused_for_non_failed_item(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    item, _ = _enqueue(store, job.id)
    with pytest.raises(InvalidQueueTransition):
        publishing.retry_item(store, item.item_id)


def test_operations_on_unknown_item_raise(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(QueueItemNotFoundError):
        publishing.get_item(store, "nope")
    with pytest.raises(QueueItemNotFoundError):
        publishing.cancel_item(store, "nope")
    with pytest.raises(QueueItemNotFoundError):
        publishing.retry_item(store, "nope")


# --- claiming (worker side) ----------------------------------------------------


def test_claim_next_marks_publishing_and_counts_attempt(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    item, _ = _enqueue(store, job.id)

    claimed = publishing.claim_next_item(store, worker="worker-1", lease_seconds=60)

    assert claimed is not None and claimed.item_id == item.item_id
    assert claimed.status == publishing.QUEUE_PUBLISHING
    assert claimed.attempt_count == 1
    assert claimed.claimed_by == "worker-1"
    assert claimed.claim_token  # internal capability, separate from the worker name
    assert claimed.claimed_by not in (claimed.claim_token or "")
    # Nothing else is claimable now.
    assert publishing.claim_next_item(store, worker="worker-2") is None


def test_claim_next_skips_items_not_yet_due(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    _enqueue(store, job.id, scheduled_for=time.time() + 3600)

    assert publishing.claim_next_item(store, worker="w") is None


def test_claim_specific_item_is_single_use(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    item, _ = _enqueue(store, job.id)

    assert publishing.claim_item(store, item.item_id, worker="a") is not None
    assert publishing.claim_item(store, item.item_id, worker="b") is None


def test_concurrent_workers_claim_only_one(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    _enqueue(store, job.id)

    barrier = threading.Barrier(4)
    results: list[object] = []
    lock = threading.Lock()

    def attempt(worker: str) -> None:
        barrier.wait()
        claimed = store.claim_next_publish_item(worker=worker, lease_seconds=60)
        with lock:
            results.append(claimed)

    threads = [threading.Thread(target=attempt, args=(f"w{i}",)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    winners = [r for r in results if r is not None]
    assert len(winners) == 1
    assert store.get_publish_item_by_clip(job.id, 0).status == publishing.QUEUE_PUBLISHING


def test_claim_fails_when_artifact_vanished(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, output = _make_job(store, tmp_path)
    item, _ = _enqueue(store, job.id)

    output.unlink()  # disappears between enqueue and publish time

    result = publishing.claim_next_item(store, worker="w")

    assert result is not None
    assert result.status == publishing.QUEUE_FAILED
    assert result.last_error and "missing" in result.last_error.lower()
    assert str(tmp_path) not in json.dumps(result.to_dict())


def test_complete_and_fail_transitions(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    item, _ = _enqueue(store, job.id)

    # Completing an unclaimed item is refused (no live claim token).
    with pytest.raises(InvalidQueueTransition):
        publishing.complete_item(store, item.item_id, claim_token="not-a-claim")

    claimed = publishing.claim_item(store, item.item_id, worker="w")
    assert claimed is not None and claimed.claim_token
    published = publishing.complete_item(
        store, item.item_id, claim_token=claimed.claim_token
    )
    assert published.status == publishing.QUEUE_PUBLISHED
    assert published.published_at is not None

    # A published item cannot be failed or retried.
    with pytest.raises(InvalidQueueTransition):
        publishing.fail_item(
            store, item.item_id, error="late", claim_token=claimed.claim_token
        )
    with pytest.raises(InvalidQueueTransition):
        publishing.retry_item(store, item.item_id)


def test_release_stale_claims_fails_only_expired_leases(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    item, _ = _enqueue(store, job.id)
    store.claim_publish_item(item.item_id, worker="w", lease_seconds=1000)

    # Not yet expired -> untouched.
    assert publishing.release_stale_claims(store, now=time.time()) == 0
    assert store.get_publish_item(item.item_id).status == publishing.QUEUE_PUBLISHING

    # Force the lease into the past -> failed, needs explicit retry.
    released = publishing.release_stale_claims(store, now=time.time() + 10_000)
    assert released == 1
    stale = store.get_publish_item(item.item_id)
    assert stale.status == publishing.QUEUE_FAILED
    assert stale.claimed_by is None
    assert stale.claim_token is None


def test_stale_worker_cannot_complete_or_fail_after_losing_its_lease(
    tmp_path: Path,
) -> None:
    """Regression: a worker whose lease was released must not finish an item.

    The dangerous case is a *re-claimed* item: worker A's lease expires, the
    item is failed, retried, and claimed by worker B. Stale A must be refused,
    not allowed to mark B's in-flight work as published or failed.
    """
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    item, _ = _enqueue(store, job.id)

    a = publishing.claim_item(
        store, item.item_id, worker="A", lease_seconds=1, now=1000.0
    )
    assert a is not None and a.claim_token and a.claimed_by == "A"
    stale_token = a.claim_token

    # A's lease expires; recovery fails the item (never auto-resumes).
    assert publishing.release_stale_claims(store, now=1001.0) == 1
    assert store.get_publish_item(item.item_id).status == publishing.QUEUE_FAILED

    # Explicit retry, then worker B claims the same item.
    publishing.retry_item(store, item.item_id, now=1002.0)
    b = publishing.claim_item(
        store, item.item_id, worker="B", lease_seconds=1000, now=1003.0
    )
    assert b is not None and b.claim_token and b.claim_token != stale_token

    # Stale A cannot complete or fail B's live claim.
    with pytest.raises(InvalidQueueTransition):
        publishing.complete_item(
            store, item.item_id, claim_token=stale_token, now=1004.0
        )
    with pytest.raises(InvalidQueueTransition):
        publishing.fail_item(
            store,
            item.item_id,
            error="stale",
            claim_token=stale_token,
            now=1005.0,
        )

    live = store.get_publish_item(item.item_id)
    assert live.status == publishing.QUEUE_PUBLISHING
    assert live.claim_token == b.claim_token and live.claimed_by == "B"

    # The real owner can still finish normally, and completion clears the claim.
    done = publishing.complete_item(
        store, item.item_id, claim_token=b.claim_token, now=1006.0
    )
    assert done.status == publishing.QUEUE_PUBLISHED
    assert done.claimed_by is None and done.claim_token is None
    assert done.published_at == pytest.approx(1006.0)


def test_claim_token_is_never_serialized(tmp_path: Path) -> None:
    """The internal capability token must not leak through the API view."""
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    item, _ = _enqueue(store, job.id)

    claimed = publishing.claim_item(store, item.item_id, worker="secret-worker")
    assert claimed is not None and claimed.claim_token

    payload = claimed.to_dict()
    assert "claim_token" not in payload
    assert claimed.claim_token not in json.dumps(payload)
    # The worker name is safe to expose; the capability token is not.
    assert payload["claimed_by"] == "secret-worker"


# --- persistence & isolation ---------------------------------------------------


def test_queue_survives_close_and_reopen(tmp_path: Path) -> None:
    db = tmp_path / "jobs.db"
    store = JobStore(str(db))
    job, _ = _make_job(store, tmp_path)
    item, _ = _enqueue(store, job.id, scheduled_for=time.time() + 3600)
    store.close()

    reopened = JobStore(str(db))
    try:
        found = reopened.get_publish_item(item.item_id)
        assert found is not None
        assert found.status == publishing.QUEUE_SCHEDULED
        assert found.scheduled_for == pytest.approx(item.scheduled_for)
        assert reopened.count_publish_items() == 1
    finally:
        reopened.close()


def test_in_memory_stores_do_not_share_the_queue(tmp_path: Path) -> None:
    a = JobStore(":memory:")
    b = JobStore(":memory:")
    try:
        job, _ = _make_job(a, tmp_path)
        _enqueue(a, job.id)
        assert a.count_publish_items() == 1
        assert b.count_publish_items() == 0
    finally:
        a.close()
        b.close()


def test_migration_adds_claim_token_to_pre_existing_queue_table(
    tmp_path: Path,
) -> None:
    """An older (same-phase) database gains the internal column additively."""
    db = tmp_path / "jobs.db"
    legacy = sqlite3.connect(str(db))
    legacy.execute(
        """
        CREATE TABLE publishing_queue (
            id TEXT PRIMARY KEY,
            job_id TEXT NOT NULL,
            clip_index INTEGER NOT NULL,
            output_path TEXT NOT NULL,
            title TEXT NOT NULL DEFAULT '',
            description TEXT,
            hashtags TEXT,
            status TEXT NOT NULL DEFAULT 'queued',
            scheduled_for REAL,
            attempt_count INTEGER NOT NULL DEFAULT 0,
            last_error TEXT,
            claimed_at REAL,
            claimed_by TEXT,
            lease_expires_at REAL,
            published_at REAL,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            UNIQUE (job_id, clip_index)
        );
        """
    )
    legacy.commit()
    legacy.close()

    store = JobStore(str(db))
    try:
        # Selecting every queue column (including claim_token) must not fail.
        assert store.list_publish_items() == []
    finally:
        store.close()

    check = sqlite3.connect(str(db))
    try:
        columns = {
            row[1] for row in check.execute("PRAGMA table_info(publishing_queue);")
        }
    finally:
        check.close()
    assert "claim_token" in columns


# --- state machine & safe errors -----------------------------------------------


def test_transition_table_is_enforced() -> None:
    assert publishing.can_transition(publishing.QUEUE_QUEUED, publishing.QUEUE_PUBLISHING)
    assert publishing.can_transition(publishing.QUEUE_FAILED, publishing.QUEUE_QUEUED)
    assert not publishing.can_transition(publishing.QUEUE_PUBLISHED, publishing.QUEUE_QUEUED)
    assert not publishing.can_transition(publishing.QUEUE_CANCELLED, publishing.QUEUE_QUEUED)
    with pytest.raises(InvalidQueueTransition):
        publishing.require_transition(publishing.QUEUE_CANCELLED, publishing.QUEUE_QUEUED)


def test_all_transitions_target_known_states() -> None:
    for source, targets in publishing.ALLOWED_TRANSITIONS.items():
        assert source in publishing.QUEUE_STATUSES
        for target in targets:
            assert target in publishing.QUEUE_STATUSES


def test_safe_error_message_redacts_paths_and_secrets() -> None:
    message = publishing.safe_error_message(
        RuntimeError("upload failed at /Users/someone/secret/clip.mp4 with hunter2"),
        redact=("hunter2",),
    )
    assert "/Users" not in message
    assert "hunter2" not in message
    assert "<path>" in message
