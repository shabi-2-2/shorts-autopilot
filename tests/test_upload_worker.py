"""Phase 6: upload-worker tests (claim, revalidate, upload, token-gated finish).

Everything runs against a file-backed SQLite store and an injected fake uploader.
No network, no OAuth, no real YouTube client.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import pytest

from app.services import approvals, publishing, upload_worker, youtube_auth, youtube_upload
from app.services.publishing import PublishQueueItem, QueueItemNotFoundError
from app.services.upload_worker import (
    OUTCOME_AMBIGUOUS,
    OUTCOME_CLAIM_LOST,
    OUTCOME_FAILED,
    OUTCOME_NOT_CLAIMABLE,
    OUTCOME_PUBLISHED,
    process_queue_item,
    revalidate_for_upload,
)
from app.services.video_pipeline import STATUS_SUCCEEDED, JobStore
from app.services.youtube_upload import (
    AmbiguousUploadOutcome,
    AuthExpiredError,
    QuotaExceededError,
    UploadResult,
    YouTubeUploadError,
)


# --- helpers -------------------------------------------------------------------


def _store(tmp_path: Path) -> JobStore:
    return JobStore(str(tmp_path / "jobs.db"))


def _make_job(
    store: JobStore,
    tmp_path: Path,
    *,
    decision: str = "approved",
    output_exists: bool = True,
    index: int = 0,
):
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
    if decision != "missing":
        token = approvals.mint_token()
        store.create_pending_approval(
            job.id,
            index,
            token_hash=approvals.hash_token(token),
            token_expires_at=time.time() + 3600,
            token_issued_at=time.time(),
        )
        if decision != "pending":
            store.decide_approval(
                approvals.hash_token(token),
                decision=(
                    approvals.DECISION_APPROVED
                    if decision == "approved"
                    else approvals.DECISION_REJECTED
                ),
            )
    return store.get(job.id), output


def _enqueue(store: JobStore, job_id: str, index: int = 0, **kwargs: Any):
    return publishing.enqueue_approved_clip(
        store, job_id=job_id, clip_index=index, **kwargs
    )


class _FakeUploader:
    def __init__(
        self,
        *,
        video_id: str = "yt-video-123",
        error: BaseException | None = None,
    ) -> None:
        self.video_id = video_id
        self.error = error
        self.requests: list[Any] = []

    def upload(self, request: Any) -> UploadResult:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return UploadResult(
            video_id=self.video_id,
            title=request.title,
            privacy_status=request.privacy_status,
        )


# --- revalidation (unit) -------------------------------------------------------


class _StubStore:
    def __init__(self, approval: Any) -> None:
        self.approval = approval

    def get_approval(self, job_id: str, clip_index: int) -> Any:
        return self.approval


class _Approval:
    def __init__(self, status: str) -> None:
        self.status = status


def _publishing_item(output_path: str) -> PublishQueueItem:
    return PublishQueueItem(
        item_id="item-1",
        job_id="job-1",
        clip_index=0,
        output_path=output_path,
        status=publishing.QUEUE_PUBLISHING,
    )


def test_revalidate_pending_clip_is_blocked(tmp_path: Path) -> None:
    artifact = tmp_path / "clip.mp4"
    artifact.write_bytes(b"x")
    reason = revalidate_for_upload(
        _StubStore(_Approval(approvals.DECISION_PENDING)), _publishing_item(str(artifact))
    )
    assert reason is not None and "approved" in reason.lower()


def test_revalidate_rejected_clip_is_blocked(tmp_path: Path) -> None:
    artifact = tmp_path / "clip.mp4"
    artifact.write_bytes(b"x")
    reason = revalidate_for_upload(
        _StubStore(_Approval(approvals.DECISION_REJECTED)),
        _publishing_item(str(artifact)),
    )
    assert reason is not None


def test_revalidate_missing_approval_is_blocked(tmp_path: Path) -> None:
    artifact = tmp_path / "clip.mp4"
    artifact.write_bytes(b"x")
    assert revalidate_for_upload(_StubStore(None), _publishing_item(str(artifact)))


def test_revalidate_missing_artifact_is_blocked(tmp_path: Path) -> None:
    reason = revalidate_for_upload(
        _StubStore(_Approval(approvals.DECISION_APPROVED)),
        _publishing_item(str(tmp_path / "gone.mp4")),
    )
    assert reason is not None and "artifact" in reason.lower()


def test_revalidate_wrong_state_is_blocked(tmp_path: Path) -> None:
    artifact = tmp_path / "clip.mp4"
    artifact.write_bytes(b"x")
    item = _publishing_item(str(artifact))
    object.__setattr__(item, "status", publishing.QUEUE_QUEUED)
    assert revalidate_for_upload(
        _StubStore(_Approval(approvals.DECISION_APPROVED)), item
    )


def test_revalidate_approved_and_present_passes(tmp_path: Path) -> None:
    artifact = tmp_path / "clip.mp4"
    artifact.write_bytes(b"x")
    assert (
        revalidate_for_upload(
            _StubStore(_Approval(approvals.DECISION_APPROVED)),
            _publishing_item(str(artifact)),
        )
        is None
    )


# --- happy path ----------------------------------------------------------------


def test_upload_private_by_default_and_persists_video_id(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    item, _ = _enqueue(store, job.id)
    uploader = _FakeUploader(video_id="yt-abc")

    outcome = process_queue_item(store, item_id=item.item_id, uploader=uploader)

    assert outcome.status == OUTCOME_PUBLISHED
    assert outcome.video_id == "yt-abc"
    assert uploader.requests[0].privacy_status == "private"
    stored = store.get_publish_item(item.item_id)
    assert stored is not None
    assert stored.status == publishing.QUEUE_PUBLISHED
    assert stored.youtube_video_id == "yt-abc"
    assert stored.upload_status == "succeeded"
    assert stored.uploaded_at is not None
    assert stored.upload_error is None
    assert stored.claim_token is None and stored.claimed_by is None


def test_upload_explicit_unlisted_privacy(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    item, _ = _enqueue(store, job.id)
    uploader = _FakeUploader()

    outcome = process_queue_item(
        store, item_id=item.item_id, uploader=uploader, privacy_status="unlisted"
    )

    assert outcome.status == OUTCOME_PUBLISHED
    assert uploader.requests[0].privacy_status == "unlisted"


def test_upload_metadata_survives_store_reopen(tmp_path: Path) -> None:
    db = tmp_path / "jobs.db"
    store = JobStore(str(db))
    job, _ = _make_job(store, tmp_path)
    item, _ = _enqueue(store, job.id)
    process_queue_item(store, item_id=item.item_id, uploader=_FakeUploader(video_id="yt-1"))
    store.close()

    reopened = JobStore(str(db))
    try:
        stored = reopened.get_publish_item(item.item_id)
        assert stored is not None
        assert stored.youtube_video_id == "yt-1"
        assert stored.upload_status == "succeeded"
    finally:
        reopened.close()


# --- gating --------------------------------------------------------------------


def test_pending_clip_cannot_be_enqueued(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path, decision="pending")
    with pytest.raises(publishing.NotApprovedError):
        _enqueue(store, job.id)


def test_rejected_clip_cannot_be_enqueued(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path, decision="rejected")
    with pytest.raises(publishing.NotApprovedError):
        _enqueue(store, job.id)


def test_worker_refuses_when_approval_disappears(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    item, _ = _enqueue(store, job.id)
    uploader = _FakeUploader()

    monkeypatch.setattr(type(store), "get_approval", lambda self, job_id, idx: None)
    outcome = process_queue_item(store, item_id=item.item_id, uploader=uploader)

    assert outcome.status == OUTCOME_FAILED
    assert uploader.requests == []
    stored = store.get_publish_item(item.item_id)
    assert stored is not None and stored.status == publishing.QUEUE_FAILED


def test_missing_artifact_blocks_upload(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, output = _make_job(store, tmp_path)
    item, _ = _enqueue(store, job.id)
    uploader = _FakeUploader()
    output.unlink()

    outcome = process_queue_item(store, item_id=item.item_id, uploader=uploader)

    assert outcome.status == OUTCOME_FAILED
    assert uploader.requests == []
    stored = store.get_publish_item(item.item_id)
    assert stored is not None and stored.status == publishing.QUEUE_FAILED


def test_future_scheduled_item_is_not_claimable(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    item, _ = _enqueue(store, job.id, scheduled_for=time.time() + 3600)
    uploader = _FakeUploader()

    outcome = process_queue_item(store, item_id=item.item_id, uploader=uploader)

    assert outcome.status == OUTCOME_NOT_CLAIMABLE
    assert uploader.requests == []


def test_already_publishing_item_is_not_claimable(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    item, _ = _enqueue(store, job.id)
    publishing.claim_item(store, item.item_id, worker="other-worker")
    uploader = _FakeUploader()

    outcome = process_queue_item(store, item_id=item.item_id, uploader=uploader)

    assert outcome.status == OUTCOME_NOT_CLAIMABLE
    assert uploader.requests == []


def test_unknown_item_raises_not_found(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(QueueItemNotFoundError):
        process_queue_item(store, item_id="does-not-exist", uploader=_FakeUploader())


def test_invalid_privacy_is_rejected_without_uploading(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    item, _ = _enqueue(store, job.id)
    uploader = _FakeUploader()

    outcome = process_queue_item(
        store, item_id=item.item_id, uploader=uploader, privacy_status="public"
    )

    assert outcome.status == OUTCOME_FAILED
    assert uploader.requests == []


# --- claim-token safety --------------------------------------------------------


class _ReleasingUploader:
    """Simulates losing the lease while the upload is in flight."""

    def __init__(self, store: JobStore, item_id: str) -> None:
        self._store = store
        self._item_id = item_id
        self.calls = 0

    def upload(self, request: Any) -> UploadResult:
        self.calls += 1
        # Someone else's expiry sweep fails the item and clears the claim token.
        publishing.release_stale_claims(self._store, now=time.time() + 10**9)
        return UploadResult(
            video_id="yt-should-not-persist",
            title=request.title,
            privacy_status=request.privacy_status,
        )


def test_claim_token_mismatch_prevents_completion(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    item, _ = _enqueue(store, job.id)
    uploader = _ReleasingUploader(store, item.item_id)

    outcome = process_queue_item(store, item_id=item.item_id, uploader=uploader)

    assert outcome.status == OUTCOME_CLAIM_LOST
    assert uploader.calls == 1
    stored = store.get_publish_item(item.item_id)
    assert stored is not None
    assert stored.status == publishing.QUEUE_FAILED  # from the release, not a publish
    assert stored.youtube_video_id is None
    assert stored.upload_status != "succeeded"


def test_stale_worker_cannot_fail_a_reclaimed_item(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    item, _ = _enqueue(store, job.id)

    first = publishing.claim_item(store, item.item_id, worker="A")
    assert first is not None and first.claim_token
    stale_token = first.claim_token
    # The lease lapses and a second worker re-claims the same item.
    publishing.release_stale_claims(store, now=time.time() + 10**9)
    publishing.retry_item(store, item.item_id)
    second = publishing.claim_item(store, item.item_id, worker="B")
    assert second is not None and second.claim_token != stale_token

    with pytest.raises(publishing.InvalidQueueTransition):
        publishing.fail_item(
            store, item.item_id, error="late", claim_token=stale_token
        )
    live = store.get_publish_item(item.item_id)
    assert live is not None and live.claim_token == second.claim_token


# --- failure taxonomy ----------------------------------------------------------


def test_ambiguous_outcome_is_not_retried(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    item, _ = _enqueue(store, job.id)
    uploader = _FakeUploader(error=AmbiguousUploadOutcome("maybe"))

    outcome = process_queue_item(store, item_id=item.item_id, uploader=uploader)

    assert outcome.status == OUTCOME_AMBIGUOUS
    assert len(uploader.requests) == 1  # never retried automatically
    stored = store.get_publish_item(item.item_id)
    assert stored is not None
    assert stored.status == publishing.QUEUE_FAILED
    assert stored.upload_status == "ambiguous"
    assert stored.youtube_video_id is None
    assert "NOT retried" in (stored.last_error or "")


def test_unexpected_exception_is_treated_as_ambiguous(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    item, _ = _enqueue(store, job.id)
    uploader = _FakeUploader(error=RuntimeError("boom"))

    outcome = process_queue_item(store, item_id=item.item_id, uploader=uploader)

    assert outcome.status == OUTCOME_AMBIGUOUS
    stored = store.get_publish_item(item.item_id)
    assert stored is not None and stored.upload_status == "ambiguous"


def test_quota_failure_is_recorded(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    item, _ = _enqueue(store, job.id)
    uploader = _FakeUploader(error=QuotaExceededError("quota"))

    outcome = process_queue_item(store, item_id=item.item_id, uploader=uploader)

    assert outcome.status == OUTCOME_FAILED
    stored = store.get_publish_item(item.item_id)
    assert stored is not None
    assert stored.status == publishing.QUEUE_FAILED
    assert stored.upload_status == "failed"
    assert "quota" in (stored.last_error or "").lower()


def test_auth_failure_is_recorded(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    item, _ = _enqueue(store, job.id)
    uploader = _FakeUploader(error=AuthExpiredError("expired"))

    outcome = process_queue_item(store, item_id=item.item_id, uploader=uploader)

    assert outcome.status == OUTCOME_FAILED
    stored = store.get_publish_item(item.item_id)
    assert stored is not None and stored.upload_status == "failed"
    assert "oauth" in (stored.last_error or "").lower()


def test_upload_error_is_sanitized(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    item, _ = _enqueue(store, job.id)
    uploader = _FakeUploader(
        error=YouTubeUploadError("failed reading /Users/secret/clip.mp4")
    )

    process_queue_item(store, item_id=item.item_id, uploader=uploader)

    stored = store.get_publish_item(item.item_id)
    assert stored is not None
    assert "/Users" not in (stored.upload_error or "")
    assert "<path>" in (stored.upload_error or "")


def test_failed_item_can_be_explicitly_retried(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    item, _ = _enqueue(store, job.id)
    process_queue_item(
        store, item_id=item.item_id, uploader=_FakeUploader(error=QuotaExceededError("q"))
    )
    # No auto-resume: the operator must retry explicitly.
    assert store.get_publish_item(item.item_id).status == publishing.QUEUE_FAILED

    publishing.retry_item(store, item.item_id)
    outcome = process_queue_item(
        store, item_id=item.item_id, uploader=_FakeUploader(video_id="yt-after-retry")
    )
    assert outcome.status == OUTCOME_PUBLISHED
    assert store.get_publish_item(item.item_id).youtube_video_id == "yt-after-retry"


# --- migration -----------------------------------------------------------------


def test_migration_adds_upload_columns(tmp_path: Path) -> None:
    db = tmp_path / "legacy.db"
    legacy = sqlite3.connect(str(db))
    try:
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
                claim_token TEXT,
                lease_expires_at REAL,
                published_at REAL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                UNIQUE (job_id, clip_index)
            );
            """
        )
        legacy.commit()
    finally:
        legacy.close()

    store = JobStore(str(db))
    try:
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
    assert {"youtube_video_id", "upload_status", "upload_error", "uploaded_at"} <= columns


def test_queue_item_dict_exposes_upload_metadata_without_secrets(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _make_job(store, tmp_path)
    item, _ = _enqueue(store, job.id)
    process_queue_item(store, item_id=item.item_id, uploader=_FakeUploader(video_id="yt-9"))

    payload = json.dumps(store.get_publish_item(item.item_id).to_dict())
    assert "yt-9" in payload
    assert "claim_token" not in payload
    assert "output_path" not in payload


# --- default uploader construction ---------------------------------------------


class RefreshError(Exception):
    """Stand-in for google.auth.exceptions.RefreshError (matched by class name)."""


def test_default_uploader_translates_refresh_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(youtube_auth, "load_credentials", lambda _cfg=None: object())
    monkeypatch.setattr(
        youtube_upload,
        "build_youtube_service",
        lambda _c: (_ for _ in ()).throw(RefreshError("invalid_grant")),
    )

    with pytest.raises(AuthExpiredError):
        upload_worker.default_uploader()


def test_default_uploader_passes_through_dependency_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(youtube_auth, "load_credentials", lambda _cfg=None: object())

    def _boom(_credentials: Any) -> Any:
        raise youtube_auth.YouTubeDependencyError("libs missing")

    monkeypatch.setattr(youtube_upload, "build_youtube_service", _boom)
    with pytest.raises(youtube_auth.YouTubeDependencyError):
        upload_worker.default_uploader()
