"""Regression tests for Phase 7 metadata propagation.

The live failure was a queue row whose title/description/hashtags were blank
even though the job record held valid generated metadata. These tests cover the
whole path: job record -> approval -> new/legacy queue item -> the exact
``videos.insert`` snippet sent to the (mocked) YouTube API.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest

from app.services import approvals, publishing, upload_worker
from app.services.upload_worker import (
    OUTCOME_FAILED,
    OUTCOME_NOT_CLAIMABLE,
    OUTCOME_PUBLISHED,
    process_queue_item,
)
from app.services.video_pipeline import STATUS_SUCCEEDED, JobStore
from app.services.youtube_upload import UploadResult
from tests.test_youtube_upload import _uploader


class FakeUploader:
    def __init__(self, video_id: str = "yt-regression-1") -> None:
        self.video_id = video_id
        self.requests: list[Any] = []

    def upload(self, request: Any) -> UploadResult:
        self.requests.append(request)
        return UploadResult(
            video_id=self.video_id,
            title=request.title,
            privacy_status=request.privacy_status,
        )


def _store(tmp_path: Path) -> JobStore:
    return JobStore(str(tmp_path / "jobs.db"))


def _clip(tmp_path: Path, index: int) -> dict[str, Any]:
    output = tmp_path / f"clip_{index:02d}.mp4"
    output.write_bytes(b"clip-bytes")
    return {
        "index": index,
        "start": float(index * 10),
        "end": float(index * 10 + 8),
        "title": f"Generated title {index}",
        "hook": f"Hook {index}",
        "rationale": f"Rationale {index}",
        "caption": f"Planner caption {index}",
        "output": str(output),
        "captions": None,
        "framing": None,
        "crop": None,
        "description": f"Generated description {index}.\n\n#tag{index} #shorts",
        "hashtags": [f"tag{index}", "shorts"],
        "metadata": {
            "title": f"Generated title {index}",
            "description": f"Generated description {index}.",
            "hashtags": [f"tag{index}", "shorts"],
            "alternative_titles": ["One", "Two", "Three"],
            "content_keywords": [f"keyword {index}"],
            "source": "gemini",
            "model": "test-model",
            "error": None,
        },
    }


def _job_with_clips(store: JobStore, tmp_path: Path, indexes=(0, 1)):
    job = store.create("source.mp4", str(tmp_path / "incoming" / "source.mp4"))
    clips = [_clip(tmp_path, index) for index in indexes]
    store.update(job.id, status=STATUS_SUCCEEDED, stage="done", clips=clips)
    return store.get(job.id), clips


def _approve(store: JobStore, job_id: str, index: int) -> None:
    token = approvals.mint_token()
    store.create_pending_approval(
        job_id,
        index,
        token_hash=approvals.hash_token(token),
        token_expires_at=time.time() + 3600,
        token_issued_at=time.time(),
    )
    result = store.decide_approval(
        approvals.hash_token(token), decision=approvals.DECISION_APPROVED
    )
    assert result.ok


def _approved_job(store: JobStore, tmp_path: Path, indexes=(0, 1)):
    job, clips = _job_with_clips(store, tmp_path, indexes)
    for index in indexes:
        _approve(store, job.id, index)
    return job, clips


def _insert_legacy_blank_item(
    store: JobStore, job_id: str, index: int, *, title: str = ""
) -> publishing.PublishQueueItem:
    """Insert a pre-Phase-7 style queue row directly, bypassing the service."""
    job = store.get(job_id)
    clip = publishing.find_clip(job, index)
    assert clip is not None
    item, _ = store.enqueue_publish_item(
        job_id=job_id,
        clip_index=index,
        output_path=str(clip["output"]),
        title=title,
        description=None,
        hashtags=None,
        status=publishing.QUEUE_QUEUED,
        scheduled_for=None,
    )
    return item


# --- job record -> queue -------------------------------------------------------


def test_job_record_keeps_generated_metadata_per_clip(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, clips = _job_with_clips(store, tmp_path)
    stored = store.get(job.id)

    assert stored is not None
    assert stored.clips[0]["title"] == "Generated title 0"
    assert stored.clips[0]["description"].startswith("Generated description 0.")
    assert stored.clips[0]["hashtags"] == ["tag0", "shorts"]
    assert stored.clips[1]["title"] == "Generated title 1"
    assert stored.clips[1]["metadata"]["source"] == "gemini"


def test_enqueue_snapshots_metadata_for_the_selected_clip_index(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    job, _ = _approved_job(store, tmp_path)

    item, created = publishing.enqueue_approved_clip(
        store, job_id=job.id, clip_index=1
    )

    assert created is True
    assert item.clip_index == 1
    assert item.title == "Generated title 1"
    assert item.description == "Generated description 1.\n\n#tag1 #shorts"
    assert item.hashtags == ("tag1", "shorts")
    assert "Generated title 0" not in item.title


def test_new_queue_metadata_survives_store_reopen(tmp_path: Path) -> None:
    database = tmp_path / "jobs.db"
    store = JobStore(str(database))
    job, _ = _approved_job(store, tmp_path)
    item, _ = publishing.enqueue_approved_clip(
        store, job_id=job.id, clip_index=0
    )
    store.close()

    reopened = JobStore(str(database))
    try:
        stored = reopened.get_publish_item(item.item_id)
        assert stored is not None
        assert stored.title == "Generated title 0"
        assert stored.description.startswith("Generated description 0.")
        assert stored.hashtags == ("tag0", "shorts")
    finally:
        reopened.close()


# --- override semantics --------------------------------------------------------


def test_omitted_overrides_preserve_generated_metadata(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _approved_job(store, tmp_path)

    item, _ = publishing.enqueue_approved_clip(
        store, job_id=job.id, clip_index=0
    )

    assert item.title == "Generated title 0"
    assert item.description.startswith("Generated description 0.")
    assert item.hashtags == ("tag0", "shorts")


def test_blank_overrides_do_not_erase_generated_metadata(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _approved_job(store, tmp_path)

    item, created = publishing.enqueue_approved_clip(
        store,
        job_id=job.id,
        clip_index=0,
        title="",
        description="   ",
        hashtags=[],
    )

    assert created is True
    assert item.title == "Generated title 0"
    assert item.description.startswith("Generated description 0.")
    assert item.hashtags == ("tag0", "shorts")


def test_non_empty_overrides_preserve_intentional_edits(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _approved_job(store, tmp_path)

    item, _ = publishing.enqueue_approved_clip(
        store,
        job_id=job.id,
        clip_index=0,
        title="Hand-edited title",
        description="Hand-edited description.",
        hashtags=["edited"],
    )

    assert item.title == "Hand-edited title"
    assert item.description == "Hand-edited description."
    assert item.hashtags == ("edited",)

    # Re-enqueueing with omitted fields must not replace the human edit.
    again, created = publishing.enqueue_approved_clip(
        store, job_id=job.id, clip_index=0
    )
    assert created is False
    assert again.title == "Hand-edited title"
    assert again.description == "Hand-edited description."
    assert again.hashtags == ("edited",)


# --- legacy queue rows ---------------------------------------------------------


def test_re_enqueue_backfills_legacy_blank_queue_item(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _approved_job(store, tmp_path)
    legacy = _insert_legacy_blank_item(store, job.id, 0)
    assert legacy.title == "" and legacy.description is None

    item, created = publishing.enqueue_approved_clip(
        store, job_id=job.id, clip_index=0
    )

    assert created is False
    assert item.item_id == legacy.item_id
    assert item.title == "Generated title 0"
    assert item.description.startswith("Generated description 0.")
    assert item.hashtags == ("tag0", "shorts")


def test_legacy_blank_queue_item_is_backfilled_at_upload(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _approved_job(store, tmp_path)
    legacy = _insert_legacy_blank_item(store, job.id, 1)
    uploader = FakeUploader()

    outcome = process_queue_item(store, item_id=legacy.item_id, uploader=uploader)

    assert outcome.status == OUTCOME_PUBLISHED
    assert len(uploader.requests) == 1
    request = uploader.requests[0]
    assert request.title == "Generated title 1"
    assert request.description.startswith("Generated description 1.")
    assert request.tags == ("tag1", "shorts")

    stored = store.get_publish_item(legacy.item_id)
    assert stored is not None
    assert stored.status == publishing.QUEUE_PUBLISHED
    assert stored.title == "Generated title 1"
    assert stored.description.startswith("Generated description 1.")


def test_legacy_item_backfill_keeps_a_human_edited_title(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _approved_job(store, tmp_path)
    legacy = _insert_legacy_blank_item(store, job.id, 0, title="My edit")
    uploader = FakeUploader()

    outcome = process_queue_item(store, item_id=legacy.item_id, uploader=uploader)

    assert outcome.status == OUTCOME_PUBLISHED
    assert uploader.requests[0].title == "My edit"
    assert uploader.requests[0].description.startswith("Generated description 0.")


# --- the mocked YouTube API request -------------------------------------------


def test_queue_metadata_reaches_the_youtube_insert_snippet(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _approved_job(store, tmp_path)
    item, _ = publishing.enqueue_approved_clip(
        store, job_id=job.id, clip_index=1
    )
    uploader, videos = _uploader(
        [{"id": "yt-snippet-1", "status": {"uploadStatus": "uploaded"}}]
    )

    outcome = process_queue_item(store, item_id=item.item_id, uploader=uploader)

    assert outcome.status == OUTCOME_PUBLISHED
    assert outcome.video_id == "yt-snippet-1"
    body = videos.last_kwargs["body"]
    assert body["snippet"]["title"] == "Generated title 1"
    assert body["snippet"]["description"].startswith("Generated description 1.")
    assert body["snippet"]["description"].count("#tag1") == 1
    assert body["snippet"]["description"].count("#shorts") == 1
    assert body["snippet"]["tags"] == ["tag1", "shorts"]
    assert body["status"]["privacyStatus"] == "private"
    assert videos.last_kwargs["part"] == "snippet,status"


def test_blank_enqueue_overrides_still_reach_the_youtube_snippet(
    tmp_path: Path,
) -> None:
    """The exact live payload: empty optional fields must not produce a blank upload."""
    store = _store(tmp_path)
    job, _ = _approved_job(store, tmp_path)
    item, _ = publishing.enqueue_approved_clip(
        store,
        job_id=job.id,
        clip_index=1,
        title="",
        description="",
        hashtags=[],
    )
    uploader, videos = _uploader(
        [{"id": "yt-snippet-2", "status": {"uploadStatus": "uploaded"}}]
    )

    outcome = process_queue_item(store, item_id=item.item_id, uploader=uploader)

    assert outcome.status == OUTCOME_PUBLISHED
    body = videos.last_kwargs["body"]
    assert body["snippet"]["title"] == "Generated title 1"
    assert body["snippet"]["description"].startswith("Generated description 1.")
    assert body["snippet"]["tags"] == ["tag1", "shorts"]
    assert body["snippet"]["title"] != "Clip 1"


# --- safety: no generic placeholder upload, no duplicate upload ---------------


def test_blank_item_without_any_valid_metadata_fails_before_upload(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    job = store.create("source.mp4", str(tmp_path / "incoming" / "source.mp4"))
    clip = _clip(tmp_path, 0)
    clip["title"] = ""
    clip["caption"] = ""
    clip["description"] = ""
    clip["hashtags"] = []
    store.update(job.id, status=STATUS_SUCCEEDED, stage="done", clips=[clip])
    _approve(store, job.id, 0)
    legacy = _insert_legacy_blank_item(store, job.id, 0)
    uploader = FakeUploader()

    outcome = process_queue_item(store, item_id=legacy.item_id, uploader=uploader)

    assert outcome.status == OUTCOME_FAILED
    assert uploader.requests == []
    stored = store.get_publish_item(legacy.item_id)
    assert stored is not None
    assert stored.status == publishing.QUEUE_FAILED
    assert "title" in (stored.last_error or "").lower()
    assert "description" in (stored.last_error or "").lower()
    assert stored.youtube_video_id is None


def test_successful_upload_is_not_duplicated(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _approved_job(store, tmp_path)
    item, _ = publishing.enqueue_approved_clip(
        store, job_id=job.id, clip_index=0
    )
    uploader = FakeUploader()

    first = process_queue_item(store, item_id=item.item_id, uploader=uploader)
    second = process_queue_item(store, item_id=item.item_id, uploader=uploader)

    assert first.status == OUTCOME_PUBLISHED
    assert second.status == OUTCOME_NOT_CLAIMABLE
    assert len(uploader.requests) == 1
    stored = store.get_publish_item(item.item_id)
    assert stored is not None and stored.youtube_video_id == "yt-regression-1"


def test_unapproved_clip_cannot_create_a_queue_item(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job, _ = _job_with_clips(store, tmp_path)

    with pytest.raises(publishing.NotApprovedError):
        publishing.enqueue_approved_clip(store, job_id=job.id, clip_index=0)
