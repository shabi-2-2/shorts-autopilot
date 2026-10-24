"""Phase 5: HTTP tests for the publishing-queue endpoints.

The pipeline's shared store accessor is patched to a fresh file-backed store, so
no background work runs and each test is isolated. No test contacts YouTube,
SMTP, or any network service.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, NamedTuple

import pytest
from fastapi.testclient import TestClient

from app.config import ENV_DATA_DIR, ENV_INCOMING_DIR
from app.main import app
from app.services import approvals
from app.services.video_pipeline import STATUS_SUCCEEDED, JobStore


class Api(NamedTuple):
    client: TestClient
    store: JobStore
    tmp: Path


def _seed_job(
    api: Api,
    *,
    decision: str = "approved",
    output_exists: bool = True,
    index: int = 0,
):
    output = api.tmp / f"clip_{index:02d}.mp4"
    if output_exists:
        output.write_bytes(b"clip-bytes")
    job = api.store.create("clip.mp4", str(api.tmp / "incoming" / "clip.mp4"))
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
    api.store.update(job.id, status=STATUS_SUCCEEDED, stage="done", clips=[clip])
    if decision != "missing":
        token = approvals.mint_token()
        api.store.create_pending_approval(
            job.id,
            index,
            token_hash=approvals.hash_token(token),
            token_expires_at=time.time() + 3600,
            token_issued_at=time.time(),
        )
        if decision != "pending":
            api.store.decide_approval(
                approvals.hash_token(token),
                decision=(
                    approvals.DECISION_APPROVED
                    if decision == "approved"
                    else approvals.DECISION_REJECTED
                ),
            )
    return job, output


@pytest.fixture()
def api(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Api:
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    (incoming / "clip.mp4").write_bytes(b"fake video")
    monkeypatch.setenv(ENV_INCOMING_DIR, str(incoming))
    monkeypatch.setenv(ENV_DATA_DIR, str(tmp_path / "data"))

    store = JobStore(str(tmp_path / "jobs.db"))
    import app.services.video_pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "get_job_store", lambda: store)
    return Api(TestClient(app), store, tmp_path)


# --- enqueue -------------------------------------------------------------------


def test_enqueue_approved_clip_returns_201(api: Api) -> None:
    job, output = _seed_job(api)

    response = api.client.post(
        "/publishing/queue", json={"job_id": job.id, "clip_index": 0}
    )

    assert response.status_code == 201
    body = response.json()
    assert body["created"] is True
    item = body["item"]
    assert item["status"] == "queued"
    assert item["job_id"] == job.id and item["clip_index"] == 0
    assert item["title"] == "Title 0"
    assert item["artifact"] == output.name
    assert item["artifact_present"] is True


def test_blank_enqueue_overrides_keep_generated_metadata(api: Api) -> None:
    job, _ = _seed_job(api)
    stored = api.store.get(job.id)
    assert stored is not None
    clip = dict(stored.clips[0])
    clip.update(
        {
            "title": "Generated title",
            "description": "Generated description.\n\n#tag",
            "hashtags": ["tag"],
        }
    )
    api.store.update(job.id, clips=[clip])

    # This is the automation payload that produced the live failure: every
    # optional field present but empty.
    response = api.client.post(
        "/publishing/queue",
        json={
            "job_id": job.id,
            "clip_index": 0,
            "title": "",
            "description": "",
            "hashtags": [],
        },
    )

    assert response.status_code == 201
    item = response.json()["item"]
    assert item["title"] == "Generated title"
    assert item["description"].startswith("Generated description.")
    assert item["hashtags"] == ["tag"]


def test_enqueue_is_idempotent(api: Api) -> None:
    job, _ = _seed_job(api)

    first = api.client.post("/publishing/queue", json={"job_id": job.id, "clip_index": 0})
    second = api.client.post("/publishing/queue", json={"job_id": job.id, "clip_index": 0})

    assert first.status_code == 201 and first.json()["created"] is True
    assert second.status_code == 200 and second.json()["created"] is False
    assert first.json()["item"]["item_id"] == second.json()["item"]["item_id"]
    assert api.store.count_publish_items() == 1


def test_enqueue_accepts_future_schedule(api: Api) -> None:
    job, _ = _seed_job(api)
    future = time.time() + 3600

    response = api.client.post(
        "/publishing/queue",
        json={"job_id": job.id, "clip_index": 0, "scheduled_for": future},
    )

    assert response.status_code == 201
    assert response.json()["item"]["status"] == "scheduled"
    assert response.json()["item"]["scheduled_for"] == pytest.approx(future)


def test_enqueue_pending_approval_is_conflict(api: Api) -> None:
    job, _ = _seed_job(api, decision="pending")
    response = api.client.post("/publishing/queue", json={"job_id": job.id, "clip_index": 0})
    assert response.status_code == 409


def test_enqueue_rejected_approval_is_conflict(api: Api) -> None:
    job, _ = _seed_job(api, decision="rejected")
    response = api.client.post("/publishing/queue", json={"job_id": job.id, "clip_index": 0})
    assert response.status_code == 409


def test_enqueue_missing_artifact_is_conflict(api: Api) -> None:
    job, _ = _seed_job(api)
    Path(job.clips[0]["output"]).unlink()
    response = api.client.post("/publishing/queue", json={"job_id": job.id, "clip_index": 0})
    assert response.status_code == 409


def test_enqueue_unknown_job_is_404(api: Api) -> None:
    response = api.client.post("/publishing/queue", json={"job_id": "nope", "clip_index": 0})
    assert response.status_code == 404


def test_enqueue_unknown_clip_is_404(api: Api) -> None:
    job, _ = _seed_job(api)
    response = api.client.post("/publishing/queue", json={"job_id": job.id, "clip_index": 9})
    assert response.status_code == 404


def test_enqueue_past_schedule_is_400(api: Api) -> None:
    job, _ = _seed_job(api)
    response = api.client.post(
        "/publishing/queue",
        json={"job_id": job.id, "clip_index": 0, "scheduled_for": time.time() - 10},
    )
    assert response.status_code == 400


def test_enqueue_invalid_body_is_422(api: Api) -> None:
    job, _ = _seed_job(api)
    assert (
        api.client.post("/publishing/queue", json={"clip_index": 0}).status_code == 422
    )
    assert (
        api.client.post(
            "/publishing/queue", json={"job_id": job.id, "clip_index": -1}
        ).status_code
        == 422
    )


# --- listing / viewing ---------------------------------------------------------


def test_list_queue_filters_and_paginates(api: Api) -> None:
    job0, _ = _seed_job(api, index=0)
    job1, _ = _seed_job(api, index=1)
    api.client.post("/publishing/queue", json={"job_id": job0.id, "clip_index": 0})
    api.client.post("/publishing/queue", json={"job_id": job1.id, "clip_index": 1})

    listing = api.client.get("/publishing/queue")
    assert listing.status_code == 200
    payload = listing.json()
    assert payload["total"] == 2 and len(payload["items"]) == 2
    assert payload["limit"] == 50 and payload["offset"] == 0

    filtered = api.client.get("/publishing/queue", params={"job_id": job1.id})
    assert filtered.json()["total"] == 1
    assert filtered.json()["items"][0]["job_id"] == job1.id

    page = api.client.get("/publishing/queue", params={"limit": 1, "offset": 1})
    assert len(page.json()["items"]) == 1 and page.json()["total"] == 2


def test_list_rejects_unknown_status(api: Api) -> None:
    response = api.client.get("/publishing/queue", params={"status": "bogus"})
    assert response.status_code == 422


def test_get_item_and_404(api: Api) -> None:
    job, _ = _seed_job(api)
    created = api.client.post(
        "/publishing/queue", json={"job_id": job.id, "clip_index": 0}
    ).json()
    item_id = created["item"]["item_id"]

    found = api.client.get(f"/publishing/queue/{item_id}")
    assert found.status_code == 200
    assert found.json()["item_id"] == item_id

    assert api.client.get("/publishing/queue/unknown").status_code == 404


# --- state changes -------------------------------------------------------------


def _enqueue(api: Api, job_id: str, clip_index: int = 0) -> dict[str, Any]:
    response = api.client.post(
        "/publishing/queue", json={"job_id": job_id, "clip_index": clip_index}
    )
    assert response.status_code == 201
    return response.json()["item"]


def test_schedule_unschedule_and_invalid(api: Api) -> None:
    job, _ = _seed_job(api)
    item = _enqueue(api, job.id)

    scheduled = api.client.post(
        f"/publishing/queue/{item['item_id']}/schedule",
        json={"scheduled_for": time.time() + 3600},
    )
    assert scheduled.status_code == 200
    assert scheduled.json()["status"] == "scheduled"

    unscheduled = api.client.post(
        f"/publishing/queue/{item['item_id']}/schedule", json={"scheduled_for": None}
    )
    assert unscheduled.status_code == 200
    assert unscheduled.json()["status"] == "queued"

    past = api.client.post(
        f"/publishing/queue/{item['item_id']}/schedule",
        json={"scheduled_for": time.time() - 5},
    )
    assert past.status_code == 400

    # Cancel, then scheduling is an invalid transition.
    api.client.post(f"/publishing/queue/{item['item_id']}/cancel")
    refused = api.client.post(
        f"/publishing/queue/{item['item_id']}/schedule",
        json={"scheduled_for": time.time() + 3600},
    )
    assert refused.status_code == 409


def test_cancel_and_invalid(api: Api) -> None:
    job, _ = _seed_job(api)
    item = _enqueue(api, job.id)

    cancelled = api.client.post(f"/publishing/queue/{item['item_id']}/cancel")
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "cancelled"

    again = api.client.post(f"/publishing/queue/{item['item_id']}/cancel")
    assert again.status_code == 409


def test_retry_and_invalid(api: Api) -> None:
    job, _ = _seed_job(api)
    item = _enqueue(api, job.id)

    # A queued item is not retryable.
    assert (
        api.client.post(f"/publishing/queue/{item['item_id']}/retry").status_code == 409
    )

    # Drive it to 'failed' directly through the store, then retry via the API.
    claimed = api.store.claim_publish_item(item["item_id"], worker="w")
    assert claimed is not None and claimed.claim_token
    api.store.fail_publish_item(
        item["item_id"], error="boom", claim_token=claimed.claim_token
    )
    retried = api.client.post(f"/publishing/queue/{item['item_id']}/retry")
    assert retried.status_code == 200
    assert retried.json()["status"] == "queued"


def test_queue_responses_never_leak_local_paths(api: Api) -> None:
    job, _ = _seed_job(api)
    item = _enqueue(api, job.id)

    for response in (
        api.client.get("/publishing/queue"),
        api.client.get(f"/publishing/queue/{item['item_id']}"),
    ):
        blob = json.dumps(response.json())
        assert str(api.tmp) not in blob
        assert "output_path" not in blob


def test_api_never_exposes_the_claim_token(api: Api) -> None:
    job, _ = _seed_job(api)
    item = _enqueue(api, job.id)
    claimed = api.store.claim_publish_item(item["item_id"], worker="w")
    assert claimed is not None and claimed.claim_token

    response = api.client.get(f"/publishing/queue/{item['item_id']}")
    assert response.status_code == 200
    body = response.json()
    assert "claim_token" not in body
    assert claimed.claim_token not in json.dumps(body)
    # The worker name is fine to surface; the capability token is not.
    assert body["claimed_by"] == "w"


def test_no_publish_endpoint_exists(api: Api) -> None:
    job, _ = _seed_job(api)
    item = _enqueue(api, job.id)

    # There is deliberately no endpoint that uploads/publishes.
    assert (
        api.client.post(f"/publishing/queue/{item['item_id']}/publish").status_code
        == 404
    )
    assert api.client.post(f"/publishing/queue/{item['item_id']}").status_code == 405
