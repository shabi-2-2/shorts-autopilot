"""FastAPI routes for video preview jobs and the Phase 4 approval workflow."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request, status
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from app.config import resolve_paths
from app.services import approvals, video_pipeline
from app.services.approvals import (
    DECISION_APPROVED,
    DECISION_REJECTED,
    OUTCOME_HTTP_STATUS,
    DecisionResult,
)
from app.services.paths import (
    MediaNotFoundError,
    PathSecurityError,
    UnsupportedMediaError,
    resolve_incoming_video,
)
from app.services.renderer import RenderOptions
from app.services.video_pipeline import JobRecord

router = APIRouter(prefix="/videos", tags=["videos"])


class PreviewRequest(BaseModel):
    """Request body for starting a preview render."""

    path: str = Field(
        ...,
        description=(
            "Path to a video relative to the incoming directory. Absolute "
            "paths and '..' traversal are rejected."
        ),
    )
    strategy: Literal["crop", "pad"] = Field(
        default="crop",
        description=(
            "Fallback framing for clips the planner did not frame itself. "
            "Phase 3.2 lets Gemini choose a per-clip framing (fill_crop, "
            "fit_pad or subject_crop); this request-level strategy is only used "
            "for clips that carry no framing decision."
        ),
    )
    burn_captions: bool = Field(
        default=True,
        description=(
            "Burn the generated captions into each clip. On by default: the "
            "pipeline always transcribes and writes .srt sidecars, so clips "
            "without the burned-in text looked unsubtitled. Send false to "
            "render clean clips and use the sidecars instead."
        ),
    )


class PreviewResponse(BaseModel):
    """Returned immediately; processing continues in the background."""

    job_id: str
    status: str
    stage: str


class JobStatusResponse(BaseModel):
    """Current state of a preview job."""

    job_id: str
    source: str
    status: str
    stage: str
    error: str | None = None
    created_at: float
    updated_at: float
    artifacts_dir: str | None = None
    clips: list[dict] = Field(default_factory=list)
    # Phase 4: per-clip approval state. Empty unless approval is enabled. Never
    # contains a token or token hash.
    approvals: list[dict] = Field(default_factory=list)


@router.post(
    "/preview",
    response_model=PreviewResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def create_preview(
    request: PreviewRequest, background_tasks: BackgroundTasks
) -> PreviewResponse:
    """Queue a local preview job and return its id immediately.

    The request is validated synchronously (path safety, extension, existence);
    the heavy work (transcribe, plan, render) runs in the background so the
    HTTP call does not block.
    """
    paths = resolve_paths()

    try:
        source = resolve_incoming_video(paths.incoming_dir, request.path)
    except PathSecurityError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except UnsupportedMediaError as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=str(exc)
        )
    except MediaNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))

    # Resolve the shared store at request time so that submission and status
    # lookup always operate on the same instance, even if this module or the
    # pipeline module was re-imported since startup.
    store = video_pipeline.get_job_store()
    options = RenderOptions(strategy=request.strategy)
    job = store.create(request.path, source)
    background_tasks.add_task(
        video_pipeline.run_job,
        job.id,
        paths=paths,
        store=store,
        render_options=options,
        burn_captions=request.burn_captions,
    )

    return PreviewResponse(job_id=job.id, status=job.status, stage=job.stage)


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
def get_job(job_id: str) -> JobStatusResponse:
    """Return the current status of a preview job."""
    store = video_pipeline.get_job_store()
    job: JobRecord | None = store.get(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown job: {job_id}"
        )
    data = job.to_dict()
    data["approvals"] = [a.to_dict() for a in store.list_approvals(job_id)]
    return JobStatusResponse(**data)


# --- Phase 4: human approval -------------------------------------------------


def _wants_json(request: Request) -> bool:
    """True when the caller explicitly prefers JSON over the HTML page."""
    accept = request.headers.get("accept", "")
    return "application/json" in accept and "text/html" not in accept


def _find_clip(job: JobRecord | None, index: int) -> dict[str, Any] | None:
    if job is None:
        return None
    for clip in job.clips:
        if clip.get("index") == index:
            return clip
    return None


def _decision_json(result: DecisionResult) -> JSONResponse:
    return JSONResponse(
        {
            "outcome": result.outcome,
            "detail": result.detail,
            "decision": result.approval.status if result.approval else None,
        },
        status_code=OUTCOME_HTTP_STATUS.get(result.outcome, 400),
    )


def _apply_decision(token: str, decision: str, request: Request):
    """Shared approve/reject handler. The decision is applied atomically."""
    store = video_pipeline.get_job_store()
    result = store.decide_approval(approvals.hash_token(token), decision=decision)

    if _wants_json(request):
        return _decision_json(result)

    job = store.get(result.approval.job_id) if result.approval else None
    clip = _find_clip(job, result.approval.clip_index) if result.approval else None
    page = approvals.render_decision_page(
        outcome=result.outcome,
        approval=result.approval,
        job=job,
        clip=clip,
        detail=result.detail,
    )
    return HTMLResponse(
        page, status_code=OUTCOME_HTTP_STATUS.get(result.outcome, 400)
    )


@router.get("/approvals/{token}")
def review_approval(token: str, request: Request):
    """Render the human-facing review page for an approval link.

    Safe and idempotent: viewing never consumes the token. Only the POST
    approve/reject endpoints below apply a decision.
    """
    store = video_pipeline.get_job_store()
    approval = store.find_approval_by_token(approvals.hash_token(token))
    if approval is None:
        if _wants_json(request):
            return JSONResponse(
                {"outcome": "invalid", "detail": "Unknown approval link."},
                status_code=404,
            )
        return HTMLResponse(
            approvals.render_decision_page(
                outcome="invalid",
                approval=None,
                job=None,
                clip=None,
                detail="Unknown or superseded approval link.",
            ),
            status_code=404,
        )

    job = store.get(approval.job_id)
    clip = _find_clip(job, approval.clip_index)

    if _wants_json(request):
        return JSONResponse(
            {
                "outcome": "ok",
                "clip_index": approval.clip_index,
                "status": approval.status,
                "email_status": approval.email_status,
            }
        )

    page = approvals.render_review_page(
        config=approvals.load_config(),
        approval=approval,
        job=job,
        clip=clip,
        token=token,
    )
    return HTMLResponse(page)


@router.post("/approvals/{token}/approve")
def approve_clip(token: str, request: Request):
    """Approve the clip referenced by a valid, single-use token."""
    return _apply_decision(token, DECISION_APPROVED, request)


@router.post("/approvals/{token}/reject")
def reject_clip(token: str, request: Request):
    """Reject the clip referenced by a valid, single-use token."""
    return _apply_decision(token, DECISION_REJECTED, request)


@router.post("/jobs/{job_id}/approvals/notify")
def notify_job_approvals(job_id: str) -> JSONResponse:
    """(Re)send approval emails for a job's still-pending clips.

    This is the recovery path when an initial delivery failed. It is a no-op
    when approval is disabled, and never marks a clip as emailed unless the
    transport actually accepted the message.

    Delivery is best-effort: this endpoint always returns HTTP 200 so a mail
    outage can never fail the caller or disturb the job lifecycle. Success must
    therefore be read from the body, not the status code:

    * ``enabled=false`` -- approval is off; nothing was attempted.
    * ``failed>0`` -- one or more clips could not be delivered.
    * ``outcomes`` -- a per-clip breakdown (``sent``/``skipped``/``failed``)
      where each failure carries a sanitized SMTP reason (credentials redacted).
    """
    store = video_pipeline.get_job_store()
    job = store.get(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown job: {job_id}"
        )
    result = approvals.notify_job(job, store=store)
    return JSONResponse(result.to_dict())
