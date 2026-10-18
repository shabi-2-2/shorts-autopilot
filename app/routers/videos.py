"""FastAPI routes for video preview jobs."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, BackgroundTasks, HTTPException, status
from pydantic import BaseModel, Field

from app.config import resolve_paths
from app.services import video_pipeline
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
    job: JobRecord | None = video_pipeline.get_job_store().get(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown job: {job_id}"
        )
    return JobStatusResponse(**job.to_dict())
