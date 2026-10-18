from contextlib import asynccontextmanager
import logging
from typing import AsyncGenerator

from fastapi import FastAPI

from app.config import load_dotenv_if_present
from app.routers import queue, videos, youtube
from app.services import publishing, video_pipeline

# Ensure environment variables from .env are loaded on startup.
load_dotenv_if_present()

logger = logging.getLogger("app.main")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan management.

    On startup, inspects the persistent job store for jobs left in queued or
    running states by an aborted previous process and marks them as interrupted.
    """
    store = video_pipeline.get_job_store()
    recovered = store.recover_interrupted_jobs()
    if recovered:
        logger.warning(
            "Marked %d stale job(s) from previous run as interrupted: %s",
            len(recovered),
            [j.id for j in recovered],
        )
    # Phase 5: a publishing worker that died mid-claim leaves an item in
    # 'publishing' with a lease. Expired leases are failed (never auto-resumed),
    # so they need an explicit retry, mirroring job recovery above.
    released = publishing.release_stale_claims(store)
    if released:
        logger.warning(
            "Failed %d publishing-queue item(s) whose lease expired: they need "
            "an explicit retry.",
            released,
        )
    yield


app = FastAPI(
    title="Shorts Autopilot",
    description="Personal-use YouTube Shorts automation backend.",
    version="0.2.0",
    lifespan=lifespan,
)

app.include_router(videos.router)
app.include_router(queue.router)
app.include_router(youtube.router)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe. Confirms the API process is up."""
    return {"status": "ok"}
