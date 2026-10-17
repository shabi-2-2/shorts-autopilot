"""Shorts Autopilot — FastAPI application."""

from fastapi import FastAPI

from app.routers import videos

app = FastAPI(
    title="Shorts Autopilot",
    description="Personal-use YouTube Shorts automation backend.",
    version="0.2.0",
)

app.include_router(videos.router)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe. Confirms the API process is up."""
    return {"status": "ok"}
