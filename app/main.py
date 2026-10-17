"""Shorts Autopilot — minimal FastAPI application (Phase 0)."""

from fastapi import FastAPI

app = FastAPI(
    title="Shorts Autopilot",
    description="Personal-use YouTube Shorts automation backend.",
    version="0.1.0",
)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe. Confirms the API process is up."""
    return {"status": "ok"}
