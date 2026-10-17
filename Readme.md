# Shorts Autopilot

Personal-use, zero-budget YouTube Shorts automation system for macOS.

Phase 0 delivers only the project skeleton and health check. No external
APIs are wired up yet, and no credentials are stored in this repository.

## Constraints

- Zero recurring cost. Never silently enable paid services or paid models.
- Never use a personal Gmail address for automation or human approval.
- Never upload a video before explicit human approval.
- Never expose secrets, OAuth tokens, or local video files.

## Requirements

- Python 3.13
- FFmpeg (local rendering, added in a later phase)
- Docker (for n8n Community Edition, added in a later phase)

## Setup

Create and populate the virtual environment:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Activation

```bash
source .venv/bin/activate
```

## Run

```bash
uvicorn app.main:app --reload
```

Then open <http://127.0.0.1:8000/health> and confirm it returns
`{"status":"ok"}`.

## Test

```bash
pytest -q
```

## Configuration

Copy `.env.example` to `.env` and fill in real values locally. `.env` is
git-ignored and must never be committed. Placeholder keys in
`.env.example` are not real credentials.

## Project layout

```
app/            FastAPI application package
tests/          Pytest test suite
requirements.txt  Pinned dependencies
.env.example    Placeholder environment variable names
```
