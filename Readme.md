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

## Gemini integration (Phase 1)

The Gemini service lives in `app/services/`. It is free-tier only:

- The configured `GEMINI_MODEL` must be on the verified free-tier allowlist in
  `app/services/gemini_models.py`. Paid-only models (Gemini 4 Argon, all Pro
  models, Omni, and image-generation models) are refused before any request.
- There is no automatic fallback to another model and no retry of quota
  failures. Quota errors stop and are reported to you.
- No paid features (grounding, context caching, paid tools) are used.
- Only short text prompts belong here. Do not send personal or sensitive
  footage to Gemini in this phase.
- The API key is read from the environment only and is never logged, printed,
  or included in error messages.

Diagnostic (makes at most one small text-only request):

```bash
.venv/bin/python scripts/test_gemini.py
```

Set `GEMINI_API_KEY` and `GEMINI_MODEL` in `.env` first. Output shows the
selected model and the response text; the key is never displayed.

## Project layout

```
app/            FastAPI application package
tests/          Pytest test suite
requirements.txt  Pinned dependencies
.env.example    Placeholder environment variable names
```
