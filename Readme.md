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
- FFmpeg (installed in Phase 2)
- whisper.cpp (installed in Phase 2)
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
uvicorn app.main:app
```

Then open <http://127.0.0.1:8000/health> and confirm it returns
`{"status":"ok"}`.

> **Do not add `--reload` while testing job status.** Job records are kept in
> memory for now (a later phase may persist them, e.g. in SQLite). uvicorn's
> auto-reload restarts the worker process whenever any watched `.py` file
> changes, which discards every job record while the artifacts already written
> under `data/jobs/` stay on disk. `GET /videos/jobs/{id}` then answers
> `404 Unknown job` for jobs submitted before the restart, exactly as if the
> job had never existed. `--reload` is fine for editing routes when you are
> not mid-way through polling a job.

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

## Local video pipeline (Phase 2)

Phase 2 turns one source video into ready-to-review vertical shorts, all
locally. No YouTube, Gmail, or publishing code exists yet.

Flow: `ffprobe` the file → extract mono 16 kHz audio with `ffmpeg` →
transcribe locally with `whisper.cpp` → ask Gemini for a validated clip plan →
render each clip to a 1080x1920 MP4 with `ffmpeg`.

- Only transcript text and metadata are sent to Gemini. Source footage never
  leaves the machine.
- Every clip plan field is re-validated locally: boundaries against the source
  duration, minimum/maximum clip length, required non-empty text fields, and
  non-overlapping cuts (overlaps allowed only with an explicit justification).
- The transcript is treated as untrusted data; the prompt forbids inventing
  dialogue or claiming visual events were verified.
- The plan is requested as structured JSON (`response_mime_type` plus an
  explicit schema), so the model cannot answer with prose or markdown fences.
  The output budget is sized for a full plan plus the model's thinking budget,
  and a reply cut off at the token cap raises an explicit truncation error
  instead of a vague "not valid JSON" message.
- No automatic model fallback and no paid model can ever be selected here.

### API

- `POST /videos/preview` — body `{"path": "clip.mp4", "strategy": "crop"|"pad",
  "burn_captions": bool}`. `burn_captions` **defaults to `true`**: the pipeline
  transcribes and writes `.srt` sidecars anyway, so rendering without the
  burned-in text produced clips that looked unsubtitled. Send `false` to render
  clean clips and use the sidecars. Returns `202` with a job id immediately; the
  heavy work runs in the background. The path must be a file directly inside the
  configured incoming directory (absolute paths, `..` traversal, symlink
  escapes, unknown extensions, and missing files are rejected with `400`,
  `415`, or `404`).
- `GET /videos/jobs/{job_id}` — inspect status, stage, errors, and artifacts.

### Required manual setup

`ffmpeg` and the `whisper-cli` binary are detected automatically. A whisper
model must be provided by you; nothing is ever downloaded automatically:

1. Install whisper.cpp if it is missing (e.g. `brew install whisper-cpp`).
2. Download a model manually, for example `ggml-base.en.bin` from the
   <https://huggingface.co/ggerganov/whisper.cpp> repository.
3. In `.env`, set `WHISPER_MODEL_PATH` to that file's absolute path (plus the
   optional `WHISPER_CLI_PATH`, `WHISPER_TIMEOUT_SECONDS`, `WHISPER_LANGUAGE`,
   `WHISPER_WORD_TIMESTAMPS`, `INCOMING_VIDEO_DIR`, `DATA_DIR`).

### Caption burn-in

Burn-in uses ffmpeg's `subtitles` filter, which needs a build compiled with
libass. Check a binary with `ffmpeg -filters | grep subtitles`. Homebrew's
plain `ffmpeg` bottle may omit libass even though the library is installed; the
`ffmpeg-full` formula includes it.

- The `.srt` sidecar is always written next to each clip with **clip-relative**
  timestamps, and is kept even when captions are also burned in.
- Captions are burned in **by default** (the API and the pipeline both default
  `burn_captions` to `true`); pass `false` to render clean clips plus sidecars.
  A clip whose range contains no speech simply renders without captions.
- When burn-in is on and the active ffmpeg cannot burn captions, the clip is
  **not** rendered: the job fails with an actionable error instead of producing
  an uncaptioned video silently.
- To enable burn-in without changing your default `ffmpeg`, point `FFMPEG_PATH`
  at a libass-enabled binary, e.g.

  ```bash
  FFMPEG_PATH="$(brew --prefix ffmpeg-full)/bin/ffmpeg" .venv/bin/uvicorn app.main:app
  ```

  The capability check inspects the same binary that renders, so `FFMPEG_PATH`
  is honored. Rendering with `burn_captions: false` always works.

### Caption styling (Phase 3)

Burned-in captions are styled for vertical short-form playback instead of using
libass's defaults:

- **Placement** — bottom-centred but lifted well clear of the Shorts UI overlay
  band (bottom margin ≈ 18% of the frame height) with a ≈ 7% horizontal safe
  margin on each side.
- **Readability** — bold white text with a solid black outline and a soft,
  semi-transparent shadow, so it stays legible over any footage.
- **Wrapping** — cue text is pre-wrapped at word boundaries and long speech is
  split into consecutive cues, so a caption never grows past one or two lines.
  Split cues keep the segment's overall timing, divided in proportion to how
  much text each chunk carries, so captions stay in sync with the speech.
- **Scaling** — every value is expressed as a fraction of the output resolution
  and converted to libass script units (measured: 1 unit = `height / 288`
  vertically, `width / 384` horizontally), so the same styling looks right at
  720x1280, 1080x1920, or anything else. See `caption_style_metrics()`.
- The `.srt` sidecar carries the same line breaks as the burn-in, so it is
  readable on its own.

The knobs live in the `CAPTION_*` constants at the top of
`app/services/renderer.py`.

## Project layout

```
app/            FastAPI application package
  config.py       Local path configuration
  main.py         App + health endpoint
  routers/videos.py   POST /videos/preview, GET /videos/jobs/{id}
  services/       media, paths, transcription, edit_planner, renderer, video_pipeline,
                  gemini_client, gemini_models
scripts/        Manual diagnostics (Gemini)
tests/          Pytest test suite
data/incoming/  Source videos (git-ignored, you provide them)
data/           Job artifacts: extracted audio, transcripts, plans, clips
data/output/    Reserved for finished outputs across phases (Phase 2 clips
                are written to data/jobs/<job_id>/clip_NN.mp4, not here)
data/processing/ Reserved for work-in-progress across phases
requirements.txt  Pinned dependencies
.env.example    Placeholder environment variable names
```
