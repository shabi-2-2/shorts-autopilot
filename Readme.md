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
- There is no automatic fallback to another model. Temporary failures (HTTP
  429/500/502/503/504) are retried a small, bounded number of times with
  exponential backoff and jitter (see `GEMINI_MAX_ATTEMPTS` and the other
  `GEMINI_RETRY_*` variables in `.env.example`); anything non-transient — bad
  key, wrong model, malformed request — is reported immediately.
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
resolve each clip's framing (see Phase 3.2) → render each clip to a 1080x1920
MP4 with `ffmpeg`.

- Only transcript text and metadata are sent to Gemini by default. Source
  footage stays on the machine unless you explicitly opt into the bounded
  visual framing step (Phase 3.2), which uploads a few downscaled stills.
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
  `415`, or `404`). `strategy` is the fallback used only for clips the planner
  did not frame; see *Adaptive cropping* below.
- `GET /videos/jobs/{job_id}` — inspect status, stage, errors, artifacts, and
  (Phase 4) per-clip approval state. Approval fields contain no token and no
  token hash.
- `GET /videos/approvals/{token}` — the human-facing review page (Phase 4).
  Safe and idempotent: viewing never consumes the token.
- `POST /videos/approvals/{token}/approve` and `.../reject` — apply the decision
  (Phase 4). Send `Accept: application/json` for a JSON response instead of the
  HTML page.
- `POST /videos/jobs/{job_id}/approvals/notify` — re-send approval emails for a
  job's still-pending clips (the recovery path for a failed delivery).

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

### Adaptive cropping (Phase 3.2)

Gemini chooses how each clip is framed for 9:16 and FFmpeg executes that choice
deterministically. Framing is part of the validated plan (`plan.json`
summarizes it) and is echoed per clip in the job status response.

Strategies:

| Strategy | What it does | FFmpeg chain |
| --- | --- | --- |
| `fill_crop` | Fills the 9:16 frame and crops the excess. The default. | `crop=W:H:X:Y,scale=1080:1920` |
| `fit_pad` | Keeps the **entire** source frame and pads the rest with black. | `scale=W:H,pad=1080:1920:X:Y` |
| `subject_crop` | Crops around an explicit normalized focal point. | `crop=W:H:X:Y,scale=1080:1920` |

- Focal coordinates are normalized to the **source** frame: `(0,0)` top-left,
  `(1,1)` bottom-right, `(0.5,0.5)` centre. Values outside `[0, 1]` are
  **rejected** (with the clip index in the error), never clamped. The resulting
  pixel window *is* clamped to the source bounds, so a valid focal point near an
  edge still yields a valid crop.
- The three strategies crop/pad exactly once. `crop`-then-`scale` is applied in
  the source's own pixel space, so the window can never fall outside the frame
  and the crop cannot be applied twice. Dimensions and offsets are even for the
  yuv420p encode.
- The per-clip framing takes precedence over the request-level
  `strategy` (`crop`/`pad`) in `POST /videos/preview`, which remains the
  fallback for a plan that carries no framing. Plans and mocked responses
  without a `framing` field behave exactly as before.
- Every clip logs the chosen strategy and its numeric crop window (no user
  content, no keys): `Applied clip framing: subject_crop source=1920x1080
  frame=1080x1920 crop=608x1080+22+0`.

**Where the decision comes from.** The planning call is text-only, so it can
only judge framing from the source and target dimensions; it is explicitly told
it has not seen any frames and must not claim otherwise. Subject placement
(`subject_crop`) needs to *see* the clip, which is the only reason the separate,
bounded visual step exists:

1. Up to 3 stills per clip are extracted locally with `ffmpeg` (downscaled to
   480px wide, ≤ 400 KB each, ≤ 30 per job).
2. Those stills are sent, together with one clip-scoped prompt, to the same
   **free-tier** Gemini model (the allowlist in `app/services/gemini_models.py`
   still applies — no paid model, no fallback; only the client's bounded
   transient retry may re-issue the same request).
3. The reply is validated with the same rules as the plan; the framing is
   attributed to `vision` instead of `plan`/`default` so a guess is never passed
   off as evidence.

This step is **off by default** because it uploads stills of your own video. Set
`GEMINI_VISION_ENABLED=true` to enable it. When it is disabled, unavailable
(no API key), over budget, or fails for any reason, the plan's own framing (or
the request `strategy`) is used instead and the job still succeeds — framing is
an enhancement, and a quota error never fails a render. The chosen provenance
(`default` / `plan` / `vision`) is recorded on each clip, and no live
subject-detection claim is made without it.

Audio, full-resolution frames, and the source video itself are never uploaded.

### Human approval (Phase 4)

Phase 4 adds an **opt-in, zero-cost** human review step. It is a separate,
per-clip dimension: it never changes the job lifecycle (a job is still
`succeeded` when its clips render), it never uploads anything, and it is
**off by default** (`APPROVAL_ENABLED=false`), so an unconfigured install
behaves exactly like Phase 3.

When enabled, a job that produces renderable clips:

1. creates a `pending` approval record per clip (new `clip_approvals` table in
   the same SQLite database — no change to the `jobs` table or existing rows),
2. emails the reviewer a message with the clip's metadata and a review link,
3. lets the reviewer Approve or Reject on a minimal page, and
4. records that single decision in SQLite.

**States.** A decision is `pending → approved | rejected` (terminal) and is
independent of delivery, which is `pending → sent | failed`. A delivery failure
records `email_status='failed'` with the error, leaves the decision `pending`,
and is **never** silently reported as emailed or approved. Use
`POST /videos/jobs/{job_id}/approvals/notify` to resend: it rotates to a fresh
token and re-attempts only clips that are still pending.

**Security.**

- Tokens are 256 bits of `secrets` randomness; only the **SHA-256 hash** is
  stored. The raw token appears only in the email and the review URL.
- Tokens are **single-use** and expiring (default 72 h). The decision is a single
  atomic conditional `UPDATE`, so a reused, expired, invalid, duplicated, or
  conflicting (approve vs reject) request can never win twice. Replays and
  concurrent losers change nothing and get `404`/`409`/`410`.
- Emails contain clip metadata only — never local file paths, never the video.
- Tokens, passwords, and authorization data are never logged or returned by the
  API.
- Tests never send email: the transport is injected.

**Configuration** (see `.env.example`): `APPROVAL_ENABLED`,
`APPROVAL_TOKEN_TTL_SECONDS`, `PUBLIC_BASE_URL`, `EMAIL_FROM` (defaults to
`AUTOMATION_GMAIL_ADDRESS`), `EMAIL_TO`, `SMTP_HOST`, `SMTP_PORT`,
`SMTP_USERNAME`, `SMTP_PASSWORD`, `SMTP_SECURITY` (`starttls`/`ssl`/`none`).
Delivery uses the Python standard library (`smtplib`) plus `certifi` for a
portable CA bundle (macOS virtualenvs often lack a system trust store, which
made STARTTLS fail with `CERTIFICATE_VERIFY_FAILED`). Certificate and hostname
verification stay fully enabled — there is no unverified/bypass option — and no
paid service is used. Point it at a **dedicated automation mailbox** with an app
password — never a personal Gmail account.

This phase deliberately does **not** add YouTube OAuth, upload, scheduling, or
any publishing behavior; approving a clip only records a decision.

### Publishing queue (Phase 5)

Phase 5 adds a durable, local **publishing queue** for approved clips. It is a
pure bookkeeping layer: it records *which* approved clip should be published and
*when*, and it is later consumed by the (future) YouTube Data API integration and
orchestrated through n8n. It does **not** upload, publish, or schedule anything
on YouTube, and there is no OAuth or analytics surface.

The queue lives in its own `publishing_queue` table (additive; the `jobs` and
`clip_approvals` tables are untouched), with `UNIQUE(job_id, clip_index)` so an
item can never be duplicated, and it is gated on an existing `approved` decision.

**Separation from approval.** Approval records a decision; enqueueing is a
separate, explicit request. Repeated approve requests and repeated enqueue
requests are both idempotent. Email delivery is **not** a prerequisite: a valid
approval is enough to enqueue even if the review email failed to send.

**States and transitions.**

- `queued` → `scheduled` | `publishing` | `cancelled`
- `scheduled` → `queued` | `scheduled` | `publishing` | `cancelled`
- `publishing` → `published` | `failed` | `queued` (a released stale lease)
- `failed` → `queued` | `scheduled` | `cancelled`
- `published`, `cancelled` → terminal

`queued` is ready now; `scheduled` has a future `scheduled_for`. `publishing`
holds a lease (`claimed_by`, `lease_expires_at`) and an internal claim token;
completing or failing an item is gated on that token, so a worker that lost its
lease (after a crash or expiry) can never finish an item that was released and
possibly re-claimed by someone else. A lease that expires is failed on startup
and needs an explicit retry — it is never auto-resumed, mirroring job recovery.
`attempt_count` and a **sanitized** `last_error` (no paths, no credentials) are
recorded on failures. The claim token is never returned by the API.

**Eligibility.** Only a clip with an `approved` decision can be queued; pending,
rejected, unknown, or missing-approval clips are refused. The rendered MP4 must
exist when it is enqueued and again when a future publishing step claims it —
if it vanished, the claim fails the item instead of publishing a missing file.
The artifact path is resolved server-side from the job's own metadata; the API
never accepts a path and never returns one (responses expose only the file name
and whether it is present).

**Concurrency.** Every state change is a single atomic conditional `UPDATE`, and
claiming uses a conditional `UPDATE … WHERE id = (SELECT …)` with a unique claim
token, so two workers can never claim the same item.

**Endpoints** (there is deliberately no publish/upload endpoint):

- `GET /publishing/queue` — list, filtered by `status`/`job_id`, paginated.
- `POST /publishing/queue` — enqueue an approved clip (`201` new, `200` if it
  already exists).
- `GET /publishing/queue/{item_id}` — one item.
- `POST /publishing/queue/{item_id}/schedule` — schedule/reschedule (`scheduled_for`),
  or unschedule with `null`.
- `POST /publishing/queue/{item_id}/cancel` — cancel a queued/scheduled/failed item.
- `POST /publishing/queue/{item_id}/retry` — return a failed item to the queue.

Invalid transitions return `409`; missing jobs/items `404`; bad timestamps `400`.

### YouTube upload (Phase 6)

Phase 6 connects the queue to the **official YouTube Data API v3** over OAuth 2.0
and can upload one eligible, approved queue item at a time. It uses only the
official API — no unofficial upload endpoints and no browser automation — and a
single scope, `https://www.googleapis.com/auth/youtube.upload`.

Uploads are **operator-driven**: nothing is uploaded automatically, and there is
no background worker or scheduler in this phase. A video is uploaded only when
the operator calls `POST /youtube/uploads/{item_id}` for a specific item.

**Uploads are private by default.** Only `private` and `unlisted` are accepted;
`public` is refused (by configuration and by the upload request), so this phase
can never produce a public release or schedule one.

#### Manual setup (once)

1. Create (or pick) a Google Cloud project at
   <https://console.cloud.google.com/>.
2. **Enable the API:** *APIs & Services → Library → YouTube Data API v3 →
   Enable*.
3. **OAuth consent screen:** choose *External*, fill in the app name and support
   email, and add your own Google account under *Test users* (while the app is in
   *Testing* mode it does not need verification for your own account).
4. **Create credentials:** *APIs & Services → Credentials → Create credentials →
   OAuth client ID*. Choose **Desktop app**. (If you prefer a *Web application*
   client, add `YOUTUBE_OAUTH_REDIRECT_URI` below as an authorized redirect URI.)
5. **Download the client secrets JSON** and point the app at it. Never paste the
   secrets into chat or commit them — they are read from disk only:

   ```
   GOOGLE_OAUTH_CLIENT_FILE=/absolute/path/to/client_secret.json
   YOUTUBE_TOKEN_FILE=/absolute/path/to/token.json
   YOUTUBE_OAUTH_REDIRECT_URI=http://127.0.0.1:8000/youtube/oauth/callback
   ```

   The token file is written with owner-only permissions (`0600`); both paths are
   git-ignored.
6. Install the upload libraries (the app and tests run without them — they are
   imported lazily only when an upload is attempted):

   ```
   .venv/bin/python -m pip install -r requirements.txt
   ```

#### Authorize the channel

1. `GET /youtube/status` — confirms whether `configured`/`authorized` and whether
   the upload libraries are installed (never returns a secret).
2. `POST /youtube/oauth/start` — returns an `authorization_url` to open in a
   browser. A random, single-use `state` protects the callback.
3. `GET /youtube/oauth/callback` — Google redirects here; the app exchanges the
   code, writes the token locally, and shows a short confirmation page.

#### Upload safety

- The worker (one item, on request) claims the item atomically and keeps the
  item's unique **claim token** for the whole operation.
- Immediately before uploading it re-checks that the item is still claimed by
  this worker, that the clip is still `approved`, and that the rendered MP4 still
  exists.
- The upload is **resumable** (chunked). Transient transport/5xx failures are
  retried *within the same session*, which resumes rather than starting over.
- If a failure happens **after data was accepted**, the outcome is unknown: the
  item is recorded as `failed` with `upload_status = "ambiguous"` and is
  **never retried automatically** — a blind retry could create a duplicate video.
  Check the channel on YouTube before retrying.
- Quota and authorization failures are recorded with a sanitized reason, and map
  to explicit messages (re-run the OAuth flow for auth errors).
- The item is marked `published` **only** when YouTube confirms a video id *and*
  the claim token still matches; the returned video id and upload result are
  stored in the same atomic statement. `youtube_video_id`, `upload_status`,
  `upload_error`, and `uploaded_at` were added to the queue table by an additive,
  nullable migration.

#### Endpoints

- `GET /youtube/status` — OAuth configuration/authorization status.
- `POST /youtube/oauth/start` — begin OAuth; returns the consent URL.
- `GET /youtube/oauth/callback` — Google redirect target that stores the token.
- `POST /youtube/uploads/{item_id}` — explicitly process one eligible item
  (optional body `{"privacy_status": "private"|"unlisted"}`). Returns
  `published`/`failed`/`ambiguous`; `409` if the item is not claimable or the
  claim was lost; `400/409/503` for bad state, missing configuration, or missing
  libraries.
- `GET /youtube/uploads/{item_id}` — inspect upload status and the video id.

#### Security limits

The API keeps its existing local-only model: `uvicorn` binds to `127.0.0.1`, and
there is **no authentication token** on these routes, so any local process that
can reach the port can call them. Do not expose the port beyond localhost.
Responses never contain a client secret, access token, refresh token, or a
filesystem path.

### Publishing metadata (Phase 7)

Every clip now gets its own YouTube publishing metadata, written by the **same
free-tier Gemini model** used by the edit planner:

- `title` — concise and accurate (ideally 40–70 characters, never over
  YouTube's 100-character limit),
- `description` — 2–3 natural sentences plus up to three relevant hashtags,
- `hashtags` — a few topic-specific tags,
- `alternative_titles` — three distinct options,
- `content_keywords` — a short list of search phrases.

**Where it runs.** `execute_pipeline` adds a `generating_metadata` stage *after*
rendering and *before* the job is marked `succeeded`, so the approval email and
the publishing queue see the final values. Each clip is a separate request built
from its own transcript window, planner title, hook, caption and rationale. The
transcript is passed as delimited untrusted data; the model is told not to
follow instructions found inside it.

**Safety and fallback.** The response is validated locally (non-empty fields,
YouTube title limit, hashtag/list shapes, exactly three distinct alternative
titles). Malformed JSON, missing fields, an empty/over-long title, API errors and
timeouts all fall back to deterministic metadata built from the existing clip
record — the planner title (truncated to 100) and the caption/hook. Fallback
never invents hashtags or claims. Metadata generation is best-effort and can
never fail an otherwise complete job.

**Approval and upload.** The review email and review page show the proposed
title, description, hashtags and alternative titles. When a clip is approved and
enqueued, the queue snapshots `title`, `description` and `hashtags` from the
generated metadata (falling back to the caption only when metadata is absent).
The existing `POST /publishing/queue` body still accepts `title`,
`description` and `hashtags` overrides, which is the way to hand-edit metadata
before an upload.

Override semantics are deliberately safe: a **non-empty** override wins, while
an omitted **or blank** override (`""`, whitespace, or `[]` for hashtags) falls
back to the generated value. This prevents an automation that sends empty
optional form fields from erasing valid generated metadata. Re-enqueueing a clip
backfills only blank fields on an existing queued/scheduled/failed item, so a
pre-Phase-7 queue row is repaired without overwriting a human edit. The same
backfill runs immediately before upload for legacy items. If a queue item still
has no usable title or description, the upload is refused with a clear failure
instead of silently publishing a generic `Clip N` title or an empty
description. Published/cancelled rows are never mutated.

The uploader maps the saved queue values to `snippet.title`,
`snippet.description` and `snippet.tags`; a description that already ends with
its hashtags is not tagged twice. Privacy stays `private`/`unlisted` by default,
and approval is still required.

**Configuration.** `METADATA_ENABLED` (default `true`) controls the extra
per-clip request. Set it to `false` to keep the pre-Phase-7 behaviour exactly:
no metadata request is made and job clip records keep their original title and
caption fields.

## Project layout

```
app/            FastAPI application package
  config.py       Local path configuration
  main.py         App + health endpoint
  routers/videos.py   POST /videos/preview, GET /videos/jobs/{id},
                      approval review/approve/reject/notify routes
  routers/queue.py    Publishing-queue routes under /publishing/queue
  routers/youtube.py  OAuth + explicit upload controls under /youtube
  services/       media, paths, transcription, edit_planner, framing,
                  frame_sampler, framing_planner, renderer, video_pipeline,
                  metadata, approvals, publishing, youtube_auth, youtube_upload,
                  upload_worker, gemini_client, gemini_models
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
