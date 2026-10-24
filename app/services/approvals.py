"""Phase 4: email-based human approval workflow.

Approval is an *orthogonal*, per-clip dimension of a job. It never changes the
job lifecycle (a job is still ``succeeded`` once its clips render) and it never
uploads anything anywhere. It creates a review link, emails it, and records a
single human decision (approve/reject) so a future publishing phase has an
explicit, auditable go-ahead.

Everything in this module is inert unless ``APPROVAL_ENABLED`` is truthy, so a
system with no approval configuration behaves exactly like Phase 3.

Security properties
-------------------
* Tokens are 256 bits from :mod:`secrets`; only their SHA-256 hash is stored.
  The raw token exists only in the outbound email and the review URL.
* A token is single-use. The decision is an atomic conditional ``UPDATE`` that
  requires ``status='pending' AND token_used_at IS NULL AND token_expires_at > now``,
  so concurrent or repeated requests can never both win.
* Emails carry clip metadata only -- never local file paths, never the video.
* Outbound SMTP uses TLS with full certificate and hostname verification against
  the ``certifi`` CA bundle. Verification is never disabled or bypassed.
* Tokens, passwords and authorization data are never logged.
"""

from __future__ import annotations

import hashlib
import html
import logging
import os
import secrets
import smtplib
import ssl
import time
from dataclasses import dataclass
from email.message import EmailMessage
from email.utils import make_msgid
from pathlib import Path
from typing import Any, Iterable, Protocol
from urllib.parse import quote

import certifi

logger = logging.getLogger(__name__)

# Load a local ``.env`` once, at import time, so this module is self-sufficient:
# an entry point that imports only ``approvals`` must not silently report the
# workflow as disabled merely because nothing imported :mod:`app.config` first.
# ``override=False`` keeps real process variables authoritative. This is
# deliberately *not* re-run inside :func:`load_config`, so the test suite can
# clear these variables per-test without them being reloaded from a developer's
# real ``.env``.
try:
    from app.config import load_dotenv_if_present

    load_dotenv_if_present()
except Exception:  # noqa: BLE001 - keep import robust when dotenv is unavailable
    pass

# --- Environment variable names ------------------------------------------------

ENV_APPROVAL_ENABLED = "APPROVAL_ENABLED"
ENV_TOKEN_TTL = "APPROVAL_TOKEN_TTL_SECONDS"
ENV_PUBLIC_BASE_URL = "PUBLIC_BASE_URL"
ENV_EMAIL_FROM = "EMAIL_FROM"
ENV_EMAIL_TO = "EMAIL_TO"
ENV_SMTP_HOST = "SMTP_HOST"
ENV_SMTP_PORT = "SMTP_PORT"
ENV_SMTP_USERNAME = "SMTP_USERNAME"
ENV_SMTP_PASSWORD = "SMTP_PASSWORD"
ENV_SMTP_SECURITY = "SMTP_SECURITY"
# Reused as the default sender so a single "automation" address is configured
# in one place. This must never be the user's personal mailbox.
ENV_AUTOMATION_GMAIL = "AUTOMATION_GMAIL_ADDRESS"

# --- Defaults ------------------------------------------------------------------

DEFAULT_APPROVAL_ENABLED = False
DEFAULT_TOKEN_TTL_SECONDS = 3 * 24 * 60 * 60  # 72 hours
DEFAULT_SMTP_PORT = 587
DEFAULT_SMTP_SECURITY = "starttls"
DEFAULT_PUBLIC_BASE_URL = "http://127.0.0.1:8000"
SECURITY_CHOICES = ("starttls", "ssl", "none")

# --- Decision states (human intent) --------------------------------------------

DECISION_PENDING = "pending"
DECISION_APPROVED = "approved"
DECISION_REJECTED = "rejected"
FINAL_DECISIONS = (DECISION_APPROVED, DECISION_REJECTED)

# --- Delivery states (email) ---------------------------------------------------

EMAIL_PENDING = "pending"
EMAIL_SENT = "sent"
EMAIL_FAILED = "failed"

# --- Decision outcomes ---------------------------------------------------------

OUTCOME_OK = "ok"
OUTCOME_INVALID = "invalid"
OUTCOME_USED = "used"
OUTCOME_EXPIRED = "expired"
OUTCOME_ALREADY_DECIDED = "already_decided"

# The HTTP status code that best communicates each outcome.
OUTCOME_HTTP_STATUS = {
    OUTCOME_OK: 200,
    OUTCOME_INVALID: 404,
    OUTCOME_USED: 409,
    OUTCOME_ALREADY_DECIDED: 409,
    OUTCOME_EXPIRED: 410,
}

# --- Per-clip notification outcomes --------------------------------------------

NOTIFY_SENT = "sent"
NOTIFY_FAILED = "failed"
NOTIFY_SKIPPED = "skipped"


def _env_str(name: str, default: str = "") -> str:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip()


def _env_bool(name: str, default: bool = False) -> bool:
    raw = _env_str(name)
    if raw == "":
        return default
    return raw.lower() in {"1", "true", "yes", "on"}


class EmailNotConfiguredError(RuntimeError):
    """Raised when an email is requested but the SMTP transport is not set up."""


@dataclass(frozen=True)
class ApprovalConfig:
    """Runtime approval configuration resolved from the environment."""

    enabled: bool = DEFAULT_APPROVAL_ENABLED
    token_ttl_seconds: int = DEFAULT_TOKEN_TTL_SECONDS
    public_base_url: str = DEFAULT_PUBLIC_BASE_URL
    email_from: str = ""
    email_to: str = ""
    smtp_host: str = ""
    smtp_port: int = DEFAULT_SMTP_PORT
    smtp_username: str = ""
    smtp_password: str = ""
    smtp_security: str = DEFAULT_SMTP_SECURITY

    @property
    def transport_configured(self) -> bool:
        """True when enough is configured to attempt a real SMTP delivery."""
        return bool(self.smtp_host and self.email_from and self.email_to)

    def review_url(self, token: str) -> str:
        base = self.public_base_url.rstrip("/")
        return f"{base}/videos/approvals/{quote(token)}"


def load_config() -> ApprovalConfig:
    """Resolve approval configuration from the environment (safe defaults).

    The local ``.env`` is loaded once at import time (see the module-level call
    above), so the values read here are the same regardless of which module was
    imported first.
    """
    enabled = _env_bool(ENV_APPROVAL_ENABLED, DEFAULT_APPROVAL_ENABLED)

    raw_ttl = _env_str(ENV_TOKEN_TTL)
    try:
        ttl = int(raw_ttl) if raw_ttl else DEFAULT_TOKEN_TTL_SECONDS
    except ValueError:
        logger.warning("Invalid %s=%r; using default", ENV_TOKEN_TTL, raw_ttl)
        ttl = DEFAULT_TOKEN_TTL_SECONDS
    if ttl <= 0:
        logger.warning("%s must be positive; using default", ENV_TOKEN_TTL)
        ttl = DEFAULT_TOKEN_TTL_SECONDS

    email_from = _env_str(ENV_EMAIL_FROM) or _env_str(ENV_AUTOMATION_GMAIL)
    email_to = _env_str(ENV_EMAIL_TO)
    smtp_host = _env_str(ENV_SMTP_HOST)

    raw_port = _env_str(ENV_SMTP_PORT)
    try:
        smtp_port = int(raw_port) if raw_port else DEFAULT_SMTP_PORT
    except ValueError:
        logger.warning("Invalid %s=%r; using %d", ENV_SMTP_PORT, raw_port, DEFAULT_SMTP_PORT)
        smtp_port = DEFAULT_SMTP_PORT

    security = (_env_str(ENV_SMTP_SECURITY) or DEFAULT_SMTP_SECURITY).lower()
    if security not in SECURITY_CHOICES:
        logger.warning(
            "Unknown %s=%r; falling back to %s",
            ENV_SMTP_SECURITY,
            security,
            DEFAULT_SMTP_SECURITY,
        )
        security = DEFAULT_SMTP_SECURITY

    smtp_username = _env_str(ENV_SMTP_USERNAME) or email_from

    return ApprovalConfig(
        enabled=enabled,
        token_ttl_seconds=ttl,
        public_base_url=_env_str(ENV_PUBLIC_BASE_URL) or DEFAULT_PUBLIC_BASE_URL,
        email_from=email_from,
        email_to=email_to,
        smtp_host=smtp_host,
        smtp_port=smtp_port,
        smtp_username=smtp_username,
        smtp_password=os.environ.get(ENV_SMTP_PASSWORD, ""),
        smtp_security=security,
    )


# --- Tokens --------------------------------------------------------------------


def mint_token() -> str:
    """Return a fresh, URL-safe, 256-bit approval token."""
    return secrets.token_urlsafe(32)


def hash_token(token: str) -> str:
    """Hash a raw token for storage/lookup. Only the hash is ever persisted."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


# --- Records -------------------------------------------------------------------


@dataclass(frozen=True)
class ClipApproval:
    """One clip's approval record (persisted in SQLite)."""

    job_id: str
    clip_index: int
    status: str = DECISION_PENDING
    email_status: str = EMAIL_PENDING
    email_error: str | None = None
    email_sent_at: float | None = None
    message_id: str | None = None
    token_hash: str = ""
    token_expires_at: float = 0.0
    token_used_at: float | None = None
    token_issued_at: float = 0.0
    decided_at: float | None = None
    decided_by: str | None = None
    created_at: float = 0.0
    updated_at: float = 0.0

    @property
    def is_pending(self) -> bool:
        return self.status == DECISION_PENDING

    def is_expired(self, now: float) -> bool:
        return self.token_expires_at <= now

    def to_dict(self) -> dict[str, Any]:
        """Public view for API responses. Deliberately omits ``token_hash``."""
        return {
            "clip_index": self.clip_index,
            "status": self.status,
            "email_status": self.email_status,
            "email_error": self.email_error,
            "email_sent_at": self.email_sent_at,
            "token_expires_at": self.token_expires_at,
            "decided_at": self.decided_at,
            "decided_by": self.decided_by,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class DecisionResult:
    """Outcome of an approve/reject attempt."""

    outcome: str
    approval: ClipApproval | None = None
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.outcome == OUTCOME_OK


@dataclass(frozen=True)
class ClipNotifyOutcome:
    """What happened to one clip during a notification pass.

    ``reason`` is always sanitized: for a failure it is the delivery error with
    any configured credential redacted, never the password, the raw token, or
    the message body.
    """

    clip_index: int | None
    outcome: str
    reason: str = ""
    email_status: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "clip_index": self.clip_index,
            "outcome": self.outcome,
            "reason": self.reason,
            "email_status": self.email_status,
        }


@dataclass(frozen=True)
class NotifyResult:
    """Summary of an approval-notification pass. Safe to log/return.

    Aggregate counts are kept for backward compatibility; ``outcomes`` carries a
    per-clip breakdown so a delivery failure is never indistinguishable from
    success at the HTTP layer (the endpoint still returns 200 by design).
    """

    enabled: bool
    detail: str = ""
    created: int = 0
    sent: int = 0
    failed: int = 0
    skipped: int = 0
    outcomes: tuple[ClipNotifyOutcome, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "detail": self.detail,
            "created": self.created,
            "sent": self.sent,
            "failed": self.failed,
            "skipped": self.skipped,
            "outcomes": [outcome.to_dict() for outcome in self.outcomes],
        }


# --- Email transport -----------------------------------------------------------


class EmailSender(Protocol):
    """Minimal transport interface so tests can inject a fake."""

    def send(self, message: EmailMessage) -> str:  # pragma: no cover - protocol
        ...


def _verified_ssl_context() -> ssl.SSLContext:
    """Build a TLS context that always trusts a portable CA bundle.

    ``ssl.create_default_context()`` with no CA file relies on the platform
    trust store. On macOS virtualenvs built from python.org or Homebrew, that
    store is frequently empty, so SMTP STARTTLS fails with
    ``[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get
    local issuer certificate``. ``certifi`` ships a maintained bundle, so we
    load it explicitly.

    Verification and hostname checking stay at ``create_default_context``'s
    secure defaults (``CERT_REQUIRED`` + ``check_hostname=True``); the values
    are re-asserted here so an accidental downgrade is caught in review/tests.
    This is deliberately *not* configurable, so no environment variable can turn
    verification off.
    """
    context = ssl.create_default_context(cafile=certifi.where())
    context.verify_mode = ssl.CERT_REQUIRED
    context.check_hostname = True
    return context


@dataclass
class SmtpEmailSender:
    """Deliver via the standard library, with a verified TLS CA bundle.

    The only third-party piece is ``certifi`` for its CA bundle; the transport
    itself remains ``smtplib``. No cost, and no unverified TLS is ever used.
    """

    config: ApprovalConfig

    def send(self, message: EmailMessage) -> str:
        cfg = self.config
        if not cfg.transport_configured:
            raise EmailNotConfiguredError(
                "SMTP transport is not configured (need SMTP_HOST, EMAIL_FROM, EMAIL_TO)"
            )

        if cfg.smtp_security == "ssl":
            context = _verified_ssl_context()
            with smtplib.SMTP_SSL(
                cfg.smtp_host, cfg.smtp_port, timeout=30, context=context
            ) as server:
                if cfg.smtp_username:
                    server.login(cfg.smtp_username, cfg.smtp_password)
                server.send_message(message)
        else:
            with smtplib.SMTP(cfg.smtp_host, cfg.smtp_port, timeout=30) as server:
                server.ehlo()
                if cfg.smtp_security == "starttls":
                    server.starttls(context=_verified_ssl_context())
                    server.ehlo()
                if cfg.smtp_username:
                    server.login(cfg.smtp_username, cfg.smtp_password)
                server.send_message(message)

        return str(message.get("Message-ID") or "")


# --- Formatting helpers --------------------------------------------------------


def _safe_error(exc: BaseException, *, redact: Iterable[str] = ()) -> str:
    """A short, single-line, credential-free description of a failure.

    Any configured secret passed in ``redact`` is masked if it happens to appear
    in the exception text, so a sanitized error can be logged or returned.
    """
    text = str(exc).replace("\r", " ").replace("\n", " ").strip()
    if not text:
        text = exc.__class__.__name__
    for secret in redact:
        if secret:
            text = text.replace(secret, "***")
    return text[:300]


def _fmt_seconds(value: Any) -> str:
    try:
        return f"{float(value):.2f}s"
    except (TypeError, ValueError):
        return "unknown"


def _clip_window(clip: dict[str, Any]) -> tuple[str, str, str]:
    start = _fmt_seconds(clip.get("start"))
    end = _fmt_seconds(clip.get("end"))
    try:
        span = f"{float(clip.get('end')) - float(clip.get('start')):.2f}s"
    except (TypeError, ValueError):
        span = "unknown"
    return start, end, span


def _clip_hashtags(clip: dict[str, Any]) -> str:
    tags = clip.get("hashtags")
    if not isinstance(tags, (list, tuple)):
        return "(none)"
    rendered = [
        str(tag).strip() if str(tag).strip().startswith("#") else f"#{str(tag).strip()}"
        for tag in tags
        if str(tag).strip()
    ]
    return " ".join(rendered) if rendered else "(none)"


def _clip_alternative_titles(clip: dict[str, Any]) -> str:
    metadata = clip.get("metadata")
    titles = metadata.get("alternative_titles") if isinstance(metadata, dict) else None
    if not isinstance(titles, (list, tuple)):
        return "(none)"
    rendered = [str(title).strip() for title in titles if str(title).strip()]
    return " | ".join(rendered) if rendered else "(none)"


# --- Email content -------------------------------------------------------------


def build_review_email(
    *,
    config: ApprovalConfig,
    job: Any,
    clip: dict[str, Any],
    index: int,
    token: str,
) -> EmailMessage:
    """Build the review email. Metadata only: no local paths, no attachments."""
    url = config.review_url(token)
    title = str(clip.get("title") or f"Clip {index}")
    hook = str(clip.get("hook") or "(none)")
    rationale = str(clip.get("rationale") or "(none)")
    caption = str(clip.get("caption") or "(none)")
    description = str(clip.get("description") or caption or "(none)")
    hashtags = _clip_hashtags(clip)
    alternatives = _clip_alternative_titles(clip)
    source = str(getattr(job, "source_name", "") or "(unknown)")
    job_id = str(getattr(job, "id", "") or "")
    start, end, span = _clip_window(clip)

    subject = f"[Shorts Autopilot] Review clip {index}: {title}"

    text = "\n".join(
        [
            "A new clip is ready for review.",
            "",
            f"Source:    {source}",
            f"Job:       {job_id}",
            f"Clip:      {index}",
            f"Window:    {start} - {end} ({span})",
            f"Title:     {title}",
            f"Description: {description}",
            f"Hashtags:  {hashtags}",
            f"Alt titles: {alternatives}",
            f"Hook:      {hook}",
            f"Rationale: {rationale}",
            f"Caption:   {caption}",
            "",
            "Review and decide here:",
            url,
            "",
            "The link is single-use and expires. Approving records your decision "
            "only; nothing is uploaded to YouTube in this phase.",
        ]
    )

    rows = [
        ("Source", source),
        ("Job", job_id),
        ("Clip", str(index)),
        ("Window", f"{start} - {end} ({span})"),
        ("Title", title),
        ("Description", description),
        ("Hashtags", hashtags),
        ("Alternative titles", alternatives),
        ("Hook", hook),
        ("Rationale", rationale),
        ("Caption", caption),
    ]
    rows_html = "".join(
        f"<dt>{html.escape(str(k))}</dt><dd>{html.escape(str(v))}</dd>" for k, v in rows
    )
    html_body = f"""<!doctype html>
<html lang="en"><body>
<h2>{html.escape(subject)}</h2>
<dl>{rows_html}</dl>
<p><a href="{html.escape(url)}">Review this clip</a></p>
<p>The link is single-use and expires. Approving records your decision only;
nothing is uploaded to YouTube in this phase.</p>
</body></html>"""

    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = config.email_from
    message["To"] = config.email_to
    message["Message-ID"] = make_msgid(domain="shorts-autopilot.local")
    message.set_content(text)
    message.add_alternative(html_body, subtype="html")
    return message


# --- Notification --------------------------------------------------------------


def notify_job(
    job: Any,
    *,
    store: Any,
    config: ApprovalConfig | None = None,
    sender: EmailSender | None = None,
    now: float | None = None,
) -> NotifyResult:
    """Create approval rows for a job's reviewable clips and email them.

    Best-effort and idempotent:

    * disabled by default -> a single no-op result;
    * a clip is "reviewable" only once its rendered file exists on disk;
    * clips already decided, or already delivered with a live link, are skipped;
    * a delivery failure is recorded as ``email_status='failed'`` and the
      decision stays ``pending`` -- the clip is never marked as emailed;
    * the whole pass never raises.
    """
    cfg = config or load_config()
    if not cfg.enabled:
        return NotifyResult(
            enabled=False,
            detail=(
                "Approval workflow is disabled. Set APPROVAL_ENABLED=true and "
                "configure SMTP_HOST, EMAIL_FROM, and EMAIL_TO to send review emails."
            ),
        )

    moment = time.time() if now is None else now
    active_sender: EmailSender = sender or SmtpEmailSender(cfg)

    created = sent = failed = skipped = 0
    outcomes: list[ClipNotifyOutcome] = []
    job_id = str(getattr(job, "id", "") or "")
    clips = list(getattr(job, "clips", []) or [])

    for clip in clips:
        index = clip.get("index")
        if index is None:
            skipped += 1
            outcomes.append(
                ClipNotifyOutcome(None, NOTIFY_SKIPPED, "clip has no index")
            )
            continue
        index = int(index)
        output = clip.get("output")
        if not output or not Path(str(output)).is_file():
            # Nothing renderable to review.
            skipped += 1
            outcomes.append(
                ClipNotifyOutcome(
                    index, NOTIFY_SKIPPED, "no rendered clip file to review"
                )
            )
            continue

        try:
            approval = store.get_approval(job_id, index)
            token: str

            if approval is None:
                token = mint_token()
                approval = store.create_pending_approval(
                    job_id,
                    index,
                    token_hash=hash_token(token),
                    token_expires_at=moment + cfg.token_ttl_seconds,
                    token_issued_at=moment,
                    now=moment,
                )
                created += 1
            elif approval.status != DECISION_PENDING:
                # A human already decided; never re-open it.
                skipped += 1
                outcomes.append(
                    ClipNotifyOutcome(
                        index,
                        NOTIFY_SKIPPED,
                        f"already {approval.status}",
                        approval.email_status,
                    )
                )
                continue
            elif approval.email_status == EMAIL_SENT and not approval.is_expired(moment):
                # Already delivered with a live link.
                skipped += 1
                outcomes.append(
                    ClipNotifyOutcome(
                        index, NOTIFY_SKIPPED, "already delivered", approval.email_status
                    )
                )
                continue
            else:
                # Delivery previously failed, or the link expired: rotate to a
                # fresh token so a stale or never-received link cannot be the
                # only path forward. The old link stops working.
                token = mint_token()
                approval = store.rotate_approval_token(
                    job_id,
                    index,
                    token_hash=hash_token(token),
                    token_expires_at=moment + cfg.token_ttl_seconds,
                    token_issued_at=moment,
                    now=moment,
                )

            message = build_review_email(
                config=cfg, job=job, clip=clip, index=index, token=token
            )
            message_id = active_sender.send(message)
        except Exception as exc:  # noqa: BLE001 - never fail the caller
            failed += 1
            # Never let a configured credential leak into the recorded error.
            safe_error = _safe_error(
                exc, redact=(cfg.smtp_password, cfg.smtp_username)
            )
            try:
                store.record_email_result(
                    job_id,
                    index,
                    email_status=EMAIL_FAILED,
                    error=safe_error,
                    message_id=None,
                    sent_at=None,
                    now=moment,
                )
            except Exception:  # noqa: BLE001 - the store itself failed
                pass
            outcomes.append(
                ClipNotifyOutcome(index, NOTIFY_FAILED, safe_error, EMAIL_FAILED)
            )
            logger.warning(
                "Approval email failed for job %s clip %s: %s", job_id, index, safe_error
            )
            continue

        store.record_email_result(
            job_id,
            index,
            email_status=EMAIL_SENT,
            error=None,
            message_id=message_id,
            sent_at=moment,
            now=moment,
        )
        sent += 1
        outcomes.append(
            ClipNotifyOutcome(index, NOTIFY_SENT, "", EMAIL_SENT)
        )

    if failed:
        detail = (
            "Some approval emails could not be delivered; see outcomes for each "
            "clip's sanitized reason."
            if sent
            else "No approval email could be delivered; see outcomes for the "
            "sanitized reason."
        )
    elif sent:
        detail = "Approval email(s) accepted by the SMTP server; see outcomes."
    else:
        detail = "Nothing sent; every clip was skipped. See outcomes for why."

    return NotifyResult(
        enabled=True,
        detail=detail,
        created=created,
        sent=sent,
        failed=failed,
        skipped=skipped,
        outcomes=tuple(outcomes),
    )


# --- HTML pages ----------------------------------------------------------------


_PAGE_STYLE = """
body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
margin:0;padding:24px;background:#0f1115;color:#e8eaed}
main{max-width:640px;margin:0 auto}
h1{font-size:1.4rem}
dl{display:grid;grid-template-columns:max-content 1fr;gap:4px 16px;margin:16px 0}
dt{color:#9aa0a6}
dd{margin:0;word-break:break-word}
form{display:inline-block;margin:12px 8px 0 0}
button{font-size:1rem;padding:10px 18px;border:0;border-radius:6px;cursor:pointer;color:#fff}
.approve{background:#1a7f37}
.reject{background:#b3261e}
.status{padding:12px;border-radius:6px;background:#1f2229}
.note{color:#9aa0a6;font-size:.85rem}
"""


def _page(heading: str, body_html: str) -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<title>{html.escape(heading)}</title>
<style>{_PAGE_STYLE}</style>
</head>
<body><main>
<h1>{html.escape(heading)}</h1>
{body_html}
</main></body>
</html>"""


def _metadata_html(clip: dict[str, Any] | None, job: Any) -> str:
    if not clip:
        return ""
    start, end, span = _clip_window(clip)
    rows = [
        ("Source", str(getattr(job, "source_name", "") or "(unknown)") if job else "?"),
        ("Clip", str(clip.get("index", "?"))),
        ("Window", f"{start} - {end} ({span})"),
        ("Title", str(clip.get("title") or "")),
        (
            "Description",
            str(clip.get("description") or clip.get("caption") or ""),
        ),
        ("Hashtags", _clip_hashtags(clip)),
        ("Alternative titles", _clip_alternative_titles(clip)),
        ("Hook", str(clip.get("hook") or "")),
        ("Rationale", str(clip.get("rationale") or "")),
        ("Caption", str(clip.get("caption") or "")),
    ]
    items = "".join(
        f"<dt>{html.escape(k)}</dt><dd>{html.escape(v)}</dd>" for k, v in rows
    )
    return f"<dl>{items}</dl>"


def render_review_page(
    *,
    config: ApprovalConfig,
    approval: ClipApproval,
    job: Any,
    clip: dict[str, Any] | None,
    token: str,
    now: float | None = None,
) -> str:
    """Render the human-facing review page for a live approval link."""
    moment = time.time() if now is None else now
    heading = f"Review clip {approval.clip_index}"
    meta = _metadata_html(clip, job)

    if approval.status != DECISION_PENDING:
        body = (
            f'<p class="status">This clip was already '
            f"<strong>{html.escape(approval.status)}</strong>.</p>{meta}"
        )
        return _page(heading, body)

    if approval.is_expired(moment):
        body = (
            '<p class="status">This approval link has expired.</p>'
            f"{meta}"
            '<p class="note">Re-run the job or call the notify endpoint to '
            "request a fresh link.</p>"
        )
        return _page(heading, body)

    safe_token = html.escape(quote(token), quote=True)
    body = (
        f"{meta}"
        '<form method="post" '
        f'action="/videos/approvals/{safe_token}/approve">'
        '<button class="approve" type="submit">Approve</button></form>'
        '<form method="post" '
        f'action="/videos/approvals/{safe_token}/reject">'
        '<button class="reject" type="submit">Reject</button></form>'
        '<p class="note">Approving records your decision only. Nothing is '
        "uploaded to YouTube in this phase.</p>"
    )
    return _page(heading, body)


_DECISION_HEADINGS = {
    OUTCOME_OK: "Decision recorded",
    OUTCOME_INVALID: "Invalid approval link",
    OUTCOME_USED: "Link already used",
    OUTCOME_EXPIRED: "Link expired",
    OUTCOME_ALREADY_DECIDED: "Already decided",
}


def render_decision_page(
    *,
    outcome: str,
    approval: ClipApproval | None,
    job: Any,
    clip: dict[str, Any] | None,
    detail: str = "",
) -> str:
    """Render the result page after an approve/reject attempt."""
    heading = _DECISION_HEADINGS.get(outcome, "Approval")
    if outcome == OUTCOME_OK and approval is not None:
        heading = f"Clip {approval.clip_index} {approval.status}"
    meta = _metadata_html(clip, job)
    detail_html = f'<p class="status">{html.escape(detail)}</p>' if detail else ""
    if approval is not None and approval.status != DECISION_PENDING:
        detail_html += (
            f'<p>Current state: <strong>{html.escape(approval.status)}</strong></p>'
        )
    return _page(heading, f"{detail_html}{meta}")
