"""Phase 4: human approval workflow tests.

Covers token lifecycle (valid/invalid/expired/reused), idempotency, conflicting
concurrent decisions, persistence across restart, email-delivery failure
visibility and recovery, the opt-in default, the HTTP surface, and the guarantee
that no approval state is fabricated when email cannot be delivered.

No test ever contacts an SMTP server: the transport is always a fake.
"""

from __future__ import annotations

import re
import smtplib
import ssl
import threading
import time
from email.message import EmailMessage
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import ENV_DATA_DIR
from app.main import app
from app.services import approvals, video_pipeline
from app.services.video_pipeline import JobRecord, JobStore

_URL_RE = re.compile(r"https?://\S+/videos/approvals/([A-Za-z0-9_\-]+)")


# --- helpers -------------------------------------------------------------------


class FakeSender:
    """Records messages; can be told to fail the first N attempts."""

    def __init__(self, fail_times: int = 0) -> None:
        self.fail_times = fail_times
        self.attempts = 0
        self.sent: list[object] = []

    def send(self, message) -> str:
        self.attempts += 1
        if self.attempts <= self.fail_times:
            raise RuntimeError("smtp boom")
        self.sent.append(message)
        return f"<msg-{self.attempts}@test>"


def _config(**overrides) -> approvals.ApprovalConfig:
    base = {
        "enabled": True,
        "token_ttl_seconds": 3600,
        "public_base_url": "http://testserver",
        "email_from": "automation@example.com",
        "email_to": "reviewer@example.com",
        "smtp_host": "smtp.example.com",
        "smtp_port": 587,
        "smtp_username": "automation@example.com",
        "smtp_password": "hunter2",
        "smtp_security": "starttls",
    }
    base.update(overrides)
    return approvals.ApprovalConfig(**base)  # type: ignore[arg-type]


def _clip(tmp_path: Path, index: int, *, exists: bool = True) -> dict:
    out = tmp_path / f"clip_{index:02d}.mp4"
    if exists:
        out.write_bytes(b"clip-bytes")
    return {
        "index": index,
        "start": 0.0,
        "end": 5.0,
        "title": f"Title {index}",
        "hook": f"Hook {index}",
        "rationale": "Because it is good.",
        "caption": "Hello world",
        "output": str(out),
    }


def _job(clips: list[dict]) -> JobRecord:
    return JobRecord(
        id="job-1",
        source_name="clip.mp4",
        source_path="/incoming/clip.mp4",
        status="succeeded",
        stage="done",
        clips=clips,
    )


def _plain_text(message) -> str:
    return message.get_body(preferencelist=("plain",)).get_content()


def _email_token(message) -> str:
    match = _URL_RE.search(_plain_text(message))
    assert match is not None, _plain_text(message)
    return match.group(1)


def _store(tmp_path: Path) -> JobStore:
    """A fresh, file-backed SQLite database for one test.

    A file DB is used here so each test also exercises the real on-disk
    persistence path; in-memory isolation is covered separately in
    ``tests/test_job_store.py``.
    """
    return JobStore(str(tmp_path / "jobs.db"))


def _seed_pending(store: JobStore, job_id: str, index: int, *, ttl: float = 3600.0):
    token = approvals.mint_token()
    store.create_pending_approval(
        job_id,
        index,
        token_hash=approvals.hash_token(token),
        token_expires_at=time.time() + ttl,
        token_issued_at=time.time(),
    )
    return token


# --- notification --------------------------------------------------------------


def test_disabled_by_default_is_a_noop(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job = _job([_clip(tmp_path, 0)])
    sender = FakeSender()

    result = approvals.notify_job(
        job, store=store, config=_config(enabled=False), sender=sender
    )

    assert result.enabled is False
    assert sender.attempts == 0
    assert store.list_approvals("job-1") == []


def test_notify_creates_rows_and_sends_one_email_per_reviewable_clip(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    job = _job([_clip(tmp_path, 0), _clip(tmp_path, 1)])
    sender = FakeSender()

    result = approvals.notify_job(
        job, store=store, config=_config(), sender=sender
    )

    assert (result.enabled, result.created, result.sent, result.failed) == (
        True,
        2,
        2,
        0,
    )
    rows = store.list_approvals("job-1")
    assert [r.clip_index for r in rows] == [0, 1]
    assert all(r.status == approvals.DECISION_PENDING for r in rows)
    assert all(r.email_status == approvals.EMAIL_SENT for r in rows)
    assert len(sender.sent) == 2

    # Only the hash is stored; the raw token is not in the persisted record.
    for row, message in zip(rows, sender.sent):
        token = _email_token(message)
        assert row.token_hash == approvals.hash_token(token)
        assert token != row.token_hash
        assert row.message_id

    # Metadata only: no local path leaks into the email.
    body = _plain_text(sender.sent[0])
    assert str(tmp_path) not in body
    assert "clip_00.mp4" not in body


def test_notify_skips_clips_with_no_rendered_file(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job = _job([_clip(tmp_path, 0, exists=False)])
    sender = FakeSender()

    result = approvals.notify_job(job, store=store, config=_config(), sender=sender)

    assert (result.created, result.sent, result.skipped) == (0, 0, 1)
    assert store.list_approvals("job-1") == []


def test_notify_is_idempotent_once_delivered(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job = _job([_clip(tmp_path, 0)])
    sender = FakeSender()

    approvals.notify_job(job, store=store, config=_config(), sender=sender)
    second = approvals.notify_job(job, store=store, config=_config(), sender=sender)

    assert sender.attempts == 1
    assert (second.created, second.sent) == (0, 0)
    assert second.skipped == 1


def test_email_failure_is_visible_and_not_marked_sent(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job = _job([_clip(tmp_path, 0)])
    sender = FakeSender(fail_times=10)

    result = approvals.notify_job(job, store=store, config=_config(), sender=sender)

    assert (result.sent, result.failed) == (0, 1)
    row = store.get_approval("job-1", 0)
    assert row is not None
    assert row.email_status == approvals.EMAIL_FAILED
    assert row.status == approvals.DECISION_PENDING
    assert row.email_sent_at is None
    assert row.message_id is None
    assert "smtp boom" in (row.email_error or "")


def test_failed_delivery_leaves_the_clip_pending_not_decided(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job = _job([_clip(tmp_path, 0)])
    failing = FakeSender(fail_times=1)

    approvals.notify_job(job, store=store, config=_config(), sender=failing)

    row = store.get_approval("job-1", 0)
    assert row is not None
    assert row.status == approvals.DECISION_PENDING
    assert row.email_status == approvals.EMAIL_FAILED
    # A failed delivery never fabricates a decision.
    assert row.decided_at is None
    assert row.token_used_at is None


def test_resend_after_failure_rotates_token_and_sends(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job = _job([_clip(tmp_path, 0)])
    config = _config()

    failing = FakeSender(fail_times=1)
    approvals.notify_job(job, store=store, config=config, sender=failing)
    assert store.get_approval("job-1", 0).email_status == approvals.EMAIL_FAILED
    old_hash = store.get_approval("job-1", 0).token_hash

    working = FakeSender()
    result = approvals.notify_job(job, store=store, config=config, sender=working)

    assert (result.sent, result.failed) == (1, 0)
    row = store.get_approval("job-1", 0)
    assert row.email_status == approvals.EMAIL_SENT
    assert row.token_hash != old_hash  # the failed link was rotated away
    assert store.find_approval_by_token(old_hash) is None

    # The new, delivered token works.
    token = _email_token(working.sent[0])
    assert store.decide_approval(
        approvals.hash_token(token), decision=approvals.DECISION_APPROVED
    ).ok


# --- SMTP delivery diagnostics -------------------------------------------------


class RaisingSender:
    """A transport that always raises a specific exception (never contacts SMTP)."""

    def __init__(self, exc: BaseException) -> None:
        self.exc = exc
        self.attempts = 0

    def send(self, message) -> str:
        self.attempts += 1
        raise self.exc


def test_notify_exposes_per_clip_sent_outcomes(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job = _job([_clip(tmp_path, 0), _clip(tmp_path, 1)])
    sender = FakeSender()

    result = approvals.notify_job(job, store=store, config=_config(), sender=sender)

    assert [o.clip_index for o in result.outcomes] == [0, 1]
    assert all(o.outcome == approvals.NOTIFY_SENT for o in result.outcomes)
    assert all(o.email_status == approvals.EMAIL_SENT for o in result.outcomes)
    assert all(o.reason == "" for o in result.outcomes)

    payload = result.to_dict()
    assert payload["sent"] == 2 and payload["failed"] == 0
    assert [o["outcome"] for o in payload["outcomes"]] == ["sent", "sent"]


def test_smtp_authentication_failure_is_reported_and_persisted(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job = _job([_clip(tmp_path, 0)])
    exc = smtplib.SMTPAuthenticationError(
        535,
        b"5.7.8 Username and Password not accepted. "
        b"Learn more at https://support.google.com/mail/?p=BadCredentials",
    )

    result = approvals.notify_job(
        job, store=store, config=_config(), sender=RaisingSender(exc)
    )

    assert (result.sent, result.failed) == (0, 1)
    outcome = result.outcomes[0]
    assert outcome.outcome == approvals.NOTIFY_FAILED
    assert "535" in outcome.reason
    assert "hunter2" not in outcome.reason  # the configured password never leaks
    assert result.detail  # a human-readable summary is always present

    row = store.get_approval("job-1", 0)
    assert row.email_status == approvals.EMAIL_FAILED
    assert "535" in (row.email_error or "")
    assert row.message_id is None
    assert row.email_sent_at is None


def test_smtp_connection_failure_is_reported_and_persisted(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job = _job([_clip(tmp_path, 0)])
    exc = smtplib.SMTPConnectError(421, b"4.7.0 Cannot connect, try again later")

    result = approvals.notify_job(
        job, store=store, config=_config(), sender=RaisingSender(exc)
    )

    assert result.failed == 1
    assert result.outcomes[0].outcome == approvals.NOTIFY_FAILED
    assert "421" in result.outcomes[0].reason
    assert store.get_approval("job-1", 0).email_status == approvals.EMAIL_FAILED


def test_successful_send_persists_status_and_message_id(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job = _job([_clip(tmp_path, 0)])
    sender = FakeSender()

    result = approvals.notify_job(job, store=store, config=_config(), sender=sender)

    assert (result.sent, result.failed) == (1, 0)
    row = store.get_approval("job-1", 0)
    assert row.email_status == approvals.EMAIL_SENT
    assert row.email_error is None
    assert row.message_id == "<msg-1@test>"
    assert row.email_sent_at is not None


def test_reported_error_redacts_configured_credentials(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job = _job([_clip(tmp_path, 0)])
    exc = RuntimeError(
        "login failed for automation@example.com using hunter2 at smtp.example.com"
    )

    result = approvals.notify_job(
        job,
        store=store,
        config=_config(
            smtp_username="automation@example.com", smtp_password="hunter2"
        ),
        sender=RaisingSender(exc),
    )

    reason = result.outcomes[0].reason
    assert "hunter2" not in reason
    assert "automation@example.com" not in reason
    assert "***" in reason


def test_unconfigured_transport_is_reported_as_a_failure(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job = _job([_clip(tmp_path, 0)])
    config = _config(email_from="", email_to="", smtp_host="")

    result = approvals.notify_job(
        job, store=store, config=config, sender=approvals.SmtpEmailSender(config)
    )

    assert result.failed == 1
    assert "not configured" in result.outcomes[0].reason
    assert store.get_approval("job-1", 0).email_status == approvals.EMAIL_FAILED


# --- TLS / certificate trust ---------------------------------------------------


class _RecordingSmtp:
    """Stand-in for ``smtplib.SMTP`` / ``SMTP_SSL`` that never touches the network."""

    last: "_RecordingSmtp | None" = None

    def __init__(self, host, port, timeout=None, context=None):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.initial_context = context
        self.starttls_context = None
        self.logged_in = None
        self.sent: list[object] = []
        _RecordingSmtp.last = self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def ehlo(self) -> None:
        pass

    def starttls(self, *, context=None) -> None:
        self.starttls_context = context

    def login(self, username, password) -> None:
        self.logged_in = (username, password)

    def send_message(self, message) -> None:
        self.sent.append(message)


class _TlsFailingSmtp(_RecordingSmtp):
    """Simulates the macOS failure: STARTTLS cannot verify the server cert."""

    def starttls(self, *, context=None) -> None:
        self.starttls_context = context
        raise ssl.SSLCertVerificationError(
            1,
            "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: "
            "unable to get local issuer certificate",
        )


def _message() -> EmailMessage:
    message = EmailMessage()
    message["From"] = "automation@example.com"
    message["To"] = "reviewer@example.com"
    message["Subject"] = "review"
    message["Message-ID"] = "<tls-test@example.com>"
    message.set_content("hello")
    return message


def _assert_verified(context) -> None:
    assert isinstance(context, ssl.SSLContext)
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname is True
    # A real CA bundle was loaded, not an empty/undefined trust store.
    assert context.cert_store_stats()["x509_ca"] > 0


def test_starttls_receives_a_verified_ssl_context(monkeypatch) -> None:
    monkeypatch.setattr(approvals.smtplib, "SMTP", _RecordingSmtp)

    approvals.SmtpEmailSender(_config(smtp_security="starttls")).send(_message())

    server = _RecordingSmtp.last
    assert server is not None
    _assert_verified(server.starttls_context)


def test_smtp_ssl_receives_a_verified_ssl_context(monkeypatch) -> None:
    monkeypatch.setattr(approvals.smtplib, "SMTP_SSL", _RecordingSmtp)

    approvals.SmtpEmailSender(
        _config(smtp_security="ssl", smtp_port=465)
    ).send(_message())

    server = _RecordingSmtp.last
    assert server is not None
    _assert_verified(server.initial_context)


def test_verified_context_is_anchored_on_the_certifi_bundle(monkeypatch) -> None:
    captured: dict[str, object] = {}
    real = ssl.create_default_context

    def spy(*args, **kwargs):
        captured.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(approvals.ssl, "create_default_context", spy)
    monkeypatch.setattr(approvals.smtplib, "SMTP", _RecordingSmtp)

    approvals.SmtpEmailSender(_config()).send(_message())

    # The fix: load certifi's maintained bundle instead of relying on the
    # (absent) macOS/pyenv system trust store.
    assert captured.get("cafile") == approvals.certifi.where()
    assert Path(approvals.certifi.where()).is_file()


def test_starttls_still_authenticates_and_sends(monkeypatch) -> None:
    monkeypatch.setattr(approvals.smtplib, "SMTP", _RecordingSmtp)
    sender = approvals.SmtpEmailSender(
        _config(smtp_username="automation@example.com", smtp_password="app-only-pw")
    )

    message_id = sender.send(_message())

    server = _RecordingSmtp.last
    assert server is not None
    assert server.logged_in == ("automation@example.com", "app-only-pw")
    assert len(server.sent) == 1
    assert message_id == "<tls-test@example.com>"


def test_certificate_error_is_not_bypassed(monkeypatch) -> None:
    monkeypatch.setattr(approvals.smtplib, "SMTP", _TlsFailingSmtp)

    # Verification failure must surface, never be swallowed or downgraded.
    with pytest.raises(ssl.SSLCertVerificationError):
        approvals.SmtpEmailSender(_config()).send(_message())


def test_certificate_error_is_reported_safely(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(approvals.smtplib, "SMTP", _TlsFailingSmtp)
    store = _store(tmp_path)
    job = _job([_clip(tmp_path, 0)])
    config = _config(
        smtp_username="automation@example.com", smtp_password="hunter2"
    )

    result = approvals.notify_job(
        job, store=store, config=config, sender=approvals.SmtpEmailSender(config)
    )

    assert (result.sent, result.failed) == (0, 1)
    reason = result.outcomes[0].reason
    assert "CERTIFICATE_VERIFY_FAILED" in reason
    assert "hunter2" not in reason  # the configured password never leaks
    assert "automation@example.com" not in reason

    row = store.get_approval("job-1", 0)
    assert row.email_status == approvals.EMAIL_FAILED
    assert "CERTIFICATE_VERIFY_FAILED" in (row.email_error or "")
    assert row.message_id is None


# --- decision lifecycle --------------------------------------------------------


def test_approve_records_decision(tmp_path: Path) -> None:
    store = _store(tmp_path)
    token = _seed_pending(store, "job-1", 0)

    result = store.decide_approval(
        approvals.hash_token(token), decision=approvals.DECISION_APPROVED
    )

    assert result.ok
    row = result.approval
    assert row is not None
    assert row.status == approvals.DECISION_APPROVED
    assert row.decided_at is not None
    assert row.decided_by == "email"
    assert row.token_used_at is not None


def test_reject_records_decision(tmp_path: Path) -> None:
    store = _store(tmp_path)
    token = _seed_pending(store, "job-1", 0)

    result = store.decide_approval(
        approvals.hash_token(token), decision=approvals.DECISION_REJECTED
    )

    assert result.ok
    assert result.approval is not None
    assert result.approval.status == approvals.DECISION_REJECTED


def test_invalid_token_is_rejected(tmp_path: Path) -> None:
    store = _store(tmp_path)
    result = store.decide_approval(
        approvals.hash_token("not-a-real-token"),
        decision=approvals.DECISION_APPROVED,
    )
    assert result.outcome == approvals.OUTCOME_INVALID
    assert result.approval is None


def test_token_reuse_is_rejected_and_state_is_unchanged(tmp_path: Path) -> None:
    store = _store(tmp_path)
    token = _seed_pending(store, "job-1", 0)
    h = approvals.hash_token(token)

    first = store.decide_approval(h, decision=approvals.DECISION_APPROVED, now=100.0)
    assert first.ok
    decided_at = first.approval.decided_at

    replay = store.decide_approval(h, decision=approvals.DECISION_APPROVED, now=200.0)

    assert replay.outcome == approvals.OUTCOME_USED
    row = store.get_approval("job-1", 0)
    assert row.status == approvals.DECISION_APPROVED
    assert row.decided_at == decided_at  # untouched by the replay


def test_duplicate_request_does_not_change_state(tmp_path: Path) -> None:
    store = _store(tmp_path)
    token = _seed_pending(store, "job-1", 0)
    h = approvals.hash_token(token)

    store.decide_approval(h, decision=approvals.DECISION_REJECTED, now=100.0)
    before = store.get_approval("job-1", 0)

    again = store.decide_approval(h, decision=approvals.DECISION_REJECTED, now=150.0)

    assert not again.ok
    assert again.outcome in {
        approvals.OUTCOME_USED,
        approvals.OUTCOME_ALREADY_DECIDED,
    }
    after = store.get_approval("job-1", 0)
    assert after.status == before.status
    assert after.decided_at == before.decided_at


def test_expired_token_is_rejected_and_stays_pending(tmp_path: Path) -> None:
    store = _store(tmp_path)
    token = _seed_pending(store, "job-1", 0, ttl=-10.0)

    result = store.decide_approval(
        approvals.hash_token(token), decision=approvals.DECISION_APPROVED
    )

    assert result.outcome == approvals.OUTCOME_EXPIRED
    row = store.get_approval("job-1", 0)
    assert row.status == approvals.DECISION_PENDING  # still reviewable after reissue
    assert row.token_used_at is None


def test_concurrent_conflicting_decisions_have_exactly_one_winner(
    tmp_path: Path,
) -> None:
    store = JobStore(str(tmp_path / "jobs.db"))
    token = _seed_pending(store, "job-c", 0)
    h = approvals.hash_token(token)

    decisions = [approvals.DECISION_APPROVED, approvals.DECISION_REJECTED] * 6
    results: list[approvals.DecisionResult] = []
    barrier = threading.Barrier(len(decisions))

    def worker(decision: str) -> None:
        barrier.wait()
        results.append(store.decide_approval(h, decision=decision))

    threads = [threading.Thread(target=worker, args=(d,)) for d in decisions]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    winners = [r for r in results if r.ok]
    assert len(winners) == 1

    final = store.get_approval("job-c", 0)
    assert final is not None
    assert final.status == winners[0].approval.status
    assert final.status in (approvals.DECISION_APPROVED, approvals.DECISION_REJECTED)
    for loser in (r for r in results if not r.ok):
        assert loser.outcome in {
            approvals.OUTCOME_USED,
            approvals.OUTCOME_ALREADY_DECIDED,
        }


def test_decision_persists_across_restart(tmp_path: Path) -> None:
    db = tmp_path / "jobs.db"
    store = JobStore(str(db))
    token = _seed_pending(store, "job-p", 0)
    h = approvals.hash_token(token)
    assert store.decide_approval(h, decision=approvals.DECISION_APPROVED).ok
    store.close()

    reopened = JobStore(str(db))
    row = reopened.get_approval("job-p", 0)
    assert row is not None
    assert row.status == approvals.DECISION_APPROVED
    assert row.token_used_at is not None
    replay = reopened.decide_approval(h, decision=approvals.DECISION_REJECTED)
    assert replay.outcome == approvals.OUTCOME_USED
    reopened.close()


# --- HTTP surface --------------------------------------------------------------


@pytest.fixture()
def api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(ENV_DATA_DIR, str(tmp_path / "data"))
    monkeypatch.setenv(approvals.ENV_APPROVAL_ENABLED, "true")
    store = JobStore(str(tmp_path / "jobs.db"))
    monkeypatch.setattr(video_pipeline, "get_job_store", lambda: store)
    return TestClient(app), store


def _seed_job(store: JobStore, tmp_path: Path) -> tuple[str, str]:
    source = tmp_path / "incoming" / "clip.mp4"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(b"video")
    job = store.create("clip.mp4", source)
    store.update(
        job.id,
        status="succeeded",
        stage="done",
        clips=[_clip(tmp_path, 0), _clip(tmp_path, 1)],
    )
    token = _seed_pending(store, job.id, 0)
    return job.id, token


def test_review_page_renders_actions(api, tmp_path: Path) -> None:
    client, store = api
    _, token = _seed_job(store, tmp_path)

    response = client.get(f"/videos/approvals/{token}")

    assert response.status_code == 200
    assert "Approve" in response.text
    assert "Reject" in response.text
    assert f"/videos/approvals/{token}/approve" in response.text


def test_review_page_unknown_token_is_404(api) -> None:
    client, _ = api
    response = client.get("/videos/approvals/nope-not-real")
    assert response.status_code == 404


def test_approve_via_api_then_replay_conflicts(api, tmp_path: Path) -> None:
    client, store = api
    job_id, token = _seed_job(store, tmp_path)

    first = client.post(f"/videos/approvals/{token}/approve")
    assert first.status_code == 200
    assert store.get_approval(job_id, 0).status == approvals.DECISION_APPROVED

    replay = client.post(f"/videos/approvals/{token}/approve")
    assert replay.status_code == 409
    # The replay changed nothing.
    assert store.get_approval(job_id, 0).status == approvals.DECISION_APPROVED


def test_reject_via_api(api, tmp_path: Path) -> None:
    client, store = api
    job_id, token = _seed_job(store, tmp_path)

    response = client.post(f"/videos/approvals/{token}/reject")

    assert response.status_code == 200
    assert store.get_approval(job_id, 0).status == approvals.DECISION_REJECTED


def test_expired_token_via_api_is_410(api, tmp_path: Path) -> None:
    client, store = api
    job_id, _ = _seed_job(store, tmp_path)
    expired = approvals.mint_token()
    store.create_pending_approval(
        job_id,
        1,
        token_hash=approvals.hash_token(expired),
        token_expires_at=time.time() - 5,
        token_issued_at=time.time() - 100,
    )

    response = client.post(f"/videos/approvals/{expired}/approve")

    assert response.status_code == 410
    assert store.get_approval(job_id, 1).status == approvals.DECISION_PENDING


def test_json_accept_returns_json_outcome(api, tmp_path: Path) -> None:
    client, store = api
    _, token = _seed_job(store, tmp_path)

    response = client.post(
        f"/videos/approvals/{token}/approve",
        headers={"Accept": "application/json"},
    )

    assert response.status_code == 200
    assert response.json()["outcome"] == approvals.OUTCOME_OK


def test_job_status_exposes_approvals_without_secrets(api, tmp_path: Path) -> None:
    client, store = api
    job_id, _ = _seed_job(store, tmp_path)

    body = client.get(f"/videos/jobs/{job_id}").json()

    assert body["approvals"]
    first = body["approvals"][0]
    assert "token_hash" not in first
    assert "token" not in first
    assert first["status"] == approvals.DECISION_PENDING


def test_notify_endpoint_reports_result(api, tmp_path: Path, monkeypatch) -> None:
    client, store = api
    job_id, _ = _seed_job(store, tmp_path)
    monkeypatch.setattr(
        approvals,
        "notify_job",
        lambda job, **kwargs: approvals.NotifyResult(enabled=True, sent=2),
    )

    response = client.post(f"/videos/jobs/{job_id}/approvals/notify")

    assert response.status_code == 200
    assert response.json() == {
        "enabled": True,
        "detail": "",
        "created": 0,
        "sent": 2,
        "failed": 0,
        "skipped": 0,
        "outcomes": [],
    }


def test_notify_endpoint_unknown_job_is_404(api) -> None:
    client, _ = api
    response = client.post("/videos/jobs/missing/approvals/notify")
    assert response.status_code == 404


def test_notify_endpoint_surfaces_per_clip_failure(
    api, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, store = api
    job_id, _ = _seed_job(store, tmp_path)
    monkeypatch.setenv(approvals.ENV_SMTP_PASSWORD, "app-only-pw")
    exc = smtplib.SMTPAuthenticationError(
        535, b"5.7.8 Username and Password not accepted: app-only-pw"
    )
    monkeypatch.setattr(approvals, "SmtpEmailSender", lambda config: RaisingSender(exc))

    response = client.post(f"/videos/jobs/{job_id}/approvals/notify")

    # Best-effort by design: a mail outage must not fail the caller.
    assert response.status_code == 200
    body = response.json()
    assert body["failed"] == 2  # both seeded clips fail to deliver
    assert body["sent"] == 0
    assert {o["outcome"] for o in body["outcomes"]} == {"failed"}
    assert all("535" in o["reason"] for o in body["outcomes"])
    assert "app-only-pw" not in response.text  # credential is redacted


def test_notify_endpoint_surfaces_sent_outcomes(
    api, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, store = api
    job_id, _ = _seed_job(store, tmp_path)
    monkeypatch.setattr(approvals, "SmtpEmailSender", lambda config: FakeSender())

    response = client.post(f"/videos/jobs/{job_id}/approvals/notify")

    assert response.status_code == 200
    body = response.json()
    assert body["sent"] == 2 and body["failed"] == 0
    assert all(o["outcome"] == "sent" for o in body["outcomes"])
    assert store.get_approval(job_id, 0).email_status == approvals.EMAIL_SENT


def test_notify_endpoint_disabled_reports_detail_and_sends_nothing(
    api, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, store = api
    job_id, _ = _seed_job(store, tmp_path)
    monkeypatch.setenv(approvals.ENV_APPROVAL_ENABLED, "false")

    def _explode(config):  # must never be constructed while disabled
        raise AssertionError("transport constructed while approval is disabled")

    monkeypatch.setattr(approvals, "SmtpEmailSender", _explode)

    response = client.post(f"/videos/jobs/{job_id}/approvals/notify")

    assert response.status_code == 200
    body = response.json()
    assert body["enabled"] is False
    assert body["outcomes"] == []
    assert "disabled" in body["detail"].lower()


# --- pipeline integration ------------------------------------------------------


def test_notify_approvals_helper_swallows_notifier_failure(tmp_path: Path) -> None:
    def boom(job, **kwargs):
        raise RuntimeError("smtp down")

    record = JobRecord(
        id="j", source_name="s", source_path="/x", status="succeeded", stage="done"
    )

    # Must not raise.
    video_pipeline._notify_approvals(JobStore(":memory:"), record, boom)


def test_notify_approvals_helper_skips_unfinished_jobs(tmp_path: Path) -> None:
    called = []
    record = JobRecord(
        id="j", source_name="s", source_path="/x", status="failed", stage="probing"
    )
    video_pipeline._notify_approvals(
        JobStore(":memory:"), record, lambda job, **kwargs: called.append(job.id)
    )
    assert called == []


# --- safety guarantees ---------------------------------------------------------


def test_approval_is_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """With nothing configured, approval must be off."""
    monkeypatch.delenv(approvals.ENV_APPROVAL_ENABLED, raising=False)
    cfg = approvals.load_config()
    assert cfg.enabled is False


def test_get_review_link_never_decides_or_consumes_the_token(api, tmp_path: Path) -> None:
    """Viewing the review page is safe: only an explicit POST may decide."""
    client, store = api
    job_id, token = _seed_job(store, tmp_path)

    for _ in range(3):
        assert client.get(f"/videos/approvals/{token}").status_code == 200

    row = store.get_approval(job_id, 0)
    assert row.status == approvals.DECISION_PENDING
    assert row.token_used_at is None
    assert row.decided_at is None

    # The token is still usable: only the POST consumed it.
    assert client.post(f"/videos/approvals/{token}/approve").status_code == 200
    assert store.get_approval(job_id, 0).status == approvals.DECISION_APPROVED


def test_approval_pages_do_not_leak_secrets_or_local_paths(
    api, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, store = api
    job_id, token = _seed_job(store, tmp_path)
    token_hash = store.get_approval(job_id, 0).token_hash
    monkeypatch.setenv(approvals.ENV_SMTP_PASSWORD, "super-secret-pw")

    for response in (
        client.get(f"/videos/approvals/{token}"),
        client.post(f"/videos/approvals/{token}/approve"),
    ):
        body = response.text
        assert token_hash not in body
        assert "super-secret-pw" not in body
        assert str(tmp_path) not in body


def test_notify_skips_already_decided_clips_without_rotating(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    job = _job([_clip(tmp_path, 0)])
    delivered = FakeSender()
    approvals.notify_job(job, store=store, config=_config(), sender=delivered)
    token = _email_token(delivered.sent[0])
    store.decide_approval(
        approvals.hash_token(token), decision=approvals.DECISION_APPROVED
    )
    before = store.get_approval("job-1", 0)

    retry = FakeSender()
    result = approvals.notify_job(job, store=store, config=_config(), sender=retry)

    assert retry.attempts == 0
    assert result.skipped == 1
    after = store.get_approval("job-1", 0)
    assert after.status == approvals.DECISION_APPROVED
    assert after.token_hash == before.token_hash  # a decided clip is left alone


def test_approval_records_are_separate_from_the_job_lifecycle(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job = store.create("clip.mp4", tmp_path / "clip.mp4")
    store.update(
        job.id, status="succeeded", stage="done", clips=[_clip(tmp_path, 0)]
    )
    before = store.get(job.id)

    sender = FakeSender()
    approvals.notify_job(
        store.get(job.id), store=store, config=_config(), sender=sender
    )
    token = _email_token(sender.sent[0])
    store.decide_approval(
        approvals.hash_token(token), decision=approvals.DECISION_REJECTED
    )

    after = store.get(job.id)
    assert after.status == before.status == "succeeded"
    assert after.stage == before.stage == "done"
    assert after.clips == before.clips


def test_api_surface_matches_the_approved_phases() -> None:
    """The full surface: approval + local queue + explicit YouTube controls.

    Phase 6 adds OAuth and upload operator endpoints, so the Phase 4 ban on
    "upload/oauth/youtube" no longer applies. What must still hold: every
    mutating action is explicit and item-scoped, there is no bulk or automatic
    publish, and no unsupported third-party platform is wired up.
    """
    paths = set(app.openapi()["paths"])
    assert paths == {
        "/health",
        "/videos/preview",
        "/videos/jobs/{job_id}",
        "/videos/jobs/{job_id}/approvals/notify",
        "/videos/approvals/{token}",
        "/videos/approvals/{token}/approve",
        "/videos/approvals/{token}/reject",
        "/publishing/queue",
        "/publishing/queue/{item_id}",
        "/publishing/queue/{item_id}/schedule",
        "/publishing/queue/{item_id}/cancel",
        "/publishing/queue/{item_id}/retry",
        "/youtube/status",
        "/youtube/oauth/start",
        "/youtube/oauth/callback",
        "/youtube/uploads/{item_id}",
    }
    for path in paths:
        lowered = path.lower()
        # No unsupported third-party platform is wired up.
        assert not any(
            banned in lowered
            for banned in ("facebook", "tiktok", "instagram", "twitter", "linkedin")
        )
        # No bulk/automatic publish action.
        assert not lowered.endswith(("/publish", "/claim", "/publish-all"))
    # The upload control is always scoped to a single queue item.
    assert "/youtube/uploads/{item_id}" in paths
