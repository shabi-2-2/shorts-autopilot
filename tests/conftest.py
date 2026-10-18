"""Shared pytest fixtures for the Shorts Autopilot suite.

The Phase 4 approval workflow is forced **off** for every test, and every SMTP
credential is cleared from the environment, so the suite can never send an
email or contact an SMTP server regardless of the developer's local ``.env``.
Approval tests opt in explicitly by passing a config/sender of their own.
"""

from __future__ import annotations

import pytest

from app.services import approvals, gemini_client


@pytest.fixture(autouse=True)
def _approvals_disabled_and_smtp_cleared(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(approvals.ENV_APPROVAL_ENABLED, "false")
    for name in (
        approvals.ENV_SMTP_HOST,
        approvals.ENV_SMTP_PORT,
        approvals.ENV_SMTP_USERNAME,
        approvals.ENV_SMTP_PASSWORD,
        approvals.ENV_SMTP_SECURITY,
        approvals.ENV_EMAIL_FROM,
        approvals.ENV_EMAIL_TO,
        approvals.ENV_PUBLIC_BASE_URL,
        approvals.ENV_AUTOMATION_GMAIL,
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _gemini_retry_is_single_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the suite deterministic and fast.

    Gemini retries are bounded and enabled by default for real jobs. Tests that
    do not opt in get a single attempt and a no-op sleep, so they neither wait on
    real backoff nor depend on the default retry budget. Retry behaviour itself
    is covered explicitly in ``tests/test_gemini_client.py``.
    """
    monkeypatch.setenv(gemini_client.ENV_MAX_ATTEMPTS, "1")
    monkeypatch.setattr(gemini_client, "_sleep", lambda _seconds: None)
