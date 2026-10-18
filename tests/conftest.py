"""Shared pytest fixtures for the Shorts Autopilot suite.

The Phase 4 approval workflow is forced **off** for every test, and every SMTP
credential is cleared from the environment, so the suite can never send an
email or contact an SMTP server regardless of the developer's local ``.env``.
Approval tests opt in explicitly by passing a config/sender of their own.
"""

from __future__ import annotations

import pytest

from app.services import approvals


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
