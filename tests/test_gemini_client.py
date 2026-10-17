"""Unit tests for the Gemini service. No network access, no API quota used.

Every test either exercises pure configuration logic or injects a fake client,
so the suite never constructs a real ``genai.Client`` against the network.
"""

from __future__ import annotations

import os
from typing import Any
from unittest import mock

import pytest
from google.genai import errors as genai_errors

from app.services import gemini_client as gc
from app.services.gemini_models import FREE_TIER_MODELS, is_free_tier_eligible


# --- Free-tier allowlist -------------------------------------------------


def test_known_free_models_are_allowed() -> None:
    assert is_free_tier_eligible("gemini-2.0-flash")
    assert is_free_tier_eligible("gemini-2.5-flash")


def test_paid_only_models_are_rejected() -> None:
    # Verified paid-only as of 2026-10-17 pricing page.
    for paid in ("gemini-4-argon", "gemini-3.1-pro-preview", "gemini-omni-1.1-flash"):
        assert not is_free_tier_eligible(paid)


def test_allowlist_is_non_empty_frozenset() -> None:
    assert isinstance(FREE_TIER_MODELS, frozenset)
    assert len(FREE_TIER_MODELS) > 0


# --- Configuration resolution --------------------------------------------


def _with_env(**env: str | None) -> Any:
    """Patch os.environ for the named keys only."""
    clean = {k: v for k, v in env.items()}
    return mock.patch.dict(os.environ, clean, clear=False)


def test_missing_api_key_raises_actionable_error() -> None:
    with mock.patch.dict(os.environ, {}, clear=True):
        with pytest.raises(gc.GeminiConfigurationError) as exc:
            gc.resolve_settings()
    assert "GEMINI_API_KEY" in str(exc.value)
    # The error must never contain a key-like value.
    assert "AIza" not in str(exc.value)


def test_placeholder_api_key_is_rejected() -> None:
    with mock.patch.dict(
        os.environ,
        {"GEMINI_API_KEY": "your-gemini-api-key-here", "GEMINI_MODEL": "gemini-2.0-flash"},
        clear=True,
    ):
        with pytest.raises(gc.GeminiConfigurationError) as exc:
            gc.resolve_settings()
    assert "placeholder" in str(exc.value).lower()
    assert "your-gemini-api-key-here" not in str(exc.value)


def test_default_model_used_when_unset() -> None:
    with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-key-not-real"}, clear=True):
        settings = gc.resolve_settings()
    assert settings.model == gc.DEFAULT_MODEL
    assert gc.DEFAULT_MODEL in FREE_TIER_MODELS


def test_paid_model_rejected_before_any_request() -> None:
    with mock.patch.dict(
        os.environ,
        {"GEMINI_API_KEY": "test-key-not-real", "GEMINI_MODEL": "gemini-3.1-pro-preview"},
        clear=True,
    ):
        with pytest.raises(gc.GeminiModelNotAllowedError) as exc:
            gc.resolve_settings()
    assert "free-tier" in str(exc.value)


def test_settings_repr_redacts_api_key() -> None:
    settings = gc.GeminiSettings(api_key="super-secret-value", model="gemini-2.0-flash")
    rendered = repr(settings)
    assert "super-secret-value" not in rendered
    assert "<redacted>" in rendered


# --- generate_short_text with a fake client ------------------------------


class _FakeResponse:
    def __init__(self, text: str | None) -> None:
        self.text = text


class _FakeModels:
    def __init__(self, behaviour: Any) -> None:
        self._behaviour = behaviour
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> _FakeResponse:
        self.calls.append(kwargs)
        result = self._behaviour(kwargs)
        if isinstance(result, BaseException):
            raise result
        return result


class _FakeClient:
    def __init__(self, behaviour: Any) -> None:
        self.models = _FakeModels(behaviour)


def _settings(model: str = "gemini-2.0-flash") -> gc.GeminiSettings:
    return gc.GeminiSettings(api_key="test-key-not-real", model=model)


def test_generate_returns_text_and_uses_configured_model() -> None:
    client = _FakeClient(lambda _kw: _FakeResponse("hello there"))
    out = gc.generate_short_text("hi", settings=_settings(), client=client)
    assert out == "hello there"
    assert client.models.calls[0]["model"] == "gemini-2.0-flash"


def test_generate_makes_exactly_one_call() -> None:
    client = _FakeClient(lambda _kw: _FakeResponse("ok"))
    gc.generate_short_text("hi", settings=_settings(), client=client)
    assert len(client.models.calls) == 1


def test_generate_rejects_empty_prompt_without_calling_client() -> None:
    client = _FakeClient(lambda _kw: _FakeResponse("nope"))
    with pytest.raises(ValueError):
        gc.generate_short_text("   ", settings=_settings(), client=client)
    assert client.models.calls == []


def _client_error(status: int) -> genai_errors.ClientError:
    return genai_errors.ClientError(
        status,
        {"error": {"code": status, "message": "boom", "status": "X"}},
    )


def test_quota_error_is_not_retried_and_switches_no_model() -> None:
    client = _FakeClient(lambda _kw: _client_error(429))
    with pytest.raises(gc.GeminiQuotaError):
        gc.generate_short_text("hi", settings=_settings(), client=client)
    # Exactly one attempt: no automatic retry.
    assert len(client.models.calls) == 1
    # No fallback model was ever requested.
    assert all(c["model"] == "gemini-2.0-flash" for c in client.models.calls)


def test_auth_error_maps_to_auth_exception() -> None:
    for status in (401, 403):
        client = _FakeClient(lambda _kw, s=status: _client_error(s))
        with pytest.raises(gc.GeminiAuthError):
            gc.generate_short_text("hi", settings=_settings(), client=client)


def test_model_unavailable_maps_to_model_exception() -> None:
    client = _FakeClient(lambda _kw: _client_error(404))
    with pytest.raises(gc.GeminiModelUnavailableError):
        gc.generate_short_text("hi", settings=_settings(), client=client)


def test_server_error_maps_to_request_error() -> None:
    client = _FakeClient(
        lambda _kw: genai_errors.ServerError(500, {"error": {"code": 500}})
    )
    with pytest.raises(gc.GeminiRequestError):
        gc.generate_short_text("hi", settings=_settings(), client=client)


def test_empty_model_text_raises() -> None:
    client = _FakeClient(lambda _kw: _FakeResponse("   "))
    with pytest.raises(gc.GeminiRequestError):
        gc.generate_short_text("hi", settings=_settings(), client=client)


# --- Secret hygiene ------------------------------------------------------


def test_auth_error_message_leaks_no_key() -> None:
    secret = "AIzaSyFAKEKEYVALUE0123456789"
    settings = gc.GeminiSettings(api_key=secret, model="gemini-2.0-flash")
    client = _FakeClient(lambda _kw: _client_error(403))
    with pytest.raises(gc.GeminiAuthError) as exc:
        gc.generate_short_text("hi", settings=settings, client=client)
    assert secret not in str(exc.value)
