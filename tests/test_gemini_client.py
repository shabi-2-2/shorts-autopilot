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
from google.genai import types

from app.services import gemini_client as gc
from app.services.gemini_models import FREE_TIER_MODELS, is_free_tier_eligible


# --- Free-tier allowlist -------------------------------------------------


def test_known_free_models_are_allowed() -> None:
    # Verified against the official models/pricing pages on 2026-10-18.
    assert is_free_tier_eligible("gemini-3.6-flash")
    assert is_free_tier_eligible("gemini-3.5-flash-lite")


def test_shut_down_models_are_rejected() -> None:
    # gemini-2.0-flash was shut down; it must not pass the allowlist gate.
    assert not is_free_tier_eligible("gemini-2.0-flash")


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
        {"GEMINI_API_KEY": "your-gemini-api-key-here", "GEMINI_MODEL": "gemini-3.6-flash"},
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


class _FakeCandidate:
    def __init__(self, finish_reason: Any = None) -> None:
        self.finish_reason = finish_reason


class _FakeResponse:
    def __init__(self, text: str | None, finish_reason: Any = None) -> None:
        self.text = text
        self.candidates = (
            [_FakeCandidate(finish_reason)] if finish_reason is not None else []
        )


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


def test_quota_error_is_retried_then_surfaced_without_switching_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(gc.ENV_MAX_ATTEMPTS, "3")
    client = _FakeClient(lambda _kw: _client_error(429))
    with pytest.raises(gc.GeminiQuotaError):
        gc.generate_short_text("hi", settings=_settings(), client=client)
    # 429 is transient: bounded retries, then the quota error is surfaced.
    assert len(client.models.calls) == 3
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


# --- HTTP 503 / transient server errors ----------------------------------


def _server_error(status: int) -> genai_errors.ServerError:
    return genai_errors.ServerError(
        status,
        {
            "error": {
                "code": status,
                "message": "The model is overloaded. Please try again later.",
                "status": "UNAVAILABLE",
            }
        },
    )


def test_503_is_a_temporary_server_error_not_a_config_problem() -> None:
    client = _FakeClient(lambda _kw: _server_error(503))
    with pytest.raises(gc.GeminiServerError) as exc:
        gc.generate_short_text("hi", settings=_settings(), client=client)

    message = str(exc.value)
    assert "503" in message
    assert "temporary" in message
    assert "not a configuration or model-name problem" in message
    # Conftest forces a single attempt for non-retry tests; same model, no fallback.
    assert len(client.models.calls) == 1
    assert all(c["model"] == "gemini-2.0-flash" for c in client.models.calls)


def test_server_error_is_a_request_error_subclass() -> None:
    assert issubclass(gc.GeminiServerError, gc.GeminiRequestError)


@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_5xx_statuses_are_reported_as_temporary(status: int) -> None:
    client = _FakeClient(lambda _kw, s=status: _server_error(s))
    with pytest.raises(gc.GeminiServerError) as exc:
        gc.generate_short_text("hi", settings=_settings(), client=client)
    assert str(status) in str(exc.value)
    assert len(client.models.calls) == 1


def test_503_is_not_confused_with_model_or_config_errors() -> None:
    """503 must be type-distinguishable from wrong-model and bad-config cases."""
    unavailable = _FakeClient(lambda _kw: _server_error(503))
    with pytest.raises(gc.GeminiServerError) as exc:
        gc.generate_short_text("hi", settings=_settings(), client=unavailable)
    for unrelated in (
        gc.GeminiModelUnavailableError,
        gc.GeminiConfigurationError,
        gc.GeminiAuthError,
        gc.GeminiQuotaError,
    ):
        assert not isinstance(exc.value, unrelated)

    # A wrong model name is HTTP 404, which maps to a different type.
    not_found = _FakeClient(lambda _kw: _client_error(404))
    with pytest.raises(gc.GeminiModelUnavailableError):
        gc.generate_short_text("hi", settings=_settings(), client=not_found)

    # Bad configuration is rejected before any request is made.
    with mock.patch.dict(
        os.environ,
        {
            "GEMINI_API_KEY": "test-key-not-real",
            "GEMINI_MODEL": "gemini-3.1-pro-preview",
        },
        clear=True,
    ):
        with pytest.raises(gc.GeminiModelNotAllowedError):
            gc.generate_short_text("hi", client=_FakeClient(lambda _kw: _FakeResponse("no")))


def test_non_4xx_5xx_api_error_is_translated() -> None:
    client = _FakeClient(lambda _kw: genai_errors.APIError(302, {"error": {"code": 302}}))
    with pytest.raises(gc.GeminiRequestError) as exc:
        gc.generate_short_text("hi", settings=_settings(), client=client)
    assert "302" in str(exc.value)
    assert len(client.models.calls) == 1


def test_transport_sees_one_request_per_application_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The google-genai SDK itself never retries; each attempt is ours.

    With a bounded retry budget of 3, the transport sees exactly 3 HTTP
    requests, all for the same model, and the SDK's own retry policy stays
    ``None`` so our layer is the only source of retries.
    """
    import httpx
    from google import genai
    from google.genai import types

    monkeypatch.setenv(gc.ENV_MAX_ATTEMPTS, "3")

    hits: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hits.append(1)
        return httpx.Response(
            503,
            json={
                "error": {
                    "code": 503,
                    "message": "overloaded",
                    "status": "UNAVAILABLE",
                }
            },
        )

    client = genai.Client(
        api_key="dummy-not-real",
        http_options=types.HttpOptions(
            httpx_client=httpx.Client(transport=httpx.MockTransport(handler))
        ),
    )

    with pytest.raises(gc.GeminiServerError) as exc:
        gc.generate_short_text(
            "hi", settings=_settings(model="gemini-3.5-flash"), client=client
        )

    assert len(hits) == 3  # one HTTP request per application attempt, no more
    assert "gemini-3.5-flash" in str(exc.value)  # same model, no fallback
    assert client._api_client._http_options.retry_options is None


def test_empty_model_text_raises() -> None:
    client = _FakeClient(lambda _kw: _FakeResponse("   "))
    with pytest.raises(gc.GeminiRequestError):
        gc.generate_short_text("hi", settings=_settings(), client=client)


def test_empty_model_text_reports_finish_reason() -> None:
    client = _FakeClient(
        lambda _kw: _FakeResponse("", finish_reason=types.FinishReason.SAFETY)
    )
    with pytest.raises(gc.GeminiRequestError) as exc:
        gc.generate_short_text("hi", settings=_settings(), client=client)
    assert "SAFETY" in str(exc.value)
    # Still exactly one attempt, still no fallback model.
    assert len(client.models.calls) == 1
    assert all(c["model"] == "gemini-2.0-flash" for c in client.models.calls)


# --- Structured output and truncation ------------------------------------


def test_generate_requests_structured_json_when_asked() -> None:
    schema = {
        "type": "object",
        "properties": {"clips": {"type": "array"}},
        "required": ["clips"],
    }
    client = _FakeClient(lambda _kw: _FakeResponse('{"clips": []}'))
    out = gc.generate_short_text(
        "hi",
        settings=_settings(),
        client=client,
        response_mime_type="application/json",
        response_schema=schema,
    )
    assert out == '{"clips": []}'
    config = client.models.calls[0]["config"]
    assert config.response_mime_type == "application/json"
    assert config.response_schema == schema


def test_generate_defaults_to_no_structured_output() -> None:
    client = _FakeClient(lambda _kw: _FakeResponse("plain text"))
    gc.generate_short_text("hi", settings=_settings(), client=client)
    config = client.models.calls[0]["config"]
    assert config.response_mime_type is None
    assert config.response_schema is None


def test_truncated_response_raises_specific_error() -> None:
    partial = '{"clips": [{"start": 10.0, "end": 30.0, "hook": "Wait'
    client = _FakeClient(
        lambda _kw: _FakeResponse(partial, finish_reason=types.FinishReason.MAX_TOKENS)
    )
    with pytest.raises(gc.GeminiResponseTruncatedError) as exc:
        gc.generate_short_text("hi", settings=_settings(), client=client)

    message = str(exc.value)
    assert "output-token" in message
    assert "max_output_tokens" in message
    # A truncated reply is never retried and never triggers a model fallback.
    assert len(client.models.calls) == 1
    assert all(c["model"] == "gemini-2.0-flash" for c in client.models.calls)


def test_truncated_error_is_a_request_error() -> None:
    assert issubclass(gc.GeminiResponseTruncatedError, gc.GeminiRequestError)


# --- generate_with_images (bounded vision requests) ----------------------


JPEG = b"\xff\xd8" + b"\x00" * 16 + b"\xff\xd9"


def test_generate_with_images_sends_prompt_and_inline_stills() -> None:
    client = _FakeClient(lambda _kw: _FakeResponse('{"strategy": "fill_crop"}'))
    out = gc.generate_with_images(
        "choose a framing",
        [gc.InlineImage(data=JPEG), gc.InlineImage(data=JPEG)],
        settings=_settings(),
        client=client,
        response_mime_type="application/json",
    )

    assert out == '{"strategy": "fill_crop"}'
    assert len(client.models.calls) == 1
    call = client.models.calls[0]
    assert call["model"] == "gemini-2.0-flash"
    contents = call["contents"]
    assert contents[0] == "choose a framing"
    assert len(contents) == 3
    assert all(part.inline_data.mime_type == "image/jpeg" for part in contents[1:])
    assert all(part.inline_data.data == JPEG for part in contents[1:])


def test_generate_with_images_accepts_raw_bytes() -> None:
    client = _FakeClient(lambda _kw: _FakeResponse("ok"))
    gc.generate_with_images("p", [JPEG], settings=_settings(), client=client)
    assert client.models.calls[0]["contents"][1].inline_data.data == JPEG


def test_generate_with_images_rejects_empty_prompt_without_calling() -> None:
    client = _FakeClient(lambda _kw: _FakeResponse("ok"))
    with pytest.raises(ValueError):
        gc.generate_with_images("  ", [JPEG], settings=_settings(), client=client)
    assert client.models.calls == []


@pytest.mark.parametrize(
    "images",
    [
        [],
        [b""],
        [JPEG] * (gc.MAX_VISION_IMAGES + 1),
        [b"x" * (gc.MAX_VISION_IMAGE_BYTES + 1)],
        [b"x" * 700_000] * 4,  # each under the per-image cap, over the total cap
    ],
)
def test_generate_with_images_enforces_the_payload_bounds(images: list[bytes]) -> None:
    client = _FakeClient(lambda _kw: _FakeResponse("ok"))
    with pytest.raises(ValueError):
        gc.generate_with_images("p", images, settings=_settings(), client=client)
    # An oversized payload is rejected locally: nothing is uploaded.
    assert client.models.calls == []


def test_generate_with_images_keeps_the_free_tier_allowlist() -> None:
    with mock.patch.dict(
        os.environ,
        {
            "GEMINI_API_KEY": "test-key-not-real",
            "GEMINI_MODEL": "gemini-3.1-pro-preview",
        },
        clear=True,
    ):
        client = _FakeClient(lambda _kw: _FakeResponse("no"))
        with pytest.raises(gc.GeminiModelNotAllowedError):
            gc.generate_with_images("p", [JPEG], client=client)
        assert client.models.calls == []


def test_generate_with_images_retries_temporary_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(gc.ENV_MAX_ATTEMPTS, "3")
    calls = {"n": 0}

    def behaviour(_kw):
        calls["n"] += 1
        if calls["n"] == 1:
            return _server_error(503)
        return _FakeResponse("ok")

    client = _FakeClient(behaviour)
    out = gc.generate_with_images("p", [JPEG], settings=_settings(), client=client)
    assert out == "ok"
    assert len(client.models.calls) == 2


# --- Bounded retry policy ------------------------------------------------


def test_503_retries_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(gc.ENV_MAX_ATTEMPTS, "4")
    state = {"n": 0}

    def behaviour(_kw):
        state["n"] += 1
        if state["n"] <= 2:  # two transient failures, then recovery
            return _server_error(503)
        return _FakeResponse("recovered")

    client = _FakeClient(behaviour)
    out = gc.generate_short_text("hi", settings=_settings(), client=client)

    assert out == "recovered"
    assert len(client.models.calls) == 3
    # Still the same model on every attempt: no fallback.
    assert all(c["model"] == "gemini-2.0-flash" for c in client.models.calls)


def test_503_exhausts_bounded_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(gc.ENV_MAX_ATTEMPTS, "3")
    client = _FakeClient(lambda _kw: _server_error(503))

    with pytest.raises(gc.GeminiServerError) as exc:
        gc.generate_short_text("hi", settings=_settings(), client=client)

    assert "503" in str(exc.value)
    assert "3 attempt(s)" in str(exc.value)
    assert len(client.models.calls) == 3
    assert all(c["model"] == "gemini-2.0-flash" for c in client.models.calls)


def test_single_attempt_when_retries_are_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One attempt when retries are disabled (attempts == 1)."""
    monkeypatch.setenv(gc.ENV_MAX_ATTEMPTS, "1")
    client = _FakeClient(lambda _kw: _server_error(503))
    with pytest.raises(gc.GeminiServerError):
        gc.generate_short_text("hi", settings=_settings(), client=client)
    assert len(client.models.calls) == 1


def test_retry_backoff_is_exponential_with_jitter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(gc.ENV_MAX_ATTEMPTS, "4")
    monkeypatch.setenv(gc.ENV_RETRY_BASE_SECONDS, "1.0")
    monkeypatch.setenv(gc.ENV_RETRY_MAX_SECONDS, "8.0")
    monkeypatch.setenv(gc.ENV_RETRY_TOTAL_SECONDS, "60.0")
    delays: list[float] = []
    monkeypatch.setattr(gc, "_sleep", lambda seconds: delays.append(seconds))
    # Full jitter: uniform(0, ceiling) -> ceiling, so the schedule is visible.
    monkeypatch.setattr(gc.random, "uniform", lambda _lo, hi: hi)

    client = _FakeClient(lambda _kw: _server_error(503))
    with pytest.raises(gc.GeminiServerError):
        gc.generate_short_text("hi", settings=_settings(), client=client)

    assert delays == [1.0, 2.0, 4.0]  # base * 2**(n-1), capped and jittered
    assert len(client.models.calls) == 4


def test_retry_respects_the_total_time_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(gc.ENV_MAX_ATTEMPTS, "10")
    monkeypatch.setenv(gc.ENV_RETRY_BASE_SECONDS, "5.0")
    monkeypatch.setenv(gc.ENV_RETRY_MAX_SECONDS, "100.0")
    monkeypatch.setenv(gc.ENV_RETRY_TOTAL_SECONDS, "6.0")
    delays: list[float] = []
    monkeypatch.setattr(gc, "_sleep", lambda seconds: delays.append(seconds))
    monkeypatch.setattr(gc.random, "uniform", lambda _lo, hi: hi)

    client = _FakeClient(lambda _kw: _server_error(503))
    with pytest.raises(gc.GeminiServerError):
        gc.generate_short_text("hi", settings=_settings(), client=client)

    # 5s slept, the next 10s delay would breach the 6s budget: stop at 2 tries.
    assert delays == [5.0]
    assert len(client.models.calls) == 2


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (400, gc.GeminiRequestError),
        (401, gc.GeminiAuthError),
        (403, gc.GeminiAuthError),
        (404, gc.GeminiModelUnavailableError),
    ],
)
def test_non_retryable_statuses_make_a_single_attempt(
    monkeypatch: pytest.MonkeyPatch, status: int, expected: type[Exception]
) -> None:
    monkeypatch.setenv(gc.ENV_MAX_ATTEMPTS, "5")
    client = _FakeClient(lambda _kw, s=status: _client_error(s))

    with pytest.raises(expected):
        gc.generate_short_text("hi", settings=_settings(), client=client)

    assert len(client.models.calls) == 1  # never retried


def test_non_4xx_5xx_api_error_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(gc.ENV_MAX_ATTEMPTS, "5")
    client = _FakeClient(lambda _kw: genai_errors.APIError(302, {"error": {"code": 302}}))
    with pytest.raises(gc.GeminiRequestError):
        gc.generate_short_text("hi", settings=_settings(), client=client)
    assert len(client.models.calls) == 1


def test_retry_policy_defaults_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        gc.ENV_MAX_ATTEMPTS,
        gc.ENV_RETRY_BASE_SECONDS,
        gc.ENV_RETRY_MAX_SECONDS,
        gc.ENV_RETRY_TOTAL_SECONDS,
    ):
        monkeypatch.delenv(name, raising=False)

    policy = gc.load_retry_policy()

    assert policy == gc.RetryPolicy()


def test_retry_policy_clamps_invalid_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(gc.ENV_MAX_ATTEMPTS, "0")  # below minimum
    monkeypatch.setenv(gc.ENV_RETRY_BASE_SECONDS, "not-a-number")
    monkeypatch.setenv(gc.ENV_RETRY_MAX_SECONDS, "-3")
    monkeypatch.setenv(gc.ENV_RETRY_TOTAL_SECONDS, "")

    policy = gc.load_retry_policy()

    assert policy == gc.RetryPolicy()


# --- Secret hygiene ------------------------------------------------------


def test_auth_error_message_leaks_no_key() -> None:
    secret = "AIzaSyFAKEKEYVALUE0123456789"
    settings = gc.GeminiSettings(api_key=secret, model="gemini-2.0-flash")
    client = _FakeClient(lambda _kw: _client_error(403))
    with pytest.raises(gc.GeminiAuthError) as exc:
        gc.generate_short_text("hi", settings=settings, client=client)
    assert secret not in str(exc.value)
