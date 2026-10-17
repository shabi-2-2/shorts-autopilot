"""Secure Gemini API integration for Shorts Autopilot.

Design rules enforced here:

* The API key is read only from the environment (optionally via a local
  ``.env`` file). It is never logged, never included in exception messages,
  and never returned to callers.
* The configured model must be on the verified free-tier allowlist before any
  request is made. Paid-only models are rejected before hitting the network.
* There is deliberately NO automatic fallback to another model and NO retry of
  quota failures. A quota error is surfaced to the caller so a human decides.
* No paid features (grounding, context caching, image/video tools) are used.
* Only short, text-only prompts belong here. Do not send personal or sensitive
  footage through this module.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.services.gemini_models import is_free_tier_eligible

# Environment variable names (values are never printed).
ENV_API_KEY = "GEMINI_API_KEY"
ENV_MODEL = "GEMINI_MODEL"

# Fallback model name if GEMINI_MODEL is unset. This must be a free-tier model.
DEFAULT_MODEL = "gemini-2.0-flash"

# Keep responses short and cheap. Thinking is disabled so we never burn
# free-tier tokens on hidden reasoning.
MAX_OUTPUT_TOKENS = 512
TEMPERATURE = 0.7


class GeminiConfigurationError(RuntimeError):
    """Raised when required configuration is missing or invalid.

    The message is always safe to display: it names variables, never values.
    """


class GeminiModelNotAllowedError(GeminiConfigurationError):
    """Raised when the configured model is not free-tier eligible."""


class GeminiAuthError(RuntimeError):
    """Raised when the API rejects our credentials (HTTP 401/403)."""


class GeminiQuotaError(RuntimeError):
    """Raised when the free-tier quota is exhausted (HTTP 429).

    Never retried automatically and never worked around by switching models.
    """


class GeminiModelUnavailableError(RuntimeError):
    """Raised when the model does not exist or is not usable (HTTP 404)."""


class GeminiRequestError(RuntimeError):
    """Catch-all for non-2xx errors that do not fit the categories above."""


@dataclass(frozen=True)
class GeminiSettings:
    """Resolved Gemini configuration.

    ``api_key`` is held so the client can be constructed, but it is never
    rendered by ``__repr__`` and must not be logged or serialized.
    """

    api_key: str
    model: str

    def __repr__(self) -> str:  # pragma: no cover - trivial, keeps key hidden
        return f"GeminiSettings(model={self.model!r}, api_key=<redacted>)"


def load_dotenv_if_present() -> None:
    """Load a local ``.env`` file if one exists, without overriding real env.

    Uses ``python-dotenv``'s default behaviour (``override=False``), so
    variables already present in the process environment win.
    """
    from dotenv import load_dotenv

    load_dotenv(override=False)


def resolve_settings(require_api_key: bool = True) -> GeminiSettings:
    """Build settings from environment variables.

    Raises:
        GeminiConfigurationError: if the API key is missing/placeholder, or the
            model name is empty.
        GeminiModelNotAllowedError: if the model is not free-tier eligible.
    """
    raw_key = os.environ.get(ENV_API_KEY, "").strip()
    model = os.environ.get(ENV_MODEL, "").strip() or DEFAULT_MODEL

    if require_api_key and not raw_key:
        raise GeminiConfigurationError(
            f"{ENV_API_KEY} is not set. Add it to your local .env file "
            f"(see .env.example). Never commit the real key."
        )

    if require_api_key and _looks_like_placeholder(raw_key):
        raise GeminiConfigurationError(
            f"{ENV_API_KEY} is still a placeholder value from .env.example. "
            f"Set a real Google AI Studio API key in your local .env file."
        )

    if not is_free_tier_eligible(model):
        raise GeminiModelNotAllowedError(
            f"Model {model!r} is not on the verified free-tier allowlist. "
            f"Set {ENV_MODEL} to a free-tier model. See "
            f"app/services/gemini_models.py. Refusing to use a "
            f"potentially paid model."
        )

    return GeminiSettings(api_key=raw_key, model=model)


def _looks_like_placeholder(value: str) -> bool:
    lowered = value.lower()
    return "your-" in lowered or "placeholder" in lowered or lowered in {"", "changeme"}


def build_client(settings: GeminiSettings | None = None) -> genai.Client:
    """Construct a ``google-genai`` client from resolved settings.

    The client is always built with the API key injected directly, so the SDK
    never needs to read credentials from ambient state.
    """
    resolved = settings or resolve_settings()
    return genai.Client(api_key=resolved.api_key)


def generate_short_text(
    prompt: str,
    *,
    settings: GeminiSettings | None = None,
    client: genai.Client | None = None,
    max_output_tokens: int = MAX_OUTPUT_TOKENS,
) -> str:
    """Send one short, text-only prompt and return the response text.

    Only free-tier models are permitted. Errors are translated into explicit,
    actionable exceptions; nothing is retried and no model fallback occurs.

    Raises:
        GeminiConfigurationError / GeminiModelNotAllowedError: bad config.
        GeminiAuthError: credentials rejected.
        GeminiQuotaError: free-tier quota exhausted (NOT retried).
        GeminiModelUnavailableError: model missing or unusable.
        GeminiRequestError: any other API failure.
    """
    if not prompt or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")

    resolved = settings or resolve_settings()
    active_client = client or build_client(resolved)

    config = types.GenerateContentConfig(
        max_output_tokens=max_output_tokens,
        temperature=TEMPERATURE,
    )

    try:
        response = active_client.models.generate_content(
            model=resolved.model,
            contents=prompt,
            config=config,
        )
    except genai_errors.ClientError as exc:
        raise _translate_client_error(exc, resolved.model) from None
    except genai_errors.ServerError as exc:
        raise GeminiRequestError(
            f"Gemini returned a server error for model {resolved.model!r}. "
            f"This is temporary; retry manually later. (status={_status_of(exc)})"
        ) from None

    return _extract_text(response)


def _translate_client_error(
    exc: genai_errors.ClientError, model: str
) -> RuntimeError:
    """Map a 4xx client error onto a specific, actionable exception.

    The original exception is not chained (``from None``) so tracebacks never
    risk echoing request headers.
    """
    status = _status_of(exc)
    if status in (401, 403):
        return GeminiAuthError(
            "Gemini rejected the API key (HTTP "
            f"{status}). Verify GEMINI_API_KEY is a valid Google AI Studio key "
            "and that the Generative Language API is enabled for its project."
        )
    if status == 429:
        return GeminiQuotaError(
            "Gemini free-tier quota exhausted (HTTP 429). Not retrying and not "
            "switching models. Check usage in Google AI Studio, then wait for "
            "the quota window to reset."
        )
    if status == 404:
        return GeminiModelUnavailableError(
            f"Model {model!r} was not found or is not available to this project "
            "(HTTP 404). Choose a free-tier model for GEMINI_MODEL."
        )
    if status == 400:
        return GeminiRequestError(
            "Gemini rejected the request as invalid (HTTP 400). Check the "
            "prompt and model name."
        )
    return GeminiRequestError(
        f"Gemini request failed (HTTP {status}). See the Gemini API error "
        "reference for this status code."
    )


def _status_of(exc: BaseException) -> int:
    """Best-effort HTTP status extraction from a google-genai error."""
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code
    return -1


def _extract_text(response: object) -> str:
    """Pull plain text out of a GenerateContentResponse.

    ``response.text`` is the documented convenience accessor. If the model
    returned no text (for example it was blocked), we raise rather than
    silently returning an empty string.
    """
    text = getattr(response, "text", None)
    if text is None or not str(text).strip():
        raise GeminiRequestError(
            "Gemini returned no text for this prompt (it may have been blocked "
            "by a safety filter). No retry is performed."
        )
    return str(text).strip()
