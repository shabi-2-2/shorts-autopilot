"""Secure Gemini API integration for Shorts Autopilot.

Design rules enforced here:

* The API key is read only from the environment (optionally via a local
  ``.env`` file). It is never logged, never included in exception messages,
  and never returned to callers.
* The configured model must be on the verified free-tier allowlist before any
  request is made. Paid-only models are rejected before hitting the network.
* There is deliberately NO automatic fallback to another model and NO retry of
  quota failures. A quota error is surfaced to the caller so a human decides.
* No paid features (grounding, context caching, image/video generation) are used.
* Short text prompts are the default. The single exception is the bounded
  framing analysis (:func:`generate_with_images`), which sends a few
  downscaled stills of the user's own video so the model can judge subject
  placement. It is opt-in, hard-capped in count and size, and never runs
  unless the caller asks for it. Audio, video and full-resolution frames are
  never sent.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Sequence

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.services.gemini_models import is_free_tier_eligible

# Environment variable names (values are never printed).
ENV_API_KEY = "GEMINI_API_KEY"
ENV_MODEL = "GEMINI_MODEL"

# Fallback model name if GEMINI_MODEL is unset. This must be a free-tier model.
DEFAULT_MODEL = "gemini-2.0-flash"

# Keep responses short and cheap.
#
# NOTE: thinking is left at the model's default. On thinking models (the
# Gemini 3.x family) the thinking budget is drawn from ``max_output_tokens``,
# so that cap must fit both the hidden reasoning *and* the visible answer.
# If it is too small the answer is truncated mid-JSON; callers should therefore
# size ``max_output_tokens`` generously and rely on the explicit
# ``GeminiResponseTruncatedError`` raised below rather than guessing.
MAX_OUTPUT_TOKENS = 512
TEMPERATURE = 0.7

# Hard bounds for the optional image prompts (the bounded framing analysis).
# Enforced before any request is built so an oversized payload is rejected
# locally instead of being uploaded.
MIME_JPEG = "image/jpeg"
MAX_VISION_IMAGES = 4
MAX_VISION_IMAGE_BYTES = 700_000
MAX_VISION_TOTAL_BYTES = 2_500_000


@dataclass(frozen=True)
class InlineImage:
    """A small inline image attached to one prompt.

    Only used by the bounded framing analysis. The bytes never leave the
    process except as part of the validated request below.
    """

    data: bytes
    mime_type: str = MIME_JPEG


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


class GeminiServerError(GeminiRequestError):
    """The API returned a 5xx error, e.g. HTTP 503 Service Unavailable.

    The service was unavailable or overloaded, so this is temporary and is
    deliberately distinct from the non-transient cases:

    * :class:`GeminiModelUnavailableError` — the model name is wrong (HTTP 404);
    * :class:`GeminiConfigurationError` / :class:`GeminiModelNotAllowedError` —
      configuration problems, detected before any request is made;
    * :class:`GeminiAuthError` — credentials rejected;
    * :class:`GeminiQuotaError` — free-tier quota exhausted.

    A 5xx is never retried automatically and never triggers a model switch;
    callers decide whether to run again later.
    """


class GeminiResponseTruncatedError(GeminiRequestError):
    """The model hit the output-token limit before finishing.

    The reply is incomplete (for example JSON cut off mid-object), so it must
    never be treated as a parsable answer. Nothing is retried automatically and
    no other model is tried.
    """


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
    response_mime_type: str | None = None,
    response_schema: dict[str, Any] | None = None,
) -> str:
    """Send one short, text-only prompt and return the response text.

    Pass ``response_mime_type="application/json"`` (optionally with a
    ``response_schema`` dict) to ask Gemini for structured JSON output, which
    stops the model from wrapping the answer in prose or markdown fences.

    Only free-tier models are permitted. Errors are translated into explicit,
    actionable exceptions; nothing is retried and no model fallback occurs.

    Raises:
        GeminiConfigurationError / GeminiModelNotAllowedError: bad config.
        GeminiAuthError: credentials rejected.
        GeminiQuotaError: free-tier quota exhausted (NOT retried).
        GeminiModelUnavailableError: model missing or unusable.
        GeminiServerError: temporary 5xx (e.g. 503) — NOT retried.
        GeminiResponseTruncatedError: the answer was cut off at the output cap.
        GeminiRequestError: any other API failure.
    """
    if not prompt or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")

    resolved = settings or resolve_settings()
    active_client = client or build_client(resolved)
    return _generate(
        prompt,
        resolved=resolved,
        client=active_client,
        max_output_tokens=max_output_tokens,
        response_mime_type=response_mime_type,
        response_schema=response_schema,
    )


def generate_with_images(
    prompt: str,
    images: Sequence[InlineImage] | Sequence[bytes],
    *,
    settings: GeminiSettings | None = None,
    client: genai.Client | None = None,
    max_output_tokens: int = MAX_OUTPUT_TOKENS,
    response_mime_type: str | None = None,
    response_schema: dict[str, Any] | None = None,
) -> str:
    """Send one prompt together with a small, bounded set of inline images.

    This is the only place in the project that sends image data to Gemini. It
    exists for the bounded framing analysis, which needs to *see* stills to make
    an honest subject-placement decision. Callers must keep the payload small:
    the number and size of images are validated here and rejected outright when
    they exceed the caps, so a long source can never become an unbounded upload.

    The free-tier allowlist, the no-retry rule and the no-model-fallback rule are
    identical to :func:`generate_short_text`; both share the same request path.

    Raises:
        ValueError: no images, too many images, or the payload exceeds its cap.
        Whatever :func:`generate_short_text` raises for API/config failures.
    """
    if not prompt or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")

    parts = _inline_image_parts(images)

    resolved = settings or resolve_settings()
    active_client = client or build_client(resolved)
    return _generate(
        [prompt, *parts],
        resolved=resolved,
        client=active_client,
        max_output_tokens=max_output_tokens,
        response_mime_type=response_mime_type,
        response_schema=response_schema,
    )


def _inline_image_parts(
    images: Sequence[InlineImage] | Sequence[bytes],
) -> list[types.Part]:
    """Validate the image payload and convert it into inline content parts."""
    items = [
        image if isinstance(image, InlineImage) else InlineImage(data=image)
        for image in images
    ]
    if not items:
        raise ValueError("at least one image is required")
    if len(items) > MAX_VISION_IMAGES:
        raise ValueError(
            f"at most {MAX_VISION_IMAGES} images may be sent per request "
            f"(got {len(items)})"
        )

    parts: list[types.Part] = []
    total = 0
    for index, image in enumerate(items):
        if not image.data:
            raise ValueError(f"image {index} is empty")
        if len(image.data) > MAX_VISION_IMAGE_BYTES:
            raise ValueError(
                f"image {index} is {len(image.data)} bytes, over the "
                f"{MAX_VISION_IMAGE_BYTES} byte limit"
            )
        total += len(image.data)
        parts.append(types.Part.from_bytes(data=image.data, mime_type=image.mime_type))
    if total > MAX_VISION_TOTAL_BYTES:
        raise ValueError(
            f"image payload is {total} bytes, over the "
            f"{MAX_VISION_TOTAL_BYTES} byte limit"
        )
    return parts


def _generate(
    contents: Any,
    *,
    resolved: GeminiSettings,
    client: genai.Client,
    max_output_tokens: int,
    response_mime_type: str | None,
    response_schema: dict[str, Any] | None,
) -> str:
    """Shared request path for text-only and image prompts."""
    config_kwargs: dict[str, Any] = {
        "max_output_tokens": max_output_tokens,
        "temperature": TEMPERATURE,
    }
    if response_mime_type:
        config_kwargs["response_mime_type"] = response_mime_type
    if response_schema is not None:
        config_kwargs["response_schema"] = response_schema
    config = types.GenerateContentConfig(**config_kwargs)

    try:
        response = client.models.generate_content(
            model=resolved.model,
            contents=contents,
            config=config,
        )
    except genai_errors.ClientError as exc:
        raise _translate_client_error(exc, resolved.model) from None
    except genai_errors.ServerError as exc:
        # 5xx: unavailable/overloaded. Temporary, and explicitly distinguished
        # from a wrong model name (404) or bad configuration (which is caught
        # before any request). Nothing is retried and no model is switched.
        raise GeminiServerError(
            f"Gemini returned a temporary server error for model "
            f"{resolved.model!r} (HTTP {_status_of(exc)}). The service was "
            f"unavailable or overloaded; this is not a configuration or "
            f"model-name problem. Nothing was retried and no other model was "
            f"tried; run the job again later."
        ) from None
    except genai_errors.APIError as exc:
        # Status codes outside the 4xx/5xx ranges (rare gateway/proxy cases).
        # Translated here so no raw SDK error can leak into a job error string.
        raise GeminiRequestError(
            f"Gemini request failed (HTTP {_status_of(exc)}). See the Gemini "
            f"API error reference for this status code. Nothing was retried."
        ) from None

    # ``response.text`` happily returns truncated text, so a reply that hit the
    # output cap must be rejected before anything tries to parse it.
    _raise_if_truncated(response, resolved.model)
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


def _finish_reason(response: object) -> str | None:
    """Best-effort extraction of the first candidate's finish reason name."""
    candidates = getattr(response, "candidates", None) or ()
    if not candidates:
        return None
    reason = getattr(candidates[0], "finish_reason", None)
    if reason is None:
        return None
    return getattr(reason, "name", None) or str(reason)


def _raise_if_truncated(response: object, model: str) -> None:
    """Fail loudly when the model stopped because it ran out of output tokens."""
    if _finish_reason(response) != "MAX_TOKENS":
        return
    raise GeminiResponseTruncatedError(
        f"The response from model {model!r} was cut off at the output-token "
        "limit before it finished, so it is incomplete and cannot be trusted. "
        "Ask for a shorter response or raise max_output_tokens, then run again. "
        "No automatic retry and no model fallback is performed."
    )


def _extract_text(response: object) -> str:
    """Pull plain text out of a GenerateContentResponse.

    ``response.text`` is the documented convenience accessor. If the model
    returned no text (for example it was blocked), we raise rather than
    silently returning an empty string.
    """
    text = getattr(response, "text", None)
    if text is None or not str(text).strip():
        reason = _finish_reason(response)
        detail = f" (finish reason: {reason})" if reason else ""
        raise GeminiRequestError(
            f"Gemini returned no text for this prompt{detail}. It may have been "
            "blocked by a safety filter. No retry is performed."
        )
    return str(text).strip()
