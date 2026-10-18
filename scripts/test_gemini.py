#!/usr/bin/env python
"""Manual diagnostic: send exactly one small text-only Gemini request.

This script is NOT part of the automated test suite. It is the only place in
Phase 1 that makes a real network request, and it does so at most once.

It prints the selected model and the response text. It never prints the API
key, and it never falls back to a different model; temporary failures are
retried only by the client's bounded transient-retry policy.

Usage:
    .venv/bin/python scripts/test_gemini.py
    .venv/bin/python scripts/test_gemini.py "Say hello in exactly three words."

Exit codes:
    0  success
    1  configuration problem (missing key, disallowed model)
    2  API problem (auth, quota, model unavailable, other)
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running as a plain script from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.gemini_client import (  # noqa: E402
    GeminiAuthError,
    GeminiConfigurationError,
    GeminiModelNotAllowedError,
    GeminiModelUnavailableError,
    GeminiQuotaError,
    GeminiRequestError,
    GeminiServerError,
    generate_short_text,
    load_dotenv_if_present,
    resolve_settings,
)

DEFAULT_PROMPT = "Reply with a single short sentence confirming you are reachable."


def main(argv: list[str]) -> int:
    prompt = argv[1] if len(argv) > 1 else DEFAULT_PROMPT

    load_dotenv_if_present()

    try:
        settings = resolve_settings()
    except GeminiModelNotAllowedError as exc:
        print(f"[config error] {exc}", file=sys.stderr)
        return 1
    except GeminiConfigurationError as exc:
        print(f"[config error] {exc}", file=sys.stderr)
        return 1

    # Safe to display: the model name is not a secret. The key never is.
    print(f"Model:  {settings.model}")
    print("Sending one small text-only request...")

    try:
        text = generate_short_text(prompt, settings=settings)
    except GeminiAuthError as exc:
        print(f"[auth error] {exc}", file=sys.stderr)
        return 2
    except GeminiQuotaError as exc:
        print(f"[quota error] {exc}", file=sys.stderr)
        return 2
    except GeminiModelUnavailableError as exc:
        print(f"[model error] {exc}", file=sys.stderr)
        return 2
    except GeminiServerError as exc:
        print(f"[server error] {exc}", file=sys.stderr)
        return 2
    except GeminiRequestError as exc:
        print(f"[request error] {exc}", file=sys.stderr)
        return 2

    print("Response:")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
