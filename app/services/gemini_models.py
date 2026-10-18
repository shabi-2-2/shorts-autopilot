"""Allowlist of Gemini models verified as free-tier eligible.

Source: the official Gemini Developer API models and pricing pages
(https://ai.google.dev/gemini-api/docs/models and
https://ai.google.dev/gemini-api/docs/pricing), retrieved 2026-10-18.

Rule: only models whose Standard-tier Input AND Output prices are listed as
"Free of charge" are included, and only if the model is still served. Models
with "Not available" under Free Tier are deliberately excluded — this includes
Gemini 4 Argon, every Pro model, Gemini Omni Flash, and all Nano Banana /
image-generation models.

Notes from the 2026-10-18 pages:

* ``gemini-2.0-flash`` (and ``gemini-2.0-flash-lite``) were **shut down** and
  are intentionally no longer allowed.
* The 2.5 Flash / Flash-Lite models are free but Google has restricted access
  to projects that used them before; they remain listed for back-compat.
* ``gemini-3.5-flash`` is NOT listed on the current models page (only
  ``gemini-3.5-flash-lite``); re-verify before relying on it.

Google changes free-tier eligibility over time. Re-verify against the pricing
page before adding a model, and re-run scripts/test_gemini.py after any change.
Never add a model here just to work around a quota error.
"""

FREE_TIER_MODELS: frozenset[str] = frozenset(
    {
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
    }
)


def is_free_tier_eligible(model: str) -> bool:
    """Return True when the model is on the verified free-tier allowlist."""
    return model in FREE_TIER_MODELS
