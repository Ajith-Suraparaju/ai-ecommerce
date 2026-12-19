"""Turn unexpected provider / library errors into clear, friendly API responses.

Errors raised inside LangChain agents come straight from the provider SDKs (OpenAI/OpenRouter, Google),
not as our own EcomAIError, so without this they surface as a bare "500 Internal Server Error".
"""
from __future__ import annotations

import re

from ecomai.core.config import get_settings


def _status(exc: Exception) -> int | None:
    for attr in ("status_code", "code", "http_status"):
        v = getattr(exc, attr, None)
        if isinstance(v, int):
            return v
    m = re.search(r"\b(400|401|402|403|404|408|429|500|502|503|504)\b", str(exc))
    return int(m.group(1)) if m else None


def classify(exc: Exception) -> tuple[int, str]:
    """Return (HTTP status, message a visitor can understand)."""
    s = get_settings()
    provider = "OpenRouter" if s.llm_provider == "openrouter" else "Gemini"
    key = "OPENROUTER_API_KEY" if s.llm_provider == "openrouter" else "GOOGLE_API_KEY"
    name, text, code = type(exc).__name__, str(exc), _status(exc)

    busy = (429, (f"The AI model is busy or today's free {provider} quota is used up. Please try again later - "
                  "the suggested questions still answer instantly."))
    by_status = {
        429: busy,
        401: (503, f"{provider} rejected the API key. The site owner needs to check {key} in .env."),
        403: (503, f"{provider} rejected the API key. The site owner needs to check {key} in .env."),
        402: (503, f"{provider} needs credits for this model. The site owner can switch to a ':free' model."),
        404: (503, f"{provider} could not find the model '{s.active_model}'. The site owner needs to check the "
                   "model name in .env."),
        400: (503, f"{provider} refused the request: {text[:200]}"),
    }
    if code in by_status:  # the HTTP status is the most reliable signal
        return by_status[code]
    if code in (408, 500, 502, 503, 504) or "Connection" in name or "Timeout" in name:
        return 503, f"Could not reach {provider} right now. Please try again in a minute."
    if "RateLimit" in name or "RESOURCE_EXHAUSTED" in text or "rate limit" in text.lower():
        return busy
    if "Authentication" in name or "PermissionDenied" in name:
        return by_status[401]
    if "NotFound" in name:
        return by_status[404]
    return 500, f"Unexpected error ({name}): {text[:200]}"
