"""Thin wrapper around the Gemini API (answer generation only) with retry + quota handling."""
import time
from functools import lru_cache

from . import config


class GeminiError(Exception):
    """Any non-quota failure talking to Gemini."""


class QuotaExhausted(GeminiError):
    """Daily free-tier quota is used up - retrying today is pointless."""


class RateLimited(GeminiError):
    """Per-minute limit still hit after retries."""


@lru_cache(maxsize=1)
def _client():
    from google import genai
    key = config.api_key()
    if not key:
        raise GeminiError("GOOGLE_API_KEY is not set (put it in .env locally, or in Vercel env vars).")
    return genai.Client(api_key=key)


def _retry(fn, attempts: int, base: float):
    for attempt in range(attempts):
        last = attempt == attempts - 1
        try:
            return fn()
        except GeminiError:
            raise
        except Exception as e:  # SDK raises its own error types; classify by message
            msg = str(e)
            low = msg.lower()
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                if "perday" in low.replace(" ", "").replace("_", "") or "per day" in low:
                    raise QuotaExhausted(msg) from e
                if last:
                    raise RateLimited(msg) from e
            elif any(s in msg for s in ("500", "503", "UNAVAILABLE", "DEADLINE")):
                if last:
                    raise GeminiError(msg) from e
            else:
                raise GeminiError(msg) from e
            time.sleep(min(60, base * 2 ** attempt))
    raise GeminiError("unreachable")


def generate(system: str, prompt: str, attempts: int = 6, base: float = 5.0) -> str:
    from google.genai import types

    def call():
        r = _client().models.generate_content(
            model=config.LLM_MODEL, contents=prompt,
            config=types.GenerateContentConfig(system_instruction=system, temperature=0.1))
        return r.text or ""
    return _retry(call, attempts, base)
