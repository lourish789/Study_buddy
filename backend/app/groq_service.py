"""Thin, defensive wrapper around Groq's OpenAI-compatible chat completions API."""

import asyncio
import json
import logging
import re
from typing import Optional, Type, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from .config import settings

log = logging.getLogger("studybuddy.groq")

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MAX_ATTEMPTS = 3

T = TypeVar("T", bound=BaseModel)


class AIError(Exception):
    """Raised for any AI failure. Carries a student-friendly message and an HTTP status."""

    def __init__(self, message: str, status: int = 502, code: str = "ai_error"):
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code


# Emoji the model may still emit: pictographs in the U+1Fxxx planes, symbols that default to
# emoji presentation, any BMP symbol followed by the emoji variation selector, and joiners.
# Text-style symbols students need (✓, ♀, ♂, arrows, ©) are kept.
EMOJI_RE = re.compile(
    "(?:[\U0001F000-\U0001FAFF]|[ -⯿]️"
    "|[⌚⌛⏩-⏬⏰⏳◽◾☔☕♈-♓♿⚓"
    "⚡⚪⚫⚽⚾⛄⛅⛎⛔⛪⛲⛳⛵⛺⛽"
    "✅✊✋✨❌❎❓-❕❗➕-➗➰➿"
    "⬛⬜⭐⭕])[ \t]?"
)


def strip_emoji(text: str) -> str:
    return re.sub("[️⃣‍]", "", EMOJI_RE.sub("", text))


def is_configured() -> bool:
    return bool(settings.GROQ_API_KEY)


async def complete(
    messages: list[dict],
    *,
    json_mode: bool = False,
    temperature: float = 0.5,
    max_tokens: int = 2048,
) -> str:
    """Send a chat completion and return the assistant text."""
    if not is_configured():
        raise AIError(
            "AI features are not set up yet. Add GROQ_API_KEY to backend/.env and restart the server.",
            status=503,
            code="ai_not_configured",
        )

    payload: dict = {
        "model": settings.GROQ_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    if settings.GROQ_MODEL.startswith("openai/gpt-oss"):
        payload["reasoning_effort"] = settings.GROQ_REASONING_EFFORT
    headers = {"Authorization": f"Bearer {settings.GROQ_API_KEY}"}

    last_error = AIError("The AI service is unavailable right now. Please try again.")
    async with httpx.AsyncClient(timeout=httpx.Timeout(90, connect=10)) as client:
        for attempt in range(MAX_ATTEMPTS):
            if attempt:
                await asyncio.sleep(1.5 * attempt)
            try:
                res = await client.post(GROQ_URL, json=payload, headers=headers)
            except httpx.TimeoutException:
                last_error = AIError("The AI took too long to respond. Please try again.", 504, "ai_timeout")
                continue
            except httpx.HTTPError as exc:
                log.warning("Groq network error: %s", exc)
                last_error = AIError(
                    "Could not reach the AI service. Check your internet connection and try again.",
                    502,
                    "ai_unreachable",
                )
                continue

            if res.status_code == 200:
                try:
                    text = res.json()["choices"][0]["message"]["content"]
                except (KeyError, IndexError, ValueError, TypeError):
                    text = None
                text = strip_emoji(text).strip() if text else ""
                if text:
                    return text
                last_error = AIError("The AI returned an empty answer. Please try again.")
                continue

            detail = _error_detail(res)
            log.warning("Groq HTTP %s: %s", res.status_code, detail)
            if res.status_code in (401, 403):
                raise AIError(
                    "Groq rejected the API key. Check GROQ_API_KEY in backend/.env.", 503, "ai_auth"
                )
            if "model_decommissioned" in detail or "model_not_found" in detail:
                log.error("Groq model %r is unavailable: %s", settings.GROQ_MODEL, detail)
                raise AIError(
                    f"The AI model '{settings.GROQ_MODEL}' is no longer available on Groq. "
                    "Set GROQ_MODEL in backend/.env to a current model (see console.groq.com/docs/models).",
                    503,
                    "ai_model_unavailable",
                )
            if res.status_code == 429:
                last_error = AIError(
                    "The AI is receiving too many requests. Wait a few seconds and try again.",
                    429,
                    "ai_rate_limited",
                )
                continue
            if res.status_code >= 500 or "json_validate_failed" in detail:
                last_error = AIError("The AI service had a problem. Please try again.")
                continue
            raise AIError(f"The AI could not process this request ({detail[:160]}).", 502)

    raise last_error


def _error_detail(res: httpx.Response) -> str:
    try:
        err = res.json().get("error", {})
        return f"{err.get('code', '')} {err.get('message', '')}".strip() or res.text[:300]
    except ValueError:
        return res.text[:300]


def _parse_json(text: str) -> Optional[dict]:
    try:
        data = json.loads(text)
    except ValueError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except ValueError:
            return None
    return data if isinstance(data, dict) else None


async def complete_json(
    messages: list[dict],
    schema: Type[T],
    *,
    temperature: float = 0.4,
    max_tokens: int = 4096,
) -> T:
    """Ask for a JSON object and validate it against `schema`, retrying once on a bad shape."""
    for _ in range(2):
        text = await complete(messages, json_mode=True, temperature=temperature, max_tokens=max_tokens)
        data = _parse_json(text)
        if data is not None:
            try:
                return schema.model_validate(data)
            except ValidationError as exc:
                log.warning("AI JSON failed validation: %s", exc.errors()[:3])
    raise AIError("The AI returned an answer in an unexpected format. Please try again.", 502, "ai_bad_format")
