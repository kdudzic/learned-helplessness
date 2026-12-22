"""Minimal OpenRouter chat-completions client with retries."""

import os
import random
import time

import requests

from config import KEY_FILE, MAX_RETRIES, REQUEST_TIMEOUT_S

URL = "https://openrouter.ai/api/v1/chat/completions"
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


class OpenRouterError(RuntimeError):
    pass


def api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key and KEY_FILE.exists():
        key = KEY_FILE.read_text(encoding="utf-8").strip()
    if not key:
        raise SystemExit(f"Set OPENROUTER_API_KEY or put the key in {KEY_FILE}.")
    return key


def chat(
    model: str,
    messages: list[dict],
    *,
    provider: dict | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
) -> dict:
    """Send one request and return the parsed JSON response.

    Parameters left as None are not sent, so the model's defaults apply.
    """
    key = api_key()

    body: dict = {"model": model, "messages": messages}
    if provider:
        body["provider"] = provider
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if temperature is not None:
        body["temperature"] = temperature
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    last_error = ""
    for attempt in range(MAX_RETRIES + 1):
        if attempt:
            time.sleep(min(60, 2**attempt) + random.random())
        try:
            r = requests.post(URL, json=body, headers=headers, timeout=REQUEST_TIMEOUT_S)
        except requests.RequestException as e:
            last_error = f"{type(e).__name__}: {e}"
            continue
        if r.status_code in RETRY_STATUS:
            last_error = f"HTTP {r.status_code}: {r.text[:500]}"
            continue
        if r.status_code != 200:
            raise OpenRouterError(f"HTTP {r.status_code}: {r.text[:1000]}")
        data = r.json()
        # OpenRouter can return 200 with an error object, e.g. an upstream provider failure.
        if "error" in data or not data.get("choices"):
            last_error = f"error in body: {str(data.get('error', data))[:500]}"
            continue
        return data
    raise OpenRouterError(f"Gave up after {MAX_RETRIES + 1} attempts. Last error: {last_error}")
