"""LiteLLM wrapper: all LLM calls go through LiteLLM; model from env/config."""

from __future__ import annotations

import logging
import time

import litellm

from tapal.config import CHAT_MODEL, NVIDIA_NIM_API_KEY

logger = logging.getLogger("tapal.llm")

litellm.drop_params = True


def chat_completion(messages: list[dict], temperature: float = 0.2, max_tokens: int = 1000,
                    retries: int = 3) -> str:
    """Chat completion via LiteLLM with exponential backoff on 429/5xx.

    Model name comes from config (env CHAT_MODEL), never hardcoded here.
    """
    last_error: Exception | None = None
    backoff = 2.0
    for attempt in range(1, retries + 1):
        try:
            resp = litellm.completion(
                model=CHAT_MODEL,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                api_key=NVIDIA_NIM_API_KEY or None,
            )
            return resp.choices[0].message.content or ""
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            status = getattr(exc, "status_code", None)
            if status in (429, 500, 502, 503, 504) and attempt < retries:
                logger.warning("LLM %s (attempt %d/%d), backing off", status, attempt, retries)
                time.sleep(backoff)
                backoff *= 2
                continue
            logger.warning("LLM call failed: %s", exc)
            break
    if last_error is not None:
        raise last_error
    raise RuntimeError("LLM call failed without error")
