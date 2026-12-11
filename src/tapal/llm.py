"""LiteLLM wrapper: all LLM calls go through LiteLLM; model from env/config.

Supports Ollama (default) and NVIDIA NIM. The NVIDIA key is only used when the
model string starts with ``nvidia_nim/``.
"""

from __future__ import annotations

import logging
import re
import time

import litellm

from tapal.config import (
    ANSWER_MODEL,
    ENRICH_MODEL,
    FALLBACK_MODEL,
    LLM_TIMEOUT,
    NVIDIA_NIM_API_KEY,
    OLLAMA_API_BASE,
    ROUTER_MODEL,
)

import requests

logger = logging.getLogger("tapal.llm")

litellm.drop_params = True

THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def _role_model(role: str) -> str:
    return {
        "enrich": ENRICH_MODEL,
        "router": ROUTER_MODEL,
        "answer": ANSWER_MODEL,
    }.get(role, ENRICH_MODEL)


def _api_key_for(model: str) -> str | None:
    """NVIDIA key only for nvidia_nim/ models; Ollama needs no key."""
    return NVIDIA_NIM_API_KEY or None if model.startswith("nvidia_nim/") else None


def _extract_text(message) -> str:
    """Combine content + reasoning_content and strip think blocks."""
    content = getattr(message, "content", None) or ""
    reasoning = getattr(message, "reasoning_content", None) or ""
    text = (content + "\n" + reasoning).strip()
    return THINK_RE.sub("", text).strip()


def _clean_json(text: str) -> str:
    """Tolerant JSON extraction: take from first '[' or '{' to last ']' or '}'."""
    start = min(
        [i for i in (text.find("["), text.find("{")) if i != -1] or [-1]
    )
    end = max(
        [i for i in (text.rfind("]"), text.rfind("}")) if i != -1] or [-1]
    )
    if start == -1 or end == -1 or end <= start:
        return text
    return text[start : end + 1]


def chat_completion(
    messages: list[dict],
    role: str = "enrich",
    json_mode: bool = False,
    response_format: dict | None = None,
    temperature: float | None = None,
    max_tokens: int = 500,
    retries: int = 2,
) -> str:
    """Chat completion via LiteLLM.

    Model is chosen by role (enrich/router/answer) from env config. On failure
    retries with backoff, then one retry on FALLBACK_MODEL. Think blocks are
    stripped and JSON is extracted tolerantly.

    ``response_format`` is forwarded to the provider (e.g. a JSON Schema for
    Ollama's ``format`` field). LiteLLM forwards it; if a provider rejects it,
    the call raises and the caller can fall back to calling Ollama directly.
    """
    if temperature is None:
        temperature = 0.1 if json_mode or response_format else 0.3
    primary = _role_model(role)
    models = [primary, FALLBACK_MODEL] if FALLBACK_MODEL != primary else [primary]
    last_error: Exception | None = None

    for model in models:
        backoff = 2.0
        for attempt in range(1, retries + 1):
            try:
                kwargs = dict(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    api_base=OLLAMA_API_BASE,
                    api_key=_api_key_for(model),
                    timeout=LLM_TIMEOUT,
                )
                if response_format is not None:
                    kwargs["response_format"] = response_format
                elif json_mode:
                    kwargs["format"] = "json"
                resp = litellm.completion(**kwargs)
                text = _extract_text(resp.choices[0].message)
                if text:
                    return text
                logger.warning("LLM %s returned empty text (attempt %d/%d)", model, attempt, retries)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                status = getattr(exc, "status_code", None)
                if status in (429, 500, 502, 503, 504) and attempt < retries:
                    logger.warning("LLM %s %s (attempt %d/%d), backing off", model, status, attempt, retries)
                    time.sleep(backoff)
                    backoff *= 2
                    continue
                logger.warning("LLM %s failed (attempt %d/%d): %s", model, attempt, retries, exc)
                break
    if last_error is not None:
        raise last_error
    raise RuntimeError("LLM call returned no text")


def chat_json(messages: list[dict], role: str = "enrich", **kwargs) -> str:
    """Convenience: JSON-mode completion."""
    return chat_completion(messages, role=role, json_mode=True, **kwargs)


def ollama_reachable(timeout: float = 2.0) -> bool:
    """True if the Ollama server is reachable (GET /api/tags)."""
    try:
        r = requests.get(f"{OLLAMA_API_BASE.rstrip('/')}/api/tags", timeout=timeout)
        return r.status_code == 200
    except Exception:  # noqa: BLE001
        return False
