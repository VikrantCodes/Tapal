"""Inference facade: every LLM call goes through the provider abstraction.

The active backend is chosen by ``MODEL_PROVIDER`` (see
:mod:`tapal.providers`): LM Studio (OpenAI-compatible), Ollama (native
API) or LiteLLM.  Business logic never talks to a concrete server.

The public API of this module is unchanged - ``chat_completion``,
``chat_json``, ``is_safe_summary`` and ``ollama_reachable`` - so callers do
not have to know which provider is configured.
"""

from __future__ import annotations

import logging
import re
import time

from tapal.config import (
    ANSWER_MODEL,
    ENRICH_MODEL,
    FALLBACK_MODEL,
    LLM_TIMEOUT,
    NVIDIA_NIM_API_KEY,
    OLLAMA_BASE_URL,
    ROUTER_MODEL,
)
from tapal.providers import (
    Provider,
    ProviderError,
    all_provider_health,
    get_provider,
    provider_health,
    resolve_model,
)

import requests

logger = logging.getLogger("tapal.llm")

# LiteLLM is imported lazily.  It is a heavy import with a wide dependency
# tree, and a broken or missing install must never take the dashboard down:
# the map, filters, briefing and insights all work without it.
try:  # pragma: no cover - depends on the local environment
    import litellm as _litellm

    _litellm.drop_params = True
    LLM_IMPORT_ERROR: str | None = None
except Exception as exc:  # noqa: BLE001
    _litellm = None
    LLM_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
    logger.warning("LiteLLM unavailable (%s) — the litellm provider is disabled", exc)


def llm_available() -> bool:
    """True when the configured provider can be used.

    Only the LiteLLM provider needs the optional import; LM Studio and
    Ollama work without it.  The provider is resolved exactly as
    :func:`tapal.providers.get_provider` resolves it, so the two can never
    disagree about which backend is active.
    """
    from tapal.providers import active_provider_name

    if active_provider_name() == "litellm":
        return _litellm is not None
    return True


THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def _role_model(role: str) -> str:
    """Per-role model override; empty means "use the provider default"."""
    return {
        "enrich": ENRICH_MODEL,
        "router": ROUTER_MODEL,
        "answer": ANSWER_MODEL,
    }.get(role, ENRICH_MODEL)


def _api_key_for(model: str) -> str | None:
    """NVIDIA key only for nvidia_nim/ models; local servers need no key."""
    return NVIDIA_NIM_API_KEY or None if model.startswith("nvidia_nim/") else None


def _extract_text(message) -> str:
    """Return the model's final answer.

    Only ``content`` is used.  For reasoning models (e.g. Liquid LFM) the
    chain-of-thought arrives in ``reasoning_content`` while ``content`` holds
    the answer; merging them would leak the prompt and internal reasoning into
    the UI, so reasoning is deliberately discarded.
    """
    content = getattr(message, "content", None) or ""
    text = content.strip()
    return THINK_RE.sub("", text).strip()



def _is_reasoning_leak(text: str) -> bool:
    """True when text looks like the model's reasoning/prompt echo, not an answer."""
    if not text:
        return True
    low = text.lower()
    # Markers that betray the model's own voice wherever they appear.
    anywhere = (
        "we need to", "we must", "we should respond", "we are asked to",
        "the user asks", "the user says", "user says",
        "first case", "first example", "for the second example",
        "let's parse", "let us parse", "according to the prompt",
        "the instructions", "answer with exactly", "system prompt",
        "i will produce", "i will summarize", "i will answer", "i'll produce",
        "i'll summarize", "let me", "let us", "step by step", "think about",
        "the prompt", "parse the instructions", "the instruction says",
        "the question asks", "classify the", "as an ai", "language model",
    )
    # Structural markers that are only a leak when they lead the answer.
    # Mid-sentence they are ordinary words ("the council will extract the
    # samples", "a summary of the case"), so they must not be blocked.
    at_start = (
        "task:", "summary:", "output:", "json:", "reasoning:", "analysis:",
        "conclusion:", "category:", "label:", "answer:", "response:",
        "headline:", "snippet:", "title:", "explanation:",
    )
    if any(m in low for m in anywhere):
        return True
    stripped = low.lstrip(" \t\n\r\"'`*-•—:0123456789.")
    return any(stripped.startswith(m) for m in at_start)


def is_safe_summary(text: str, max_words: int = 40) -> bool:
    """Return True if text passes all safety checks for UI display as a summary."""
    if not text or not isinstance(text, str):
        return False
    cleaned = text.strip()
    if not cleaned:
        return False
    if _is_reasoning_leak(cleaned):
        return False
    words = cleaned.split()
    if len(words) > max_words:
        return False
    if "\n" in cleaned:
        return False
    if cleaned.startswith(("{", "[")):
        return False
    return True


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
    """Chat completion through the configured provider.

    The provider is selected by ``MODEL_PROVIDER``; the model by the per-role
    override (``ENRICH_MODEL`` / ``ROUTER_MODEL`` / ``ANSWER_MODEL``) or by
    the provider's default model.  On failure it retries with backoff, then
    tries the fallback model.  Think blocks are stripped and JSON is
    extracted tolerantly.

    ``response_format`` is forwarded as a JSON Schema when given.  Providers
    that do not implement structured output raise, and the caller can fall
    back to a plain prompt.
    """
    if temperature is None:
        temperature = 0.1 if json_mode or response_format else 0.3
    provider = get_provider()
    primary = resolve_model(provider, _role_model(role))
    fallback = FALLBACK_MODEL
    models = [primary]
    if fallback and fallback != primary:
        models.append(fallback)

    last_error: Exception | None = None
    for model in models:
        backoff = 2.0
        for attempt in range(1, retries + 1):
            try:
                result = provider.complete(
                    messages,
                    model=model,
                    json_schema=response_format,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=LLM_TIMEOUT,
                )
                if result.text:
                    return result.text
                logger.warning(
                    "LLM %s returned empty text (attempt %d/%d)%s",
                    model, attempt, retries,
                    " (reasoning present)" if result.reasoning else "",
                )
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                status = getattr(exc, "status_code", None)
                if status in (429, 500, 502, 503, 504) and attempt < retries:
                    logger.warning(
                        "LLM %s %s (attempt %d/%d), backing off", model, status, attempt, retries
                    )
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
        r = requests.get(f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags", timeout=timeout)
        return r.status_code == 200
    except Exception:  # noqa: BLE001
        return False


def provider_status() -> dict:
    """Status of every provider, for the dashboard and the CLI."""
    return {
        "health": all_provider_health(),
        "llm_available": llm_available(),
        "litellm_import_error": LLM_IMPORT_ERROR,
    }


def check_provider(name: str | None = None):
    """Health check for one provider."""
    return provider_health(name)


__all__ = [
    "Provider",
    "ProviderError",
    "chat_completion",
    "chat_json",
    "check_provider",
    "get_provider",
    "is_safe_summary",
    "llm_available",
    "ollama_reachable",
    "provider_health",
    "provider_status",
    "resolve_model",
]

