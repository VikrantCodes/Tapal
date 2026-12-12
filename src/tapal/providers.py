"""Model provider abstraction.

Tapal talks to exactly one interface, :class:`Provider`, so the inference
backend can be swapped with environment variables alone:

    MODEL_PROVIDER=lmstudio   OpenAI-compatible server (LM Studio by default)
    MODEL_PROVIDER=ollama     Ollama native /api/chat
    MODEL_PROVIDER=litellm    LiteLLM passthrough (NVIDIA NIM and friends)

Why more than one transport
---------------------------
LM Studio and Ollama both speak the OpenAI wire format, but Ollama's
``/v1`` endpoint cannot switch off the Liquid LFM model's chain-of-thought:
the reasoning lands in a ``reasoning`` field and the ``content`` field stays
empty, so every structured call fails.  Ollama's *native* ``/api/chat``
endpoint accepts ``think: false`` and a JSON-Schema ``format`` and works
reliably, so the Ollama provider uses that transport while LM Studio uses
the OpenAI Python SDK.

No provider assumes that structured output works: :meth:`Provider.json_schema`
is probed at runtime and the result is reported, not assumed.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any

import requests

from tapal.config import (
    HEALTH_TIMEOUT,
    LLM_TIMEOUT,
    MODEL_API_KEY,
    MODEL_BASE_URL,
    MODEL_NAME,
    MODEL_PROVIDER,
    MODEL_REASONING_EFFORT,
    NVIDIA_NIM_API_KEY,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
)

logger = logging.getLogger("tapal.providers")

PROVIDER_NAMES = ("lmstudio", "ollama", "litellm")

# Ollama exposes these on its native API; other OpenAI-compatible servers
# use /v1/models.
_OLLAMA_NATIVE_MODELS = "/api/tags"
_OPENAI_MODELS = "/v1/models"


@dataclass
class Health:
    """Result of a provider health check."""

    provider: str
    base_url: str
    ok: bool
    detail: str = ""
    models: list[str] = field(default_factory=list)
    error: str | None = None

    def summary(self) -> str:
        state = "OK" if self.ok else "FAIL"
        text = f"[{state}] {self.provider} @ {self.base_url}"
        if self.detail:
            text += f" - {self.detail}"
        if self.error:
            text += f"\n       error: {self.error}"
        if self.models:
            text += f"\n       models: {', '.join(self.models)}"
        return text


@dataclass
class Completion:
    """A normalised completion, independent of the provider that produced it."""

    text: str
    model: str
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning: str = ""
    finish_reason: str = ""
    raw: Any = None

    @property
    def tokens_per_second(self) -> float:
        if self.latency_s <= 0 or self.completion_tokens <= 0:
            return 0.0
        return self.completion_tokens / self.latency_s


class ProviderError(RuntimeError):
    """Raised when a provider call fails, with an actionable message."""


class Provider:
    """Base class for inference providers."""

    name = "base"

    def __init__(self, base_url: str = "", model: str = "") -> None:
        self.base_url = base_url
        self.model = model

    # -- introspection ------------------------------------------------------
    def list_models(self) -> list[str]:
        raise NotImplementedError

    def available_models(self) -> list[str]:
        """Every model this provider serves, whether or not one is selected.

        This is deliberately separate from :meth:`health`, which also
        reports whether the *selected* model is loaded.  A user who has just
        switched provider must still be able to see, and pick, the models the
        new provider offers.
        """
        return self.list_models()

    def health(self) -> Health:
        """Check that the endpoint is reachable and list the models it serves."""
        try:
            models = self.list_models()
        except Exception as exc:  # noqa: BLE001
            return Health(
                provider=self.name,
                base_url=self.base_url,
                ok=False,
                detail="endpoint unreachable",
                error=str(exc),
            )
        detail = "reachable"
        if self.model and models and self.model not in models:
            detail = (
                f"reachable, but model '{self.model}' is not loaded "
                f"(available: {', '.join(models)})"
            )
            return Health(self.name, self.base_url, False, detail, models)
        return Health(self.name, self.base_url, True, detail, models)

    # -- generation ---------------------------------------------------------
    def complete(
        self,
        messages: list[dict],
        *,
        model: str | None = None,
        json_schema: dict | None = None,
        temperature: float = 0.1,
        max_tokens: int = 500,
        timeout: float | None = None,
    ) -> Completion:
        raise NotImplementedError

    # -- capability probing -------------------------------------------------
    def memory_mb(self, model: str | None = None) -> float | None:
        """Size of the model's weights on the server, in MB.

        This is the footprint that matters when comparing models: it is the
        memory the server has to hold for the model to run.  Returns None
        when the provider cannot report it.
        """
        return None

    def process_memory_mb(self) -> float | None:
        """Resident memory of this provider's server process, in MB.

        On Apple Silicon an MLX model is held in unified (GPU) memory, so
        this can be much smaller than :meth:`memory_mb`.  Both numbers are
        reported for that reason.
        """
        return None

    def json_schema(
        self,
        model: str | None = None,
        *,
        prompt: str = "Return a JSON object with a single string field 'answer'.",
        timeout: float | None = None,
    ) -> dict:
        """Probe whether this provider honours a JSON Schema.

        Returns a dict with ``supported`` (bool | None), ``valid`` (bool),
        ``error`` and the raw ``content``.  ``supported`` is None when the
        probe could not be run at all.
        """
        schema = {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
            "additionalProperties": False,
        }
        try:
            result = self.complete(
                [{"role": "user", "content": prompt}],
                model=model,
                json_schema=schema,
                temperature=0.0,
                max_tokens=64,
                timeout=timeout,
            )
        except Exception as exc:  # noqa: BLE001
            return {
                "provider": self.name,
                "model": model or self.model,
                "supported": None,
                "valid": False,
                "error": str(exc),
                "content": "",
            }
        content = (result.text or "").strip()
        parsed = _parse_json_object(content)
        valid = parsed is not None and isinstance(parsed.get("answer"), str)
        return {
            "provider": self.name,
            "model": result.model,
            "supported": True,
            "valid": valid,
            "error": None if valid else f"response was not schema-shaped: {content[:160]!r}",
            "content": content,
        }


def _parse_json_object(text: str) -> dict | None:
    """Parse a JSON object from text, tolerating code fences and prose."""
    if not text:
        return None
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = candidate.strip("`")
        if candidate.lower().startswith("json"):
            candidate = candidate[4:]
    try:
        obj = json.loads(candidate)
        return obj if isinstance(obj, dict) else None
    except Exception:  # noqa: BLE001
        pass
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(candidate[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except Exception:  # noqa: BLE001
            return None
    return None


def _strip_reasoning(text: str) -> str:
    """Remove <think> blocks that some servers leave inside the content."""
    import re

    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def _looks_unsupported(exc: Exception) -> bool:
    """True when a server rejected a request parameter it does not know."""
    text = str(exc).lower()
    return any(
        marker in text
        for marker in (
            "reasoning_effort",
            "unknown parameter",
            "unsupported parameter",
            "unrecognized request argument",
            "unexpected keyword argument",
            "extra fields not permitted",
            "unknown field",
        )
    )


def _process_memory_mb(patterns: tuple[str, ...]) -> float | None:
    """Total resident memory of the processes matching any pattern, in MB.

    Scoped to one server so that the numbers for two different providers are
    comparable.  On Apple Silicon a model loaded by MLX lives in unified
    memory, so this can be far smaller than the model's weight footprint.
    """
    import subprocess

    try:
        output = subprocess.run(
            ["ps", "-axo", "rss=,command="],
            capture_output=True, text=True, timeout=10,
        ).stdout
    except Exception:  # noqa: BLE001
        return None
    total = 0
    found = False
    for line in output.splitlines():
        line = line.strip()
        if not line:
            continue
        rss, _, command = line.partition(" ")
        lowered = command.lower()
        if any(pattern.lower() in lowered for pattern in patterns):
            try:
                total += int(rss)
                found = True
            except ValueError:
                continue
    if not found:
        return None
    return round(total / 1024, 1)


class OpenAICompatibleProvider(Provider):
    """Any server that speaks the OpenAI wire format (LM Studio by default).

    Uses the official OpenAI Python SDK.  Structured output is requested with
    ``response_format={"type": "json_schema", ...}``; servers that do not
    implement it will reject the request, which is reported as a capability
    failure rather than silently ignored.
    """

    name = "lmstudio"

    def __init__(
        self,
        base_url: str = MODEL_BASE_URL,
        model: str = MODEL_NAME,
        api_key: str = MODEL_API_KEY,
        reasoning_effort: str = MODEL_REASONING_EFFORT,
    ) -> None:
        super().__init__(base_url=base_url, model=model)
        self.api_key = api_key or "lm-studio"
        # Hybrid reasoning models (Gemma 4, Qwen3) spend their whole token
        # budget on a "Thinking Process" block and return an empty answer.
        # Tapal never shows the reasoning, so it is switched off by default.
        self.reasoning_effort = reasoning_effort
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                from openai import OpenAI
            except Exception as exc:  # noqa: BLE001
                raise ProviderError(
                    "The 'openai' package is required for this provider. "
                    f"Install it with: pip install openai ({exc})"
                ) from exc
            self._client = OpenAI(
                base_url=self.base_url or MODEL_BASE_URL,
                api_key=self.api_key,
                timeout=LLM_TIMEOUT,
                max_retries=0,
            )
        return self._client

    def list_models(self) -> list[str]:
        client = self._get_client()
        try:
            # A health check must fail fast: the client is built with the
            # generation timeout (120s by default), so an unreachable
            # server would hold the whole page for two minutes.
            listing = client.with_options(timeout=HEALTH_TIMEOUT).models.list()
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(
                f"Could not list models at {self.base_url}. Is the server running? ({exc})"
            ) from exc
        return sorted({getattr(m, "id", "") for m in getattr(listing, "data", []) if getattr(m, "id", "")})

    def process_memory_mb(self) -> float | None:
        """Resident memory of the LM Studio server processes, in MB."""
        return _process_memory_mb(
            (".lmstudio", "lmlink", "lm studio", "lmstudio")
        )

    def memory_mb(self, model: str | None = None) -> float | None:
        """Weight footprint reported by LM Studio's native API."""
        target = model or self.model
        if not target:
            return None
        # LM Studio's own API knows the size of every model it serves.
        for path in ("/api/v1/models", "/api/v0/models"):
            try:
                response = requests.get(
                    f"{self.base_url.rstrip('/').removesuffix('/v1')}{path}", timeout=10
                )
                if response.status_code != 200:
                    continue
                payload = response.json()
            except Exception:  # noqa: BLE001
                continue
            for entry in payload.get("models", payload.get("data", []) or []):
                identifier = str(entry.get("key") or entry.get("id") or "")
                if identifier == target or identifier.endswith(target):
                    size = entry.get("size_bytes") or entry.get("size")
                    if size:
                        return round(float(size) / (1024 * 1024), 1)
        return None

    def complete(
        self,
        messages: list[dict],
        *,
        model: str | None = None,
        json_schema: dict | None = None,
        temperature: float = 0.1,
        max_tokens: int = 500,
        timeout: float | None = None,
    ) -> Completion:
        client = self._get_client()
        chosen = model or self.model
        if not chosen:
            raise ProviderError(
                "No model selected. Set MODEL_NAME to the id the server "
                f"reports at {self.base_url}/v1/models "
                "(LM Studio: the folder name of the loaded model)."
            )
        kwargs: dict[str, Any] = {
            "model": chosen,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if timeout is not None:
            kwargs["timeout"] = timeout
        if json_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": json_schema.get("title", "tapal_schema"),
                    "schema": json_schema,
                    "strict": True,
                },
            }
        if self.reasoning_effort:
            kwargs["extra_body"] = {"reasoning_effort": self.reasoning_effort}
        started = time.perf_counter()
        try:
            response = client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001
            # Not every server understands reasoning_effort.  Retry once
            # without it rather than failing the whole call.
            if "extra_body" in kwargs and _looks_unsupported(exc):
                kwargs.pop("extra_body")
                try:
                    response = client.chat.completions.create(**kwargs)
                except Exception as retry_exc:  # noqa: BLE001
                    raise ProviderError(
                        f"{self.name} call to '{chosen}' failed: {retry_exc}"
                    ) from retry_exc
            else:
                raise ProviderError(
                    f"{self.name} call to '{chosen}' failed: {exc}"
                ) from exc
        elapsed = time.perf_counter() - started

        choice = response.choices[0]
        message = choice.message
        content = getattr(message, "content", None) or ""
        reasoning = (
            getattr(message, "reasoning_content", None)
            or getattr(message, "reasoning", None)
            or ""
        )
        usage = getattr(response, "usage", None)
        return Completion(
            text=_strip_reasoning(content),
            model=getattr(response, "model", chosen) or chosen,
            latency_s=elapsed,
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            reasoning=reasoning or "",
            finish_reason=getattr(choice, "finish_reason", "") or "",
            raw=response,
        )


class OllamaProvider(Provider):
    """Ollama's native /api/chat transport.

    The native endpoint is used on purpose: it is the only one that honours
    ``think: false``, without which the Liquid LFM model spends its whole
    token budget on chain-of-thought and never emits content.
    """

    name = "ollama"

    def __init__(self, base_url: str = OLLAMA_BASE_URL, model: str = OLLAMA_MODEL) -> None:
        super().__init__(base_url=base_url, model=model)

    def list_models(self) -> list[str]:
        try:
            response = requests.get(
                f"{self.base_url.rstrip('/')}{_OLLAMA_NATIVE_MODELS}",
                timeout=HEALTH_TIMEOUT,
            )
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(
                f"Could not reach Ollama at {self.base_url}. Is 'ollama serve' running? ({exc})"
            ) from exc
        return sorted({m.get("name", "") for m in payload.get("models", []) if m.get("name")})

    def process_memory_mb(self) -> float | None:
        """Resident memory of the Ollama server process, in MB."""
        return _process_memory_mb(("ollama",))

    def memory_mb(self, model: str | None = None) -> float | None:
        """Weight footprint reported by Ollama's /api/tags."""
        target = model or self.model
        if not target:
            return None
        try:
            response = requests.get(
                f"{self.base_url.rstrip('/')}{_OLLAMA_NATIVE_MODELS}", timeout=10
            )
            response.raise_for_status()
            payload = response.json()
        except Exception:  # noqa: BLE001
            return None
        for entry in payload.get("models", []):
            name = str(entry.get("name") or "")
            if name == target or name.split(":")[0] == target.split(":")[0]:
                size = entry.get("size")
                if size:
                    return round(float(size) / (1024 * 1024), 1)
        return None

    def complete(
        self,
        messages: list[dict],
        *,
        model: str | None = None,
        json_schema: dict | None = None,
        temperature: float = 0.1,
        max_tokens: int = 500,
        timeout: float | None = None,
    ) -> Completion:
        chosen = model or self.model
        if not chosen:
            raise ProviderError(
                "No model selected. Set OLLAMA_MODEL (or MODEL_NAME) to a tag "
                f"available at {self.base_url}/api/tags."
            )
        body: dict[str, Any] = {
            "model": chosen,
            "stream": False,
            "think": False,
            "messages": messages,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if json_schema is not None:
            body["format"] = json_schema
        started = time.perf_counter()
        try:
            response = requests.post(
                f"{self.base_url.rstrip('/')}/api/chat",
                json=body,
                timeout=timeout or LLM_TIMEOUT,
            )
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(f"ollama call to '{chosen}' failed: {exc}") from exc
        elapsed = time.perf_counter() - started

        message = payload.get("message", {}) or {}
        content = message.get("content") or ""
        reasoning = message.get("thinking") or message.get("reasoning") or ""
        return Completion(
            text=_strip_reasoning(content),
            model=payload.get("model", chosen) or chosen,
            latency_s=elapsed,
            prompt_tokens=int(payload.get("prompt_eval_count", 0) or 0),
            completion_tokens=int(payload.get("eval_count", 0) or 0),
            reasoning=reasoning or "",
            finish_reason=payload.get("done_reason", "") or "",
            raw=payload,
        )


class LiteLLMProvider(Provider):
    """LiteLLM passthrough, used for hosted providers such as NVIDIA NIM."""

    name = "litellm"

    def __init__(self, base_url: str = "", model: str = "") -> None:
        super().__init__(base_url=base_url, model=model)
        self._litellm = None

    def _get(self):
        if self._litellm is None:
            try:
                import litellm
            except Exception as exc:  # noqa: BLE001
                raise ProviderError(
                    f"LiteLLM is not installed ({exc}). pip install litellm"
                ) from exc
            litellm.drop_params = True
            self._litellm = litellm
        return self._litellm

    def list_models(self) -> list[str]:
        # LiteLLM has no model listing endpoint; report what we are configured
        # with instead of pretending to enumerate.
        return [self.model] if self.model else []

    def health(self) -> Health:
        try:
            self._get()
        except Exception as exc:  # noqa: BLE001
            return Health(self.name, self.base_url or "n/a", False, "litellm unavailable", error=str(exc))
        return Health(
            self.name,
            self.base_url or "n/a",
            True,
            "litellm importable" + (f", model {self.model}" if self.model else ""),
            self.list_models(),
        )

    def complete(
        self,
        messages: list[dict],
        *,
        model: str | None = None,
        json_schema: dict | None = None,
        temperature: float = 0.1,
        max_tokens: int = 500,
        timeout: float | None = None,
    ) -> Completion:
        litellm = self._get()
        chosen = model or self.model
        if not chosen:
            raise ProviderError("No model selected. Set MODEL_NAME or a per-role model.")
        kwargs: dict[str, Any] = {
            "model": chosen,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "timeout": timeout or LLM_TIMEOUT,
            "api_key": NVIDIA_NIM_API_KEY or None if chosen.startswith("nvidia_nim/") else None,
        }
        if self.base_url:
            kwargs["api_base"] = self.base_url
        if json_schema is not None:
            kwargs["response_format"] = json_schema
        started = time.perf_counter()
        try:
            response = litellm.completion(**kwargs)
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(f"litellm call to '{chosen}' failed: {exc}") from exc
        elapsed = time.perf_counter() - started
        choice = response.choices[0]
        message = choice.message
        content = getattr(message, "content", None) or ""
        reasoning = getattr(message, "reasoning_content", None) or ""
        usage = getattr(response, "usage", None)
        return Completion(
            text=_strip_reasoning(content),
            model=getattr(response, "model", chosen) or chosen,
            latency_s=elapsed,
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            reasoning=reasoning or "",
            finish_reason=getattr(getattr(choice, "finish_reason", ""), "value", "") or "",
            raw=response,
        )


_PROVIDERS = {
    "lmstudio": OpenAICompatibleProvider,
    "openai": OpenAICompatibleProvider,
    "ollama": OllamaProvider,
    "litellm": LiteLLMProvider,
}


def _env(name: str, fallback: str = "") -> str:
    """Read an environment variable at call time.

    The provider settings are read on every call rather than frozen at import
    time, so switching provider or model is a matter of setting the
    environment, with no restart of the importing process required.
    """
    return os.environ.get(name, fallback).strip()


# The provider chosen at run time, for example from the dashboard's
# settings.  It takes precedence over the environment, so the dashboard can
# switch provider without editing .env or restarting.
_ACTIVE_PROVIDER: str = ""

# Health checks are cached for a short while, so a rerun of the dashboard
# does not probe the server again (and wait for the timeout again).
HEALTH_CACHE_TTL = 15.0
_HEALTH_CACHE: dict[str, tuple[Health, float]] = {}


def set_active_provider(name: str | None) -> None:
    """Set the provider to use for the current process."""
    global _ACTIVE_PROVIDER
    _ACTIVE_PROVIDER = (name or "").strip().lower()


# The endpoint and key the dashboard is using, when they differ from the
# configured defaults.
_ACTIVE_BASE_URL: str = ""
_ACTIVE_API_KEY: str = ""


def set_active_endpoint(base_url: str | None = None, api_key: str | None = None) -> None:
    """Set the endpoint and key the providers should use."""
    global _ACTIVE_BASE_URL, _ACTIVE_API_KEY
    _ACTIVE_BASE_URL = (base_url or "").strip().rstrip("/")
    _ACTIVE_API_KEY = (api_key or "").strip()


def active_endpoint(default: str = "") -> str:
    """The endpoint to use, if one was set at run time."""
    return _ACTIVE_BASE_URL or default


def active_api_key(default: str = "") -> str:
    """The API key to use, if one was set at run time."""
    return _ACTIVE_API_KEY or default


def active_provider_name() -> str:
    """The provider that is in effect right now.

    Precedence: the run-time choice, then the environment, then the
    configured default.  All three are read live so that
    :func:`get_provider` and the capability checks in :mod:`tapal.llm` can
    never disagree about which provider is active.
    """
    from tapal import config

    if _ACTIVE_PROVIDER:
        return _ACTIVE_PROVIDER
    return (_env("MODEL_PROVIDER", config.MODEL_PROVIDER) or "ollama").lower()


# Model chosen at runtime (for example from the dashboard's model picker).
# It takes precedence over MODEL_NAME so the UI can switch models without
# restarting the process or editing .env.
_ACTIVE_MODEL: str = ""


def set_active_model(model: str | None) -> None:
    """Set the model to use for the current process."""
    global _ACTIVE_MODEL
    _ACTIVE_MODEL = (model or "").strip()


def active_model() -> str:
    """The model that is in effect right now.

    Precedence:
      1. a model chosen at runtime (the dashboard's model picker),
      2. the choice the user saved in the dashboard, so the CLI and the
         dashboard always agree,
      3. ``MODEL_NAME`` from the environment,
      4. the configured default.
    """
    from tapal import config

    if _ACTIVE_MODEL:
        return _ACTIVE_MODEL
    try:
        from tapal.settings import selected_model

        saved = selected_model()
        if saved:
            return saved
    except Exception:  # noqa: BLE001
        pass
    return _env("MODEL_NAME", config.MODEL_NAME)


def get_provider(name: str | None = None, model: str | None = None) -> Provider:
    """Return the configured provider.

    The provider is selected by ``MODEL_PROVIDER`` unless ``name`` is given.
    """
    from tapal import config

    key = (name or active_provider_name()).lower()
    if key not in _PROVIDERS:
        raise ProviderError(
            f"Unknown provider '{key}'. Known providers: {', '.join(PROVIDER_NAMES)}."
        )
    cls = _PROVIDERS[key]
    if cls is OpenAICompatibleProvider:
        return cls(
            base_url=active_endpoint(
                _env("MODEL_BASE_URL", config.MODEL_BASE_URL)
            ),
            model=model or active_model(),
            api_key=active_api_key(
                _env("MODEL_API_KEY", config.MODEL_API_KEY)
            ) or "lm-studio",
            reasoning_effort=_env(
                "MODEL_REASONING_EFFORT", config.MODEL_REASONING_EFFORT
            ),
        )
    if cls is OllamaProvider:
        return cls(
            base_url=active_endpoint(
                _env("OLLAMA_BASE_URL", config.OLLAMA_BASE_URL)
            ),
            model=model or active_model(),
        )
    return cls(base_url="", model=model or active_model())




def provider_health(name: str | None = None) -> Health:
    """Health check for one provider (the configured one by default).

    The result is cached for a short while: the dashboard re-renders on
    every interaction, and probing the server each time would make the
    page slow and, when the server is down, repeatedly wait for the
    timeout.
    """
    key = name or active_provider_name()
    cached, checked_at = _HEALTH_CACHE.get(key, (None, 0.0))
    now = time.monotonic()
    if cached is not None and now - checked_at < HEALTH_CACHE_TTL:
        return cached
    try:
        provider = get_provider(name)
    except ProviderError as exc:
        health = Health(name or MODEL_PROVIDER, MODEL_BASE_URL, False,
                        "configuration error", error=str(exc))
    else:
        health = provider.health()
    _HEALTH_CACHE[key] = (health, now)
    return health


def clear_health_cache() -> None:
    """Forget the cached health checks (after a provider or endpoint change)."""
    _HEALTH_CACHE.clear()


def all_provider_health() -> list[Health]:
    """Health check for every known provider, so a misconfiguration is obvious."""
    results = []
    for name in ("lmstudio", "ollama", "litellm"):
        try:
            results.append(provider_health(name))
        except Exception as exc:  # noqa: BLE001
            results.append(Health(name, "", False, "check failed", error=str(exc)))
    return results


def resolve_model(provider: Provider, role_model: str = "") -> str:
    """Resolve the model id to use: an explicit role model wins over the default."""
    if role_model:
        return role_model
    return provider.model
