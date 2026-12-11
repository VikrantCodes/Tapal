"""Tagger: single-label classification via native Ollama /api/chat.

Calls Ollama directly with an enum ``format`` schema (no LiteLLM for tagging;
LiteLLM is reserved for summaries and the router).  Few-shot examples are sent
as real chat turns.  The model must return exactly one category word from
CATEGORIES; anything else (echo of the instruction, multiple labels, empty,
non-JSON) is a failure and falls back to keyword rules.

Locality and sentiment are never assigned by the LLM: locality comes from the
keyword place matcher and sentiment from classify_rules.
"""

from __future__ import annotations

import json
import re
from typing import Any

import requests

from tapal.config import CATEGORIES, LLM_TIMEOUT, OLLAMA_API_BASE, OLLAMA_TAG

CLASSIFY_EXAMPLES: list[tuple[str, str, str]] = [
    ("Panaji water supply plan", "Panaji plans alternative water supply.", "civic"),
    ("Two hurt in Margao crash", "A car and scooter collided on Margao main road injuring two people.", "accident"),
]

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": list(CATEGORIES)},
    },
    "required": ["category"],
    "additionalProperties": False,
}

_ECHO = "We need to classify the given headline snippet into one of the allowed categories: crime"


def _messages(title: str, snippet: str) -> list[dict[str, str]]:
    """Build chat messages with few-shot examples as real user/assistant turns."""
    s = (snippet or "")[:300]
    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "Classify the Goa news headline into exactly one category. "
                f"Allowed categories: {', '.join(CATEGORIES)}. "
                "Answer with exactly one category word, lowercase, no punctuation."
            ),
        }
    ]
    for t, sn, c in CLASSIFY_EXAMPLES:
        messages.append({"role": "user", "content": f"TITLE: {t}\nSNIPPET: {sn}\nLABEL:"})
        messages.append({"role": "assistant", "content": c})
    messages.append({"role": "user", "content": f"TITLE: {title}\nSNIPPET: {s}\nLABEL:"})
    return messages


def _parse_label(text: str) -> str | None:
    """Parse the model output into a single category from CATEGORIES.

    Strict JSON parse only.  The instruction-echo string is not valid JSON, so
    it fails here (as does multi-label output, empty output, or text longer
    than a single label).
    """
    if not text:
        return None
    try:
        obj = json.loads(text)
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    cat = obj.get("category")
    if not isinstance(cat, str):
        return None
    cat = cat.strip().lower()
    if cat in CATEGORIES:
        return cat
    return None


def label_category(title: str, snippet: str) -> str | None:
    """Return a single category from CATEGORIES, or None if the model fails.

    Never raises; network/parse errors degrade gracefully to None so the
    caller can fall back to keyword rules.
    """
    messages = _messages(title, snippet)
    body = {
        "model": OLLAMA_TAG,
        "stream": False,
        "think": False,
        "messages": messages,
        "format": SCHEMA,
        "options": {"temperature": 0, "num_predict": 24},
    }
    try:
        r = requests.post(
            f"{OLLAMA_API_BASE.rstrip('/')}/api/chat",
            json=body,
            timeout=LLM_TIMEOUT,
        )
        r.raise_for_status()
    except Exception:
        return None
    try:
        data = r.json()
    except Exception:
        return None
    content = (data.get("message", {}) or {}).get("content") or ""
    return _parse_label(content)


def label_is_echo(text: str) -> bool:
    """True when the output is the instruction echo (a known failure mode)."""
    return text.strip() == _ECHO
