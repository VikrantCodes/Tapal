"""Place matching: load data/places.json, keyword match against names/aliases."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from tapal.config import GOA_LAT_MAX, GOA_LAT_MIN, GOA_LON_MAX, GOA_LON_MIN, PLACES_PATH

_PLACES_CACHE: list[dict[str, Any]] | None = None

# Dateline patterns at the start of a snippet: "NT Reporter Panaji:", "Panaji —", etc.
DATELINE_RE = re.compile(
    r"^\s*(?:NT\s+Reporter\s+|Reporter\s+|Our\s+Bureau\s+|PTI\s+|ANI\s+|IANS\s+)?"
    r"([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*)\s*[:—–-]\s*",
    re.IGNORECASE,
)


def load_places(path: str = PLACES_PATH) -> list[dict[str, Any]]:
    global _PLACES_CACHE
    if _PLACES_CACHE is None:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        _PLACES_CACHE = data.get("places", [])
        for p in _PLACES_CACHE:
            if not (GOA_LAT_MIN <= p["lat"] <= GOA_LAT_MAX and GOA_LON_MIN <= p["lon"] <= GOA_LON_MAX):
                raise ValueError(f"place {p['name']} outside Goa bounds: {p['lat']}, {p['lon']}")
    return _PLACES_CACHE


def reset_places_cache() -> None:
    global _PLACES_CACHE
    _PLACES_CACHE = None


def extract_dateline(snippet: str) -> str | None:
    """Extract a dateline place from the start of a snippet.

    Matches patterns like "NT Reporter Panaji:", "Panaji —", "Reporter Margao:",
    "Our Bureau Panaji —". Returns the place name or None.
    """
    if not snippet:
        return None
    m = DATELINE_RE.match(snippet)
    if not m:
        return None
    return m.group(1)


def strip_dateline(snippet: str) -> str:
    """Remove a leading dateline from a snippet, returning the body."""
    if not snippet:
        return snippet
    m = DATELINE_RE.match(snippet)
    if not m:
        return snippet
    return snippet[m.end():]


def match_place(title: str = "", snippet: str = "", places: list[dict[str, Any]] | None = None) -> str | None:
    """Return the place name whose name or alias appears in text (case-insensitive).

    The TITLE is checked first; only if no place matches the title is the
    snippet consulted.  This keeps the article's own locality (in the title)
    from being overridden by a longer place name mentioned only in the snippet.
    Longest alias wins within each field to avoid short partial matches
    (e.g. 'goa' inside 'Margao').  Returns None when nothing matches.
    """
    if places is None:
        places = load_places()
    name = _match_in_text(title, places)
    if name:
        return name
    return _match_in_text(snippet, places)


def match_place_with_dateline(
    title: str = "", snippet: str = "", places: list[dict[str, Any]] | None = None
) -> tuple[str | None, str | None, str]:
    """Determine locality with dateline awareness.

    Returns (locality, dateline_place, locality_source):
      - locality: the resolved locality name or None
      - dateline_place: the place named in the leading dateline, or None
      - locality_source: 'title' | 'snippet' | 'none' (dateline is recorded
        separately but never overrides title/snippet-based locality)

    A dateline (e.g. "NT Reporter Panaji:") is recorded in dateline_place but
    is NOT used as the story locality unless the title names a place or the
    snippet body (after the dateline) names one.
    """
    if places is None:
        places = load_places()
    dateline_place = extract_dateline(snippet)
    snippet_body = strip_dateline(snippet) if dateline_place else snippet

    name = _match_in_text(title, places)
    if name:
        return name, dateline_place, "title"
    name = _match_in_text(snippet_body, places)
    if name:
        return name, dateline_place, "snippet"
    return None, dateline_place, "none"


def _match_in_text(text: str, places: list[dict[str, Any]]) -> str | None:
    low = (text or "").lower()
    best: str | None = None
    best_len = 0
    for p in places:
        candidates = [p["name"]] + p.get("aliases", [])
        for cand in candidates:
            if cand and cand.lower() in low and len(cand) > best_len:
                best = p["name"]
                best_len = len(cand)
    return best


def place_by_name(name: str, places: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
    if places is None:
        places = load_places()
    for p in places:
        if p["name"] == name:
            return p
    return None
