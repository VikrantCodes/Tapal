"""Place matching: load data/places.json, keyword match against names/aliases."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from tapal.config import GOA_LAT_MAX, GOA_LAT_MIN, GOA_LON_MAX, GOA_LON_MIN, PLACES_PATH

_PLACES_CACHE: list[dict[str, Any]] | None = None

# Tokens that may introduce a dateline. Only these, followed immediately by a
# KNOWN place name (whole word), count as a dateline. A dateline alone never
# sets the story locality; it is recorded separately in dateline_place.
DATELINE_TOKENS = [
    "Staff Reporter",
    "NT Reporter",
    "NT Bureau",
    "PTI",
    "IANS",
    "HNN",
    "TNN",
]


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


def _place_name_alts(places: list[dict[str, Any]]) -> str:
    """Regex alternation of known place names, longest/multi-word first."""
    names = sorted({p["name"] for p in places if p.get("name")}, key=len, reverse=True)
    return "|".join(re.escape(n) for n in names)


def _dateline_regex(places: list[dict[str, Any]]) -> re.Pattern:
    tokens = "|".join(re.escape(t) for t in sorted(DATELINE_TOKENS, key=len, reverse=True))
    places_alt = _place_name_alts(places)
    return re.compile(
        rf"^\s*(?:{tokens})\s+(?:{places_alt})\b[:\s]?",
        re.IGNORECASE,
    )


def extract_dateline(snippet: str, places: list[dict[str, Any]] | None = None) -> str | None:
    """Extract a dateline place from the start of a snippet.

    Only a leading token from DATELINE_TOKENS followed immediately by a KNOWN
    place name (whole word) counts, with or without a colon. Returns the place
    name or None. A dateline alone never sets locality.
    """
    if not snippet:
        return None
    if places is None:
        places = load_places()
    m = _dateline_regex(places).match(snippet)
    if not m:
        return None
    # The place is the last whitespace-delimited token before the optional colon.
    body = m.group(0)
    # strip leading token(s): find the place portion after the dateline token
    for t in DATELINE_TOKENS:
        if body.lower().startswith(t.lower()):
            rest = body[len(t):].strip()
            break
    else:
        rest = body
    rest = rest.rstrip(": ").strip()
    # rest should be the place name (possibly multi-word). Validate it's known.
    place_set = {p["name"] for p in places if p.get("name")}
    # try longest known prefix match
    for n in sorted(place_set, key=len, reverse=True):
        if rest.lower() == n.lower():
            return n
    return None


def strip_dateline(snippet: str, places: list[dict[str, Any]] | None = None) -> str:
    """Remove a leading dateline from a snippet, returning the body."""
    if not snippet:
        return snippet
    if places is None:
        places = load_places()
    m = _dateline_regex(places).match(snippet)
    if not m:
        return snippet
    return snippet[m.end():].lstrip()


def match_place(title: str = "", snippet: str = "", places: list[dict[str, Any]] | None = None) -> str | None:
    """Return the place name whose name or alias appears in text (whole word).

    The TITLE is checked first; only if no place matches the title is the
    snippet consulted.  Whole-word matching: "MargaoFeast" does not match
    "Margao".  Longest alias wins to avoid short partial matches.  Returns None
    when nothing matches.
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
      - locality_source: 'title' | 'snippet' | 'none'

    Order: title match, then snippet-body match (dateline removed), else
    Goa-wide.  A dateline alone never sets locality.
    """
    if places is None:
        places = load_places()
    dateline_place = extract_dateline(snippet, places)
    snippet_body = strip_dateline(snippet, places) if dateline_place else snippet

    name = _match_in_text(title, places)
    if name:
        return name, dateline_place, "title"
    name = _match_in_text(snippet_body, places)
    if name:
        return name, dateline_place, "snippet"
    return None, dateline_place, "none"


def _match_in_text(text: str, places: list[dict[str, Any]]) -> str | None:
    """Whole-word match of any place name/alias in text. Longest wins."""
    if not text:
        return None
    low = text.lower()
    best: str | None = None
    best_len = 0
    for p in places:
        candidates = [p["name"]] + p.get("aliases", [])
        for cand in candidates:
            if not cand:
                continue
            # whole-word match, case-insensitive
            if re.search(rf"\b{re.escape(cand)}\b", low, re.IGNORECASE):
                if len(cand) > best_len:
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
