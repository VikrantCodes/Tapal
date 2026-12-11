"""Place matching: load curated data/places.json plus data/places_villages.json.

Curated places win over village duplicates on name conflicts.  Matching is
whole-word, case-insensitive, longest-alias-first.  Village names shorter than
4 characters and common English words are skipped so generic tokens never
become false localities.

Every place dict carries: name, aliases, taluka, district, lat, lon, source
('curated' | 'villages').
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from tapal.config import GOA_LAT_MAX, GOA_LAT_MIN, GOA_LON_MAX, GOA_LON_MIN, PLACES_PATH

_PLACES_CACHE: list[dict[str, Any]] | None = None

# Common English words that must never be treated as a Goa locality, even when
# they pass the length filter.
COMMON_ENGLISH_WORDS = {
    "the", "and", "or", "but", "if", "then", "else", "when", "where", "why",
    "how", "what", "which", "who", "whom", "this", "that", "these", "those",
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us",
    "them", "my", "your", "his", "her", "its", "our", "their",
    "news", "today", "goa", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "as",
}

# Tokens that may introduce a dateline. Only these, followed immediately by a
# KNOWN place name (whole word), count as a dateline.  A dateline alone never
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


def _load_curated(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    out: list[dict[str, Any]] = []
    for p in data.get("places", []):
        name = (p.get("name") or "").strip()
        if not name:
            continue
        aliases = [a.strip() for a in (p.get("aliases") or []) if a and a.strip()]
        out.append(
            {
                "name": name,
                "aliases": aliases,
                "taluka": p.get("taluka"),
                "district": p.get("district"),
                "lat": p.get("lat"),
                "lon": p.get("lon"),
                "source": "curated",
            }
        )
    return out


def _load_villages(path: str) -> list[dict[str, Any]]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    out: list[dict[str, Any]] = []
    for p in data.get("places", []):
        name = (p.get("name") or "").strip()
        if not name or len(name) < 4:
            continue
        if name.lower() in COMMON_ENGLISH_WORDS:
            continue
        out.append(
            {
                "name": name,
                "aliases": [],
                "taluka": p.get("taluka"),
                "district": p.get("district"),
                "lat": p.get("lat"),
                "lon": p.get("lon"),
                "source": "villages",
            }
        )
    return out


def load_places(
    curated_path: str = PLACES_PATH, villages_path: str | None = None
) -> list[dict[str, Any]]:
    """Return merged place list: curated first, then villages.

    Curated wins when a village shares a curated name.  Village names shorter
    than 4 chars and common English words are excluded.
    """
    global _PLACES_CACHE
    if _PLACES_CACHE is None:
        curated = _load_curated(curated_path)
        if villages_path is None:
            villages_path = os.path.join(
                os.path.dirname(os.path.abspath(curated_path)), "places_villages.json"
            )
        villages = _load_villages(villages_path)
        curated_names = {p["name"].lower() for p in curated}
        merged = list(curated)
        for p in villages:
            if p["name"].lower() not in curated_names:
                merged.append(p)
                curated_names.add(p["name"].lower())
        _PLACES_CACHE = merged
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
    name or None.  A dateline alone never sets locality.
    """
    if not snippet:
        return None
    if places is None:
        places = load_places()
    m = _dateline_regex(places).match(snippet)
    if not m:
        return None
    body = m.group(0)
    for t in DATELINE_TOKENS:
        if body.lower().startswith(t.lower()):
            rest = body[len(t):].strip()
            break
    else:
        rest = body
    rest = rest.rstrip(": ").strip()
    place_set = {p["name"] for p in places if p.get("name")}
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
      - locality_source: 'title' | 'snippet' | 'dateline' | 'none'

    Order: title match, then snippet-body match (dateline removed), then the
    dateline place itself.  A dateline is the newsroom's own statement of where
    the story happened, so when nothing else is named it is the best locality
    available - it just must never override an explicit place in the text.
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
    if dateline_place:
        return dateline_place, dateline_place, "dateline"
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
