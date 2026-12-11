"""Keyword rules mapping title+snippet to a news category (no LLM).

Each keyword is matched as a whole word (case-insensitive) via word boundaries,
so generic substrings (e.g. ``crime`` inside ``crimean``) do not false-positive.
Ordered: the category with the most keyword matches wins; ties broken by the
order listed here.
"""

from __future__ import annotations

import re
from typing import Any

# Ordered: first listed wins ties. Keywords matched case-insensitively as whole
# words (\\b boundaries).
RULES: list[tuple[str, list[str]]] = [
    ("crime", ["police", "arrested", "murder", "theft", "stalking"]),
    ("accident", ["accident", "crash", "collision", "drown", "died"]),
    ("govt_scheme", ["scheme", "subsidy", "yojana", "notice", "tender", "policy"]),
    ("tourism", ["beach", "shack", "tourist"]),
    ("environment", ["wildlife", "tiger", "forest", "habitat", "wetland",
                     "pollution", "emission", "sanctuary", "biodiversity",
                     "plastic", "wildlife sanctuary", "wildlife census"]),
    ("weather", ["rain", "monsoon", "flood"]),
    ("politics", ["bjp", "congress", "mla", "election", "minister"]),
    ("economy", ["bank", "cooperative", "business", "trade", "tariff", "export",
                 "import", "gst", "market", "investment", "pact", "economy"]),
    ("civic", ["water", "power", "road", "garbage", "panchayat", "shutdown",
               "municipal", "corporation", "electricity", "supply"]),
    ("culture_sports", ["isl", "football", "cricket", "final", "tournament", "musical", "festival", "fair", "match", "cup"]),
]

DEFAULT = "other"

_COMPILED: list[tuple[str, list[re.Pattern[str]]]] = [
    (cat, [re.compile(rf"\b{re.escape(kw)}\b", re.IGNORECASE) for kw in keywords])
    for cat, keywords in RULES
]

SENTIMENT_NEG = [
    "died", "death", "kill", "murder", "fatal", "crash", "collision", "drown",
    "accident", "clash", "raid", "theft", "arrest", "stalking", "protest",
    "ban", "collapse", "fire", "flood", "injured", "killed",
]
SENTIMENT_POS = [
    "launch", "opens", "welcome", "inaugurat", "scheme", "subsidy",
    "festival", "fair", "award", "win", "approved", "grant",
]


def sentiment(title: str = "", snippet: str = "") -> int:
    """Rule-based sentiment: -1 negative, 0 neutral, 1 positive."""
    text = f"{title or ''} {snippet or ''}".lower()
    neg = any(w in text for w in SENTIMENT_NEG)
    pos = any(w in text for w in SENTIMENT_POS)
    if neg and not pos:
        return -1
    if pos and not neg:
        return 1
    return 0


def classify(title: str = "", snippet: str = "") -> str:
    """Return the best-matching category for title+snippet, or 'other'.

    Each keyword counts once per category; the category with the most matches
    wins, ties broken by RULES order. Case-insensitive whole-word match.
    """
    text = f"{title or ''} {snippet or ''}".lower()
    best_cat = DEFAULT
    best_count = 0
    for cat, patterns in _COMPILED:
        count = sum(1 for pat in patterns if pat.search(text))
        if count > best_count:
            best_count = count
            best_cat = cat
    return best_cat if best_count > 0 else DEFAULT


def categories() -> list[str]:
    """Ordered list of supported categories."""
    return [cat for cat, _ in RULES]
