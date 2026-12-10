"""Keyword rules mapping title+snippet to a news category (no LLM)."""

from __future__ import annotations

# Ordered: first listed wins ties. Keywords matched case-insensitively as substrings.
RULES: list[tuple[str, list[str]]] = [
    ("crime", ["police", "arrested", "murder", "theft", "stalking"]),
    ("accident", ["accident", "crash", "collision", "drown", "died"]),
    ("govt_scheme", ["scheme", "subsidy", "yojana", "notice", "tender", "policy"]),
    ("civic", ["water", "power", "road", "garbage", "panchayat", "shutdown"]),
    ("tourism", ["beach", "shack", "tourist"]),
    ("weather", ["rain", "monsoon", "flood"]),
    ("politics", ["bjp", "congress", "mla", "election", "minister"]),
    ("economy", ["bank", "cooperative", "business"]),
]

DEFAULT = "other"


def classify(title: str = "", snippet: str = "") -> str:
    """Return the best-matching category for title+snippet, or 'other'.

    Each keyword counts once per category; the category with the most matches wins,
    ties broken by RULES order. Case-insensitive substring match.
    """
    text = f"{title or ''} {snippet or ''}".lower()
    best_cat = DEFAULT
    best_count = 0
    for cat, keywords in RULES:
        count = sum(1 for kw in keywords if kw in text)
        if count > best_count:
            best_count = count
            best_cat = cat
    return best_cat if best_count > 0 else DEFAULT
