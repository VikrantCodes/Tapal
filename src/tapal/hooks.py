"""Hook lines: one short, precise line per article.

A hook is the smallest useful piece of context for a headline: what happened,
where, and why it matters.  Hooks are built from the richest safe source
available and always capped so the feed stays scannable.

Sources, in priority order:
  1. a validated LLM summary (``summary_source == 'llm'``)
  2. the first sentence of the article snippet
  3. a compressed form of the headline

Every candidate passes through :func:`tapal.llm.is_safe_summary` so a prompt
or reasoning echo can never reach the UI.
"""

from __future__ import annotations

import re

from tapal.llm import is_safe_summary

HOOK_MAX_CHARS = 132
HOOK_MAX_WORDS = 22

# Leading noise that adds nothing to a hook line.
_BOILERPLATE = re.compile(
    r"^(?:according to (?:the )?(?:report|reports|source|sources|official|officials)"
    r"|reportedly|it (?:is|was) (?:reported|reportedly said|said)"
    r"|the (?:report|reports|statement|press release) (?:said|states|stated)"
    r"|sources said|reported|breaking)\b[:\s-]*",
    flags=re.I,
)

# Editorial fillers that make a headline wordy without adding information.
_FILLERS = (
    "allegedly", "reportedly", "apparently", "in a major development",
    "in a significant development", "it has been reported that",
    "sources confirmed that", "the incident took place",
)


def _collapse(text: str) -> str:
    return " ".join((text or "").strip().split())


def _strip_fillers(text: str) -> str:
    out = text
    for filler in _FILLERS:
        out = re.sub(re.escape(filler), "", out, flags=re.I)
    return _collapse(out)


def _first_sentence(text: str) -> str:
    """First sentence of text, tolerant of abbreviations and no terminal dot."""
    t = _collapse(text)
    if not t:
        return ""
    match = re.search(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", t)
    if match:
        return t[: match.start()].strip()
    return t.strip()


def _ensure_stop(text: str) -> str:
    t = _collapse(text)
    if not t:
        return ""
    if t[-1] not in ".!?…":
        t += "."
    return t


# Words that read as broken when a sentence is cut just after them.
_DANGLING = {
    "a", "an", "the", "and", "or", "but", "nor", "so", "yet", "if", "then",
    "than", "as", "because", "while", "when", "where", "which", "who", "whose",
    "that", "to", "for", "with", "without", "from", "by", "of", "in", "on",
    "at", "after", "before", "during", "over", "under", "into", "onto", "about",
    "against", "among", "between", "through", "upon", "within", "across",
    "towards", "toward", "onto", "off", "per", "via", "plus",
}


def _drop_dangling(text: str) -> str:
    """Remove a trailing function word left hanging by a cut."""
    words = text.rstrip(" .,;:…").split()
    if len(words) > 3 and words[-1].lower() in _DANGLING:
        words = words[:-1]
    return " ".join(words)


def _cap(text: str, max_chars: int = HOOK_MAX_CHARS, max_words: int = HOOK_MAX_WORDS) -> str:
    """Cap a hook by words first, then characters, on a word boundary.

    A hook that is cut mid-sentence reads as broken, so a full sentence is
    preferred: if the text has a sentence end inside the limit, the hook
    stops there instead of trailing off.  A cut that would leave a
    preposition or a conjunction hanging is pulled back a word.
    """
    t = _collapse(text)
    if not t:
        return ""
    words = t.split()
    if len(words) > max_words:
        t = " ".join(words[:max_words]).rstrip(",;:")
        t = _ensure_stop(t)
    if len(t) > max_chars:
        # Prefer a sentence boundary inside the limit.
        window = t[:max_chars]
        boundary = max(window.rfind(". "), window.rfind("! "), window.rfind("? "))
        if boundary >= max_chars // 3:
            t = window[: boundary + 1].strip()
        else:
            t = window.rsplit(" ", 1)[0].rstrip(",;:-")
            t = _drop_dangling(t)
            t = t.rstrip(".") + "…"
    else:
        # Even an uncut hook can end on a preposition.
        cleaned = _drop_dangling(t)
        if cleaned != t:
            t = _ensure_stop(cleaned)
    return t


def safe_summary(summary: str | None, source: str | None) -> str:
    """Return a summary only when it is LLM-sourced and passes validation."""
    if source != "llm" or not summary:
        return ""
    if not is_safe_summary(summary):
        return ""
    return _collapse(summary)


_BYLINE = re.compile(
    r"\s*\b(?:NT\s+Reporter|PTI|ANI|IANS|AP|Reuters|AFP|Bloomberg)\b\s+"
    r"([A-Z][A-Za-z]+)"
)

_PLACE_NAMES: list[str] | None = None


def _known_places() -> set[str]:
    """The place names, lowercased, for spotting a byline."""
    global _PLACE_NAMES
    if _PLACE_NAMES is None:
        try:
            from tapal.places import load_places

            _PLACE_NAMES = {p["name"].lower() for p in load_places()}
        except Exception:  # noqa: BLE001
            _PLACE_NAMES = set()
    return set(_PLACE_NAMES)


def _strip_byline(text: str) -> str:
    """Remove a newsroom byline that sits inside the snippet.

    Some sources put the byline in the middle of the text - "Men's U-23
    Cricket NT Reporter Panaji Goa fell 11 runs" - so stripping only a
    leading dateline leaves the byline in the middle of every hook.
    """
    if not text:
        return text
    places = _known_places()
    if not places:
        return text

    def _replace(match: re.Match) -> str:
        place = match.group(1)
        if place.lower() in places:
            return " "
        return match.group(0)

    cleaned = _BYLINE.sub(_replace, text)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def hook_line(
    article: dict,
    max_chars: int = HOOK_MAX_CHARS,
    max_words: int = HOOK_MAX_WORDS,
) -> str:
    """Return a short hook line for an article row.

    Accepts a mapping (pandas ``Series`` works too) with optional
    ``summary``/``summary_source``/``snippet``/``title`` keys.
    """
    summary = safe_summary(article.get("summary"), article.get("summary_source"))
    if summary:
        return _cap(_strip_fillers(summary), max_chars, max_words)

    snippet = _collapse(_strip_byline(article.get("snippet") or ""))
    if snippet:
        sentence = _first_sentence(snippet)
        sentence = _BOILERPLATE.sub("", sentence)
        if sentence:
            return _cap(_ensure_stop(_strip_fillers(sentence)), max_chars, max_words)

    title = _collapse(article.get("title") or "")
    if title:
        return _cap(title, max_chars, max_words)
    return ""


def hook_map(articles, max_chars: int = HOOK_MAX_CHARS) -> dict[int, str]:
    """Map article id -> hook line for a list/iterable of article rows."""
    out: dict[int, str] = {}
    for row in articles:
        try:
            rid = int(row.get("id"))
        except (TypeError, ValueError):
            continue
        out[rid] = hook_line(row, max_chars=max_chars)
    return out
