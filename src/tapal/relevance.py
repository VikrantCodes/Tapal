"""Is this story about Goa?

Goan news portals republish national and international wire copy.  Those
stories cannot be pinned on the Goa map and they crowd out the local feed, so
they are detected and tagged instead of being silently mixed in.

The rule is deliberately conservative: a story counts as local when it names a
Goa place or taluka, or when it carries an unmistakably Goan marker.  Only a
story with none of those is treated as off-topic wire copy.
"""

from __future__ import annotations

import re

# Phrases that only ever appear in Goa reporting.
GOA_MARKERS = (
    "goa", "goan", "goa-wide", "goa assembly", "goa police", "goa govt",
    "goa government", "goa state", "goa congress", "goa bjp", "goa cm",
    "goa health", "goa tourism", "goa election", "goa tmc", "goa mines",
    "goa municipal", "goa corporation", "goa housing board", "goa fire service",
    "goa electricity", "goa power", "goa water", "goa traffic", "goa police station",
    "mandovi", "zuari", "mormugao port", "dabolim airport", "goa university",
    "goa institute", "konkani", "kokbor", "tapi", "ganpatipule", "goa high court",
    "goa assembly constituency", "goa panchayat", "village panchayat goa",
    "taluka panchayat goa", "goa foundation", "goa education", "goa fisheries",
)

# Outlets that publish Goa news.  Their copy counts as local unless it
# explicitly names another country or Indian state.
GOA_SOURCES = (
    "herald goa", "times of india goa", "goa.gov.in", "navhind times",
    "the goan", "pragati", "goa 365", "goahead", "goa news", "dabolim",
    "goa first", "gasetteer", "the navhind times",
)

# Datelines and country markers typical of international wire copy.
FOREIGN_MARKERS = (
    "israel", "jerusalem", "gaza", "west bank", "ukraine", "moscow", "kremlin",
    "beijing", "shanghai", "tokyo", "japan", "korea", "seoul",
    "iran", "tehran", "syria", "dubai", "abu dhabi", "qatar", "egypt",
    "turkey", "ankara", "greece", "athens", "rome", "italy", "france", "paris",
    "germany", "berlin", "london", "united kingdom", "britain", "wales",
    "scotland", "ireland", "dublin", "netherlands", "amsterdam",
    "sweden", "norway", "denmark", "finland", "poland", "spain", "portugal",
    "madrid", "barcelona", "switzerland", "austria", "belgium", "canada",
    "toronto", "ottawa", "australia", "sydney", "melbourne", "new zealand",
    "brazil", "argentina", "mexico", "nigeria", "kenya", "south africa",
    "washington", "new york", "california", "texas", "chicago", "los angeles",
    "boston", "seattle", "washington dc", "pittsburgh", "detroit",
    "european union", "brussels", "strasbourg",
    "pakistan", "bangladesh", "sri lanka", "nepal", "myanmar", "vietnam",
    "thailand", "indonesia", "philippines", "malaysia", "singapore",
    "hong kong", "saudi", "israeli", "ukrainian", "russian",
    # Short markers need a word boundary, handled by _contains.  Only
    # unambiguous abbreviations belong here: "who", "un" and "us" are ordinary
    # English words and would fire on any sentence.
    "uk", "uae", "usa", "nato", "imf", "unsc", "g7", "g20",
)

# Indian states and cities outside Goa, used as national-wire markers.
NON_GOA_INDIA = (
    "maharashtra", "karnataka", "kerala", "keralam", "tamil nadu", "tamilnadu",
    "andhra pradesh", "telangana", "odisha", "orissa", "bihar", "jharkhand",
    "uttar pradesh", "rajasthan", "gujarat", "punjab", "haryana", "himachal",
    "uttarakhand", "chhattisgarh", "madhya pradesh", "assam", "manipur",
    "meghalaya", "mizoram", "nagaland", "tripura", "arunachal", "sikkim",
    "ahmedabad", "surat", "pune", "nagpur", "bengaluru",
    "bangalore", "mysuru", "mysore", "hyderabad", "chennai", "madras",
    "kolkata", "calcutta", "patna", "lucknow", "jaipur",
    "bhopal", "indore", "bhubaneswar", "cuttack", "guwahati", "imphal",
    "shillong", "kochi", "cochin", "thiruvananthapuram", "trivandrum",
    "madurai", "coimbatore", "salem", "tiruchirappalli", "trichy", "vellore",
    "kanpur", "agra", "varanasi", "gorakhpur", "chandigarh", "dehradun",
    "shimla", "raipur", "ranchi", "jamshedpur", "dhanbad",
    "new delhi", "noida", "gurugram", "gurgaon", "faridabad", "ghaziabad",
    "vandalur", "salem district", "erode",
)

# A story that names one of these places as its dateline and no Goa place.
WIRE_DATELINE = re.compile(
    r"^\s*(?:PTI/ANI|PTI|ANI|AP|IANS|PTI IANS|Reuters|Bloomberg|AFP|Xinhua)"
    r"\s*/?\s*[A-Z][A-Za-z ]{1,24}",
    re.IGNORECASE,
)


def _contains(low: str, marker: str) -> bool:
    """Marker present in the text. Short markers need a word boundary."""
    if len(marker) <= 4 and " " not in marker:
        return re.search(rf"\b{re.escape(marker)}\b", low) is not None
    return marker in low


def _has_goa_marker(text: str) -> bool:
    low = text.lower()
    return any(_contains(low, marker) for marker in GOA_MARKERS)


def _has_foreign_marker(text: str) -> bool:
    low = text.lower()
    return any(_contains(low, marker) for marker in FOREIGN_MARKERS + NON_GOA_INDIA)


def is_goa_source(source: str | None) -> bool:
    """True when the outlet itself is a Goa publication."""
    if not source:
        return False
    low = source.strip().lower()
    if "goa" in low:
        return True
    return any(name in low for name in GOA_SOURCES)


def is_local_story(
    title: str = "",
    snippet: str = "",
    places: list | None = None,
    matched_place: str | None = None,
    source: str | None = None,
) -> tuple[bool, str]:
    """Decide whether a story is about Goa.

    Returns ``(is_local, reason)``.  ``reason`` explains the decision and is
    stored with the article so the dashboard can label it.

    A story is local when it names a Goa place, carries an unmistakably Goan
    marker, or comes from a Goa outlet and names no other region.  Everything
    else is treated as national or international wire copy.
    """
    from tapal.places import match_place_with_dateline

    text = f"{title or ''} {snippet or ''}".strip()
    if not text:
        return True, "empty"

    if matched_place is None:
        matched_place, _dateline, _source = match_place_with_dateline(
            title, snippet, places
        )

    if matched_place:
        return True, "place"
    if _has_goa_marker(text):
        return True, "goa_marker"

    # A wire dateline or an explicit other-country marker means off-topic,
    # even when the outlet is a Goa paper.
    if WIRE_DATELINE.match(snippet or ""):
        return False, "wire_dateline"
    if _has_foreign_marker(text):
        return False, "non_goa_region"

    if is_goa_source(source):
        return True, "goa_source"
    return False, "no_goa_signal"


def relevance_label(reason: str) -> str:
    """A short, human-readable label for the relevance decision."""
    return {
        "place": "Goa place matched",
        "goa_marker": "Goa reference",
        "goa_source": "Goa outlet",
        "wire_dateline": "wire copy",
        "non_goa_region": "non-Goa region",
        "no_goa_signal": "no Goa signal",
        "empty": "empty",
    }.get(reason, reason)
