"""Places tests."""

from __future__ import annotations

from tapal.places import (
    extract_dateline,
    load_places,
    match_place,
    match_place_with_dateline,
    place_by_name,
    reset_places_cache,
    strip_dateline,
)


def test_match_place_by_name_and_alias():
    places = load_places()
    assert match_place("News from Panaji today", "", places) == "Panaji"
    assert match_place("Panjim traffic update", "", places) == "Panaji"  # alias
    assert match_place("Margao fair opens", "", places) == "Margao"
    assert match_place("Vasco da Gama port", "", places) == "Vasco da Gama"


def test_match_place_none():
    places = load_places()
    assert match_place("Mumbai rains heavy", "", places) is None
    assert match_place("", "", places) is None
    # snippet-only match when title is empty
    assert match_place("", "News from Panaji today", places) == "Panaji"


def test_extract_dateline():
    places = load_places()
    assert extract_dateline("NT Reporter Panaji: The rights panel acted.", places) == "Panaji"
    assert extract_dateline("Margao — The fair opened today.", places) is None  # em-dash not a token
    assert extract_dateline("Reporter Vasco: crime rising.", places) is None  # Reporter alone not a token
    assert extract_dateline("Staff Reporter Margao The annual fair began.", places) == "Margao"
    assert extract_dateline("PTI Panaji The government acts.", places) == "Panaji"
    assert extract_dateline("IANS Panaji New factory opens.", places) == "Panaji"
    assert extract_dateline("HNN Mapusa Road work starts.", places) == "Mapusa"
    assert extract_dateline("TNN Ponda Water scheme launched.", places) == "Ponda"
    assert extract_dateline("No dateline here, just news.", places) is None
    assert extract_dateline("", places) is None


def test_strip_dateline():
    places = load_places()
    assert strip_dateline("NT Reporter Panaji: The rights panel acted.", places) == "The rights panel acted."
    assert strip_dateline("Staff Reporter Margao The annual fair began.", places) == "The annual fair began."
    assert strip_dateline("No dateline here.", places) == "No dateline here."


def test_match_place_with_dateline_stays_goa_wide():
    """Title has no place, snippet body has no place -> Goa-wide, dateline recorded."""
    places = load_places()
    locality, dateline, source = match_place_with_dateline(
        "Rights panel asks Finance Secy to act against arbitrary pension recoveries",
        "NT Reporter Panaji: The rights panel has asked the Finance Secretary to act.",
        places,
    )
    assert locality is None
    assert dateline == "Panaji"
    assert source == "none"


def test_match_place_with_dateline_title_wins():
    """Title names a place -> title locality, dateline recorded separately. MargaoFeast != Margao."""
    places = load_places()
    locality, dateline, source = match_place_with_dateline(
        "Margao fair opens, stall owners told to stay within allotted spaces",
        "NT Reporter Margao The annual MargaoFeast Fair began yesterday.",
        places,
    )
    assert locality == "Margao"   # via title
    assert dateline == "Margao"   # dateline recorded separately
    assert source == "title"


def test_place_by_name():
    places = load_places()
    p = place_by_name("Canacona", places)
    assert p is not None and p["district"] == "South Goa"


def test_places_count_and_bounds():
    places = load_places()
    assert len(places) == 25
    names = {p["name"] for p in places}
    assert {"Panaji", "Margao", "Vasco da Gama", "Mapusa", "Ponda"} <= names
    talukas = {p["taluka"] for p in places}
    assert {"Tiswadi", "Salcete", "Mormugao", "Bardez", "Ponda", "Canacona", "Quepem", "Bicholim", "Pernem", "Sanguem", "Dharbandora", "Sattari"} <= talukas
    reset_places_cache()
