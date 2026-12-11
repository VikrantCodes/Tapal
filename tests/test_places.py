"""Places tests."""

from __future__ import annotations

from tapal.places import load_places, match_place, place_by_name, reset_places_cache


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
