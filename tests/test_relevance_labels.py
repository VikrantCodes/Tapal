"""Tests for the relevance filter, the gazetteer and the label engine."""

from __future__ import annotations

import pathlib

import pytest

from tapal import relevance
from tapal.mapview import _label_key, _place_labels, _spread_pins
from tapal.places import load_places, match_place_with_dateline
from tapal.relevance import is_goa_source, is_local_story

ROOT = pathlib.Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- relevance


@pytest.mark.parametrize(
    "title,snippet",
    [
        ("UK Probes Claims Of Passport Data Leak Involving Prince Harry",
         "The UK government has launched an investigation."),
        ("Punch, The Viral Baby Monkey, Dies At Japan Zoo",
         "Punch, the baby Japanese macaque, died at a zoo in Japan."),
        ("Gadi Eisenkot Becomes Israel's New Prime Minister",
         "Israel has witnessed a major political change."),
        ("Vandalur Tiger Escape: Tranquiliser Dart Fired",
         "Forest personnel fired a dart at the escaped tiger in Tamil Nadu."),
        ("Gujarat Police Arrest Developer For Running Cyber Centre",
         "Gujarat's Cyber Centre of Excellence in Gandhinagar has arrested a man."),
        ("Khan Sir Injured in Road Accident in Bihar",
         "Popular educator Faisal Khan was injured in Bihar."),
    ],
)
def test_off_topic_wire_stories_are_detected(title, snippet):
    local, reason = is_local_story(title, snippet, source="Herald Goa")
    assert local is False
    assert reason in ("non_goa_region", "wire_dateline")


@pytest.mark.parametrize(
    "title,snippet",
    [
        ("Goa receives 44,000 electoral roll revision forms",
         "Goa gets 44,000 electoral roll revision forms."),
        ("One-day winter session to ratify women's reservation Bill",
         "The Goa Assembly holds a one-day winter session."),
        ("Researchers urge night-time humidity monitoring to avert forest fires",
         "A study of Goa's March 2023 wildfires by BITS Pilani Goa researchers."),
        ("Budget Speech (English) 2016-17", "Budget Speech English Download."),
        ("IT Investment Policy 2015-20", "Information Technology Investment Policy."),
    ],
)
def test_goa_stories_stay_local(title, snippet):
    local, _reason = is_local_story(title, snippet, source="goa.gov.in")
    assert local is True


def test_goa_outlet_story_without_a_foreign_marker_is_local():
    """A Goa paper's own copy is local even when it names no place."""
    local, reason = is_local_story(
        "Sankalp Amonkar Backs Women's Reservation Bill",
        "Minister Sankalp Amonkar has expressed his support for the Bill.",
        source="Herald Goa",
    )
    assert local is True
    assert reason == "goa_source"


def test_common_english_words_are_not_foreign_markers():
    """'who' and 'us' are ordinary words and must not trip the filter."""
    local, _ = is_local_story(
        "Deputy Collector Death Case: Driver Released on Bail",
        "Driver Vinayak Naik, who was arrested, has been released on bail. "
        "He said the bull suddenly came in front of the car.",
        source="Herald Goa",
    )
    assert local is True


def test_a_matched_place_always_wins():
    local, reason = is_local_story(
        "Fire breaks out at a restaurant in Candolim",
        "A fire broke out at Candolim.",
        matched_place="Candolim",
    )
    assert local is True
    assert reason == "place"


def test_is_goa_source():
    assert is_goa_source("Herald Goa")
    assert is_goa_source("Times of India Goa")
    assert is_goa_source("goa.gov.in")
    assert not is_goa_source("The Hindu")
    assert not is_goa_source(None)


# ---------------------------------------------------------------- gazetteer


@pytest.mark.parametrize(
    "name",
    ["Mandovi Bridge", "Surla", "Calangute", "Mollem", "Sancoale",
     "Santa Cruz", "Fatorda", "Aldona", "Penha de Franca", "North Goa",
     "South Goa", "Bardez", "Salcete"],
)
def test_gazetteer_covers_the_missing_places(name):
    names = {p["name"] for p in load_places()}
    assert name in names


def test_gazetteer_places_have_coordinates():
    for place in load_places():
        if place["source"] != "curated":
            continue
        assert place["lat"] is not None and place["lon"] is not None
        assert 14.5 < place["lat"] < 16.0
        assert 73.0 < place["lon"] < 75.0


def test_taluka_names_resolve_to_localities():
    places = load_places()
    locality, _dateline, source = match_place_with_dateline(
        "Crime in Salcete rises", "", places
    )
    assert locality == "Salcete"
    assert source == "title"


def test_dateline_resolves_when_nothing_else_is_named():
    places = load_places()
    locality, dateline, source = match_place_with_dateline(
        "Rights panel asks Finance Secy to act",
        "NT Reporter Mapusa: The rights panel has asked the Secretary to act.",
        places,
    )
    assert locality == "Mapusa"
    assert dateline == "Mapusa"
    assert source == "dateline"


def test_an_explicit_place_beats_the_dateline():
    places = load_places()
    locality, dateline, source = match_place_with_dateline(
        "Fire breaks out at a restaurant in Candolim",
        "NT Reporter Panaji: A fire broke out at Candolim.",
        places,
    )
    assert locality == "Candolim"
    assert dateline == "Panaji"
    assert source == "title"


# ------------------------------------------------------------ label engine


def test_duplicate_labels_are_collapsed():
    candidates = [
        (1.0, 1.0, "Canacona", 1),
        (1.001, 1.001, "Canacona", 2),
        (1.002, 1.002, "CANACONA", 3),
        (2.0, 2.0, "Sanguem", 1),
        (2.001, 2.001, "Sanguem", 2),
    ]
    placed = _place_labels(candidates)
    texts = [t for _x, _y, t, _p in placed]
    assert texts == ["Canacona", "Sanguem"]
    assert len(texts) == len({_label_key(t) for t in texts})


def test_colliding_labels_are_separated():
    """Labels are boxes: overlapping boxes are nudged, never stacked."""
    candidates = [
        (1.0, 1.0, "North Goa", 0),
        (1.01, 1.01, "Mapusa", 2),
        (5.0, 5.0, "Bicholim", 2),
    ]
    placed = _place_labels(candidates)
    texts = [t for _x, _y, t, _p in placed]
    assert "North Goa" in texts
    assert "Bicholim" in texts
    # The two close labels end up apart.
    north = [p for p in placed if p[2] == "North Goa"][0]
    mapusa = [p for p in placed if p[2] == "Mapusa"][0]
    assert abs(north[0] - mapusa[0]) + abs(north[1] - mapusa[1]) > 0.02


def test_pins_are_spread_apart():
    points = [(1.0, 1.0), (1.005, 1.004), (3.0, 3.0)]
    spread = _spread_pins(points)
    distance = (
        (spread[0][0] - spread[1][0]) ** 2 + (spread[0][1] - spread[1][1]) ** 2
    ) ** 0.5
    assert distance > 0.02
    # A pin that is already clear is not moved.
    assert spread[2] == points[2]


def test_label_key_normalises_case_and_punctuation():
    assert _label_key("Penha-de-Franca") == _label_key("penha de franca")
    assert _label_key("North Goa") == "northgoa"


# ------------------------------------------------------------------- store


def test_store_filters_local_only(tmp_path, monkeypatch):
    from tapal.store import clean_and_store, get_articles

    db = tmp_path / "a.db"
    monkeypatch.setenv("DB_PATH", str(db))
    clean_and_store(
        [
            {
                "title": "Fire breaks out at a restaurant in Candolim",
                "snippet": "A fire broke out at Candolim.",
                "link": "https://x/1", "source": "Herald Goa",
                "category": "accident", "locality": "Candolim",
                "taluka": "Bardez", "district": "North Goa",
                "sentiment": 0, "published": "2026-12-11 10:00:00",
            },
            {
                "title": "Japan zoo monkey dies",
                "snippet": "A macaque died at a zoo in Japan.",
                "link": "https://x/2", "source": "Herald Goa",
                "category": "other", "locality": "Goa-wide",
                "taluka": None, "district": None,
                "sentiment": 0, "published": "2026-12-11 11:00:00",
            },
        ]
    )
    everything = get_articles()
    local = get_articles(local_only=True)
    assert len(everything) == 2
    assert len(local) == 1
    assert "Candolim" in set(local["locality"])
    assert "is_local" in everything.columns
    assert "relevance" in everything.columns
