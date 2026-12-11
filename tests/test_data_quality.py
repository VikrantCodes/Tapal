"""Tests for the data-quality fixes found by the data crawl."""

from __future__ import annotations

import pathlib

import pytest

from tapal import app as tapal_app
from tapal.hooks import _cap, hook_line

ROOT = pathlib.Path(__file__).resolve().parent.parent


# ------------------------------------------------------- missing coordinates


def test_a_missing_coordinate_is_not_mistaken_for_a_pin():
    """pandas returns NaN for a missing coordinate, and NaN is not None."""
    assert tapal_app._is_missing(None) is True
    assert tapal_app._is_missing(float("nan")) is True
    assert tapal_app._is_missing(15.49) is False
    assert tapal_app._is_missing("15.49") is False


def test_a_card_without_coordinates_says_so():
    """A statewide story must not look pinned or offer a map action."""
    source = (ROOT / "src" / "tapal" / "app.py").read_text()
    assert "No map pin" in source
    assert "No pin" in source
    # The map action is only offered when there is something to show.
    assert "if has_pin:" in source


# ------------------------------------------------------------- card markup


def test_the_card_markup_is_not_an_indented_markdown_block():
    """Streamlit turns an indented tag on its own line into a code block."""
    source = (ROOT / "src" / "tapal" / "app.py").read_text()
    card = source[source.index("def _story_card("):source.index("def _select_article(")]
    # The fragments are joined in Python rather than indented into a
    # triple-quoted block.
    assert "card_html" in card
    assert "foot_parts" in card
    # No lone interpolated tag on its own line.
    for line in card.splitlines():
        stripped = line.strip()
        assert not (stripped.startswith("{") and stripped.endswith("}"))


# ------------------------------------------------------------ demo records


def test_a_demo_record_is_recognised():
    """The sample data marks its rows with the source and the title."""
    assert tapal_app._is_demo_record({"source": "Tapal Demo", "title": "Anything"}) is True
    assert tapal_app._is_demo_record({"source": "Herald Goa", "title": "Demo: x"}) is True
    assert tapal_app._is_demo_record(
        {"source": "Herald Goa", "title": "Real story"}
    ) is False


# ------------------------------------------------------------------ dates


def test_a_date_only_publication_shows_the_date_not_midnight():
    """The government portal publishes dates only; midnight is invented."""
    assert tapal_app._has_time("2026-12-11") is False
    assert tapal_app._has_time("2026-12-11 09:30:00") is True
    assert tapal_app._has_time("2026-12-11T09:30:00") is True
    assert tapal_app._has_time(None) is False
    assert tapal_app._relative_time("2026-12-11") == "11 Dec"
    # A real timestamp still gets the relative form.
    assert tapal_app._relative_time("2026-12-11 09:30:00") != "11 Dec"


# ------------------------------------------------------------- summaries


def test_a_long_hook_stops_at_a_sentence_boundary():
    text = ("The Goa government launched a water supply scheme for farmers in Quepem. "
            "Work begins next month and will cover twelve villages across the taluka.")
    assert len(text) > 132
    capped = _cap(text)
    # It ends on the sentence, not in the middle of the second one.
    assert capped.endswith("Quepem.")
    assert "next month" not in capped


def test_a_hook_without_a_sentence_boundary_ends_on_a_word():
    text = ("The Goa government launched a water supply scheme for farmers in Quepem "
            "today after a long delay caused by paperwork and approvals across the state")
    assert len(text) > 132
    capped = _cap(text)
    assert not capped.endswith(" ")
    # It ends on a complete word, marked with a full stop or an ellipsis.
    assert capped.endswith("…") or capped.endswith(".")
    assert not capped.rstrip("…. ").endswith("paperwo")


# --------------------------------------------------------------- relevance


def test_the_briefing_and_the_pulse_exclude_the_wire_copy():
    """The local-news surfaces must not include off-topic stories."""
    brief = (ROOT / "src" / "tapal" / "brief.py").read_text()
    assert "local_only=True" in brief
    insights = (ROOT / "src" / "tapal" / "insights.py").read_text()
    assert insights.count("COALESCE(is_local, 1) = 1") >= 5


def test_the_counts_name_the_local_population():
    """The geocoding figure is measured against the local stories."""
    insights = (ROOT / "src" / "tapal" / "insights.py").read_text()
    assert "local_geocoded_pct" in insights
    assert "local_located" in insights


# -------------------------------------------------------------- encoding


def test_the_fetchers_decode_utf8():
    """A page without a charset header was decoded as Latin-1."""
    base = (ROOT / "src" / "tapal" / "scrapers" / "base.py").read_text()
    assert 'resp.encoding = "utf-8"' in base
