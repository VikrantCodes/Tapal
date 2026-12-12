"""Tests for the defects the component-wise crawl found."""

from __future__ import annotations

import pathlib

import pytest

from tapal.hooks import _strip_byline, hook_line

ROOT = pathlib.Path(__file__).resolve().parent.parent
APP = (ROOT / "src" / "tapal" / "app.py").read_text()
BRIDGE = (ROOT / "src" / "tapal" / "bridge.py").read_text()


# ------------------------------------------------------------------ byline


def test_a_byline_inside_the_snippet_is_removed():
    """Some sources put the byline in the middle of the text."""
    text = (
        "Men's U-23 Cricket NT Reporter Panaji Goa fell 11 runs short "
        "against Puducherry"
    )
    cleaned = _strip_byline(text)
    assert "NT Reporter" not in cleaned
    assert "Panaji" not in cleaned
    assert cleaned.startswith("Men's U-23 Cricket Goa fell 11 runs")


def test_the_byline_stripper_leaves_ordinary_text_alone():
    text = "The Goa government said the scheme would cover twelve villages."
    assert _strip_byline(text) == text


def test_the_hook_has_no_byline():
    article = {
        "title": "Yash's 65 goes in vain",
        "snippet": (
            "Men's U-23 Cricket NT Reporter Panaji Goa fell 11 runs short "
            "against Puducherry in the Men's Under-23 State Trophy."
        ),
        "summary": "",
        "summary_source": "none",
    }
    line = hook_line(article)
    assert "NT Reporter" not in line
    assert "Panaji" not in line


# ------------------------------------------------------------------ counts


def test_counts_are_pluralised_correctly():
    assert '"1 story"' not in APP  # the helper handles it, not a literal
    assert "def _plural(" in APP
    assert '_plural(len(sub), "story", "stories")' in APP


def test_the_count_follows_a_selected_place():
    """Selecting a place narrows the list, so the count must follow."""
    assert 'shown = int((df["locality"] == selected).sum())' in APP
    assert "_render_filter_chips(shown, total_local, df, snapshot)" in APP


# ------------------------------------------------------------------ labels


def test_the_dropdowns_have_distinct_names():
    """Five selectboxes all had a dropdown button labelled "Open"."""
    assert "labelDropdowns" in BRIDGE
    assert '"Open " + name' in BRIDGE
    assert "labelDropdowns();" in BRIDGE
