"""Tests for the polish pass: strokes, the pulse and the counters."""

from __future__ import annotations

import pathlib

import pytest

from tapal import app as tapal_app
from tapal.hooks import _cap, _drop_dangling
from tapal.mapview import goa_map_figure
from tapal.theme import DARK, LIGHT

ROOT = pathlib.Path(__file__).resolve().parent.parent

PLACES = {"Panaji": (15.4909, 73.8278)}
COUNTS = {"Panaji": 4}
COLOURS = {"Panaji": "#22c55e"}
HOVER = {"Panaji": "4 articles"}


def _figure(dark=True, selected=None):
    return goa_map_figure(
        {}, {}, COUNTS, COLOURS, HOVER,
        {"Panaji": PLACES["Panaji"][0]}, {"Panaji": PLACES["Panaji"][1]},
        selected_locality=selected,
        dark_mode=dark,
    )


# ----------------------------------------------------------------- strokes


def test_the_boundary_strokes_are_hairlines():
    """The land extrusion used to stack nine borders on the outline."""
    for theme in (DARK, LIGHT):
        assert theme.state_stroke_width <= 1.0
        assert theme.coast_width <= 1.2
        assert theme.district_width <= 1.2
        assert theme.taluka_width <= 0.9


def test_the_extrusion_slices_are_fill_only():
    """Stroking every slice is what made the outline heavy."""
    source = (ROOT / "src" / "tapal" / "mapview.py").read_text()
    slice_block = source[source.index("for i in range(EXTRUSION_SLICES"):]
    slice_block = slice_block[:slice_block.index("# One hairline outlines")]
    assert "line=dict(width=0)" in slice_block
    assert "line=dict(color=theme.land_edge" not in slice_block


def test_the_coastline_is_not_a_solid_cut_out():
    """A full-contrast line read as a cut-out on the opposite theme."""
    source = (ROOT / "src" / "tapal" / "mapview.py").read_text()
    assert "_rgba(theme.coast, 0.55)" in source
    assert "line=dict(color=theme.coast, width=2.0)" not in source


def test_both_themes_stroke_the_boundaries_differently():
    assert DARK.state_stroke != LIGHT.state_stroke
    assert DARK.district_line != LIGHT.district_line


# ------------------------------------------------------------------- pulse


def test_the_pulse_never_touches_the_axes():
    """A Plotly.animate call resets the axes and loses the user's zoom."""
    source = (ROOT / "src" / "tapal" / "bridge.py").read_text()
    assert "Plotly.animate" not in source
    assert "Plotly.restyle" in source


def test_the_pulse_is_a_mild_glow():
    """The halo used to grow to nearly three times the pin."""
    source = (ROOT / "src" / "tapal" / "bridge.py").read_text()
    assert "1.06 + 0.34" in source
    assert "1.15 + 1.75" not in source


def test_the_pulse_trace_is_hidden_until_it_runs():
    figure = _figure(selected="Panaji")
    pulse = figure.layout.meta["pulse_trace"]
    assert pulse is not None
    assert figure.data[pulse].visible is False


# ------------------------------------------------------------------ counts


def test_the_counters_describe_the_same_frame():
    """The count, the corpus line and the cards come from one dataset."""
    source = (ROOT / "src" / "tapal" / "app.py").read_text()
    # The chips are rendered from the filtered frame.
    assert "filtered: <b>" in source
    assert "geocoded" in source
    assert "_render_filter_chips(shown, total_local, df, snapshot)" in source
    # A selected place narrows the list, so the count has to follow.
    assert "shown = int((df[\"locality\"] == selected).sum())" in source


def test_the_legend_is_not_in_the_map_pane():
    """A category key next to the region labels reads as a filter."""
    source = (ROOT / "src" / "tapal" / "app.py").read_text()
    map_block = source[source.index('container(key="tp_map_pane")'):]
    map_block = map_block[:map_block.index("with panel_col:")]
    assert "_render_legend()" not in map_block
    sidebar = source[source.index("def _render_sidebar("):]
    sidebar = sidebar[:sidebar.index("def _render_insights")]
    assert "_render_legend()" in sidebar


def test_the_no_map_pin_indicator_is_a_label():
    """It is metadata, so it must not look like a button."""
    source = (ROOT / "src" / "tapal" / "app.py").read_text()
    assert "tp-nomap" in source
    assert 'st.button(\n                    "No map pin"' not in source


def test_the_headline_keeps_the_primary_text_colour():
    """.stApp p is more specific than .tp-title and muted the headline."""
    source = (ROOT / "src" / "tapal" / "app.py").read_text()
    assert ".stApp .tp-title" in source


# ------------------------------------------------------------- truncation


def test_a_cut_never_leaves_a_dangling_word():
    assert _drop_dangling("the scheme was launched to") == "the scheme was launched"
    assert _drop_dangling("the scheme was launched") == "the scheme was launched"


def test_a_truncated_hook_does_not_end_on_a_preposition():
    text = ("The Goa government has approved a water supply scheme for the farmers "
            "of Quepem to")
    capped = _cap(text)
    assert capped
    assert not capped.rstrip("…. ").split()[-1].lower() in {
        "to", "for", "with", "of", "in", "on", "at", "by", "from", "and",
    }
