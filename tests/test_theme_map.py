"""Tests for the theme system, the geographic map and the feed-to-map sync."""

from __future__ import annotations

import pathlib

import pytest

from tapal import theme
from tapal.geo import load_context_states, load_districts, load_talukas
from tapal.mapview import KEY_TOWNS, MAP_BOUNDS, goa_map_figure
from tapal.theme import DARK, LIGHT

ROOT = pathlib.Path(__file__).resolve().parent.parent

PLACES = {
    "Panaji": (15.4909, 73.8278),
    "Margao": (15.2753, 73.9651),
}
COUNTS = {"Panaji": 4, "Margao": 2}
COLOURS = {"Panaji": "#22c55e", "Margao": "#f97316"}
HOVER = {k: "2 articles" for k in COUNTS}
LAT = {k: v[0] for k, v in PLACES.items()}
LON = {k: v[1] for k, v in PLACES.items()}


def _figure(dark=True, selected=None):
    return goa_map_figure(
        {"Tiswadi": 4, "Salcete": 2},
        {"Tiswadi": "#22c55e", "Salcete": "#f97316"},
        COUNTS, COLOURS, HOVER, LAT, LON,
        selected_locality=selected,
        dark_mode=dark,
    )


# ------------------------------------------------------------------- theme


def test_dark_palette_is_pitch_black_and_white():
    assert DARK.bg == "#000000"
    assert DARK.surface == "#0A0A0A"
    assert DARK.border == "#1A1A1A"
    assert DARK.text == "#FFFFFF"
    assert DARK.muted == "#9A9A9A"


def test_light_palette_is_pure_white_and_black():
    assert LIGHT.bg == "#FFFFFF"
    assert LIGHT.surface == "#F7F7F7"
    assert LIGHT.border == "#E2E2E2"
    assert LIGHT.text == "#000000"
    assert LIGHT.muted == "#525252"


def test_get_theme_picks_the_right_palette():
    assert theme.get_theme(True) is DARK
    assert theme.get_theme(False) is LIGHT


def test_css_variables_carry_every_token():
    css = DARK.css_variables()
    for token in ("--tp-bg", "--tp-surface", "--tp-border", "--tp-text", "--tp-muted"):
        assert token in css
    assert "#000000" in css


# --------------------------------------------------------------------- map


def test_context_states_cover_the_neighbours():
    """Maharashtra and Karnataka must be present for the map to read properly."""
    features = load_context_states()
    names = {f.get("properties", {}).get("name") for f in features}
    assert "Maharashtra" in names
    assert "Karnataka" in names


def test_context_states_are_clipped_but_cover_the_map_window():
    """The clip window is wider than the map, so no gap appears at the edges."""
    clip = {"lon_min": 72.85, "lon_max": 75.65, "lat_min": 13.95, "lat_max": 16.75}
    lons, lats = [], []
    for feature in load_context_states():
        for ring in feature["geometry"]["coordinates"]:
            for lon, lat in ring:
                assert clip["lon_min"] <= lon <= clip["lon_max"], lon
                assert clip["lat_min"] <= lat <= clip["lat_max"], lat
                lons.append(lon)
                lats.append(lat)
    # The context must reach the eastern edge of the map, or the sea would
    # cut into Karnataka.
    assert max(lons) >= MAP_BOUNDS["lon_max"]
    assert max(lats) >= MAP_BOUNDS["lat_max"]


def test_districts_and_talukas_are_available():
    assert len(load_districts()) == 2
    assert len(load_talukas()) == 12


def test_key_towns_cover_the_important_places():
    for name in ("Panaji", "Margao", "Vasco da Gama", "Mapusa", "Ponda",
                 "Bicholim", "Canacona", "Pernem", "Valpoi", "Quepem",
                 "Sanguem", "Curchorem"):
        assert name in KEY_TOWNS


def test_map_draws_the_sea_as_the_background():
    figure = _figure(dark=True)
    assert figure.layout.paper_bgcolor == DARK.sea
    assert figure.layout.plot_bgcolor == DARK.sea
    light = _figure(dark=False)
    assert light.layout.paper_bgcolor == LIGHT.sea


def test_map_colours_follow_the_theme():
    dark = _figure(dark=True)
    light = _figure(dark=False)
    assert dark.layout.paper_bgcolor != light.layout.paper_bgcolor
    assert dark.layout.font.color != light.layout.font.color


def test_map_draws_the_neighbouring_land():
    figure = _figure(dark=True)
    hovers = [t.hovertemplate for t in figure.data if t.hovertemplate]
    assert any("Maharashtra" in str(h) for h in hovers)
    assert any("Karnataka" in str(h) for h in hovers)


def test_map_labels_the_arabian_sea():
    figure = _figure(dark=True)
    texts = [t.text for t in figure.data if t.text]
    assert any("ARABIAN SEA" in str(t) for t in texts)


def test_map_labels_districts_and_talukas():
    figure = _figure(dark=True)
    texts = [t.text for t in figure.data if t.text]
    assert any("NORTH GOA" in str(t) for t in texts)
    assert any("Tiswadi" in str(t) for t in texts)


def test_map_has_no_legend_over_the_water():
    """The legend is drawn outside the map, so the figure must not carry one."""
    figure = _figure(dark=True)
    assert figure.layout.showlegend is False


def test_pins_carry_rich_hover_information():
    figure = _figure(dark=True)
    # The pin trace is the one whose customdata carries three fields: name,
    # hover line and the taluka/district details.
    pin_traces = [
        t for t in figure.data
        if t.customdata is not None and len(t.customdata[0]) == 3
    ]
    assert pin_traces
    template = pin_traces[0].hovertemplate
    assert "customdata[0]" in template
    assert "customdata[2]" in template
    assert "customdata[1]" in template


def test_pin_contrast_border_follows_the_theme():
    dark = _figure(dark=True)
    light = _figure(dark=False)
    def pin_trace(figure):
        return [
            t for t in figure.data
            if t.customdata is not None and len(t.customdata[0]) == 3
        ][0]

    dark_pin = pin_trace(dark)
    light_pin = pin_trace(light)
    assert dark_pin.marker.line.color == DARK.pin_ring
    assert light_pin.marker.line.color == LIGHT.pin_ring


def test_the_pulse_trace_appears_only_for_a_selected_place():
    """The pulse is a hidden, dedicated trace the client breathes."""
    without = _figure()
    with_sel = _figure(selected="Panaji")
    assert without.layout.meta["pulse_trace"] is None
    assert with_sel.layout.meta["pulse_trace"] is not None
    pulse_index = with_sel.layout.meta["pulse_trace"]
    assert 0 <= pulse_index < len(with_sel.data)
    assert with_sel.data[pulse_index].visible is False


def test_uirevision_tracks_the_selection_and_the_theme():
    state = _figure()
    picked = _figure(selected="Panaji")
    light = _figure(selected="Panaji", dark=False)
    assert state.layout.uirevision != picked.layout.uirevision
    assert picked.layout.uirevision != light.layout.uirevision


# --------------------------------------------------------------- app wiring


def test_app_css_hides_the_streamlit_chrome():
    source = (ROOT / "src" / "tapal" / "app.py").read_text()
    assert '[data-testid="stHeader"]' in source
    assert '[data-testid="stToolbar"]' in source


def test_app_styles_every_widget_family():
    source = (ROOT / "src" / "tapal" / "app.py").read_text()
    for selector in (
        ".stTextInput input",
        'div[data-baseweb="select"] > div',
        ".stButton button",
        ".stMultiSelect",
        '[data-testid="stSelectboxVirtualDropdown"]',
    ):
        assert selector in source, selector


def test_story_cards_carry_a_locality_for_the_sync_bridge():
    source = (ROOT / "src" / "tapal" / "app.py").read_text()
    assert "data-locality=" in source


def test_sync_bridge_uses_the_parent_realm():
    """The iframe must reach the parent's Plotly, not its own."""
    source = (ROOT / "src" / "tapal" / "bridge.py").read_text()
    assert "window.parent.document" in source
    assert "parentWin.Plotly.Fx.hover" in source
    assert "IntersectionObserver" in source


def test_no_gamification_strings_in_the_app():
    import re

    source = (ROOT / "src" / "tapal" / "app.py").read_text().lower()
    for word in ("xp", "badge", "streak", "gamif", "level up"):
        assert not re.search(rf"\b{re.escape(word)}\b", source), word


def test_no_progress_module_remains():
    assert not (ROOT / "src" / "tapal" / "progress.py").exists()
