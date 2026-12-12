"""Tests for the fixes found by the live UI crawl.

Each test pins a defect that was actually present in the running dashboard, so
the same breakage cannot come back unnoticed.
"""

from __future__ import annotations

import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent

APP = (ROOT / "src" / "tapal" / "app.py").read_text()
BRIDGE = (ROOT / "src" / "tapal" / "bridge.py").read_text()
CONFIG = (ROOT / "src" / "tapal" / "app.py").read_text()


# --------------------------------------------------------------- the marquee


def test_the_marquee_is_not_reset_on_every_refresh():
    """The strip used to jump back to zero every refresh and look stuck.

    The offset belongs to one animation loop that reads whichever track is
    in the page; refreshing must not touch it.
    """
    assert "marqueeOffset" in BRIDGE
    assert "marqueeRunning" in BRIDGE
    # There is no reset path any more.
    assert "__tapalMarquee" not in BRIDGE
    assert ".reset()" not in BRIDGE


def test_the_marquee_holds_one_copy_of_the_headlines():
    """A duplicated track made screen readers read every headline twice."""
    strip = APP[APP.index("def _render_headline_strip("):APP.index("def _render_map_controls")]
    assert "second" not in strip
    assert "tp-marquee-track" in strip


# ------------------------------------------------------------------ the map


def test_the_map_pane_is_the_height_of_the_viewport():
    """A sticky pane still scrolled away with the cards.

    Both panes are exactly the viewport height, so the page does not scroll
    in the map view at all.
    """
    assert "calc(100vh - 248px)" in APP
    assert "flex: 0 0 auto !important" in APP
    assert "overflow-y: auto" in APP


def test_the_map_height_is_not_carried_in_the_url():
    """The chart is sized by CSS and Plotly draws into its container.

    Reporting the height back to the server left a stale value in the URL:
    the browser updated the query string but the server never saw it, so the
    map stayed short for ever.  Sizing it in CSS removes the round trip.
    """
    assert "tapal_vh" not in APP
    assert "tapal_vh" not in BRIDGE
    assert "autosize=True" in APP
    assert "Plotly.Plots.resize" in BRIDGE
    # The chart's height comes from the pane.
    assert "--tp-map-h" in APP
    # A relayout may restore the ranges after a resize, but it must never
    # set a height: that is what fought the user's zoom.
    assert "relayout(plot, {height" not in BRIDGE


def test_the_pulse_has_its_own_trace():
    """The pulse must never overwrite another layer, such as the sea."""
    mapview = (ROOT / "src" / "tapal" / "mapview.py").read_text()
    assert "pulse_trace" in mapview
    assert "dedicated trace for the pulse" in mapview


def test_the_bridge_is_versioned():
    """A bridge update must take effect without reloading the page."""
    assert "__VERSION__" in BRIDGE
    assert "dispose" in BRIDGE
    assert "existing.version === VERSION" in BRIDGE


def test_the_chart_is_never_resized():
    """A relayout that sets a height makes Streamlit re-render the chart at
    its original height, which resizes it again - an endless loop.  The chart
    is sized by CSS and Plotly draws into its container, so the height is
    never set on a live figure.  A relayout that only restores the ranges
    after a resize is fine."""
    fit = BRIDGE[BRIDGE.index("function fitMap()"):BRIDGE.index("function applyCompact")]
    assert "relayout(plot, {height" not in fit
    assert '"height"' not in fit
    assert "Plotly.restyle" in BRIDGE
    # The chart's height comes from the pane.
    assert "--tp-map-h" in APP
    assert "autosize=True" in APP


# ---------------------------------------------------------- the chrome


def test_the_header_does_not_swallow_clicks():
    """The header covers the toolbar, so it intercepted the theme button."""
    assert "pointer-events: none !important" in APP


def test_the_toolbar_is_click_transparent():
    """The toolbar sits over the theme and settings buttons."""
    assert '[data-testid="stToolbar"]' in APP
    assert "pointer-events: none !important" in APP


def test_the_toolbar_container_is_kept():
    """The expand-sidebar button lives in it; hiding it made the sidebar
    impossible to reopen."""
    assert '[data-testid="stToolbar"] { display: none' not in APP
    assert "stExpandSidebarButton" in APP
    assert "stSidebarCollapseButton" in APP


def test_primary_buttons_are_styled_by_test_id():
    """Streamlit marks the variants with a test id, not a "kind" attribute,
    so the old selector never matched and primary buttons stayed white."""
    assert 'data-testid="stBaseButton-primary"' in APP
    assert 'data-testid="stBaseButton-secondary"' in APP


def test_button_labels_inherit_the_button_colour():
    """A blanket '.stApp p' rule painted every button label muted."""
    assert ".stButton button p, .stButton button span" in APP
    assert "color: inherit !important" in APP


# ------------------------------------------------------------------ colour


def test_each_theme_has_its_own_category_palette():
    """The bright shades are unreadable on a white panel."""
    from tapal.config import CATEGORY_COLOURS, CATEGORY_COLOURS_LIGHT

    assert set(CATEGORY_COLOURS) == set(CATEGORY_COLOURS_LIGHT)
    assert CATEGORY_COLOURS != CATEGORY_COLOURS_LIGHT


def test_light_category_colours_are_readable_on_a_light_surface():
    """Every light-mode category colour must clear 4.5:1 on #F7F7F7."""
    from tapal.config import CATEGORY_COLOURS_LIGHT

    def luminance(colour: str) -> float:
        colour = colour.lstrip("#")
        r, g, b = [int(colour[i:i + 2], 16) / 255 for i in (0, 2, 4)]

        def channel(value: float) -> float:
            return value / 12.92 if value <= 0.03928 else ((value + 0.055) / 1.055) ** 2.4

        return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)

    def ratio(foreground: str, background: str) -> float:
        a, b = luminance(foreground), luminance(background)
        return (max(a, b) + 0.05) / (min(a, b) + 0.05)

    for name, colour in CATEGORY_COLOURS_LIGHT.items():
        assert ratio(colour, "#F7F7F7") >= 4.5, f"{name} {colour} is too light"


def test_no_two_categories_share_a_colour_in_either_theme():
    """Weather and environment once shared #0f766e in the light palette."""
    from tapal.config import CATEGORY_COLOURS, CATEGORY_COLOURS_LIGHT

    assert len(set(CATEGORY_COLOURS.values())) == len(CATEGORY_COLOURS)
    assert len(set(CATEGORY_COLOURS_LIGHT.values())) == len(CATEGORY_COLOURS_LIGHT)


def test_the_theme_preference_defaults_to_system():
    assert 'st.session_state.setdefault("theme_preference", "System")' in APP


def test_the_ask_tab_has_its_own_provider_and_model_controls():
    """The model picker moved out of the top bar."""
    assert "_render_ask_model_controls" in APP
    header = APP[APP.index("def _render_header("):APP.index("def _render_corpus_metrics")]
    assert "_render_model_picker" not in header
    assert "st.selectbox" not in header
