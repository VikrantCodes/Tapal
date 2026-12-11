"""Tests for the header, the theme control and the map controls."""

from __future__ import annotations

import pathlib

import pytest

from tapal import app as tapal_app
from tapal.mapview import _place_labels

ROOT = pathlib.Path(__file__).resolve().parent.parent
SOURCE = (ROOT / "src" / "tapal" / "app.py").read_text()
BRIDGE = (ROOT / "src" / "tapal" / "bridge.py").read_text()


# ------------------------------------------------------------------ header


def test_the_header_has_no_provider_or_model_widget():
    """The top bar must stay consumer-facing."""
    start = SOURCE.index("def _render_header(")
    end = SOURCE.index("def _render_corpus_metrics", start)
    header = SOURCE[start:end]
    assert "_render_model_picker" not in header
    assert "st.selectbox" not in header
    assert "model_picker" not in header


def test_the_provider_and_model_live_in_settings_and_ask():
    assert "_render_settings_popover" in SOURCE
    assert "_render_ask_model_controls" in SOURCE
    settings = SOURCE[SOURCE.index("def _render_settings_popover"):]
    assert "MODEL_PROVIDER" in settings
    assert "MODEL_BASE_URL" in settings
    assert "MODEL_API_KEY" in settings


def test_the_corpus_summary_appears_once():
    """The corpus stats must not be duplicated between the header and sidebar."""
    header = SOURCE[
        SOURCE.index("def _render_header("):SOURCE.index("def _render_corpus_metrics")
    ]
    assert "_render_corpus_metrics" not in header
    assert "tp-summary" in header  # the header carries a status line


def test_the_sidebar_puts_filters_before_the_corpus_block():
    """The corpus facts belong with the feed, not the sidebar.

    They used to appear in both the sidebar and the header, so the same
    numbers were shown twice.  The sidebar now holds only the filters, and
    the facts are rendered above the dispatch list.
    """
    sidebar = SOURCE[SOURCE.index("def _render_sidebar("):]
    sidebar = sidebar[:sidebar.index("def _render_insights")]
    assert ">Filters<" in sidebar
    assert ">Corpus<" not in sidebar
    assert "Reset" in sidebar and "Scrape" in sidebar
    # The facts and the count are together above the feed, and they
    # describe the filtered frame.
    assert "Corpus:" in SOURCE
    assert "filtered:" in SOURCE
    assert "geocoded" in SOURCE
    assert "Showing <b>" in SOURCE


# ------------------------------------------------------------------- theme


def test_the_theme_switch_is_one_compact_control():
    """A three-option block made the toolbar bulky; it is one icon now."""
    switch = SOURCE[SOURCE.index("def _render_theme_switch("):]
    switch = switch[:switch.index("def _provider_health")]
    assert "st.popover" in switch
    assert "st.segmented_control" not in switch
    assert "st.radio" not in switch
    # The options live in a module-level tuple next to the switch.
    assert "THEME_OPTIONS" in SOURCE
    for option in ("System", "Light", "Dark"):
        assert f'"{option}"' in SOURCE
    # The trigger carries no text; the bridge draws the icon.
    assert '" ",' in switch and "tp_theme_popover" in switch


def test_the_theme_preference_defaults_to_system():
    assert 'st.session_state.setdefault("theme_preference", "System")' in SOURCE
    assert 'settings.get_setting("theme_preference", "System")' in SOURCE


def test_system_theme_follows_the_browser():
    """System reads the OS colour scheme through Streamlit's context."""
    theme = SOURCE[SOURCE.index("def _theme("):]
    theme = theme[:theme.index("def _esc(")]
    assert "st.context" in theme
    assert "theme" in theme
    assert "preference == \"Dark\"" in theme
    assert "preference == \"Light\"" in theme


def test_the_streamlit_chrome_is_hidden():
    assert '[data-testid="stHeader"]' in SOURCE
    assert '[data-testid="stToolbar"]' in SOURCE


def test_the_popover_glyph_is_removed():
    """Streamlit adds an 'expand_more' glyph to the popover button."""
    assert "stIconMaterial" in BRIDGE
    assert "cleanPopover" in BRIDGE


def test_the_toolbar_uses_svg_icons_not_emoji():
    """OS emoji render differently everywhere; the icons are drawn from scratch."""
    from tapal.icons import ALL

    assert "\U0001F5A5" not in SOURCE and "\u2699" not in SOURCE
    for name in ("system", "light", "dark", "settings", "close"):
        assert name in ALL
        assert "<svg" in ALL[name]
        assert 'stroke="currentColor"' in ALL[name]
    assert 'stroke-width="1.5"' in ALL["settings"]
    # The bridge injects them into the Streamlit buttons.
    assert "injectIcons" in BRIDGE
    assert "tp_theme_popover" in BRIDGE
    assert "tp_settings_popover" in BRIDGE


# ------------------------------------------------------------ map controls


def test_the_bridge_never_moves_streamlit_owned_nodes():
    """Moving a node into another container loses it on the next rerun."""
    assert "appendChild" not in BRIDGE
    assert "insertBefore" not in BRIDGE
    assert "prepend" not in BRIDGE


def test_the_bridge_is_re_entrant():
    """A rerun creates a new iframe; the bridge must survive that."""
    assert "__tapalBridge" in BRIDGE
    assert "existing.refresh()" in BRIDGE


def test_the_bridge_drives_the_map_controls():
    for action in ("zin", "zout", "reset", "pulse"):
        assert f'"{action}"' in BRIDGE
    assert "Plotly.Fx.hover" in BRIDGE
    assert "Plotly.restyle" in BRIDGE


def test_the_map_controls_are_rendered_after_the_chart():
    """Absolute positioning needs the chart in the DOM before the controls."""
    block = SOURCE[SOURCE.index("with tab_map:"):]
    block = block[:block.index("with tab_brief:")]
    assert block.index("st.plotly_chart") < block.index("_render_map_controls()")


def test_the_pulse_toggle_is_a_single_control():
    """The duplicate Play/Pause Plotly buttons are gone."""
    mapview = (ROOT / "src" / "tapal" / "mapview.py").read_text()
    assert "updatemenus" not in mapview
    assert "Pulse: On" in BRIDGE
    assert "Pulse: Off" in BRIDGE
    assert "togglePulse" in BRIDGE


def test_map_controls_float_over_the_canvas():
    assert "tp-mapctl-floating" in SOURCE
    assert "position: absolute" in SOURCE


# ------------------------------------------------------------------ labels


def test_labels_never_land_on_a_pin():
    """A label on top of a marker reads as a jumble."""
    labels = _place_labels(
        [(1.0, 1.0, "Margao", 1), (2.0, 2.0, "Bicholim", 1)],
        occupied=[(1.0, 1.0, 0.02), (2.0, 2.0, 0.02)],
    )
    assert labels, "the label should be nudged aside, not dropped"
    for x, y, _text, _priority in labels:
        for ox, oy, radius in ((1.0, 1.0, 0.02), (2.0, 2.0, 0.02)):
            assert ((x - ox) ** 2 + (y - oy) ** 2) ** 0.5 > radius


def test_a_blocked_label_is_nudged_not_dropped():
    labels = _place_labels(
        [(1.0, 1.0, "Margao", 1)], occupied=[(1.0, 1.0, 0.02)]
    )
    assert len(labels) == 1
    assert labels[0][2] == "Margao"
    assert (labels[0][0] - 1.0) ** 2 + (labels[0][1] - 1.0) ** 2 > 0.0001


def test_a_place_is_never_labelled_twice():
    labels = _place_labels(
        [(1.0, 1.0, "Canacona", 1), (1.001, 1.001, "Canacona", 2)]
    )
    assert len(labels) == 1


# ------------------------------------------------------------------ ticker


def test_the_headline_appears_only_in_the_strip():
    """The header used to repeat the headline the strip already carried."""
    header = SOURCE[
        SOURCE.index("def _render_header("):SOURCE.index("def _render_corpus_metrics")
    ]
    assert "tp-live" in header
    assert "stories" in header
    strip = SOURCE[SOURCE.index("def _render_headline_strip("):]
    strip = strip[:strip.index("def _render_map_controls")]
    assert "latest" in strip
    # One copy only: the track is not duplicated, so a screen reader reads
    # every headline once.
    assert "second" not in strip
    assert "tp-marquee-track" in strip


def test_the_strip_masks_its_edges():
    assert "mask-image" in SOURCE
    assert "tp-marquee-item" in SOURCE


def test_headlines_cut_on_a_word_boundary():
    source = SOURCE[SOURCE.index("def _story_card("):]
    source = source[:source.index("def _select_article")]
    assert "rsplit" in source


def test_the_ticker_is_a_single_copy():
    """The duplicated track was 24 DOM items for 12 headlines."""
    strip = SOURCE[SOURCE.index("def _render_headline_strip("):]
    strip = strip[:strip.index("def _render_map_controls")]
    assert strip.count("tp-marquee-track") == 1
    assert "second" not in strip
    # The scroll is driven by the bridge instead of a CSS keyframe.
    assert "tpScroll" not in SOURCE
    assert "initMarquee" in BRIDGE


def test_scroll_containment_is_wired():
    """The map stays anchored while the feed scrolls in its own pane.

    Both panes are exactly the viewport height, so the page does not scroll
    in the map view.  A sticky pane alone was not enough: it can only stick
    for as far as its parent column is taller than it.
    """
    assert "tp_map_pane" in SOURCE
    assert "tp_feed_pane" in SOURCE
    assert "calc(100vh - 248px)" in SOURCE
    assert "overflow-y: auto" in SOURCE
    # The pane is a flex item, so the flex algorithm would grow it back to
    # its content and the page would scroll again.
    assert "flex: 0 0 auto !important" in SOURCE


def test_filter_chips_and_result_count_exist():
    assert "def _render_filter_chips" in SOURCE
    assert "Showing <b>" in SOURCE
    assert "def _clear_filter" in SOURCE
    # Each chip clears its own filter.
    assert "on_click=_clear_filter" in SOURCE


def test_search_has_a_clear_button_and_a_keyboard_shortcut():
    assert "tp_search_clear" in SOURCE
    assert "search_clear_btn" in SOURCE
    assert 'event.key === "/"' in BRIDGE
    assert 'event.key === "Escape"' in BRIDGE


def test_compact_mode_exists():
    assert "compact_cards" in SOURCE
    assert "tp-compact" in SOURCE
    assert "applyCompact" in BRIDGE


def test_map_clicks_filter_the_feed():
    """A taluka or district click narrows the dispatch list."""
    assert 'kind == "taluka"' in SOURCE
    assert 'kind == "district"' in SOURCE
