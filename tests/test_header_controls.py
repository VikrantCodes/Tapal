"""Tests for the header, the theme control and the map controls."""

from __future__ import annotations

import pathlib

import pytest

from tapal import app as tapal_app
from tapal.mapview import _place_labels

ROOT = pathlib.Path(__file__).resolve().parent.parent
SOURCE = (ROOT / "src" / "tapal" / "app.py").read_text()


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
    sidebar = SOURCE[SOURCE.index("def _render_sidebar("):]
    sidebar = sidebar[:sidebar.index("def _render_insights")]
    filters_at = sidebar.index(">Filters<")
    corpus_at = sidebar.index(">Corpus<")
    assert filters_at < corpus_at
    assert "Reset" in sidebar and "Scrape" in sidebar


# ------------------------------------------------------------------- theme


def test_the_theme_switch_is_a_segmented_control():
    """A radio renders as circles and wraps; a segmented control does not."""
    switch = SOURCE[SOURCE.index("def _render_theme_switch("):]
    switch = switch[:switch.index("def _provider_health")]
    assert "st.segmented_control" in switch
    assert "st.radio" not in switch
    for option in ("System", "Light", "Dark"):
        assert f'"{option}"' in switch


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
    assert "stIconMaterial" in SOURCE
    assert "cleanPopover" in SOURCE


def test_the_segmented_control_hides_the_duplicate_emoji():
    """Streamlit renders an emoji icon next to an emoji label."""
    assert "stIconEmoji" in SOURCE


# ------------------------------------------------------------ map controls


def test_the_bridge_never_moves_streamlit_owned_nodes():
    """Moving a node into another container loses it on the next rerun."""
    bridge = SOURCE[SOURCE.index("def _render_sync_bridge("):]
    bridge = bridge[:bridge.index("# -------------------------------------------------------------- model picker")]
    assert "appendChild" not in bridge
    assert "insertBefore" not in bridge
    assert "prepend" not in bridge


def test_the_bridge_is_re_entrant():
    """A rerun creates a new iframe; the bridge must survive that."""
    bridge = SOURCE[SOURCE.index("def _render_sync_bridge("):]
    bridge = bridge[:bridge.index("# -------------------------------------------------------------- model picker")]
    assert "__tapalBridge" in bridge
    assert "existing.refresh()" in bridge


def test_the_bridge_drives_the_map_controls():
    bridge = SOURCE[SOURCE.index("def _render_sync_bridge("):]
    bridge = bridge[:bridge.index("# -------------------------------------------------------------- model picker")]
    for action in ("zin", "zout", "reset", "pulse"):
        assert f'"{action}"' in bridge
    assert "Plotly.relayout" in bridge
    assert "Plotly.animate" in bridge
    assert "Plotly.Fx.hover" in bridge


def test_the_map_controls_are_rendered_after_the_chart():
    """Absolute positioning needs the chart in the DOM before the controls."""
    block = SOURCE[SOURCE.index("with tab_map:"):]
    block = block[:block.index("with tab_brief:")]
    assert block.index("st.plotly_chart") < block.index("_render_map_controls()")


def test_the_pulse_toggle_is_a_single_control():
    """The duplicate Play/Pause Plotly buttons are gone."""
    mapview = (ROOT / "src" / "tapal" / "mapview.py").read_text()
    assert "updatemenus" not in mapview
    assert "Pulse: On" in SOURCE
    assert "Pulse: Off" in SOURCE


def test_map_controls_float_over_the_canvas():
    assert "tp-mapctl-floating" in SOURCE
    assert "position: absolute" in SOURCE


# ------------------------------------------------------------------ labels


def test_labels_never_land_on_a_pin():
    """A label on top of a marker reads as a jumble."""
    labels = _place_labels(
        [(1.0, 1.0, "Margao", 1), (2.0, 2.0, "Bicholim", 1)],
        occupied=[(1.0, 1.0), (2.0, 2.0)],
    )
    assert labels, "the label should be nudged aside, not dropped"
    for x, y, _text, _priority in labels:
        for ox, oy in ((1.0, 1.0), (2.0, 2.0)):
            assert ((x - ox) ** 2 + (y - oy) ** 2) ** 0.5 > 0.029


def test_a_blocked_label_is_nudged_not_dropped():
    labels = _place_labels(
        [(1.0, 1.0, "Margao", 1)], occupied=[(1.0, 1.0)]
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
    # The duplicate copy of the track carries no LATEST marker.
    assert "first" in strip and "second" in strip


def test_the_strip_masks_its_edges():
    assert "mask-image" in SOURCE
    assert "tp-marquee-item" in SOURCE


def test_headlines_cut_on_a_word_boundary():
    source = SOURCE[SOURCE.index("def _story_card("):]
    source = source[:source.index("def _select_article")]
    assert "rsplit" in source
