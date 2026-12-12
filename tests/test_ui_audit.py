"""Tests for the defects the deep UI audit found."""

from __future__ import annotations

import ast
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
APP_PATH = ROOT / "src" / "tapal" / "app.py"
BRIDGE_PATH = ROOT / "src" / "tapal" / "bridge.py"
APP = APP_PATH.read_text()
BRIDGE = BRIDGE_PATH.read_text()


def _defs() -> list[str]:
    tree = ast.parse(APP)
    return [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]


# --------------------------------------------------------- no duplicates


def test_no_function_is_defined_twice():
    """A duplicated definition means the later copy silently wins."""
    names = _defs()
    duplicates = {n for n in names if names.count(n) > 1}
    assert not duplicates, f"duplicated definitions: {sorted(duplicates)}"


def test_no_debug_probe_is_left_in_the_ui():
    assert "PROBE" not in APP
    assert "DIAG" not in APP


# ------------------------------------------------------- model controls


def test_the_settings_and_ask_selectors_share_one_helper():
    assert APP.count("_render_model_controls(") == 3  # the definition and two calls
    assert '"settings"' in APP
    assert '"ask"' in APP


def test_the_body_never_writes_the_shared_value():
    """If it wrote its own widget's value back, the second selector
    rendered in the same run would undo the first one's change."""
    source = APP[APP.index("def _render_model_controls"):]
    body = source[: source.index("def _available_models")]
    assert "_apply_model_choice" not in body
    assert "_on_model_change" in source
    assert "_on_provider_change" in source


def test_on_change_callbacks_take_no_arguments():
    source = APP[APP.index("def _render_model_controls"):]
    body = source[: source.index("def _available_models")]
    assert "args=(" not in body
    assert "on_change=lambda:" in body


# -------------------------------------------------------------- endpoint


def test_the_endpoint_and_key_reach_the_provider():
    """They must not be decorative fields."""
    assert "providers.set_active_endpoint(" in APP
    assert "_on_endpoint_change" in APP
    providers_src = (ROOT / "src" / "tapal" / "providers.py").read_text()
    assert "active_endpoint(" in providers_src
    assert "active_api_key(" in providers_src


def test_the_endpoint_input_has_no_default_and_a_state_value():
    """Streamlit warns when a widget has both a default and a session value."""
    source = APP[APP.index("def _render_settings_popover"):]
    source = source[: source.index("def _render_header")]
    block = source[source.index('"Model base URL"') - 200: source.index('"Model base URL"') + 300]
    assert "value=url_value" not in block
    assert 'key="settings_base_url"' in block


# ----------------------------------------------------------- empty state


def test_an_empty_corpus_does_not_blame_the_filters():
    source = APP[APP.index("if latest.empty:"):]
    source = source[: source.index("for _, article in latest.iterrows()")]
    empty_branch = source.index("if total_local == 0:")
    corpus_message = source.index("No articles yet")
    filter_message = source.index("No dispatches match these")
    assert empty_branch < corpus_message < filter_message


# ------------------------------------------------------------ scroll fit


def test_the_map_panes_are_pinned_and_sized():
    """A flex item is stretched by default, so the height is ignored."""
    assert "align-self: flex-start !important" in APP
    assert "flex: 0 0 auto !important" in APP


def test_the_bridge_sizes_the_panes_to_the_space_left():
    assert "fitPanes" in BRIDGE
    assert "tp-header-h" in BRIDGE


def test_the_main_block_container_has_no_bulk_bottom_padding():
    """It left the dashboard a little taller than the screen."""
    assert "padding-bottom: .35rem" in APP


# -------------------------------------------------------------- a11y


def test_the_map_controls_have_accessible_names():
    source = APP[APP.index("def _render_map_controls"):]
    source = source[: source.index("def _render_sync_bridge")]
    for label in ("Zoom in", "Zoom out", "Reset the map view", "Toggle the pin pulse"):
        assert f'aria-label="{label}"' in source


def test_the_landmarks_are_named_and_the_bridge_is_not_a_focus_stop():
    assert "nameLandmarks" in BRIDGE
    assert 'aria-label", "Tapal dashboard"' in BRIDGE or \
        '"Tapal dashboard"' in BRIDGE
    assert 'setAttribute("tabindex", "-1")' in BRIDGE
    assert 'setAttribute("aria-hidden", "true")' in BRIDGE
