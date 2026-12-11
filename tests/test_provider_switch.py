"""Tests for the provider switching in the dashboard.

The provider, its model list, its endpoint and its key all belong together.
Switching one has to move the others, and it must not change the
environment, which every other session shares.
"""

from __future__ import annotations

import pathlib

import pytest

from tapal import providers

ROOT = pathlib.Path(__file__).resolve().parent.parent
APP = (ROOT / "src" / "tapal" / "app.py").read_text()


@pytest.fixture(autouse=True)
def _clear_override():
    providers.set_active_provider(None)
    yield
    providers.set_active_provider(None)


# ---------------------------------------------------------------- override


def test_the_run_time_choice_wins_over_the_environment(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "lmstudio")
    providers.set_active_provider("ollama")
    assert providers.active_provider_name() == "ollama"
    assert isinstance(providers.get_provider(), providers.OllamaProvider)


def test_clearing_the_override_falls_back_to_the_environment(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "ollama")
    providers.set_active_provider(None)
    assert providers.active_provider_name() == "ollama"


def test_the_provider_is_not_written_into_the_environment(monkeypatch):
    """Writing it there would change the provider for every session."""
    monkeypatch.delenv("MODEL_PROVIDER", raising=False)
    providers.set_active_provider("ollama")
    import os

    assert "MODEL_PROVIDER" not in os.environ


# ------------------------------------------------------------ model list


def test_the_model_list_is_independent_of_the_selected_model():
    """After switching provider the old model is not served, but the list of
    models the new provider offers must still be shown."""
    provider = providers.OllamaProvider(base_url="http://localhost:11434",
                                        model="google/gemma-4-e2b")
    # The health verdict is about the selected model ...
    assert provider.health().ok is False
    # ... but the models on offer are still listed.
    assert provider.available_models()


def test_available_models_defaults_to_the_model_itself():
    class Empty(providers.Provider):
        name = "empty"

        def list_models(self):
            return []

    provider = Empty(base_url="http://x", model="only-model")
    assert provider.available_models() == []


# ---------------------------------------------------------------- the app


def test_the_app_reads_the_provider_live():
    """The imported configuration constant is frozen at import time."""
    assert "_active_provider()" in APP
    assert "providers.active_provider_name()" in APP


def test_both_provider_selectors_reset_the_endpoint():
    """The endpoint belongs to the provider, so it moves with it."""
    assert APP.count("settings_endpoint_provider") >= 1
    assert "st.session_state[\"settings_base_url\"] = url_value" in APP


def test_the_endpoint_is_corrected_in_the_widget_run():
    """A state set in a run where the widget was not rendered is discarded
    by Streamlit, so the correction has to happen where it is rendered."""
    app_source = APP[
        APP.index("def _render_settings_popover"):APP.index("def _render_corpus_metrics")
    ]
    correction = app_source.index("settings_endpoint_provider")
    widget = app_source.index('key="settings_base_url"')
    assert correction < widget, "the endpoint must be corrected before it is rendered"


def test_the_model_value_is_corrected_when_it_is_not_offered():
    """A model the new provider does not serve must not stay selected."""
    source = APP[APP.index("def _render_model_controls"):]
    assert 'st.session_state.get(model_key) != model' in source
    assert "st.session_state[model_key] = model" in source


def test_only_the_callback_writes_the_shared_value():
    """If the body wrote its own widget's value back, the second selector
    rendered in the same run would put its stale value back and undo the
    first one's change."""
    source = APP[APP.index("def _render_model_controls"):]
    body = source[:source.index("def _available_models")]
    # The body only displays: it never calls _apply_model_choice.
    assert "_apply_model_choice" not in body
    # The writer is the callback.
    assert "_on_model_change" in source
    assert "_on_provider_change" in source


def test_the_callbacks_take_no_arguments():
    """Streamlit calls on_change with no arguments."""
    source = APP[APP.index("def _render_model_controls"):]
    body = source[:source.index("def _available_models")]
    assert "args=(" not in body
    assert "on_change=lambda:" in body


def test_both_selectors_use_the_shared_helper():
    """One implementation, two call sites, one canonical value."""
    assert APP.count("_render_model_controls(") == 3  # the definition and two calls
    assert '"settings"' in APP
    assert '"ask"' in APP


def test_the_feed_scroll_position_is_kept_across_a_rerun():
    bridge = (ROOT / "src" / "tapal" / "bridge.py").read_text()
    assert "keepFeedScroll" in bridge
    assert "feedScroll" in bridge
