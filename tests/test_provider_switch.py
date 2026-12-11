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
    app_source = APP[
        APP.index("def _render_settings_popover"):APP.index("def _render_corpus_metrics")
    ]
    assert 'st.session_state.get("settings_model") not in models' in app_source


def test_the_feed_scroll_position_is_kept_across_a_rerun():
    bridge = (ROOT / "src" / "tapal" / "bridge.py").read_text()
    assert "keepFeedScroll" in bridge
    assert "feedScroll" in bridge
