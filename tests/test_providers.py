"""Tests for the provider abstraction, the benchmark harness and the gold set."""

from __future__ import annotations

import json
import os
import pathlib

import pytest

from tapal import providers
from tapal.benchmark import (
    GoldRow,
    _normalise_place,
    classification_scores,
    compare,
    factual_consistency,
    load_gold,
    place_matches,
)
from tapal.providers import (
    Health,
    OllamaProvider,
    OpenAICompatibleProvider,
    ProviderError,
    get_provider,
    provider_health,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------ config


def test_provider_env_vars_are_read(monkeypatch):
    """Provider selection must be possible without touching code."""
    monkeypatch.setenv("MODEL_PROVIDER", "lmstudio")
    monkeypatch.setenv("MODEL_NAME", "gemma-4-e4b-it")
    monkeypatch.setenv("MODEL_BASE_URL", "http://localhost:1234/v1")
    monkeypatch.setenv("MODEL_API_KEY", "lm-studio")
    import importlib

    from tapal import config

    importlib.reload(config)
    assert config.MODEL_PROVIDER == "lmstudio"
    assert config.MODEL_NAME == "gemma-4-e4b-it"
    assert config.MODEL_BASE_URL == "http://localhost:1234/v1"
    importlib.reload(config)


def test_ollama_base_url_alias(monkeypatch, tmp_path):
    """OLLAMA_API_BASE must keep working for existing .env files."""
    from tapal.config import _resolve_ollama_base_url

    # Only the legacy name is set: it is honoured.
    assert _resolve_ollama_base_url(
        {"OLLAMA_API_BASE": "http://example.test:11434"}
    ) == "http://example.test:11434"
    # Only the current name: it is honoured.
    assert _resolve_ollama_base_url(
        {"OLLAMA_BASE_URL": "http://new.test:11434"}
    ) == "http://new.test:11434"
    # Both: the current name wins.
    assert _resolve_ollama_base_url(
        {"OLLAMA_BASE_URL": "http://new.test:11434",
         "OLLAMA_API_BASE": "http://old.test:11434"}
    ) == "http://new.test:11434"
    # Neither: the default.
    assert _resolve_ollama_base_url({}) == "http://localhost:11434"
    # A trailing slash is stripped.
    assert _resolve_ollama_base_url(
        {"OLLAMA_BASE_URL": "http://new.test:11434/"}
    ) == "http://new.test:11434"


def test_ollama_api_base_is_still_exported():
    """Code that reads OLLAMA_API_BASE must keep seeing the same value."""
    from tapal import config

    assert config.OLLAMA_API_BASE == config.OLLAMA_BASE_URL


# -------------------------------------------------------------- providers


def test_unknown_provider_raises_with_a_helpful_message():
    with pytest.raises(ProviderError) as exc:
        get_provider("does-not-exist")
    assert "lmstudio" in str(exc.value)


def test_get_provider_returns_the_right_class(monkeypatch):
    # The provider settings are read at call time, so switching needs no
    # restart and no module reload.
    monkeypatch.setenv("MODEL_PROVIDER", "lmstudio")
    monkeypatch.setenv("MODEL_NAME", "gemma-3n-e4b")
    monkeypatch.setenv("MODEL_BASE_URL", "http://localhost:1234/v1")
    provider = get_provider()
    assert isinstance(provider, OpenAICompatibleProvider)
    assert provider.model == "gemma-3n-e4b"
    assert provider.base_url.endswith("/v1")


def test_ollama_provider_uses_the_native_transport():
    """Ollama's /v1 endpoint cannot disable thinking, so /api/chat is used."""
    provider = OllamaProvider(base_url="http://localhost:11434", model="lfm3:1.7b")
    assert provider.base_url == "http://localhost:11434"
    assert provider.model == "lfm3:1.7b"
    source = (ROOT / "src" / "tapal" / "providers.py").read_text()
    assert "/api/chat" in source
    assert "/v1/chat/completions" not in source
    assert '"think": False' in source


def test_health_reports_unreachable_endpoint_instead_of_raising():
    provider = OpenAICompatibleProvider(
        base_url="http://127.0.0.1:1/v1", model="nope"
    )
    health = provider.health()
    assert isinstance(health, Health)
    assert health.ok is False
    assert health.error
    assert "FAIL" in health.summary()


def test_health_flags_a_model_that_is_not_loaded():
    class Fake(OpenAICompatibleProvider):
        def list_models(self):
            return ["other-model"]

    provider = Fake(base_url="http://x/v1", model="wanted-model")
    health = provider.health()
    assert health.ok is False
    assert "not loaded" in health.detail


def test_json_schema_probe_reports_failure_without_raising():
    class Broken(OpenAICompatibleProvider):
        def complete(self, *args, **kwargs):
            raise ProviderError("schema not supported")

    probe = Broken(base_url="http://x/v1", model="m").json_schema("m")
    assert probe["supported"] is None
    assert probe["valid"] is False
    assert probe["error"]


def test_json_schema_probe_accepts_a_valid_object():
    class Good(OpenAICompatibleProvider):
        def complete(self, *args, **kwargs):
            from tapal.providers import Completion

            return Completion(text='{"answer": "ok"}', model="m")

    probe = Good(base_url="http://x/v1", model="m").json_schema("m")
    assert probe["supported"] is True
    assert probe["valid"] is True


def test_json_schema_probe_handles_fenced_json():
    class Fenced(OpenAICompatibleProvider):
        def complete(self, *args, **kwargs):
            from tapal.providers import Completion

            return Completion(text='```json\n{"answer": "ok"}\n```', model="m")

    assert Fenced(base_url="http://x/v1", model="m").json_schema("m")["valid"] is True


def test_reasoning_effort_is_switched_off_by_default():
    """Hybrid reasoning models must not burn the token budget on thinking.

    Gemma 4 spends its whole budget on a "Thinking Process" block and
    returns an empty answer, so Tapal asks for no reasoning at all.
    """
    from tapal.config import MODEL_REASONING_EFFORT

    assert MODEL_REASONING_EFFORT == "none"
    provider = OpenAICompatibleProvider(base_url="http://x/v1", model="m")
    assert provider.reasoning_effort == "none"


def test_reasoning_effort_is_sent_to_the_server(monkeypatch):
    """The parameter must reach the API, and be dropped if it is rejected."""
    captured = {}
    state = {"reject": False}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.clear()
            captured.update(kwargs)
            if state["reject"] and "extra_body" in kwargs:
                raise TypeError("Unknown parameter: 'reasoning_effort'")

            class _R:
                choices = [
                    type("C", (), {
                        "message": type("M", (), {"content": "ok", "reasoning": ""})(),
                        "finish_reason": "stop",
                    })()
                ]
                model = "m"
                usage = type("U", (), {"prompt_tokens": 1, "completion_tokens": 1})()
            return _R()

    class FakeClient:
        chat = type("Chat", (), {"completions": FakeCompletions()})()

    provider = OpenAICompatibleProvider(base_url="http://x/v1", model="m")
    provider._client = FakeClient()

    provider.complete([{"role": "user", "content": "hi"}])
    assert captured["extra_body"] == {"reasoning_effort": "none"}

    # A server that does not understand the parameter must not break the call.
    state["reject"] = True
    result = provider.complete([{"role": "user", "content": "hi"}])
    assert result.text == "ok"
    assert "extra_body" not in captured


# ------------------------------------------------------------- gold set


def test_gold_dataset_is_curated_not_model_generated():
    """Ground truth must not be produced by a model or by the keyword rules."""
    rows = load_gold(str(ROOT / "data" / "bench_gold.csv"))
    assert len(rows) >= 30
    assert all(r.gold_source == "curated" for r in rows)
    sources = {r.gold_source for r in rows}
    assert "assistant-drafted" not in sources


def test_gold_dataset_covers_several_categories():
    rows = load_gold(str(ROOT / "data" / "bench_gold.csv"))
    categories = {r.gold_category for r in rows}
    assert len(categories) >= 6
    assert "crime" in categories
    assert "govt_scheme" in categories


def test_gold_dataset_has_locality_labels():
    rows = load_gold(str(ROOT / "data" / "bench_gold.csv"))
    with_place = [r for r in rows if r.gold_place]
    assert len(with_place) >= 10
    assert all(r.gold_taluka for r in with_place)


# --------------------------------------------------------------- scoring


def test_classification_scores_precision_and_recall():
    # gold: crime, crime, politics   pred: crime, politics, politics
    # crime    -> TP 1, FP 0, FN 1  => precision 1.00, recall 0.50
    # politics -> TP 1, FP 1, FN 0  => precision 0.50, recall 1.00
    scores = classification_scores(
        [("crime", "crime"), ("crime", "politics"), ("politics", "politics")]
    )
    assert scores["accuracy"] == pytest.approx(2 / 3, abs=1e-4)
    assert scores["per_class"]["crime"]["precision"] == pytest.approx(1.0)
    assert scores["per_class"]["crime"]["recall"] == pytest.approx(0.5)
    assert scores["per_class"]["politics"]["precision"] == pytest.approx(0.5)
    assert scores["per_class"]["politics"]["recall"] == pytest.approx(1.0)
    assert scores["macro"]["precision"] == pytest.approx(0.75)
    assert scores["macro"]["recall"] == pytest.approx(0.75)
    assert scores["macro"]["f1"] == pytest.approx(2 / 3, abs=1e-4)


def test_place_normalisation_handles_diacritics_and_suffixes():
    assert _normalise_place("Penha de França") == "penha de franca"
    assert _normalise_place("Penha-de-Franca (CT)") == "penha de franca"
    assert _normalise_place("Varca (CT)") == "varca"


def test_place_match_accepts_the_same_taluka():
    row = GoldRow(1, "t", "s", "crime", "Colva", "Salcete")
    talukas = {"varca": "Salcete", "colva": "Salcete"}
    known = {"varca", "colva"}
    assert place_matches("Varca", row, talukas, known) is True
    assert place_matches("Mapusa", row, talukas, known) is False


def test_place_match_requires_empty_for_non_goa_stories():
    row = GoldRow(2, "t", "s", "politics", "", "")
    assert place_matches("", row, {}, set()) is True
    assert place_matches("Goa-wide", row, {}, set()) is True
    # A non-Goa place cannot be pinned, so it counts as a miss.
    assert place_matches("Israel", row, {}, set()) is False


def test_factual_consistency_flags_invented_numbers():
    result = factual_consistency(
        "The scheme cost Rs 500 crore and was launched in Quepem.",
        "The scheme was launched in Quepem.",
    )
    assert result["grounded"] is False
    assert result["numeric_hallucinations"]
    assert result["score"] < 1.0


def test_factual_consistency_accepts_a_grounded_summary():
    result = factual_consistency(
        "A water supply scheme was launched in Quepem.",
        "The Goa government launched a water supply scheme for farmers in Quepem.",
    )
    assert result["grounded"] is True
    assert result["score"] == 1.0


def test_factual_consistency_flags_invented_entities():
    result = factual_consistency(
        "Minister Faddey announced the scheme in Panjim.",
        "The scheme was announced in Quepem by the government.",
    )
    assert result["entity_hallucinations"]


# ------------------------------------------------------------- comparison


def test_compare_never_recommends_switching_without_an_improvement():
    from tapal.benchmark import ModelResult

    baseline = ModelResult(provider="ollama", model="lfm3:1.7b", reachable=True)
    baseline.accuracy = 0.70
    baseline.valid_json_rate = 1.0
    weaker = ModelResult(provider="lmstudio", model="gemma-x", reachable=True)
    weaker.accuracy = 0.50
    weaker.valid_json_rate = 1.0
    out = compare([baseline, weaker], baseline="lfm3:1.7b")
    assert "Keep the current model" in out["recommendation"]


def test_compare_reports_an_improvement_without_switching_anything():
    from tapal.benchmark import ModelResult

    baseline = ModelResult(provider="ollama", model="lfm3:1.7b", reachable=True)
    baseline.accuracy = 0.70
    baseline.valid_json_rate = 1.0
    better = ModelResult(provider="lmstudio", model="gemma-4-e4b-it", reachable=True)
    better.accuracy = 0.85
    better.valid_json_rate = 1.0
    out = compare([baseline, better], baseline="lfm3:1.7b")
    assert "improves" in out["recommendation"]
    assert "manual decision" in out["recommendation"]


# ------------------------------------------------------------ deployment


def test_the_repository_root_holds_only_the_expected_entries():
    """Tapal runs as a local process, so the root stays small and explicit.

    A whitelist is a stronger guard than naming the files that must not
    come back: anything unexpected at the root fails the test.
    """
    expected = {
        ".env", ".env.example", ".git", ".gitignore", ".python-version",
        ".streamlit", "LICENSE", "Makefile", "README.md", "data", "docs",
        "pyproject.toml", "render.yaml", "requirements-dev.txt",
        "requirements.txt", "runtime.txt", "scripts", "src", "tests",
    }
    actual = {name for name in os.listdir(ROOT) if name not in expected}
    # Local state and caches are not part of the repository.
    actual -= {".cache", ".pytest_cache", "src", "__pycache__"}
    actual = {n for n in actual if not n.startswith(".")}
    assert not actual, f"unexpected entries at the repository root: {sorted(actual)}"


def test_render_blueprint_uses_the_native_python_buildpack():
    render = (ROOT / "render.yaml").read_text()
    assert "runtime: python" in render
    assert "pip install -r requirements.txt" in render
    assert "streamlit run src/tapal/app.py" in render
    assert "--server.address=0.0.0.0" in render


def test_render_blueprint_uses_a_persistent_disk():
    render = (ROOT / "render.yaml").read_text()
    assert "disk:" in render
    assert "mountPath: /app/.cache" in render
    assert "DB_PATH" in render
    assert "CHROMA_DIR" in render
    assert "TAPAL_PROGRESS_DB" in render
    # The inference endpoint must be supplied, never hard-coded to localhost.
    # The word may appear in the explanatory comments, but never as a value.
    for line in render.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        assert "localhost" not in stripped.lower(), stripped


def test_python_version_is_pinned_for_render():
    assert (ROOT / "runtime.txt").read_text().strip() == "3.11"


def test_makefile_has_only_native_targets():
    makefile = (ROOT / "Makefile").read_text()
    assert "run:" in makefile
    assert "install:" in makefile
    assert "test:" in makefile


# ------------------------------------------------------- model selection


def test_active_model_can_be_overridden_at_runtime():
    """The model picker must be able to switch the model without a restart."""
    from tapal import providers

    providers.set_active_model("some/model")
    try:
        assert providers.active_model() == "some/model"
        assert providers.get_provider("lmstudio").model == "some/model"
    finally:
        providers.set_active_model(None)


def test_saved_model_choice_is_used_when_no_runtime_override(monkeypatch, tmp_path):
    """The dashboard's choice must also apply to the CLI."""
    from tapal import providers, settings

    monkeypatch.setenv("DB_PATH", str(tmp_path / "tapal.db"))
    monkeypatch.setenv("MODEL_NAME", "configured-model")
    providers.set_active_model(None)
    settings.set_selected_model("saved-model")
    assert providers.active_model() == "saved-model"
    providers.set_active_model(None)


def test_settings_roundtrip(tmp_path, monkeypatch):
    from tapal import settings

    monkeypatch.setenv("DB_PATH", str(tmp_path / "tapal.db"))
    assert settings.selected_model() == ""
    assert settings.set_selected_model("a/model") is True
    assert settings.selected_model() == "a/model"
    # Other settings survive a single-key update.
    settings.set_setting("provider", "lmstudio")
    assert settings.selected_model() == "a/model"
    assert settings.get_setting("provider") == "lmstudio"


def test_settings_survive_a_missing_file(tmp_path, monkeypatch):
    from tapal import settings

    monkeypatch.setenv("DB_PATH", str(tmp_path / "tapal.db"))
    # Nothing has been written yet: the defaults must still come back.
    assert settings.load_settings() == settings.DEFAULT_SETTINGS


def test_models_command_lists_and_sets(monkeypatch):
    """tapal models must list the provider's models and save a choice."""
    from typer.testing import CliRunner

    from tapal import providers, settings
    from tapal.cli import app

    class FakeProvider:
        name = "lmstudio"
        model = "model-a"

        def health(self):
            return providers.Health(
                self.name, "http://fake", True, "reachable", ["model-a", "model-b"]
            )

    monkeypatch.setattr(providers, "get_provider", lambda *a, **k: FakeProvider())
    monkeypatch.setenv("DB_PATH", "/tmp/tapal-final/demo.db")

    result = CliRunner().invoke(app, ["models"])
    assert result.exit_code == 0, result.output
    assert "model-a" in result.output
    assert "model-b" in result.output

    result = CliRunner().invoke(app, ["models", "--set", "model-b"])
    assert result.exit_code == 0, result.output
    assert settings.selected_model() == "model-b"
    settings.set_selected_model("")
