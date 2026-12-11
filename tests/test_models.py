"""Tests for tapal check-models with a fake provider.

The command is provider agnostic now, so the tests fake a provider instead of
faking Ollama's HTTP endpoints.
"""

from __future__ import annotations

from tapal import providers
from tapal.cli import app


class FakeCompletion:
    def __init__(self, text: str, model: str = "fake:1b") -> None:
        self.text = text
        self.model = model
        self.latency_s = 0.01
        self.prompt_tokens = 1
        self.completion_tokens = 1
        self.reasoning = ""
        self.finish_reason = "stop"


class FakeProvider:
    """Minimal provider stand-in for the CLI."""

    name = "ollama"

    def __init__(self, models=None, fail=False, missing=None):
        self.model = "fake:1b"
        self.models = models if models is not None else ["fake:1b", "other:1b"]
        self.fail = fail
        self.missing = missing
        self.calls = []

    def list_models(self):
        return list(self.models)

    def health(self):
        if self.fail:
            return providers.Health(
                self.name, "http://fake", False,
                "endpoint unreachable", error="connection refused",
            )
        return providers.Health(self.name, "http://fake", True, "reachable", list(self.models))

    def complete(self, messages, *, model=None, json_schema=None, **kwargs):
        self.calls.append(model)
        return FakeCompletion('{"ok": true}')


def _install(monkeypatch, provider):
    monkeypatch.setattr(providers, "get_provider", lambda *a, **k: provider)
    monkeypatch.setattr(providers, "provider_health", lambda *a, **k: provider.health())
    # The command reads the role overrides at call time from tapal.config.
    monkeypatch.setattr("tapal.config.ENRICH_MODEL", "fake:1b", raising=False)
    monkeypatch.setattr("tapal.config.ROUTER_MODEL", "fake:1b", raising=False)
    monkeypatch.setattr("tapal.config.ANSWER_MODEL", "fake:1b", raising=False)
    monkeypatch.setattr("tapal.config.FALLBACK_MODEL", "", raising=False)


def test_check_models_ok(monkeypatch):
    provider = FakeProvider()
    _install(monkeypatch, provider)
    from typer.testing import CliRunner

    result = CliRunner().invoke(app, ["check-models"])
    assert result.exit_code == 0, result.output
    assert "All models OK." in result.output
    # enrich, router and answer are each exercised.
    assert len(provider.calls) == 3
    assert provider.calls[0] == "fake:1b"


def test_check_models_provider_down(monkeypatch):
    _install(monkeypatch, FakeProvider(fail=True))
    from typer.testing import CliRunner

    result = CliRunner().invoke(app, ["check-models"])
    assert result.exit_code != 0
    # The message must tell the user how to fix it.
    assert "LM Studio" in result.output
    assert "ollama serve" in result.output


def test_check_models_reports_a_model_that_is_not_served(monkeypatch):
    provider = FakeProvider(models=["other:1b"])
    _install(monkeypatch, provider)
    from typer.testing import CliRunner

    result = CliRunner().invoke(app, ["check-models"])
    assert result.exit_code != 0
    assert "not served" in result.output
    assert "other:1b" in result.output


def test_providers_command_lists_every_provider(monkeypatch):
    from typer.testing import CliRunner

    result = CliRunner().invoke(app, ["providers"])
    # It may fail (no server running) but it must report each provider.
    assert "active provider" in result.output
    for name in ("lmstudio", "ollama", "litellm"):
        assert name in result.output
