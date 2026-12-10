"""Tests for tapal check-models with a fake Ollama / fake litellm."""

from __future__ import annotations

from tapal.cli import app
from tapal import cli


class FakeResp:
    def __init__(self, json_data, status_code=200):
        self._json = json_data
        self.status_code = status_code

    def json(self):
        return self._json


def _fake_tags():
    return FakeResp({"models": [{"name": "lfm3:1.7b"}, {"name": "other:1b"}]})


class FakeLLM:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def __call__(self, messages, role=None, json_mode=False, max_tokens=500, **kwargs):
        self.calls.append((role, json_mode))
        return self.answers.pop(0)


def test_check_models_ok(monkeypatch):
    monkeypatch.setattr(cli, "ollama_reachable", lambda timeout=2.0: True)
    monkeypatch.setattr(cli.requests, "get", lambda url, timeout=10: _fake_tags())
    fake = FakeLLM(['{"ok": true}', '{"ok": true}', '{"ok": true}'])
    monkeypatch.setattr(cli, "chat_completion", fake)
    # typer test via CliRunner
    from typer.testing import CliRunner
    runner = CliRunner()
    result = runner.invoke(app, ["check-models"])
    print(result.output)
    assert result.exit_code == 0, result.output
    assert "OK: Ollama reachable" in result.output
    assert "All models OK." in result.output
    assert fake.calls[0][0] == "enrich"
    assert fake.calls[1][0] == "router"
    assert fake.calls[2][0] == "answer"
    assert all(cm is True for _, cm in fake.calls)


def test_check_models_ollama_down(monkeypatch):
    monkeypatch.setattr(cli, "ollama_reachable", lambda timeout=2.0: False)
    from typer.testing import CliRunner
    runner = CliRunner()
    result = runner.invoke(app, ["check-models"])
    assert result.exit_code != 0
    assert "ollama serve" in result.output


def test_check_models_tag_missing(monkeypatch):
    monkeypatch.setattr(cli, "ollama_reachable", lambda timeout=2.0: True)
    monkeypatch.setattr(cli.requests, "get", lambda url, timeout=10: FakeResp({"models": [{"name": "other:1b"}]}))
    from typer.testing import CliRunner
    runner = CliRunner()
    result = runner.invoke(app, ["check-models"])
    assert result.exit_code != 0
    assert "ollama pull lfm3:1.7b" in result.output
