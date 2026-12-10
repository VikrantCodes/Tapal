"""Router tests with a fake LLM."""

from __future__ import annotations

from tapal import router


class FakeLLM:
    def __init__(self, answer):
        self.answer = answer

    def __call__(self, messages, temperature=0, max_tokens=10, retries=3):
        return self.answer


def test_route_sql(monkeypatch):
    monkeypatch.setattr(router, "_LLM", None)
    assert router.route("how many crime stories in north goa") == "sql"
    assert router.route("which taluka had the most accidents") == "sql"


def test_route_rag(monkeypatch):
    monkeypatch.setattr(router, "_LLM", None)
    assert router.route("what happened in panaji tourism") == "rag"


def test_route_both_default(monkeypatch):
    monkeypatch.setattr(router, "_LLM", None)
    assert router.route("goa news today") == "both"


def test_route_llm(monkeypatch):
    monkeypatch.setattr(router, "_LLM", FakeLLM("sql"))
    assert router.route("anything") == "sql"
    monkeypatch.setattr(router, "_LLM", FakeLLM("RAG"))
    assert router.route("anything") == "rag"
    monkeypatch.setattr(router, "_LLM", FakeLLM("garbage"))
    assert router.route("which taluka had the most crime") == "sql"  # fallback
