"""Enrichment tests with a fake LLM (monkeypatched chat_completion)."""

from __future__ import annotations

from tapal import enrich


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def __call__(self, messages, temperature=0.2, max_tokens=1000, retries=3, **kwargs):
        self.calls += 1
        return self.responses.pop(0)


def _batch(n=3):
    return [{"id": i, "title": f"title {i}", "snippet": f"snippet {i}"} for i in range(n)]


def test_enrich_valid_batch(monkeypatch):
    monkeypatch.setattr(enrich, "chat_completion", FakeLLM([
        '[{"id":0,"category":"tourism","locality":"Panaji","sentiment":1,"summary":"Great news"},'
        '{"id":1,"category":"crime","locality":"Goa-wide","sentiment":-1,"summary":"Bad news"},'
        '{"id":2,"category":"other","locality":"Margao","sentiment":0,"summary":"Meh"}]'
    ]))
    out = enrich.enrich_rows(_batch())
    assert len(out) == 3
    assert out[0] == {"id": 0, "category": "tourism", "locality": "Panaji", "sentiment": 1, "summary": "Great news"}
    assert enrich.chat_completion.calls == 1


def test_enrich_retry_invalid_json_once(monkeypatch):
    fake = FakeLLM(["not json at all", '[{"id":0,"category":"weather","locality":"Goa-wide","sentiment":0,"summary":"rain"}]'])
    monkeypatch.setattr(enrich, "chat_completion", fake)
    out = enrich.enrich_rows(_batch(1))
    assert len(out) == 1
    assert out[0]["category"] == "weather"
    assert fake.calls == 2


def test_enrich_invalid_json_twice_falls_back_to_rules(monkeypatch):
    fake = FakeLLM(["not json", "still not json"])
    monkeypatch.setattr(enrich, "chat_completion", fake)
    out = enrich.enrich_rows(_batch(2))
    assert len(out) == 2  # rule-based fallback for both
    assert all(o["category"] == "other" for o in out)
    assert all(o["summary"] for o in out)
    assert fake.calls == 4  # 2 attempts per article (split to singles)


def test_enrich_validation_failure_falls_back_to_rules(monkeypatch):
    fake = FakeLLM([
        '[{"id":0,"category":"not-a-category","locality":"Panaji","sentiment":5,"summary":"x"}]'
    ])
    monkeypatch.setattr(enrich, "chat_completion", fake)
    out = enrich.enrich_rows(_batch(1))
    assert len(out) == 1
    assert out[0]["category"] == "other"


def test_enrich_empty():
    assert enrich.enrich_rows([]) == []


def test_enrich_db_update(monkeypatch, tmp_path):
    monkeypatch.setattr(enrich, "chat_completion", FakeLLM([
        '[{"id":1,"category":"govt_scheme","locality":"Ponda","sentiment":1,"summary":"Scheme for farmers"}]'
    ]))
    monkeypatch.setattr(enrich, "index_add", lambda rows: None)
    from tapal.store import clean_and_store, connect, get_articles
    db = tmp_path / "tapal.db"
    clean_and_store([{
        "title": "New farmer scheme", "source": "goa.gov.in", "published": "2026-12-10 00:00:00",
        "snippet": "Farmers get subsidy", "link": "https://www.goa.gov.in/x/1.cms",
    }], db_path=str(db))
    n = enrich.enrich(db_path=str(db))
    assert n == 1
    df = get_articles(db_path=str(db))
    row = df.iloc[0]
    assert row["category"] == "govt_scheme"
    assert row["locality"] == "Ponda"
    assert row["sentiment"] == 1
    assert row["summary"] == "Scheme for farmers"
    assert enrich.chat_completion.calls == 1
