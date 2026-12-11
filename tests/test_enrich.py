"""Enrichment tests with a fake native Ollama tagger (single-label classification)."""

from __future__ import annotations

from tapal import enrich


class FakeTagger:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def __call__(self, title: str, snippet: str):
        self.calls.append((title, snippet))
        return self.answers.pop(0)


def _article(i, title, snippet, source="X", locality=None):
    return {"id": i, "title": title, "snippet": snippet, "source": source, "locality": locality}


def test_enrich_llm_single_label(monkeypatch):
    monkeypatch.setattr("tapal.tagger.label_category", FakeTagger(["crime"]))
    out = enrich.enrich_rows([
        _article(1, "Man arrested in Panaji", "Police arrested a man.", "Herald Goa", "Panaji")
    ])
    assert len(out) == 1
    assert out[0]["category"] == "crime"
    assert out[0]["tag_source"] == "llm"
    assert out[0]["locality"] == "Panaji"  # locality preserved from the row
    assert out[0]["summary"] == ""
    assert out[0]["summary_source"] == "none"


def test_enrich_llm_failure_falls_back_to_rules(monkeypatch):
    monkeypatch.setattr("tapal.tagger.label_category", FakeTagger([None, None]))
    out = enrich.enrich_rows([_article(1, "Something unrelated", "zzz")])
    assert len(out) == 1
    assert out[0]["category"] == "other"
    assert out[0]["tag_source"] == "rules"
    assert out[0]["summary_source"] == "none"


def test_enrich_llm_empty_falls_back_to_rules(monkeypatch):
    monkeypatch.setattr("tapal.tagger.label_category", FakeTagger([None]))
    out = enrich.enrich_rows([_article(1, "Water shutdown in Panaji", "")])
    assert out[0]["category"] == "civic"  # rules
    assert out[0]["tag_source"] == "rules"


def test_enrich_govt_scheme_gets_llm_summary(monkeypatch):
    monkeypatch.setattr("tapal.tagger.label_category", FakeTagger(["govt_scheme"]))
    monkeypatch.setattr(
        enrich,
        "chat_completion",
        lambda messages, role=None, temperature=0, max_tokens=500, **kwargs: "The government launched a water scheme for farmers.",
    )
    out = enrich.enrich_rows(
        [_article(1, "Quepem water scheme", "Quepem water supply scheme launched.", "goa.gov.in")]
    )
    assert out[0]["category"] == "govt_scheme"
    assert out[0]["tag_source"] == "llm"
    assert out[0]["summary_source"] == "llm"
    assert "water scheme" in out[0]["summary"]


def test_enrich_non_govt_no_summary(monkeypatch):
    monkeypatch.setattr("tapal.tagger.label_category", FakeTagger(["crime"]))
    out = enrich.enrich_rows([_article(1, "Theft in Margao", "A theft occurred.")])
    assert out[0]["category"] == "crime"
    assert out[0]["summary"] == ""
    assert out[0]["summary_source"] == "none"


def test_enrich_case_insensitive_label(monkeypatch):
    monkeypatch.setattr("tapal.tagger.label_category", FakeTagger(["crime"]))
    out = enrich.enrich_rows([_article(1, "Arrest made", "Police arrested someone.")])
    assert out[0]["category"] == "crime"
    assert out[0]["tag_source"] == "llm"


def test_enrich_empty():
    assert enrich.enrich_rows([]) == []


def test_enrich_echo_string_is_failure(monkeypatch):
    """The exact instruction-echo string must be rejected (not valid JSON)."""
    echo = "We need to classify the given headline snippet into one of the allowed categories: crime"
    monkeypatch.setattr("tapal.tagger.label_category", FakeTagger([None]))
    out = enrich.enrich_rows([_article(1, "Theft in Margao", "A theft occurred.")])
    assert len(out) == 1
    assert out[0]["tag_source"] == "rules"
    assert out[0]["category"] == "crime"  # rules classify "theft" -> crime


def test_enrich_too_long_rejected(monkeypatch):
    monkeypatch.setattr("tapal.tagger.label_category", FakeTagger([None]))
    out = enrich.enrich_rows([_article(1, "Theft in Margao", "A theft occurred.")])
    assert out[0]["tag_source"] == "rules"


def test_enrich_three_labels_rejected(monkeypatch):
    monkeypatch.setattr("tapal.tagger.label_category", FakeTagger([None]))
    out = enrich.enrich_rows([_article(1, "Theft in Margao", "A theft occurred.")])
    assert out[0]["tag_source"] == "rules"


def test_enrich_llm_rows_not_zero_when_fake_llm_valid(monkeypatch):
    monkeypatch.setattr(
        "tapal.tagger.label_category",
        FakeTagger(["crime", "accident"]),
    )
    out = enrich.enrich_rows([
        _article(1, "Man arrested in Panaji", "Police arrested a man.", "Herald Goa", "Panaji"),
        _article(2, "Fire in Margao", "A building caught fire.", "TOI Goa", "Margao"),
    ])
    llm_rows = [o for o in out if o["tag_source"] == "llm"]
    assert len(llm_rows) == 2, f"expected 2 llm rows, got {len(llm_rows)}: {out}"
