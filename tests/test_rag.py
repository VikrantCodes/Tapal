"""RAG path tests with a fake Chroma collection."""

from __future__ import annotations

from tapal import index


class FakeCollection:
    def __init__(self, results):
        self._results = results

    def count(self):
        return len(self._results["ids"][0])

    def query(self, query_texts=None, query_embeddings=None, n_results=5):
        return self._results


def _make_results():
    quepem = {
        "id": "42",
        "document": "Quepem water supply scheme launched for farmers",
        "metadata": {
            "title": "Quepem water supply scheme",
            "locality": "Quepem",
            "source": "goa.gov.in",
            "published": "2026-12-05 00:00:00",
            "link": "https://www.goa.gov.in/quepem-water",
        },
        "distance": 0.2,
    }
    unrelated = {
        "id": "99",
        "document": "Cricket match held in Margao",
        "metadata": {
            "title": "Margao cricket match",
            "locality": "Margao",
            "source": "TOI Goa",
            "published": "2026-12-04 00:00:00",
            "link": "https://example.in/cricket",
        },
        "distance": 0.9,  # above threshold -> dropped
    }
    return {
        "ids": [[quepem["id"], unrelated["id"]]],
        "documents": [[quepem["document"], unrelated["document"]]],
        "metadatas": [[quepem["metadata"], unrelated["metadata"]]],
        "distances": [[quepem["distance"], unrelated["distance"]]],
    }


def test_search_returns_quepem_not_unrelated(monkeypatch):
    monkeypatch.setattr(index, "get_collection", lambda: FakeCollection(_make_results()))
    results = index.search("water supply scheme Quepem", top_k=5)
    ids = [r["id"] for r in results]
    assert "42" in ids, ids
    assert "99" not in ids, ids  # above distance threshold, dropped
    quepem = next(r for r in results if r["id"] == "42")
    assert quepem["metadata"]["title"] == "Quepem water supply scheme"
    assert quepem["distance"] == 0.2


def test_search_empty_collection_falls_back(monkeypatch):
    class EmptyCol:
        def count(self):
            return 0

        def query(self, **kwargs):
            raise AssertionError("query should not be called on empty collection")

    monkeypatch.setattr(index, "get_collection", lambda: EmptyCol())
    # keyword fallback needs a SQLite db; with no articles it returns []
    results = index.search("water supply", top_k=5)
    assert results == []


def test_search_chroma_failure_falls_back(monkeypatch):
    class BadCol:
        def count(self):
            raise RuntimeError("chroma down")

    monkeypatch.setattr(index, "get_collection", lambda: BadCol())
    results = index.search("water supply", top_k=5)
    assert results == []
