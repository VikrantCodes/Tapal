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
        "distance": 0.9,  # above RAG_LOOSE -> dropped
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


def test_search_debug_shows_strict_loose(monkeypatch):
    monkeypatch.setattr(index, "get_collection", lambda: FakeCollection(_make_results()))
    res = index.search_debug("water supply Quepem", top_k=5)
    assert "strict" in res and "loose" in res
    assert res["embedder"] == "chromadb/default"
    assert len(res["hits"]) == 2
    # Both hits returned, even the one above strict
    distances = [h["distance"] for h in res["hits"]]
    assert 0.2 in distances
    assert 0.9 in distances
    accepted = [h for h in res["hits"] if h.get("accepted")]
    assert len(accepted) == 1  # the 0.2 distance hit (within strict)


def test_search_liquor_racket_returns_article(monkeypatch):
    """Probe: 'liquor racket' returns the Liquor racket article."""
    racket = {
        "id": "7",
        "document": "Liquor racket: Yuri blames CM, seeks suspension of officers",
        "metadata": {
            "title": "Liquor racket: Yuri blames CM, seeks suspension of officers",
            "locality": "Goa-wide",
            "source": "Times of India Goa",
            "published": "2026-12-10 00:00:00",
            "link": "https://example.in/liquor-racket",
        },
        "distance": 0.3,  # within RAG_STRICT
    }
    unrelated = {
        "id": "8",
        "document": "Cricket match held in Margao",
        "metadata": {
            "title": "Margao cricket match",
            "locality": "Margao",
            "source": "TOI Goa",
            "published": "2026-12-04 00:00:00",
            "link": "https://example.in/cricket",
        },
        "distance": 0.9,  # above RAG_LOOSE
    }
    monkeypatch.setattr(index, "get_collection", lambda: FakeCollection({
        "ids": [[racket["id"], unrelated["id"]]],
        "documents": [[racket["document"], unrelated["document"]]],
        "metadatas": [[racket["metadata"], unrelated["metadata"]]],
        "distances": [[racket["distance"], unrelated["distance"]]],
    }))
    results = index.search("liquor racket", top_k=5)
    ids = [r["id"] for r in results]
    assert "7" in ids, ids
    assert "8" not in ids, ids
    assert results[0]["metadata"]["title"].startswith("Liquor racket")


def test_search_no_match_returns_nothing(monkeypatch):
    """A query with no relevant hit returns an empty list (not a fallback)."""
    unrelated = {
        "id": "8",
        "document": "Cricket match held in Margao",
        "metadata": {
            "title": "Margao cricket match",
            "locality": "Margao",
            "source": "TOI Goa",
            "published": "2026-12-04 00:00:00",
            "link": "https://example.in/cricket",
        },
        "distance": 0.9,  # above RAG_LOOSE, no content-word match either
    }
    monkeypatch.setattr(index, "get_collection", lambda: FakeCollection({
        "ids": [[unrelated["id"]]],
        "documents": [[unrelated["document"]]],
        "metadatas": [[unrelated["metadata"]]],
        "distances": [[unrelated["distance"]]],
    }))
    results = index.search("zzz quantum gravity unicorn", top_k=5)
    assert results == []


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


def test_hybrid_keyword_fallback_when_vector_all_above_threshold(monkeypatch, tmp_path):
    # All vector hits are above threshold -> keyword fallback should kick in
    class HighDistCol:
        def count(self):
            return 2

        def query(self, query_texts=None, query_embeddings=None, n_results=5):
            return {
                "ids": [["1", "2"]],
                "documents": [["crime news in Panaji", "traffic in Margao"]],
                "metadatas": [[
                    {"title": "Panaji crime", "locality": "Panaji", "source": "X", "published": "2026-12-05"},
                    {"title": "Margao traffic", "locality": "Margao", "source": "Y", "published": "2026-12-04"},
                ]],
                "distances": [[0.95, 0.96]],  # both above RAG_LOOSE
            }

    monkeypatch.setattr(index, "get_collection", lambda: HighDistCol())
    from tapal.store import connect, clean_and_store
    import os
    db = os.environ["DB_PATH"]  # conftest sets this to tmp_path/tapal.db
    clean_and_store([{
        "title": "water supply scheme Quepem farmers",
        "snippet": "Quepem water supply scheme launched for farmers.",
        "link": "https://example.in/quepem-water",
        "source": "goa.gov.in",
        "published": "2026-12-05 00:00:00",
        "category": "govt_scheme",
        "locality": "Quepem",
        "taluka": "Quepem",
        "district": "South Goa",
        "lat": 15.2,
        "lon": 74.0,
    }], db_path=db)
    results = index.search("water supply Quepem", top_k=5, db_path=db)
    # Vector hits all above threshold, so keyword fallback finds the Quepem article
    assert len(results) >= 1, results
    assert any("quepem" in r.get("document", "").lower() for r in results), results
    # Hits should be labeled keyword
    assert all(r.get("source") == "keyword" for r in results), results
