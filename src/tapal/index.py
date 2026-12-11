"""Chroma index over article title + snippet (default embedder, optional Ollama).

Upsert by id so re-adding never duplicates. Chroma never breaks scrape/enrich:
every call is wrapped in try/except.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any

import chromadb

from tapal.config import chroma_dir as config_chroma_dir, EMBED_PROVIDER, LLM_TIMEOUT, OLLAMA_API_BASE, RAG_MAX_DISTANCE

logger = logging.getLogger("tapal.index")

_collection = None

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "in", "on", "at", "to", "for", "of",
    "and", "or", "but", "if", "then", "else", "when", "where", "why", "how",
    "what", "which", "who", "whom", "this", "that", "these", "those",
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us",
    "them", "my", "your", "his", "her", "its", "our", "their",
    "latest", "news", "articles", "happening", "about", "what", "is",
    "with", "in", "the", "for", "goa",
}


def _reset_collection() -> None:
    global _collection
    _collection = None


def get_collection():
    global _collection
    if _collection is None:
        chroma_dir = config_chroma_dir()
        os.makedirs(chroma_dir, exist_ok=True)
        client = chromadb.PersistentClient(path=chroma_dir)
        _collection = client.get_or_create_collection("articles")
    return _collection


def _embed(texts: list[str]) -> list[list[float]] | None:
    """Embed via Ollama (nomic-embed-text) when EMBED_PROVIDER=ollama, else None
    so Chroma uses its default embedder. Never raises."""
    if EMBED_PROVIDER != "ollama":
        return None
    try:
        import litellm

        litellm.drop_params = True
        resp = litellm.embedding(
            model="ollama/nomic-embed-text",
            input=texts,
            api_base=OLLAMA_API_BASE,
            timeout=LLM_TIMEOUT,
        )
        return [d["embedding"] for d in resp.data]
    except Exception as exc:  # noqa: BLE001
        logger.warning("Ollama embedding failed, using Chroma default: %s", exc)
        return None


def add_articles(rows: list[dict]) -> None:
    """Upsert articles (id dedup). Never raises."""
    if not rows:
        return
    try:
        col = get_collection()
        ids = []
        docs = []
        metas = []
        for r in rows:
            rid = r.get("id")
            if rid is None:
                import hashlib
                rid = hashlib.md5(str(r.get("link", "")).encode()).hexdigest()
            ids.append(str(rid))
            docs.append((r.get("title") or "") + " " + (r.get("snippet") or ""))
            metas.append(
                {
                    "source": r.get("source") or "",
                    "link": r.get("link") or "",
                    "locality": r.get("locality") or "",
                    "title": r.get("title") or "",
                    "published": r.get("published") or "",
                }
            )
        embeddings = _embed(docs)
        try:
            if embeddings:
                col.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embeddings)
            else:
                col.upsert(ids=ids, documents=docs, metadatas=metas)
        except Exception:  # noqa: BLE001
            try:
                col.delete(ids=ids)
            except Exception:  # noqa: BLE001
                pass
            col.add(ids=ids, documents=docs, metadatas=metas, embeddings=embeddings)
    except Exception as exc:  # noqa: BLE001 - Chroma never breaks scrape
        logger.warning("Chroma add_articles failed: %s", exc)


def _whole_word_count(text: str, words: list[str]) -> int:
    """Count how many content words appear as whole words in text."""
    padded = " " + (text or "").lower() + " "
    return sum(1 for w in words if f" {w} " in padded)


def _keyword_fallback(query: str, top_k: int) -> list[dict]:
    """SQLite whole-word search over title+snippet when Chroma is empty/failed.

    Drops generic words, requires at least one content-word match, ranks by
    number of matches. Never raises.
    """
    from tapal.sqlqa import run_sql

    words = [w for w in re.findall(r"[a-zA-Z0-9]+", query.lower()) if w not in _STOPWORDS]
    if not words:
        return []
    try:
        columns, rows = run_sql(
            "SELECT id, title, snippet, source, link, locality, published FROM articles"
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Keyword fallback failed: %s", exc)
        return []
    scored: list[tuple[int, str, dict]] = []
    for row in rows:
        text = f"{row[1] or ''} {row[2] or ''}"
        count = _whole_word_count(text, words)
        if count >= 1:
            scored.append(
                (
                    count,
                    str(row[0]),
                    {
                        "id": str(row[0]),
                        "document": (row[1] or "") + " " + (row[2] or ""),
                        "metadata": {
                            "source": row[3] or "",
                            "link": row[4] or "",
                            "locality": row[5] or "",
                            "title": row[1] or "",
                            "published": row[6] or "",
                        },
                        "distance": None,
                        "_fallback": True,
                    },
                )
            )
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [item for _count, _id, item in scored[:top_k]]


def search(query: str, top_k: int = 5) -> list[dict]:
    """Semantic search with distance threshold.

    Keyword fallback is used ONLY on a Chroma exception or count == 0. If the
    distance filter removes everything, returns an empty list (caller reports
    "no relevant articles", not a fallback).
    """
    top_k = max(1, min(top_k, 20))
    try:
        col = get_collection()
        count = col.count()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Chroma collection unreadable: %s", exc)
        return _keyword_fallback(query, top_k)

    if count == 0:
        return _keyword_fallback(query, top_k)

    embeddings = _embed([query]) if EMBED_PROVIDER == "ollama" else None
    try:
        if embeddings:
            res = col.query(query_embeddings=embeddings, n_results=top_k)
        else:
            res = col.query(query_texts=[query], n_results=top_k)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Chroma query failed: %s", exc)
        return _keyword_fallback(query, top_k)

    out: list[dict] = []
    ids = res.get("ids", [[]])[0]
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]
    for i in range(len(ids)):
        dist = dists[i]
        if dist is not None and dist > RAG_MAX_DISTANCE:
            continue
        out.append({
            "id": ids[i],
            "document": docs[i],
            "metadata": metas[i],
            "distance": dist,
        })
    return out


def rebuild(db_path: str | None = None) -> int:
    """Rebuild the Chroma collection from SQLite. Returns number indexed."""
    from tapal.config import db_path as config_db_path
    from tapal.store import connect

    db_path = db_path or config_db_path()
    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT id, title, snippet, source, link, locality, published FROM articles"
        ).fetchall()
    finally:
        conn.close()
    if not rows:
        return 0
    col = get_collection()
    try:
        all_ids = col.get().get("ids", [])
        if all_ids:
            col.delete(ids=all_ids)
    except Exception:  # noqa: BLE001
        try:
            col.delete()
        except Exception:  # noqa: BLE001
            pass
    total = 0
    for i in range(0, len(rows), 100):
        batch = rows[i : i + 100]
        add_articles(
            [
                {
                    "id": r[0],
                    "title": r[1] or "",
                    "snippet": r[2] or "",
                    "source": r[3] or "",
                    "link": r[4] or "",
                    "locality": r[5] or "",
                    "published": r[6] or "",
                }
                for r in batch
            ]
        )
        total += len(batch)
    try:
        final_count = col.count()
    except Exception:  # noqa: BLE001
        final_count = total
    return total, final_count
