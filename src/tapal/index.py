"""Chroma index over article title + snippet (default embedder, optional Ollama).

Upsert by id so re-adding never duplicates. Chroma never breaks scrape/enrich:
every call is wrapped in try/except.
"""

from __future__ import annotations

import os
from typing import Any

import chromadb

from tapal.config import chroma_dir as config_chroma_dir, EMBED_PROVIDER, LLM_TIMEOUT, OLLAMA_API_BASE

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


import logging

logger = logging.getLogger("tapal.index")


def add_articles(rows: list[dict]) -> None:
    """Upsert articles (id dedup). Never raises."""
    if not rows:
        return
    try:
        col = get_collection()
        ids = [str(r["id"]) for r in rows]
        docs = [(r.get("title") or "") + " " + (r.get("snippet") or "") for r in rows]
        metas = [
            {
                "source": r.get("source") or "",
                "link": r.get("link") or "",
                "locality": r.get("locality") or "",
            }
            for r in rows
        ]
        embeddings = _embed(docs)
        try:
            if embeddings:
                col.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embeddings)
            else:
                col.upsert(ids=ids, documents=docs, metadatas=metas)
        except Exception:  # noqa: BLE001
            # last-resort: delete then add
            try:
                col.delete(ids=ids)
            except Exception:  # noqa: BLE001
                pass
            col.add(ids=ids, documents=docs, metadatas=metas, embeddings=embeddings)
    except Exception as exc:  # noqa: BLE001 - Chroma never breaks scrape
        logger.warning("Chroma add_articles failed: %s", exc)


def search(query: str, top_k: int = 5) -> list[dict]:
    col = get_collection()
    embeddings = _embed([query]) if EMBED_PROVIDER == "ollama" else None
    try:
        if embeddings:
            res = col.query(query_embeddings=embeddings, n_results=max(1, min(top_k, 20)))
        else:
            res = col.query(query_texts=[query], n_results=max(1, min(top_k, 20)))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Chroma search failed: %s", exc)
        return []
    out: list[dict] = []
    ids = res.get("ids", [[]])[0]
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]
    for i in range(len(ids)):
        out.append({"id": ids[i], "document": docs[i], "metadata": metas[i], "distance": dists[i]})
    return out


def rebuild(db_path: str | None = None) -> int:
    """Rebuild the Chroma collection from SQLite. Returns number indexed."""
    from tapal.config import db_path as config_db_path
    from tapal.store import connect

    db_path = db_path or config_db_path()
    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT id, title, snippet, source, link, locality FROM articles"
        ).fetchall()
    finally:
        conn.close()
    if not rows:
        return 0
    col = get_collection()
    try:
        col.delete()  # clear collection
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
                }
                for r in batch
            ]
        )
        total += len(batch)
    return total
