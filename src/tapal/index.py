"""Chroma index over article title + snippet (default embedder, light usage)."""

from __future__ import annotations

import chromadb

from tapal.config import CHROMA_DIR, TOP_K

_collection = None


def get_collection():
    global _collection
    if _collection is None:
        import os
        os.makedirs(CHROMA_DIR, exist_ok=True)
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        _collection = client.get_or_create_collection("articles")
    return _collection


def add_articles(rows: list[dict]) -> None:
    if not rows:
        return
    col = get_collection()
    ids = [str(r["id"]) for r in rows]
    docs = [(r.get("title") or "") + " " + (r.get("snippet") or "") for r in rows]
    metas = [{"source": r.get("source") or "", "link": r.get("link") or "",
              "locality": r.get("locality") or ""} for r in rows]
    col.add(ids=ids, documents=docs, metadatas=metas)


def search(query: str, top_k: int = TOP_K) -> list[dict]:
    col = get_collection()
    res = col.query(query_texts=[query], n_results=max(1, min(top_k, 20)))
    out: list[dict] = []
    ids = res.get("ids", [[]])[0]
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]
    for i in range(len(ids)):
        out.append({"id": ids[i], "document": docs[i], "metadata": metas[i], "distance": dists[i]})
    return out
