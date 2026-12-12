"""Chroma index over article title + snippet (default embedder, optional Ollama).

Upsert by id so re-adding never duplicates. Chroma never breaks scrape/enrich:
every call is wrapped in try/except.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any

from tapal.config import chroma_dir as config_chroma_dir, EMBED_PROVIDER, LLM_TIMEOUT, OLLAMA_BASE_URL, RAG_LOOSE, RAG_STRICT

logger = logging.getLogger("tapal.index")

# ChromaDB is imported lazily.  It is a heavy import with a large dependency
# tree, and the dashboard (map, filters, briefing, insights) must keep working
# when it is missing or broken — only the Ask tab's RAG path needs it.
try:  # pragma: no cover - depends on the local environment
    import chromadb as _chromadb

    CHROMA_IMPORT_ERROR: str | None = None
except Exception as exc:  # noqa: BLE001
    _chromadb = None
    CHROMA_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
    logger.warning("ChromaDB unavailable (%s) — the RAG path is disabled", exc)


def chroma_available() -> bool:
    """True when ChromaDB could be imported and is usable."""
    return _chromadb is not None


_COLLECTION_NAME = "articles"
_COSINE_METADATA = {"hnsw:space": "cosine"}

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


def _make_settings():
    """Build the Chroma settings once, with telemetry disabled.

    The same instance is reused for every client: Chroma keys its client
    cache by a settings identifier, so building a new Settings object each
    time would make it believe two different clients exist for one path.
    """
    if _chromadb is None:
        return None
    try:
        return _chromadb.Settings(anonymized_telemetry=False)
    except Exception:  # noqa: BLE001
        return None


_CHROMA_SETTINGS = _make_settings()


def _client(chroma_dir: str):
    """Create a persistent Chroma client."""
    if _CHROMA_SETTINGS is not None:
        return _chromadb.PersistentClient(path=chroma_dir, settings=_CHROMA_SETTINGS)
    return _chromadb.PersistentClient(path=chroma_dir)


def _wipe(chroma_dir: str) -> None:
    """Delete the vector directory and drop any cached client for it.

    The index is a cache and can always be rebuilt from SQLite.  Chroma keeps
    a process-wide client cache keyed by path, so the cache has to be cleared
    too — otherwise the next client would reuse the broken handle and fail
    with the very error we are recovering from.
    """
    import shutil

    try:
        shutil.rmtree(chroma_dir, ignore_errors=True)
    except Exception:  # noqa: BLE001
        pass
    try:
        from chromadb.api.shared_system_client import SharedSystemClient

        SharedSystemClient.clear_system_cache()
    except Exception:  # noqa: BLE001
        pass


def get_collection():
    """Return the article collection, healing an unusable index on the way.

    The vector index is a derived cache of the SQLite article table.  If the
    on-disk directory was written by an incompatible Chroma version (or is
    otherwise corrupt), it is discarded and rebuilt from SQLite instead of
    failing the whole RAG path.
    """
    global _collection
    if _collection is not None:
        return _collection
    if _chromadb is None:
        raise RuntimeError(
            "ChromaDB is not available ("
            + (CHROMA_IMPORT_ERROR or "not installed")
            + ")"
        )
    chroma_dir = config_chroma_dir()
    os.makedirs(chroma_dir, exist_ok=True)
    try:
        client = _client(chroma_dir)
        try:
            _collection = client.get_collection(_COLLECTION_NAME)
        except Exception:  # noqa: BLE001 - collection simply does not exist yet
            _collection = client.create_collection(
                _COLLECTION_NAME, metadata=_COSINE_METADATA
            )
        return _collection
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Vector index at %s is unusable (%s); rebuilding from SQLite",
            chroma_dir, exc,
        )
        _collection = None
        _wipe(chroma_dir)
        os.makedirs(chroma_dir, exist_ok=True)
        client = _client(chroma_dir)
        _collection = client.create_collection(
            _COLLECTION_NAME, metadata=_COSINE_METADATA
        )
        try:
            rebuild()
        except Exception as rebuild_exc:  # noqa: BLE001
            logger.warning("Vector index rebuild failed: %s", rebuild_exc)
        return _collection


def collection_metric_name() -> str:
    """Return the distance metric name of the collection (e.g. 'cosine' or 'l2')."""
    try:
        meta = get_collection().metadata or {}
    except Exception:
        return "unknown"
    return str(meta.get("hnsw:space", "l2"))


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
            api_base=OLLAMA_BASE_URL,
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


def _keyword_fallback(query: str, top_k: int, db_path: str | None = None) -> list[dict]:
    """SQLite whole-word search over title+snippet with content words only.

    Drops generic words, requires at least one content-word match, ranks by
    number of matches. Labels each hit with source="keyword". Never raises.
    """
    from tapal.sqlqa import run_sql

    words = [w for w in re.findall(r"[a-zA-Z0-9]+", query.lower()) if w not in _STOPWORDS]
    if not words:
        return []
    try:
        columns, rows = run_sql(
            "SELECT id, title, snippet, source, link, locality, published FROM articles "
            "WHERE COALESCE(is_local, 1) = 1",
            db_path=db_path,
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
                        "source": "keyword",
                    },
                )
            )
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [item for _count, _id, item in scored[:top_k]]


def _query_content_words(query: str) -> list[str]:
    """Content words of a query (stopwords removed), for whole-word matching."""
    return [w for w in re.findall(r"[a-zA-Z0-9]+", query.lower()) if w not in _STOPWORDS]


def search(query: str, top_k: int = 5, db_path: str | None = None,
           allow_fallback: bool = True) -> list[dict]:
    """Semantic search with strict/loose distance acceptance, then keyword fallback.

    A vector hit is accepted if:
      * cosine distance <= RAG_STRICT, OR
      * distance <= RAG_LOOSE AND at least one content word of the query appears
        as a whole word in the hit's title/snippet (hybrid vector + keyword).

    Accepted hits are labelled ``vector``.  If none are accepted and
    ``allow_fallback`` is true, a whole-word keyword search over title/snippet is
    tried; those hits are labelled ``keyword``.  Otherwise returns an empty list
    (caller reports "no relevant articles").  Never raises.
    """
    top_k = max(1, min(top_k, 20))
    try:
        col = get_collection()
        count = col.count()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Chroma collection unreadable: %s", exc)
        return _keyword_fallback(query, top_k, db_path) if allow_fallback else []

    if count == 0:
        return _keyword_fallback(query, top_k, db_path) if allow_fallback else []

    query_words = _query_content_words(query)
    embeddings = _embed([query]) if EMBED_PROVIDER == "ollama" else None
    try:
        if embeddings:
            res = col.query(query_embeddings=embeddings, n_results=top_k)
        else:
            res = col.query(query_texts=[query], n_results=top_k)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Chroma query failed: %s", exc)
        return _keyword_fallback(query, top_k, db_path) if allow_fallback else []

    out: list[dict] = []
    ids = res.get("ids", [[]])[0]
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]
    for i in range(len(ids)):
        dist = dists[i]
        accepted = False
        if dist is not None and dist <= RAG_STRICT:
            accepted = True
        elif dist is not None and dist <= RAG_LOOSE and query_words:
            text = f"{(metas[i] or {}).get('title') or ''} {docs[i] or ''}"
            if _whole_word_count(text, query_words) >= 1:
                accepted = True
        if not accepted:
            continue
        out.append({
            "id": ids[i],
            "document": docs[i],
            "metadata": metas[i],
            "distance": dist,
            "source": "vector",
        })
    if out:
        return out
    # Hybrid fallback: no vector hits passed strict/loose -> keyword search.
    return _keyword_fallback(query, top_k, db_path) if allow_fallback else []


def search_debug(query: str, top_k: int = 5) -> dict:
    """Debug search: return top 5 hits with RAW distances (even above threshold),
    plus both thresholds, embedder name, and metric name.

    Chroma's embedding space distance depends on the metric: cosine distance
    ranges 0..2 (lower = more similar).  Inspect the distances printed here to
    judge RAG_STRICT / RAG_LOOSE: lower = stricter, higher = looser.
    """
    top_k = max(1, min(top_k, 20))
    embedder = "ollama/nomic-embed-text" if EMBED_PROVIDER == "ollama" else "chromadb/default"
    result: dict = {
        "query": query,
        "top_k": top_k,
        "strict": RAG_STRICT,
        "loose": RAG_LOOSE,
        "embedder": embedder,
        "metric": collection_metric_name(),
        "hits": [],
    }
    try:
        col = get_collection()
        count = col.count()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Chroma collection unreadable: %s", exc)
        result["error"] = str(exc)
        return result

    if count == 0:
        result["count"] = 0
        return result
    result["count"] = count

    embeddings = _embed([query]) if EMBED_PROVIDER == "ollama" else None
    try:
        if embeddings:
            res = col.query(query_embeddings=embeddings, n_results=top_k)
        else:
            res = col.query(query_texts=[query], n_results=top_k)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Chroma query failed: %s", exc)
        result["error"] = str(exc)
        return result

    ids = res.get("ids", [[]])[0]
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]
    for i in range(len(ids)):
        dist = dists[i]
        accepted = False
        if dist is not None and dist <= RAG_STRICT:
            accepted = True
        elif dist is not None and dist <= RAG_LOOSE and _query_content_words(query):
            text = f"{(metas[i] or {}).get('title') or ''} {docs[i] or ''}"
            if _whole_word_count(text, _query_content_words(query)) >= 1:
                accepted = True
        result["hits"].append({
            "id": ids[i],
            "document": docs[i],
            "metadata": metas[i],
            "distance": dist,
            "accepted": accepted,
        })
    return result


def rebuild(db_path: str | None = None) -> tuple[int, int, str]:
    """Rebuild the Chroma collection (cosine space) from SQLite.

    Returns (number indexed, final collection count, metric name).
    """
    from tapal.config import db_path as config_db_path
    from tapal.store import connect

    db_path = db_path or config_db_path()
    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT id, title, snippet, source, link, locality, published FROM articles "
            "WHERE COALESCE(is_local, 1) = 1"
        ).fetchall()
    finally:
        conn.close()
    if not rows:
        return 0, 0, collection_metric_name()

    # Recreate the collection with cosine distance so rebuild always uses it.
    global _collection
    _collection = None
    chroma_dir = config_chroma_dir()
    os.makedirs(chroma_dir, exist_ok=True)
    try:
        client = _client(chroma_dir)
        try:
            client.delete_collection(_COLLECTION_NAME)
        except Exception:  # noqa: BLE001
            pass
        col = client.create_collection(_COLLECTION_NAME, metadata=_COSINE_METADATA)
    except Exception as exc:  # noqa: BLE001
        # The on-disk index is unreadable (e.g. written by another Chroma
        # version).  It is only a cache, so discard it and start clean.
        logger.warning("Discarding unusable vector index at %s (%s)", chroma_dir, exc)
        _wipe(chroma_dir)
        os.makedirs(chroma_dir, exist_ok=True)
        client = _client(chroma_dir)
        col = client.create_collection(_COLLECTION_NAME, metadata=_COSINE_METADATA)
    _collection = col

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
    return total, final_count, collection_metric_name()


def _write_rag_strict(value: float) -> None:
    """Persist the suggested RAG_STRICT into src/tapal/config.py."""
    import os

    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.py")
    with open(config_path, encoding="utf-8") as fh:
        content = fh.read()
    import re

    new_line = f"RAG_STRICT = {value:.6f}  # suggested via tapal calibrate-rag"
    content, n = re.subn(
        r"^RAG_STRICT = .*$",
        new_line,
        content,
        flags=re.M,
    )
    if n == 0:
        content += f"\n{new_line}\n"
    with open(config_path, "w", encoding="utf-8") as fh:
        fh.write(content)


def calibrate_rag(probes_path: str = "data/rag_probes.json", demo_csv: str = "data/sample_articles.csv",
                  top_k: int = 10) -> str:
    """Probe RAG distances using demo data and probe queries.

    Indexes the synthetic demo data into a *temporary* Chroma collection
    (cosine space), runs each probe, and prints the expected-hit distance and
    best-wrong-hit distance per probe.  Suggests RAG_STRICT between the two
    groups and writes it to config.py.  Both thresholds (RAG_STRICT, RAG_LOOSE)
    live in config.py; this tool only refines RAG_STRICT.
    """
    import csv
    import json
    import tempfile

    import chromadb

    probes = json.load(open(probes_path, encoding="utf-8"))
    demo_rows = []
    with open(demo_csv, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            demo_rows.append(r)

    tmpdir = tempfile.mkdtemp(prefix="tapal-calibrate-")
    client = _chromadb.PersistentClient(path=tmpdir)
    col = client.create_collection("calibrate", metadata=_COSINE_METADATA)

    ids = [str(i) for i in range(len(demo_rows))]
    docs = [(r.get("title", "") or "") + " " + (r.get("snippet", "") or "") for r in demo_rows]
    metas = [
        {"title": r.get("title", "") or "", "source": r.get("source", "") or "", "link": r.get("link", "") or ""}
        for r in demo_rows
    ]
    col.add(ids=ids, documents=docs, metadatas=metas)

    lines = [
        f"calibrate-rag: {len(probes)} probes, {len(demo_rows)} demo docs, metric={collection_metric_name()}",
    ]
    expected_dists: list[float] = []
    wrong_dists: list[float] = []
    for probe in probes:
        q = probe["query"]
        expected_sub = str(probe.get("expected_title", "")).lower()
        res = col.query(query_texts=[q], n_results=top_k)
        ids_q = res.get("ids", [[]])[0]
        docs_q = res.get("documents", [[]])[0]
        dists_q = res.get("distances", [[]])[0]
        exp_dist = None
        wrong_dist = None
        for i in range(len(ids_q)):
            d = dists_q[i]
            title = (docs_q[i] or "").lower()
            if expected_sub and expected_sub in title:
                exp_dist = d
            else:
                if wrong_dist is None or (d is not None and d < wrong_dist):
                    wrong_dist = d
        if exp_dist is not None:
            expected_dists.append(exp_dist)
        if wrong_dist is not None:
            wrong_dists.append(wrong_dist)
        exp_s = f"{exp_dist:.4f}" if exp_dist is not None else "NOT FOUND"
        wrong_s = f"{wrong_dist:.4f}" if wrong_dist is not None else "NONE"
        lines.append(f"  {q}: expected={exp_s}  best_wrong={wrong_s}")

    if expected_dists and wrong_dists:
        suggested = (max(expected_dists) + min(wrong_dists)) / 2
    elif expected_dists:
        suggested = max(expected_dists) * 1.25
    elif wrong_dists:
        suggested = min(wrong_dists) * 0.75
    else:
        suggested = RAG_STRICT

    lines.append("")
    lines.append(f"max expected distance: {max(expected_dists):.4f}" if expected_dists else "max expected distance: N/A")
    lines.append(f"min wrong distance: {min(wrong_dists):.4f}" if wrong_dists else "min wrong distance: N/A")
    lines.append(f"suggested RAG_STRICT: {suggested:.4f}")
    lines.append(f"current RAG_STRICT: {RAG_STRICT}  (RAG_LOOSE: {RAG_LOOSE})")
    _write_rag_strict(suggested)
    lines.append(f"updated config.py RAG_STRICT to {suggested:.4f}")
    return "\n".join(lines)

