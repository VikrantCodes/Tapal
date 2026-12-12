"""Read-only insights over the article database.

Everything here is a plain aggregate query against SQLite: no LLM, no writes.
The results back the dashboard hero strip, the hotspot leaderboard, the
category mix bar, the 7-day activity sparkline and the source health panel.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any

from tapal.config import CATEGORIES, db_path as config_db_path


def _connect(db_path: str | None = None) -> sqlite3.Connection:
    from tapal.store import connect

    return connect(db_path or config_db_path())


def _rows(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> list[dict]:
    cur = conn.execute(sql, params)
    cols = [c[0] for c in cur.description or []]
    return [dict(zip(cols, row)) for row in cur.fetchall()]


def overview(db_path: str | None = None) -> dict[str, Any]:
    """Headline numbers for the hero strip."""
    conn = _connect(db_path)
    try:
        row = conn.execute(
            """
            SELECT
              COUNT(*) AS total,
              SUM(CASE WHEN locality IS NOT NULL AND locality != 'Goa-wide' THEN 1 ELSE 0 END) AS located,
              COUNT(DISTINCT source) AS sources,
              COUNT(DISTINCT locality) AS localities,
              MAX(published) AS latest,
              SUM(CASE WHEN summary_source = 'llm' THEN 1 ELSE 0 END) AS summarised,
              SUM(CASE WHEN COALESCE(is_local, 1) = 1 THEN 1 ELSE 0 END) AS local,
              SUM(CASE WHEN COALESCE(is_local, 1) = 1
                       AND lat IS NOT NULL AND lon IS NOT NULL
                       THEN 1 ELSE 0 END) AS local_located
            FROM articles
            """
        ).fetchone()
    finally:
        conn.close()
    total = int(row[0] or 0)
    located = int(row[1] or 0)
    # The corpus holds the off-topic wire copy too, so the local feed and the
    # geocoding coverage are measured against the local stories alone.
    local = int(row[6] or 0)
    local_located = int(row[7] or 0)
    return {
        "total": total,
        "located": located,
        "located_pct": round(located / total * 100, 1) if total else 0.0,
        "sources": int(row[2] or 0),
        "localities": int(row[3] or 0),
        "latest": row[4] or "",
        "summarised": int(row[5] or 0),
        "local": local,
        "local_geocoded_pct": round(local_located / local * 100, 1) if local else 0.0,
    }


def hotspots(limit: int = 5, db_path: str | None = None) -> list[dict]:
    """Talukas with the most articles, with their dominant category."""
    conn = _connect(db_path)
    try:
        rows = _rows(
            conn,
            """
            SELECT taluka, COUNT(*) AS n FROM articles
            WHERE taluka IS NOT NULL AND taluka != ''
              AND COALESCE(is_local, 1) = 1
            GROUP BY taluka ORDER BY n DESC, taluka ASC LIMIT ?
            """,
            (max(1, limit),),
        )
        for r in rows:
            cat = conn.execute(
                """
                SELECT category, COUNT(*) AS c FROM articles
                WHERE taluka = ? AND category IS NOT NULL
                  AND COALESCE(is_local, 1) = 1
                GROUP BY category ORDER BY c DESC LIMIT 1
                """,
                (r["taluka"],),
            ).fetchone()
            r["category"] = (cat[0] if cat else "other") or "other"
            r["count"] = int(r["n"])
    finally:
        conn.close()
    return rows


def category_mix(db_path: str | None = None) -> list[dict]:
    """Article count per category, ordered by the canonical category order."""
    conn = _connect(db_path)
    try:
        rows = _rows(
            conn,
            """
            SELECT COALESCE(NULLIF(category, ''), 'other') AS category, COUNT(*) AS n
            FROM articles WHERE COALESCE(is_local, 1) = 1 GROUP BY category
            """,
        )
    finally:
        conn.close()
    counts = {r["category"]: int(r["n"]) for r in rows}
    total = sum(counts.values()) or 1
    out = [
        {
            "category": cat,
            "count": counts.get(cat, 0),
            "pct": round(counts.get(cat, 0) / total * 100, 1),
        }
        for cat in CATEGORIES
    ]
    extra = {k: v for k, v in counts.items() if k not in CATEGORIES}
    for cat, n in sorted(extra.items(), key=lambda kv: -kv[1]):
        out.append({"category": cat, "count": n, "pct": round(n / total * 100, 1)})
    return [r for r in out if r["count"] > 0]


def timeline(days: int = 7, db_path: str | None = None) -> list[dict]:
    """Article counts per day for the last N days (oldest first)."""
    days = max(2, min(days, 60))
    since = (datetime.now(timezone.utc) - timedelta(days=days - 1)).strftime("%Y-%m-%d")
    conn = _connect(db_path)
    try:
        rows = _rows(
            conn,
            """
            SELECT substr(published, 1, 10) AS day, COUNT(*) AS n
            FROM articles
            WHERE published IS NOT NULL AND published >= ?
              AND COALESCE(is_local, 1) = 1
            GROUP BY day ORDER BY day ASC
            """,
            (since,),
        )
    finally:
        conn.close()
    counts = {r["day"]: int(r["n"]) for r in rows}
    out = []
    for i in range(days):
        d = (datetime.now(timezone.utc) - timedelta(days=days - 1 - i)).strftime("%Y-%m-%d")
        out.append({"day": d, "count": counts.get(d, 0)})
    return out


def source_health(db_path: str | None = None) -> list[dict]:
    """Per-source article counts and freshness."""
    conn = _connect(db_path)
    try:
        rows = _rows(
            conn,
            """
            SELECT source,
                   COUNT(*) AS n,
                   MAX(published) AS latest,
                   COUNT(DISTINCT locality) AS localities
            FROM articles WHERE COALESCE(is_local, 1) = 1
            GROUP BY source ORDER BY n DESC, source ASC
            """,
        )
    finally:
        conn.close()
    for r in rows:
        r["count"] = int(r["n"])
        r["localities"] = int(r["localities"])
    return rows


def locality_board(limit: int = 8, db_path: str | None = None) -> list[dict]:
    """Most-covered localities with their dominant category and top headline."""
    conn = _connect(db_path)
    try:
        rows = _rows(
            conn,
            """
            SELECT locality, COUNT(*) AS n FROM articles
            WHERE locality IS NOT NULL AND locality != 'Goa-wide'
              AND COALESCE(is_local, 1) = 1
            GROUP BY locality ORDER BY n DESC, locality ASC LIMIT ?
            """,
            (max(1, limit),),
        )
        for r in rows:
            r["count"] = int(r["n"])
            cat = conn.execute(
                """
                SELECT category, COUNT(*) AS c FROM articles
                WHERE locality = ? AND category IS NOT NULL
                GROUP BY category ORDER BY c DESC LIMIT 1
                """,
                (r["locality"],),
            ).fetchone()
            r["category"] = (cat[0] if cat else "other") or "other"
            title = conn.execute(
                "SELECT title FROM articles WHERE locality = ? ORDER BY published DESC LIMIT 1",
                (r["locality"],),
            ).fetchone()
            r["headline"] = (title[0] if title else "") or ""
    finally:
        conn.close()
    return rows


def sentiment_split(db_path: str | None = None) -> dict[str, int]:
    """Counts by sentiment bucket."""
    conn = _connect(db_path)
    try:
        rows = _rows(
            conn,
            """
            SELECT COALESCE(sentiment, 0) AS s, COUNT(*) AS n
            FROM articles WHERE COALESCE(is_local, 1) = 1 GROUP BY s
            """,
        )
    finally:
        conn.close()
    out = {"negative": 0, "neutral": 0, "positive": 0}
    for r in rows:
        key = {-1: "negative", 0: "neutral", 1: "positive"}.get(int(r["s"]), "neutral")
        out[key] += int(r["n"])
    return out


def dashboard_snapshot(db_path: str | None = None) -> dict[str, Any]:
    """One call that returns every aggregate the dashboard needs."""
    return {
        "overview": overview(db_path),
        "hotspots": hotspots(5, db_path),
        "category_mix": category_mix(db_path),
        "timeline": timeline(7, db_path),
        "sources": source_health(db_path),
        "localities": locality_board(8, db_path),
        "sentiment": sentiment_split(db_path),
    }
