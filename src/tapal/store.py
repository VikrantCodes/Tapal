"""Store: pandas clean/dedupe, SQLite articles table, parameterised filters."""

from __future__ import annotations

import csv
import os
import random
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from html import unescape
from typing import Any

import pandas as pd
from bs4 import BeautifulSoup
from difflib import SequenceMatcher
from tapal.classify_rules import classify
from tapal.config import db_path as config_db_path
from tapal.places import load_places, match_place, match_place_with_dateline, place_by_name
from tapal.relevance import is_local_story

TITLE_NEAR_DUP_RATIO = 0.92

# UTF-8 text that was decoded as cp1252/latin-1 on its way in ("â€™" for a
# right single quote, "â€œ" for an opening quote).  The byte round-trip
# repairs it; the explicit pairs cover text where the round-trip breaks.
_MOJIBAKE_SUSPECTS = ("â", "Ã", "Â")
_MOJIBAKE_PAIRS = {
    "â€™": "’", "â€˜": "‘", "â€œ": "“", "â€\u009d": "”", "â€“": "–",
    "â€”": "—", "â€¦": "…", "â€¢": "•", "Ã©": "é", "Ã¨": "è",
    "Ã ": "à", "Ã±": "ñ", "â‚¬": "€",
}


def _repair_mojibake(text: str) -> str:
    """Undo a UTF-8-as-cp1252 decode, e.g. "Womenâ€™s" -> "Women’s"."""
    if not text or not any(s in text for s in _MOJIBAKE_SUSPECTS):
        return text
    for encoding in ("cp1252", "latin-1"):
        try:
            repaired = text.encode(encoding).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        if sum(repaired.count(s) for s in _MOJIBAKE_SUSPECTS) < sum(
            text.count(s) for s in _MOJIBAKE_SUSPECTS
        ):
            text = repaired
            break
    for broken, fixed in _MOJIBAKE_PAIRS.items():
        text = text.replace(broken, fixed)
    return text


def _clip_document(text: str, limit: int = 300) -> str:
    """Cut a document to a limit on a word boundary.

    Cutting mid-word leaves the snippet unreadable, which is what the
    summary of an article ends on.  Text with no space in the window is
    hard-cut so the ellipsis still fits inside the limit.  A cut that
    leaves a half-finished sentence is marked with an ellipsis too, so it
    reads as an excerpt instead of as a complete report.
    """
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    window = text[:limit]
    if " " in window:
        cut = window.rsplit(" ", 1)[0].rstrip(",;:-")
    else:
        cut = window[: limit - 1]
    return cut + "…"

CREATE_SQL = """
CREATE TABLE IF NOT EXISTS articles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    source TEXT NOT NULL,
    published TEXT,
    snippet TEXT,
    link TEXT UNIQUE,
    category TEXT,
    locality TEXT,
    taluka TEXT,
    district TEXT,
    lat REAL,
    lon REAL,
    sentiment INTEGER,
    summary TEXT,
    fetched_at TEXT NOT NULL,
    tag_source TEXT,
    summary_source TEXT,
    dateline_place TEXT,
    locality_source TEXT,
    is_local INTEGER DEFAULT 1,
    relevance TEXT
);
"""

def _migrate(conn: sqlite3.Connection) -> None:
    """Add provenance columns to pre-existing databases (safe, idempotent)."""
    cols = {r[1] for r in conn.execute("PRAGMA table_info(articles)")}
    if "tag_source" not in cols:
        conn.execute("ALTER TABLE articles ADD COLUMN tag_source TEXT")
    if "summary_source" not in cols:
        conn.execute("ALTER TABLE articles ADD COLUMN summary_source TEXT")
    if "dateline_place" not in cols:
        conn.execute("ALTER TABLE articles ADD COLUMN dateline_place TEXT")
    if "locality_source" not in cols:
        conn.execute("ALTER TABLE articles ADD COLUMN locality_source TEXT")
    if "is_local" not in cols:
        conn.execute("ALTER TABLE articles ADD COLUMN is_local INTEGER DEFAULT 1")
    if "relevance" not in cols:
        conn.execute("ALTER TABLE articles ADD COLUMN relevance TEXT")
    conn.commit()


def connect(db_path: str | None = None) -> sqlite3.Connection:
    db_path = db_path or config_db_path()
    os_makedirs(db_path)
    conn = sqlite3.connect(db_path)
    conn.execute(CREATE_SQL)
    _migrate(conn)
    return conn


def os_makedirs(db_path: str) -> None:
    import os

    os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)


def _parse_published(published: str | None) -> str | None:
    """Normalise published to ISO-8601 UTC; best effort, returns None if unknown."""
    if not published:
        return None
    published = published.strip()
    try:
        from email.utils import parsedate_to_datetime

        dt = parsedate_to_datetime(published)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        pass
    # "10 Dec" style (goa.gov.in) -> current year
    try:
        dt = datetime.strptime(published, "%d %b")
        dt = dt.replace(year=datetime.now().year, tzinfo=timezone.utc)
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return published


def clean_snippet(snippet: str | None) -> str | None:
    """Strip HTML, unescape entities, collapse whitespace, cap at 300 chars."""
    if snippet is None:
        return None
    text = BeautifulSoup(str(snippet), "html.parser").get_text(" ")
    text = _repair_mojibake(unescape(text)).strip()
    text = " ".join(text.split())
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    return _clip_document(text, 300) if text else None


# A snippet that stops here is an excerpt, not a finished sentence.
_SENTENCE_END = (".", "!", "?", "…", '"', "'", ")", "]", "”", "’")


def _near_duplicate_title(existing: list[str], title: str, ratio: float = TITLE_NEAR_DUP_RATIO) -> bool:
    for old in existing:
        if SequenceMatcher(None, old.lower(), title.lower()).ratio() >= ratio:
            return True
    return False


def clean_and_store(articles: list[dict[str, Any]], db_path: str | None = None) -> int:
    """Clean, dedupe (by link and near-identical title), insert new articles.

    Returns the number of newly inserted rows.
    """
    db_path = db_path or config_db_path()
    if not articles:
        return 0
    df = pd.DataFrame(articles)
    for col in ("title", "source", "link", "snippet", "published", "category", "locality", "taluka", "district", "summary", "dateline_place", "locality_source"):
        if col not in df.columns:
            df[col] = None
    df["title"] = df["title"].astype(str).str.strip()
    df["link"] = df["link"].astype(str).str.strip()
    df["snippet"] = df["snippet"].apply(clean_snippet)
    df["published"] = df["published"].apply(_parse_published)
    df = df[df["title"].ne("") & df["link"].ne("")]
    df = df.drop_duplicates(subset=["link"], keep="first")

    conn = connect(db_path)
    try:
        existing_links = {r[0] for r in conn.execute("SELECT link FROM articles")}
        existing_titles = [r[0] for r in conn.execute("SELECT title FROM articles")]
        new_rows: list[dict[str, Any]] = []
        seen_links = set(existing_links)
        seen_titles = list(existing_titles)
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        for row in df.to_dict("records"):
            link = row["link"]
            title = str(row["title"])
            if link in seen_links or _near_duplicate_title(seen_titles, title):
                continue
            seen_links.add(link)
            seen_titles.append(title)
            category = row.get("category") or classify(title, row.get("snippet") or "")
            place_name, dateline_place, locality_source = match_place_with_dateline(
                title, row.get("snippet") or ""
            )
            if place_name:
                p = place_by_name(place_name)
                location = {
                    "locality": p["name"],
                    "taluka": p["taluka"],
                    "district": p["district"],
                    "lat": p["lat"],
                    "lon": p["lon"],
                }
            else:
                location = {"locality": "Goa-wide", "taluka": None, "district": None, "lat": None, "lon": None}
            is_local, relevance = is_local_story(
                title, row.get("snippet") or "", matched_place=place_name,
                source=row.get("source"),
            )
            new_rows.append(
                {
                    "title": title,
                    "source": row.get("source"),
                    "published": row.get("published"),
                    "snippet": row.get("snippet"),
                    "link": link,
                    "category": category,
                    **location,
                    "sentiment": row.get("sentiment"),
                    "summary": row.get("summary"),
                    "fetched_at": now,
                    "tag_source": "rules",
                    "summary_source": "none",
                    "dateline_place": dateline_place,
                    "locality_source": locality_source,
                    "is_local": 1 if is_local else 0,
                    "relevance": relevance,
                }
            )
        if not new_rows:
            return []
        conn.executemany(
            """
            INSERT INTO articles
            (title, source, published, snippet, link, category, locality, taluka, district, lat, lon, sentiment, summary, fetched_at, is_local, relevance)
            VALUES (:title, :source, :published, :snippet, :link, :category, :locality, :taluka, :district, :lat, :lon, :sentiment, :summary, :fetched_at, :is_local, :relevance)
            """,
            new_rows,
        )
        conn.commit()
        return new_rows
    finally:
        conn.close()


def _time_clause(column: str, rng: str) -> tuple[str, list[Any]]:
    now = datetime.now(timezone.utc)
    spans = {"24h": 1, "7d": 7, "30d": 30}
    days = spans.get(rng)
    if days is None:
        return "", []
    since = (now - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
    return f" AND {column} >= ?", [since]


def filter_sql(
    category: list[str] | None = None,
    district: list[str] | None = None,
    taluka: list[str] | None = None,
    locality: list[str] | None = None,
    sentiment: list[int] | None = None,
    time_range: str | None = None,
    search: str | None = None,
    local_only: bool = False,
) -> tuple[str, list[Any]]:
    """Build a parameterised SELECT WHERE clause + params. All filters parameterised."""
    clauses: list[str] = []
    params: list[Any] = []

    def add(values: list[Any], template: str) -> None:
        if not values:
            return
        placeholders = ",".join("?" for _ in values)
        clauses.append(template.format(placeholders=placeholders))
        params.extend(values)

    if category:
        add(list(category), "category IN ({placeholders})")
    if district:
        add(list(district), "district IN ({placeholders})")
    if taluka:
        add(list(taluka), "taluka IN ({placeholders})")
    if locality:
        add(list(locality), "locality IN ({placeholders})")
    if sentiment:
        add([str(s) for s in sentiment], "sentiment IN ({placeholders})")
    if time_range:
        clause, p = _time_clause("published", time_range)
        if clause:
            clauses.append(clause[4:])  # strip leading " AND "
            params.extend(p)
    if search:
        clauses.append("(title LIKE ? OR snippet LIKE ?)")
        like = f"%{search}%"
        params.extend([like, like])
    if local_only:
        clauses.append("COALESCE(is_local, 1) = 1")

    where = " AND ".join(clauses)
    if where:
        where = "WHERE " + where
    return where, params


def get_articles(
    category: list[str] | None = None,
    district: list[str] | None = None,
    taluka: list[str] | None = None,
    locality: list[str] | None = None,
    sentiment: list[int] | None = None,
    time_range: str | None = None,
    search: str | None = None,
    order_by: str = "published DESC",
    db_path: str | None = None,
    local_only: bool = False,
) -> pd.DataFrame:
    where, params = filter_sql(
        category, district, taluka, locality, sentiment, time_range, search, local_only
    )
    sql = (
        "SELECT id, title, source, published, snippet, link, category, locality, "
        "taluka, district, lat, lon, sentiment, summary, tag_source, summary_source, "
        f"dateline_place, locality_source, is_local, relevance FROM articles {where} "
        f"ORDER BY {order_by}"
    )
    conn = connect(db_path)
    try:
        df = pd.read_sql_query(sql, conn, params=params)
    finally:
        conn.close()
    return df


def locality_counts(db_path: str | None = None) -> pd.DataFrame:
    db_path = db_path or config_db_path()
    conn = connect(db_path)
    try:
        df = pd.read_sql_query(
            """
            SELECT locality, COUNT(*) AS n
            FROM articles
            GROUP BY locality
            """,
            conn,
        )
    finally:
        conn.close()
    return df


def distinct(db_path: str | None = None, column: str = "category") -> list[str]:
    db_path = db_path or config_db_path()
    conn = connect(db_path)
    try:
        rows = conn.execute(f"SELECT DISTINCT {column} FROM articles WHERE {column} IS NOT NULL").fetchall()
    finally:
        conn.close()
    return [r[0] for r in rows]


def repair_summaries(db_path: str | None = None) -> int:
    """Clear stored summaries that are actually prompt/reasoning echoes.

    A leaked summary (model reasoning rather than an answer) is set to empty
    with summary_source='none' so the UI falls back to the clean snippet.
    Returns the number of rows repaired.
    """
    from tapal.enrich import _clean_summary

    db_path = db_path or config_db_path()
    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT id, summary, summary_source FROM articles WHERE summary IS NOT NULL AND summary != ''"
        ).fetchall()
        fixed = 0
        for rid, summary, summary_source in rows:
            cleaned = _clean_summary(summary or "")
            if not cleaned:
                conn.execute(
                    "UPDATE articles SET summary = NULL, summary_source = 'none' WHERE id = ?", (rid,)
                )
                fixed += 1
            elif cleaned != summary:
                conn.execute(
                    "UPDATE articles SET summary = ? WHERE id = ?", (cleaned, rid)
                )
                fixed += 1
        conn.commit()
        return fixed
    finally:
        conn.close()


def repair_mojibake(db_path: str | None = None) -> int:
    """Repair mojibake already stored in title/snippet/summary columns.

    ``clean_snippet`` repairs new scrapes, but rows stored before the
    encoding fix keep their broken characters until they are rewritten.
    Returns the number of rows changed.
    """
    db_path = db_path or config_db_path()
    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT id, title, snippet, summary FROM articles"
        ).fetchall()
        fixed = 0
        for rid, title, snippet, summary in rows:
            updates: list[str] = []
            params: list[Any] = []
            for column, value in (
                ("title", title), ("snippet", snippet), ("summary", summary),
            ):
                if value:
                    repaired = _repair_mojibake(str(value))
                    if repaired != value:
                        updates.append(f"{column} = ?")
                        params.append(repaired)
            if updates:
                conn.execute(
                    f"UPDATE articles SET {', '.join(updates)} WHERE id = ?",
                    (*params, rid),
                )
                fixed += 1
        conn.commit()
        return fixed
    finally:
        conn.close()


def repair_snippets(db_path: str | None = None) -> int:
    """Repair stored snippets that were cut mid-word or mid-sentence.

    Snippets stored before the word-boundary clip end mid-word
    ("…the acc").  The lost words cannot be recovered, so the partial
    final word is dropped and an ellipsis marks the cut.  A snippet that
    ends on a whole word but in the middle of a sentence gets the same
    mark, so it reads as an excerpt.  Returns the number of rows changed.
    """
    db_path = db_path or config_db_path()
    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT id, snippet FROM articles WHERE snippet IS NOT NULL"
        ).fetchall()
        fixed = 0
        for rid, snippet in rows:
            text = str(snippet)
            if not text or text.endswith("…"):
                continue
            trimmed = ""
            if len(text) >= 300 and text[-1].isalnum() and " " in text:
                # Cut mid-word: drop the partial final word.
                trimmed = text.rsplit(" ", 1)[0].rstrip(",;:-") + "…"
            elif len(text) >= 250 and not text.rstrip().endswith(_SENTENCE_END):
                # Cut mid-sentence: mark it as an excerpt.
                trimmed = text.rstrip() + "…"
            if trimmed and trimmed != text:
                conn.execute(
                    "UPDATE articles SET snippet = ? WHERE id = ?", (trimmed, rid)
                )
                fixed += 1
        conn.commit()
        return fixed
    finally:
        conn.close()


def backfill_locations(db_path: str | None = None, all_rows: bool = False) -> int:
    """Backfill location/category and re-clean snippets for stored articles.

    When all_rows is True, recompute location and rule category for every row,
    not only ones with missing values.
    """
    db_path = db_path or config_db_path()
    from tapal.classify_rules import classify
    from tapal.places import load_places, match_place_with_dateline, place_by_name

    places = load_places()
    conn = connect(db_path)
    try:
        if all_rows:
            rows = conn.execute("SELECT id, title, snippet, category, locality, source FROM articles").fetchall()
        else:
            rows = conn.execute(
                "SELECT id, title, snippet, category, locality, source FROM articles WHERE locality IS NULL OR locality = 'Goa-wide' OR category IS NULL OR category = '' OR tag_source IS NULL OR locality_source IS NULL"
            ).fetchall()
        updated = 0
        for rid, title, snippet, category, locality, source in rows:
            updates: list[str] = []
            params: list[Any] = []
            cleaned = clean_snippet(snippet)
            if cleaned is not None and cleaned != (snippet or ""):
                updates.append("snippet = ?")
                params.append(cleaned)
            place_name, dateline_place, locality_source = match_place_with_dateline(title, snippet)
            if place_name and (all_rows or not locality or locality == "Goa-wide"):
                p = place_by_name(place_name, places)
                updates.extend(["locality = ?", "taluka = ?", "district = ?", "lat = ?", "lon = ?"])
                params.extend([p["name"], p["taluka"], p["district"], p["lat"], p["lon"]])
            updates.append("dateline_place = ?")
            params.append(dateline_place)
            updates.append("locality_source = ?")
            params.append(locality_source)
            is_local, relevance = is_local_story(
                title, snippet, places, matched_place=place_name, source=source
            )
            updates.append("is_local = ?")
            params.append(1 if is_local else 0)
            updates.append("relevance = ?")
            params.append(relevance)
            cat = classify(title, snippet)
            if all_rows or (not category or category == ""):
                if cat != "other":
                    updates.append("category = ?")
                    params.append(cat)
                updates.append("tag_source = ?")
                params.append("rules")
                updates.append("summary_source = ?")
                params.append("none")
            if updates:
                conn.execute(
                    f"UPDATE articles SET {', '.join(updates)} WHERE id = ?",
                    (*params, rid),
                )
                updated += 1
        conn.commit()
        return updated
    finally:
        conn.close()


def export_gold(db_path: str | None = None, n: int = 120, out_path: str | None = None) -> str:
    """Export a stratified random sample of articles to a gold CSV.

    Each row is drafted with my best judgment from title+snippet:
    gold_category via classify_rules, gold_place via the keyword place matcher,
    gold_source='assistant-drafted'.  Columns:
    id, title, snippet, gold_category, gold_place, gold_source.
    Returns the path written and prints the first 15 rows for spot-check.
    """
    import csv

    from tapal.classify_rules import classify
    from tapal.places import load_places, match_place

    db_path = db_path or config_db_path()
    out_path = out_path or os.path.join(os.path.dirname(os.path.abspath(db_path)), "gold.csv")
    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT id, title, snippet, category FROM articles WHERE title IS NOT NULL AND snippet IS NOT NULL"
        ).fetchall()
    finally:
        conn.close()
    if not rows:
        with open(out_path, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(
                ["id", "title", "snippet", "gold_category", "gold_place", "gold_source"]
            )
        return out_path

    # Stratify by category (draw proportionally, min 1 per present category).
    by_cat: dict[str, list[tuple]] = {}
    for rid, title, snippet, cat in rows:
        by_cat.setdefault(cat or "other", []).append((rid, title, snippet, cat))

    total = len(rows)
    chosen: list[tuple] = []
    for cat, items in by_cat.items():
        k = max(1, round(len(items) / total * n))
        k = min(k, len(items))
        chosen.extend(random.sample(items, k))
    if len(chosen) > n:
        chosen = random.sample(chosen, n)
    chosen.sort(key=lambda r: r[0])

    places = load_places()
    drafted: list[tuple] = []
    for rid, title, snippet, _cat in chosen:
        gold_category = classify(title, snippet)
        gold_place = match_place(title, snippet, places) or ""
        drafted.append((rid, title or "", snippet or "", gold_category, gold_place, "assistant-drafted"))

    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "title", "snippet", "gold_category", "gold_place", "gold_source"])
        for row in drafted:
            w.writerow(row)

    # Spot-check: print the first 15 drafted rows.
    print(f"export-gold: drafted {len(drafted)} rows -> {out_path}")
    print("First 15 drafted rows (spot-check):")
    print("id | title | snippet | gold_category | gold_place | gold_source")
    for rid, title, snippet, gc, gp, gs in drafted[:15]:
        print(f"{rid} | {title[:60]} | {snippet[:50]} | {gc} | {gp} | {gs}")
    return out_path


def load_gold(path: str) -> list[dict[str, str]]:
    """Load gold CSV rows; returns list of dicts with id/title/snippet/gold_category/gold_place."""
    import csv

    rows: list[dict[str, str]] = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append(r)
    return rows

