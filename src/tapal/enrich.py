"""Enrichment: batch LLM tagging with Pydantic validation, small-model
safeguards (single-article split, rule-based fallback, template summary).
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from typing import Any

from pydantic import BaseModel, field_validator

from tapal.classify_rules import classify
from tapal.config import BATCH_SIZE, CATEGORIES, SENTIMENTS
from tapal.index import add_articles as index_add
from tapal.llm import chat_completion

logger = logging.getLogger("tapal.enrich")


class Enrichment(BaseModel):
    id: int
    category: str
    locality: str
    sentiment: int
    summary: str

    @field_validator("category")
    @classmethod
    def _category(cls, v: str) -> str:
        if v not in CATEGORIES:
            raise ValueError(f"bad category {v}")
        return v

    @field_validator("sentiment")
    @classmethod
    def _sentiment(cls, v: int) -> int:
        if v not in SENTIMENTS:
            raise ValueError(f"bad sentiment {v}")
        return v

    @field_validator("locality")
    @classmethod
    def _locality(cls, v: str) -> str:
        return v.strip() or "Goa-wide"


FEW_SHOT = [
    {"id": 1, "title": "Panaji water supply plan", "snippet": "Panaji plans alternative water supply by lifting raw water from Sanquelim.", "category": "civic", "locality": "Panaji", "sentiment": 0, "summary": "Panaji plans a new water supply project."},
    {"id": 2, "title": "Two hurt in Margao crash", "snippet": "A car and scooter collided on Margao main road injuring two people.", "category": "accident", "locality": "Margao", "sentiment": -1, "summary": "Two people injured in a Margao road crash."},
]

SYSTEM = (
    "You label Goa news headlines. Return only a JSON list, one object per input id, "
    "with keys id, category, locality, sentiment, summary. Use only the allowed values. "
    f"Categories: {', '.join(CATEGORIES)}. Sentiment: -1, 0, or 1. "
    "Locality: a Goa locality named in the article, or 'Goa-wide'. "
    "Summary: maximum 25 words, one sentence, no claims beyond the headline/snippet."
)


def _build_prompt(batch: list[dict]) -> str:
    examples = json.dumps(FEW_SHOT, ensure_ascii=False)
    items = [{"id": a["id"], "title": a.get("title") or "", "snippet": a.get("snippet") or ""} for a in batch]
    return (
        f"Examples: {examples}\n"
        f"Articles to label (JSON): {json.dumps(items, ensure_ascii=False)}\n"
        "Return only the JSON list."
    )


def _parse_response(text: str) -> list[dict[str, Any]] | None:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        text = _clean_json(text)
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return None
    if not isinstance(data, list):
        return None
    out: list[dict[str, Any]] = []
    for obj in data:
        try:
            valid = Enrichment(**obj)
            out.append({"id": valid.id, "category": valid.category, "locality": valid.locality,
                        "sentiment": valid.sentiment, "summary": valid.summary})
        except Exception:  # noqa: BLE001
            logger.warning("Enrichment validation failed for %r", obj)
    return out or None


def _clean_json(text: str) -> str:
    start = min([i for i in (text.find("["), text.find("{")) if i != -1] or [-1])
    end = max([i for i in (text.rfind("]"), text.rfind("}")) if i != -1] or [-1])
    if start == -1 or end == -1 or end <= start:
        return text
    return text[start : end + 1]


def _template_summary(title: str) -> str:
    t = (title or "").strip()
    return (t[:117] + "...") if len(t) > 120 else t


def _rule_based(article: dict) -> dict[str, Any]:
    return {
        "id": article["id"],
        "category": classify(article.get("title", ""), article.get("snippet", "")),
        "locality": "Goa-wide",
        "sentiment": 0,
        "summary": _template_summary(article.get("title", "")),
    }


def _enrich_one(article: dict) -> dict[str, Any] | None:
    """Single-article enrichment with two JSON retries; never returns None."""
    prompt = _build_prompt([article])
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    text = ""
    for _ in range(2):
        try:
            text = chat_completion(messages, role="enrich", json_mode=True)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Single enrich LLM call failed: %s", exc)
            break
        parsed = _parse_response(text)
        if parsed:
            return parsed[0]
        logger.warning("Invalid JSON from LLM, retrying once")
    return None


def enrich_rows(batch_rows: list[dict]) -> list[dict[str, Any]]:
    """Tag rows in batches of BATCH_SIZE. Failed batches split into singles;
    singles that still fail use rule-based category + template summary."""
    enriched: list[dict[str, Any]] = []
    llm_count = 0
    rules_count = 0
    for i in range(0, len(batch_rows), BATCH_SIZE):
        batch = batch_rows[i : i + BATCH_SIZE]
        prompt = _build_prompt(batch)
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
        parsed: list[dict[str, Any]] | None = None
        for _ in range(2):
            try:
                text = chat_completion(messages, role="enrich", json_mode=True)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Batch enrich LLM call failed: %s", exc)
                text = ""
                break
            parsed = _parse_response(text)
            if parsed is not None:
                break
            logger.warning("Invalid JSON from LLM batch, retrying once")
        if parsed is None:
            # split into singles
            for article in batch:
                single = _enrich_one(article)
                if single is not None:
                    enriched.append(single)
                    llm_count += 1
                else:
                    enriched.append(_rule_based(article))
                    rules_count += 1
            continue
        by_id = {e["id"]: e for e in parsed}
        for article in batch:
            if article["id"] in by_id:
                enriched.append(by_id[article["id"]])
                llm_count += 1
            else:
                enriched.append(_rule_based(article))
                rules_count += 1
    logger.info("Enrichment: %d via LLM, %d via rule-based fallback", llm_count, rules_count)
    return enriched


def enrich(db_path: str | None = None) -> int:
    """Enrich articles missing category/sentiment/summary; persist to SQLite and index."""
    from tapal.config import db_path as _db_path
    from tapal.store import connect, get_articles

    db_path = db_path or _db_path()
    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT id, title, snippet FROM articles WHERE category IS NULL OR sentiment IS NULL OR summary IS NULL"
        ).fetchall()
    finally:
        conn.close()
    if not rows:
        return 0
    data = [{"id": r[0], "title": r[1] or "", "snippet": r[2] or ""} for r in rows]
    enriched = enrich_rows(data)
    conn = connect(db_path)
    try:
        conn.executemany(
            "UPDATE articles SET category = ?, locality = ?, sentiment = ?, summary = ? WHERE id = ?",
            [(e["category"], e["locality"], e["sentiment"], e["summary"], e["id"]) for e in enriched],
        )
        conn.commit()
    finally:
        conn.close()
    # Index the enriched rows for RAG (Chroma never breaks enrich).
    full = get_articles(db_path=db_path)
    id_to_row = {int(r["id"]): r for _, r in full.iterrows()}
    index_rows = [id_to_row[e["id"]] for e in enriched if e["id"] in id_to_row]
    index_add(index_rows)
    return len(enriched)
