"""Enrichment: batch LLM tagging with Pydantic validation and one JSON retry."""

from __future__ import annotations

import json
import logging
from typing import Any

from pydantic import BaseModel, field_validator

from tapal.config import BATCH_SIZE, CATEGORIES, SENTIMENTS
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


SYSTEM = (
    "You label Goa news headlines. Return only a JSON list, one object per input id, "
    "with keys id, category, locality, sentiment, summary. Use only the allowed values. "
    f"Categories: {', '.join(CATEGORIES)}. Sentiment: -1, 0, or 1. "
    "Locality: a Goa locality named in the article, or 'Goa-wide'. "
    "Summary: one sentence, no source claims beyond the headline/snippet."
)

_USER_TEMPLATE = """Articles to label (JSON):
{items}

Return only the JSON list."""


def _build_prompt(batch: list[dict]) -> str:
    items = [{"id": a["id"], "title": a.get("title") or "", "snippet": a.get("snippet") or ""} for a in batch]
    return _USER_TEMPLATE.format(items=json.dumps(items, ensure_ascii=False))


def _parse_response(text: str) -> list[dict[str, Any]] | None:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("[")
        end = text.rfind("]")
        if start != -1 and end != -1 and end > start:
            try:
                data = json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                return None
        else:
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


def enrich_rows(rows: list[dict]) -> list[dict[str, Any]]:
    """Tag rows in batches of BATCH_SIZE. Invalid JSON is retried once, then skipped."""
    enriched: list[dict[str, Any]] = []
    for i in range(0, len(rows), BATCH_SIZE):
        batch = rows[i:i + BATCH_SIZE]
        prompt = _build_prompt(batch)
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
        text = ""
        try:
            text = chat_completion(messages)
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM batch failed: %s", exc)
            continue
        parsed = _parse_response(text)
        if parsed is None:
            logger.warning("Invalid JSON from LLM, retrying once")
            try:
                text = chat_completion(messages + [{"role": "assistant", "content": text},
                                                   {"role": "user", "content": "Return only valid JSON, no markdown."}])
            except Exception as exc:  # noqa: BLE001
                logger.warning("LLM retry failed: %s", exc)
                continue
            parsed = _parse_response(text)
        if parsed is None:
            logger.warning("Skipping batch (%d articles): invalid JSON", len(batch))
            continue
        by_id = {e["id"]: e for e in parsed}
        for a in batch:
            if a["id"] in by_id:
                enriched.append(by_id[a["id"]])
            else:
                logger.warning("No enrichment for id %s, skipping", a.get("id"))
    return enriched


def enrich(db_path: str | None = None) -> int:
    """Enrich articles missing category/sentiment/summary; persist to SQLite."""
    from tapal.config import DB_PATH as _DB
    from tapal.store import connect

    db_path = db_path or _DB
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
        return len(enriched)
    finally:
        conn.close()
