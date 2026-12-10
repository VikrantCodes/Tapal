"""Text-to-SQL over the articles table with a SELECT-only guard (read-only)."""

from __future__ import annotations

import re
import sqlite3
from typing import Any

from tapal.config import db_path as config_db_path

COLUMNS = ("id", "title", "source", "published", "snippet", "link", "category", "locality",
           "taluka", "district", "lat", "lon", "sentiment", "summary", "fetched_at")
SCHEMA_SNIPPET = ", ".join(COLUMNS)

BANNED = re.compile(r"\b(insert|update|delete|drop|alter|create|replace|attach|pragma|exec|xp_|--|/\*)\b", re.I)


def _strip_comments(sql: str) -> str:
    sql = re.sub(r"--[^\n]*", "\n", sql)
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    return sql


def is_select_only(sql: str) -> bool:
    """True only for a single read-only SELECT statement."""
    cleaned = _strip_comments(sql).strip()
    if not cleaned:
        return False
    if cleaned.rstrip(";") != cleaned and ";" in cleaned[:-1]:
        return False
    cleaned = cleaned.rstrip(";")
    if not re.match(r"\s*select\b", cleaned, re.I):
        return False
    return BANNED.search(cleaned) is None


def connect_readonly(db_path: str | None = None) -> sqlite3.Connection:
    import os
    db_path = db_path or config_db_path()
    os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
    uri = f"file:{os.path.abspath(db_path)}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def run_sql(sql: str, params: tuple[Any, ...] = (), db_path: str | None = None
            ) -> tuple[list[str], list[tuple]]:
    """Execute a parameterised SELECT-only query; returns (columns, rows)."""
    if not is_select_only(sql):
        raise ValueError("Only a single read-only SELECT statement is allowed")
    conn = connect_readonly(db_path)
    try:
        cur = conn.execute(sql, params)
        columns = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchall()
    finally:
        conn.close()
    return columns, rows


SQL_SYSTEM = f"""You write SQLite SELECT queries for the table articles({SCHEMA_SNIPPET}).
Rules: return only one SELECT statement, no comments, no DML/DDL, no attached databases.
Available columns: {SCHEMA_SNIPPET}.
Published is stored as 'YYYY-MM-DD HH:MM:SS' UTC text.
"""


def _extract_sql(text: str) -> str:
    m = re.search(r"```sql\s*(.*?)```", text, re.S | re.I)
    if m:
        return m.group(1).strip()
    m = re.search(r"(select.*)", text, re.S | re.I)
    if m:
        cand = m.group(1).strip()
        end = cand.rfind(";")
        return cand[: end + 1] if end != -1 else cand
    return text.strip()


def generate_sql(question: str, chat_completion=None) -> str:
    if chat_completion is None:
        from tapal.llm import chat_completion as _cc
        chat_completion = _cc
    messages = [
        {"role": "system", "content": SQL_SYSTEM},
        {"role": "user", "content": f"Question: {question}\nReturn only the SQL."},
    ]
    text = chat_completion(messages, temperature=0, max_tokens=300)
    return _extract_sql(text)
