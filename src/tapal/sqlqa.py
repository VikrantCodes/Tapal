"""Text-to-SQL over the articles table with a SELECT-only guard (read-only).

Deterministic templates run first; the LLM is used only when no template
matches.  The generation path ("template" | "llm") is recorded on
generate_sql.last_path so the CLI/UI can display it.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from typing import Any

from tapal.config import db_path as config_db_path

COLUMNS = ("id", "title", "source", "published", "snippet", "link", "category", "locality",
           "taluka", "district", "lat", "lon", "sentiment", "summary", "fetched_at",
           "is_local")
SCHEMA_SNIPPET = ", ".join(COLUMNS)

BANNED = re.compile(r"\b(insert|update|delete|drop|alter|create|replace|attach|pragma|exec|xp_|--|/\*)\b", re.I)

# ---- deterministic template detection -------------------------------------

CATEGORY_WORDS = ["govt scheme", "crime", "accident", "tourism", "civic", "weather", "politics"]
GROUP_BY_WORDS = ["taluka", "district", "locality", "source", "category"]
TIME_WINDOW_SQL = {
    "today": "date(published) >= date('now')",
    "this week": "date(published) >= date('now', '-6 days')",
    "this month": "date(published) >= date('now', 'start of month')",
}
DEFAULT_LIMIT = 10

# The database holds the off-topic wire copy too.  A question about "the
# news" means the local news, so every template counts the same stories the
# feed shows.
LOCAL_ONLY = "COALESCE(is_local, 1) = 1"

_PLACES_CACHE: list[dict[str, Any]] | None = None
_TALUKA_CACHE: set[str] | None = None


def _load_places() -> list[dict[str, Any]]:
    global _PLACES_CACHE
    if _PLACES_CACHE is None:
        import json

        with open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "places.json"),
                  encoding="utf-8") as fh:
            _PLACES_CACHE = json.load(fh).get("places", [])
    return _PLACES_CACHE


def _taluka_names() -> set[str]:
    global _TALUKA_CACHE
    if _TALUKA_CACHE is None:
        _TALUKA_CACHE = {p["taluka"] for p in _load_places() if p.get("taluka")}
    return _TALUKA_CACHE


def _detect(question: str) -> dict[str, Any]:
    q = question.lower()
    found: dict[str, Any] = {}
    for cat in CATEGORY_WORDS:
        if cat in q:
            found["category"] = cat
            break
    if "sentiment" in q:
        found["sentiment"] = True
    for gb in GROUP_BY_WORDS:
        if gb in q:
            found["group_by"] = gb
            break
    for tw in TIME_WINDOW_SQL:
        if tw in q:
            found["time_window"] = tw
            break
    m = re.search(r"\b(?:top|latest|last)\s+(\d+)\b", q)
    if m:
        found["limit"] = int(m.group(1))
    # locality detection: any place name/alias appearing in the question
    places = _load_places()
    for p in places:
        candidates = [p["name"]] + p.get("aliases", [])
        for c in candidates:
            if c and c.lower() in q:
                found["locality"] = p["name"]
                break
        if "locality" in found:
            break
    # taluka detection: any taluka name appearing in the question
    for t in _taluka_names():
        if t and t.lower() in q:
            found["taluka"] = t
            break
    return found


def extract_place(question: str) -> tuple[str | None, str | None]:
    """Return (locality, taluka) named in the question, else (None, None)."""
    d = _detect(question)
    return d.get("locality"), d.get("taluka")


def template_sql(question: str) -> tuple[str, tuple[Any, ...]] | None:
    """Return (sql, params) for a matching deterministic template, else None."""
    d = _detect(question)
    if not d:
        return None
    cat = d.get("category")
    gb = d.get("group_by")
    tw_sql = TIME_WINDOW_SQL.get(d.get("time_window", ""), "")
    limit = d.get("limit", DEFAULT_LIMIT)

    # top-N by group for a category in a time window
    if cat and gb and gb != "category":
        sql = (
            f"SELECT {gb}, COUNT(*) AS n FROM articles "
            f"WHERE category = ? AND {LOCAL_ONLY} "
        )
        params: list[Any] = [cat]
        if tw_sql:
            sql += f"AND {tw_sql} "
        sql += f"AND {gb} IS NOT NULL GROUP BY {gb} ORDER BY n DESC LIMIT {limit}"
        return sql, tuple(params)

    # category + named taluka (e.g. "crime news in Bardez")
    if cat and d.get("taluka"):
        return (
            "SELECT title, source, published FROM articles "
            f"WHERE category = ? AND taluka = ? AND {LOCAL_ONLY} "
            "ORDER BY published DESC LIMIT ?",
            (cat, d["taluka"], limit),
        )

    # sentiment by category (checked before plain count)
    if cat and d.get("sentiment"):
        return (
            "SELECT sentiment, COUNT(*) AS n FROM articles "
            f"WHERE category = ? AND {LOCAL_ONLY} GROUP BY sentiment",
            (cat,),
        )

    # count by category
    if cat and not gb:
        return (
            "SELECT COUNT(*) AS n FROM articles "
            f"WHERE category = ? AND {LOCAL_ONLY}",
            (cat,),
        )

    # latest N articles for a locality
    if d.get("locality") and ("latest" in question.lower() or "recent" in question.lower()):
        return (
            "SELECT title, source, published FROM articles "
            f"WHERE locality = ? AND {LOCAL_ONLY} "
            "ORDER BY published DESC LIMIT ?",
            (d["locality"], limit),
        )

    return None


# ---- LLM fallback ---------------------------------------------------------

SQL_SYSTEM = f"""You write SQLite SELECT queries for the table articles({SCHEMA_SNIPPET}).
Rules: return only one SELECT statement, no comments, no DML/DDL, no attached databases.
Every query must include the predicate COALESCE(is_local, 1) = 1: is_local is 1 for a
local Goa story and 0 for off-topic wire copy, and answers describe the local news only.
Available columns: {SCHEMA_SNIPPET}.
Published is stored as 'YYYY-MM-DD HH:MM:SS' UTC text.
Allowed categories: {', '.join(['crime', 'accident', 'govt_scheme', 'tourism', 'civic', 'environment', 'politics', 'economy', 'weather', 'other'])}.
Allowed talukas: Pernem, Bardez, Tiswadi, Bicholim, Sattari, Ponda, Mormugao, Salcete, Quepem, Sanguem, Canacona, Dharbandora.
Allowed districts: North Goa, South Goa.
"""

FEW_SHOT = [
    ("which taluka had the most crime news this week",
     "SELECT taluka, COUNT(*) AS n FROM articles WHERE category = ? AND COALESCE(is_local, 1) = 1 AND date(published) >= date('now', '-6 days') AND taluka IS NOT NULL GROUP BY taluka ORDER BY n DESC LIMIT 10"),
    ("how many accident news in north goa",
     "SELECT COUNT(*) AS n FROM articles WHERE category = ? AND district = ? AND COALESCE(is_local, 1) = 1"),
    ("latest 5 articles for panaji",
     "SELECT title, source, published FROM articles WHERE locality = ? AND COALESCE(is_local, 1) = 1 ORDER BY published DESC LIMIT 5"),
    ("sentiment for tourism",
     "SELECT sentiment, COUNT(*) AS n FROM articles WHERE category = ? AND COALESCE(is_local, 1) = 1 GROUP BY sentiment"),
    ("top 3 district by govt scheme",
     "SELECT district, COUNT(*) AS n FROM articles WHERE category = ? AND COALESCE(is_local, 1) = 1 AND district IS NOT NULL GROUP BY district ORDER BY n DESC LIMIT 3"),
]


def _few_shot_prompt(question: str) -> str:
    lines = ["Examples (question -> SQL):"]
    for qq, sql in FEW_SHOT:
        lines.append(f"Q: {qq}")
        lines.append(f"A: {sql}")
    lines.append(f"Q: {question}")
    lines.append("A: return only the SQL, no markdown fences.")
    return "\n".join(lines)


# ---- public API -----------------------------------------------------------

last_path: str = "template"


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
    validate_bindings(sql, params)
    conn = connect_readonly(db_path)
    try:
        cur = conn.execute(sql, params)
        columns = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchall()
    finally:
        conn.close()
    return columns, rows


def show_sql(sql: str, params: tuple[Any, ...] = ()) -> str:
    """The statement with its values inlined, for display.

    The SQL is shown to the user so they can see what was asked of the
    database.  Showing "category = ?" alone says nothing, so the values are
    substituted for the display only; the statement that runs is still
    parameterised.
    """
    if not params:
        return sql
    values = list(params)

    def _quote(value: Any) -> str:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(value)
        return "'" + str(value).replace("'", "''") + "'"

    out = sql
    for value in values:
        out = out.replace("?", _quote(value), 1)
    return out


def count_placeholders(sql: str) -> int:
    """How many parameters a statement expects."""
    return _strip_comments(sql).count("?")


def validate_bindings(sql: str, params: tuple[Any, ...]) -> None:
    """Check the parameter count before running, with a readable message.

    SQLite's own error for this is cryptic ("Incorrect number of bindings
    supplied"), so the check is done here instead.
    """
    expected = count_placeholders(sql)
    if expected != len(params):
        raise ValueError(
            f"The generated query expects {expected} parameter(s) but "
            f"{len(params)} were supplied. Please rephrase the question."
        )


# The columns a placeholder can be bound to, and where the value comes from.
_BINDABLE = (
    ("category", "category"),
    ("taluka", "taluka"),
    ("district", "district"),
    ("locality", "locality"),
    ("source", "source"),
)


def bind_params(sql: str, question: str) -> tuple[Any, ...]:
    """Bind the values a statement asks for, in the order it asks for them.

    The LLM is shown examples with ``?`` placeholders, so the SQL it returns
    needs values attached.  Each placeholder is matched to the column it is
    compared against, and that column's value comes from the question.
    """
    detected = _detect(question)
    params: list[Any] = []
    # Find every "column = ?" comparison, in the order it appears.
    pattern = re.compile(
        r"\b(" + "|".join(c for c, _ in _BINDABLE) + r")\s*=\s*\?",
        re.I,
    )
    for match in pattern.finditer(_strip_comments(sql)):
        column = match.group(1).lower()
        value = detected.get(column)
        if value is None:
            raise ValueError(
                f"The generated query filters on '{column}', which the question "
                "does not name. Please rephrase it."
            )
        params.append(value)
    return tuple(params)


def _bind_or_fail(sql: str, question: str) -> tuple[Any, ...]:
    """Bind the parameters for a generated statement, or explain why not."""
    expected = count_placeholders(sql)
    if expected == 0:
        return ()
    params = bind_params(sql, question)
    validate_bindings(sql, params)
    return params


def extract_sql(text: str) -> str:
    """Robustly extract the first SELECT statement from LLM output.

    Strips markdown code fences and surrounding prose, then returns the first
    statement that starts with SELECT (up to its first semicolon or end of text).
    """
    # Remove markdown fences
    text = re.sub(r"```sql\s*", "", text, flags=re.I)
    text = re.sub(r"```\s*", "", text)
    # Find the first SELECT ... statement
    m = re.search(r"(select[^;]*)", text, re.I | re.S)
    if not m:
        return text.strip()
    cand = m.group(1).strip()
    # trim at first semicolon
    end = cand.find(";")
    if end != -1:
        cand = cand[:end]
    return cand.strip()


def generate_sql(question: str, chat_completion=None) -> tuple[str, tuple[Any, ...], str]:
    """Return (sql, params, path) where path is 'template' or 'llm'.

    Templates are tried first and come with their parameters attached.  The
    LLM is used only when no template matches; its SQL is shown examples
    with ``?`` placeholders, so the values are bound from the question
    before the statement is run.  One repair retry includes the error.
    """
    global last_path
    templ = template_sql(question)
    if templ is not None:
        last_path = "template"
        sql, params = templ
        validate_bindings(sql, params)
        return sql, params, "template"

    last_path = "llm"
    if chat_completion is None:
        from tapal.llm import chat_completion as _cc
        chat_completion = _cc

    messages = [
        {"role": "system", "content": SQL_SYSTEM},
        {"role": "user", "content": _few_shot_prompt(question)},
    ]
    text = chat_completion(messages, temperature=0, max_tokens=300)
    sql = extract_sql(text)

    if not is_select_only(sql):
        raise ValueError(f"Generated SQL failed the safety guard: {sql}")
    params = _bind_or_fail(sql, question)
    try:
        run_sql(sql, params)
    except sqlite3.OperationalError as exc:  # noqa: BLE001
        if "unable to open" in str(exc) or "cannot open" in str(exc):
            pass  # DB not created yet; trust the guard
        else:
            raise ValueError(f"Generated SQL failed to execute: {exc}")
    except Exception as exc:  # noqa: BLE001
        # one repair retry including the error message
        repair_msg = [
            {"role": "system", "content": SQL_SYSTEM},
            {"role": "user", "content": _few_shot_prompt(question)},
            {"role": "assistant", "content": sql},
            {"role": "user", "content": f"That SQL failed with: {exc}\nReturn only corrected SQL, no markdown fences."},
        ]
        text2 = chat_completion(repair_msg, temperature=0, max_tokens=300)
        sql = extract_sql(text2)
        if not is_select_only(sql):
            raise ValueError(f"Generated SQL failed the safety guard: {sql}")
        params = _bind_or_fail(sql, question)
        try:
            run_sql(sql, params)
        except sqlite3.OperationalError as exc2:  # noqa: BLE001
            if "unable to open" in str(exc2) or "cannot open" in str(exc2):
                pass
            else:
                raise ValueError(f"Generated SQL failed to execute: {exc2}")
    return sql, params, "llm"
