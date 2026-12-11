"""Player progress: XP, badges, streaks and explored places.

Gamification state is persisted in a small SQLite table so progress survives
Streamlit restarts (each browser tab is a fresh session otherwise).  The
table lives beside the articles database by default but can be pointed
elsewhere with ``TAPAL_PROGRESS_DB``.

Schema:
    progress(key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)

All values are JSON encoded.  Every function degrades gracefully: if the
progress database cannot be opened the caller still gets a working in-memory
fallback, so a read-only filesystem never breaks the dashboard.
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import date, datetime, timedelta, timezone
from typing import Any

from tapal.config import db_path as config_db_path

PROGRESS_KEY = "player"

# Badge definitions: key -> (label, requirement description, hint).
BADGES: dict[str, dict[str, str]] = {
    "first_pin": {
        "label": "First Contact",
        "hint": "Click your first map pin",
    },
    "map_hopper": {
        "label": "Map Hopper",
        "hint": "Explore 5 different localities",
    },
    "local_explorer": {
        "label": "Local Explorer",
        "hint": "Read stories from 10 localities",
    },
    "news_hunter": {
        "label": "News Hunter",
        "hint": "Open 25 articles",
    },
    "category_crawler": {
        "label": "Category Crawler",
        "hint": "Filter across 5 categories",
    },
    "briefing_reader": {
        "label": "Briefing Reader",
        "hint": "Read the daily briefing",
    },
    "streak_3": {
        "label": "On a Roll",
        "hint": "Return for 3 days in a row",
    },
}

LEVELS = [
    (0, "Newcomer"),
    (10, "Scout"),
    (30, "Explorer"),
    (60, "Navigator"),
    (100, "Cartographer"),
    (160, "Goa Authority"),
]


def progress_db_path() -> str:
    """Path of the progress database."""
    override = os.environ.get("TAPAL_PROGRESS_DB")
    if override:
        return override
    return os.path.join(os.path.dirname(os.path.abspath(config_db_path())), "progress.db")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _today() -> str:
    return date.today().isoformat()


def _connect(path: str | None = None) -> sqlite3.Connection | None:
    path = path or progress_db_path()
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        # A short busy timeout so two browser tabs writing at once wait for
        # the lock instead of raising "database is locked".
        conn = sqlite3.connect(path, timeout=10.0)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS progress ("
            "key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)"
        )
        return conn
    except Exception:  # noqa: BLE001 - progress must never break the app
        return None


def default_state() -> dict[str, Any]:
    return {
        "xp": 0,
        "badges": [],
        "localities": [],
        "categories": [],
        "articles_opened": 0,
        "days": [],
        "last_active": "",
    }


def load_state(path: str | None = None) -> dict[str, Any]:
    """Load the player state; returns defaults when nothing is stored."""
    state = default_state()
    conn = _connect(path)
    if conn is None:
        return state
    try:
        row = conn.execute(
            "SELECT value FROM progress WHERE key = ?", (PROGRESS_KEY,)
        ).fetchone()
    except Exception:  # noqa: BLE001
        row = None
    finally:
        conn.close()
    if not row:
        return state
    try:
        stored = json.loads(row[0])
    except (TypeError, ValueError):
        return state
    if isinstance(stored, dict):
        state.update(stored)
    state["badges"] = list(state.get("badges") or [])
    state["localities"] = list(state.get("localities") or [])
    state["categories"] = list(state.get("categories") or [])
    state["days"] = list(state.get("days") or [])
    return state


def save_state(state: dict[str, Any], path: str | None = None) -> None:
    """Persist the player state; silently ignores storage failures."""
    conn = _connect(path)
    if conn is None:
        return
    try:
        conn.execute(
            "INSERT INTO progress (key, value, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
            "updated_at = excluded.updated_at",
            (PROGRESS_KEY, json.dumps(state, default=str), _now()),
        )
        conn.commit()
    except Exception:  # noqa: BLE001
        pass
    finally:
        conn.close()


def _award(state: dict[str, Any], key: str) -> bool:
    """Add a badge if it is not already earned. Returns True when newly earned."""
    badges = state.setdefault("badges", [])
    if key in badges:
        return False
    if key in BADGES:
        badges.append(key)
        state["xp"] = int(state.get("xp", 0)) + 25
        return True
    return False


def _streak(state: dict[str, Any]) -> int:
    days = [d for d in state.get("days", []) if isinstance(d, str)]
    if not days:
        return 0
    ordered = sorted(set(days), reverse=True)
    today = date.today()
    try:
        newest = datetime.strptime(ordered[0], "%Y-%m-%d").date()
    except ValueError:
        return 0
    if newest not in (today, today - timedelta(days=1)):
        return 0
    streak = 1
    cursor = newest
    for d in ordered[1:]:
        try:
            parsed = datetime.strptime(d, "%Y-%m-%d").date()
        except ValueError:
            continue
        if parsed == cursor - timedelta(days=1):
            streak += 1
            cursor = parsed
        else:
            break
    return streak


def touch(state: dict[str, Any], path: str | None = None) -> dict[str, Any]:
    """Record activity for today and refresh the daily streak badge."""
    days = state.setdefault("days", [])
    today = _today()
    if today not in days:
        days.append(today)
        state["days"] = days[-60:]
        state["xp"] = int(state.get("xp", 0)) + 5
    state["last_active"] = today
    if _streak(state) >= 3:
        _award(state, "streak_3")
    save_state(state, path)
    return state


def record_event(
    event: str,
    value: str | None = None,
    path: str | None = None,
    state: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Record a player event.

    Events:
        ``pin``       - a map pin was opened (``value`` = locality)
        ``article``   - an article was opened
        ``category``  - a category filter was used (``value`` = category)
        ``briefing``  - the briefing tab was read
        ``locality``  - a locality was selected from the feed (``value`` = locality)

    Returns the updated state and the list of badges newly earned.
    """
    state = state if state is not None else load_state(path)
    earned: list[str] = []

    if event == "pin":
        state["xp"] = int(state.get("xp", 0)) + 5
        if _award(state, "first_pin"):
            earned.append("first_pin")
    elif event == "article":
        state["articles_opened"] = int(state.get("articles_opened", 0)) + 1
        state["xp"] = int(state.get("xp", 0)) + 3
        if state["articles_opened"] >= 25:
            if _award(state, "news_hunter"):
                earned.append("news_hunter")
    elif event == "category" and value:
        cats = state.setdefault("categories", [])
        if value not in cats:
            cats.append(value)
            state["xp"] = int(state.get("xp", 0)) + 2
        if len(cats) >= 5:
            if _award(state, "category_crawler"):
                earned.append("category_crawler")
    elif event == "locality" and value:
        locs = state.setdefault("localities", [])
        if value not in locs:
            locs.append(value)
            state["xp"] = int(state.get("xp", 0)) + 4
        if len(locs) >= 5:
            if _award(state, "map_hopper"):
                earned.append("map_hopper")
        if len(locs) >= 10:
            if _award(state, "local_explorer"):
                earned.append("local_explorer")
    elif event == "briefing":
        state["xp"] = int(state.get("xp", 0)) + 8
        if _award(state, "briefing_reader"):
            earned.append("briefing_reader")

    state = touch(state, path)
    return state, earned


def level_for(xp: int) -> tuple[int, str, int, int]:
    """Return (level_number, level_name, xp_floor, xp_needed_for_next)."""
    xp = int(xp or 0)
    level = 1
    name = LEVELS[0][1]
    floor = 0
    for idx, (threshold, label) in enumerate(LEVELS, start=1):
        if xp >= threshold:
            level = idx
            name = label
            floor = threshold
    if level < len(LEVELS):
        next_floor = LEVELS[level][0]
    else:
        next_floor = floor
    needed = max(0, next_floor - floor)
    return level, name, floor, needed


def progress_summary(state: dict[str, Any] | None = None) -> dict[str, Any]:
    """Summarise player progress for the UI."""
    state = state if state is not None else load_state()
    xp = int(state.get("xp", 0))
    level, name, floor, needed = level_for(xp)
    streak = _streak(state)
    pct = 100.0 if needed == 0 else min(100.0, round((xp - floor) / needed * 100, 1))
    badges = [
        {
            "key": key,
            "label": meta["label"],
            "hint": meta["hint"],
            "earned": key in (state.get("badges") or []),
        }
        for key, meta in BADGES.items()
    ]
    return {
        "xp": xp,
        "level": level,
        "level_name": name,
        "level_floor": floor,
        "next_level_xp": needed,
        "level_pct": pct,
        "streak": streak,
        "localities": len(state.get("localities") or []),
        "articles_opened": int(state.get("articles_opened", 0)),
        "badges": badges,
        "earned_count": sum(1 for b in badges if b["earned"]),
        "total_badges": len(badges),
    }


def reset(path: str | None = None) -> None:
    """Delete all stored progress."""
    save_state(default_state(), path)
