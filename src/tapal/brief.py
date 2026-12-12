"""Briefing: one short hook line per article (English only).

Two entry points:
  * :func:`brief`         - plain text for the CLI.
  * :func:`briefing_payload` - structured groups for the dashboard UI.

Both share :func:`tapal.hooks.hook_line`, so the CLI and the UI always show
the same one-line summary and never expose an LLM prompt or reasoning echo.
"""

from __future__ import annotations

import math

from tapal.config import CATEGORIES
from tapal.hooks import hook_line
from tapal.store import get_articles


def _is_demo(title, source) -> bool:
    """True for synthetic sample rows, mirroring the feed cards.

    The sample file marks its rows with the source "Tapal Demo" and a
    "Tapal Demo:" title prefix; either marker is enough.
    """
    source = str(source or "").strip().lower()
    title = str(title or "").strip().lower()
    return (
        "demo" in source
        or title.startswith("demo:")
        or title.startswith("tapal demo")
    )


def _has_pin(row) -> bool:
    """True when the row carries coordinates (pandas reports them as NaN)."""
    for value in (row.get("lat"), row.get("lon")):
        if value is None:
            return False
        try:
            if math.isnan(float(value)):
                return False
        except (TypeError, ValueError):
            return False
    return True


def briefing_payload(db_path: str | None = None, limit: int | None = None) -> dict:
    """Return the briefing as structured data for the dashboard.

    Shape:
        {"total": int, "groups": [{"category": str, "count": int,
                                   "items": [{"id", "title", "hook", "source",
                                              "when", "locality", "link",
                                              "is_demo", "has_pin"}]}]}
    """
    # The briefing is a local-news surface: off-topic wire copy is kept
    # out of it.
    df = get_articles(order_by="published DESC", db_path=db_path, local_only=True)
    if df.empty:
        return {"total": 0, "groups": []}
    if limit:
        df = df.head(limit)

    order = {cat: i for i, cat in enumerate(CATEGORIES)}
    df = df.assign(_cat=df["category"].fillna("other"))
    df = df.sort_values(
        by="_cat",
        key=lambda s: s.map(lambda c: order.get(c, len(order))),
    )

    groups = []
    for category, group in df.groupby("_cat", sort=False):
        items = []
        for _, row in group.iterrows():
            items.append(
                {
                    "id": int(row["id"]),
                    "title": row["title"],
                    "hook": hook_line(row),
                    "source": row.get("source") or "",
                    "when": row.get("published") or "",
                    "locality": row.get("locality") or "Goa-wide",
                    "link": row.get("link") or "",
                    "is_demo": _is_demo(row.get("title"), row.get("source")),
                    "has_pin": _has_pin(row),
                }
            )
        groups.append(
            {"category": str(category), "count": len(items), "items": items}
        )
    return {"total": int(len(df)), "groups": groups}


def _render(df) -> str:
    if df.empty:
        return "No articles yet. Run: tapal scrape"
    lines = [f"Tapal briefing — {len(df)} articles"]
    for cat, group in df.groupby("category"):
        label = cat or "other"
        lines.append(f"\n### {label} ({len(group)})")
        for _, row in group.iterrows():
            when = row["published"] or ""
            hook = hook_line(row)
            lines.append(
                f"- {row['title']} [{row['source']}, {when}]"
                + (f" — {hook}" if hook else "")
            )
    return "\n".join(lines)


def brief(lang: str = "en") -> str:
    """Print a briefing grouped by category (English only)."""
    if lang != "en":
        raise ValueError("Tapal briefing is English-only; use --lang en")
    df = get_articles(order_by="published DESC")
    return _render(df)
