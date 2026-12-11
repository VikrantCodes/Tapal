"""Briefing: articles grouped by category with links (English only)."""

from __future__ import annotations

from tapal.store import get_articles


def _render(df) -> str:
    if df.empty:
        return "No articles yet. Run: tapal scrape"
    lines = [f"Tapal briefing - {len(df)} articles"]
    for cat, g in df.groupby("category"):
        label = cat or "other"
        lines.append(f"\n### {label} ({len(g)})")
        for _, a in g.iterrows():
            when = a["published"] or ""
            lines.append(f"- {a['title']} [{a['source']}, {when}] {a['link']}")
            if a.get("summary_source") == "llm" and a.get("summary"):
                lines.append(f"  AI summary: {a['summary']}")
            elif a.get("snippet"):
                lines.append(f"  {str(a['snippet'])[:160]}")
    return "\n".join(lines)


def brief(lang: str = "en") -> str:
    """Print a briefing grouped by category (English only)."""
    if lang != "en":
        raise ValueError("Tapal briefing is English-only; use --lang en")
    df = get_articles(order_by="published DESC")
    return _render(df)
