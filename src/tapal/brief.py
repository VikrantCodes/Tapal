"""Multilingual briefing: articles grouped by category with links."""

from __future__ import annotations

from tapal.store import get_articles
from tapal.llm import chat_completion


def _render(df, lang: str) -> str:
    if df.empty:
        return "No articles yet. Run: tapal scrape"
    lines = [f"Tapal briefing ({lang}) - {len(df)} articles"]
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
    text = "\n".join(lines)
    if lang != "en":
        try:
            translated = chat_completion(
                [{"role": "system", "content": f"Translate this news briefing into {lang}. Keep links and names unchanged."},
                 {"role": "user", "content": text}],
                temperature=0.2, max_tokens=1500)
            if translated.strip():
                return translated.strip()
        except Exception:  # noqa: BLE001
            lines.insert(1, f"(Translation unavailable for {lang}; showing English.)")
            return "\n".join(lines)
    return text


def brief(lang: str = "en") -> str:
    df = get_articles(order_by="published DESC")
    return _render(df, lang)
