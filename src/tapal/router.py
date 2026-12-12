"""Question router: sql | rag | both."""

from __future__ import annotations

SQL_KEYWORDS = ("how many", "count", "most", "fewest", "which taluka", "which district",
                "list", "compare", "more than", "less than", "rank", "top",
                "latest", "recent")
RAG_KEYWORDS = ("what", "tell me", "summary", "summarise", "summarize", "happen",
                "details", "about", "who", "why")


_LLM = None


def route(question: str, chat_completion=None) -> str:
    """Pick sql, rag or both. LLM decides when available, keyword fallback otherwise."""
    if chat_completion is None:
        chat_completion = _LLM
    q = question.lower()
    if chat_completion is not None:
        try:
            messages = [
                {"role": "system", "content": (
                    "You route a user question about Goa news to one of: sql, rag, both. "
                    "sql = aggregate/compare questions needing the database (counts, most, which taluka/district). "
                    "rag = questions asking what news says about a topic (search headlines/snippets). "
                    "both = needs both. Reply with exactly one word: sql, rag, or both.")},
                {"role": "user", "content": question},
            ]
            ans = chat_completion(messages, temperature=0, max_tokens=10).strip().lower()
            if ans in ("sql", "rag", "both"):
                return ans
        except Exception:  # noqa: BLE001
            pass
    if any(k in q for k in SQL_KEYWORDS):
        return "sql"
    if any(k in q for k in RAG_KEYWORDS):
        return "rag"
    return "both"
