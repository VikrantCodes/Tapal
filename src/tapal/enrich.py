"""Enrichment: per-article single-label classification via the LLM (ENRICH_MODEL
only), rule-based locality/sentiment, LLM summaries only for govt_scheme articles.

Every article keeps a provenance: tag_source ('llm'|'rules') and
summary_source ('llm'|'rules'|'none').  Rules are the fallback when the small
local model cannot produce a usable label.
"""

from __future__ import annotations

import logging
from typing import Any

from tapal.classify_rules import classify, sentiment
from tapal.config import BATCH_SIZE, CATEGORIES
from tapal.index import add_articles as index_add
from tapal.llm import chat_completion
from tapal.store import connect, get_articles

logger = logging.getLogger("tapal.enrich")

CLASSIFY_EXAMPLES = [
    ("Panaji water supply plan", "Panaji plans alternative water supply.", "civic"),
    ("Two hurt in Margao crash", "A car and scooter collided on Margao main road injuring two people.", "accident"),
]

SUMMARY_EXAMPLES = [
    ("Quepem water supply scheme", "goa.gov.in",
     "The Goa government launched a water supply scheme for farmers in Quepem.",
     "Quepem water supply scheme launched for farmers."),
]


def _classify_prompt(title: str, snippet: str) -> str:
    s = (snippet or "")[:300]
    examples = "\n".join(
        f"TITLE: {t}\nSNIPPET: {sn}\nLABEL: {c}" for t, sn, c in CLASSIFY_EXAMPLES
    )
    return (
        "Classify the Goa news headline into exactly one category.\n"
        f"Allowed categories: {', '.join(CATEGORIES)}.\n"
        "Answer with exactly one word from the list, lowercase, no punctuation.\n"
        f"{examples}\n"
        f"TITLE: {title}\n"
        f"SNIPPET: {s}\n"
        "LABEL:"
    )


def _summary_prompt(title: str, source: str, snippet: str) -> str:
    s = (snippet or "")[:300]
    examples = "\n".join(
        f"TITLE: {t}\nSOURCE: {src}\nSNIPPET: {sn}\nSUMMARY: {sm}"
        for t, src, sn, sm in SUMMARY_EXAMPLES
    )
    return (
        "Write a one-sentence summary (max 25 words) of the Goa news item, "
        "using only the title and snippet. No claims beyond them.\n"
        f"{examples}\n"
        f"TITLE: {title}\n"
        f"SOURCE: {source}\n"
        f"SNIPPET: {s}\n"
        "SUMMARY:"
    )


def _label_category(title: str, snippet: str) -> tuple[str, str, int]:
    """Return (category, tag_source, per_article_retries).

    LLM single-label classification; anything unusable falls back to rules.
    """
    retries = 0
    prompt = _classify_prompt(title, snippet)
    messages = [
        {"role": "system", "content": "You classify Goa news headlines into one category word."},
        {"role": "user", "content": prompt},
    ]
    text = ""
    try:
        text = chat_completion(messages, role="enrich", temperature=0, max_tokens=16)
    except Exception as exc:  # noqa: BLE001
        logger.warning("LLM classify call failed: %s", exc)
        text = ""
    label = (text or "").strip().lower()
    # strip surrounding punctuation / quotes
    label = label.strip('"\'.,:;()[]{}')
    # per-article retry once on empty/unusable
    if label not in CATEGORIES:
        retries += 1
        try:
            text = chat_completion(messages, role="enrich", temperature=0, max_tokens=16)
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM classify retry failed: %s", exc)
            text = ""
        label = (text or "").strip().lower().strip('"\'.,:;()[]{}')
    if label in CATEGORIES:
        return label, "llm", retries
    return classify(title, snippet), "rules", retries


def _label_summary(title: str, source: str, snippet: str) -> tuple[str, str]:
    """Return (summary, summary_source). LLM summary; 'none' on failure."""
    prompt = _summary_prompt(title, source, snippet)
    messages = [
        {"role": "system", "content": "You write a one-sentence news summary."},
        {"role": "user", "content": prompt},
    ]
    text = ""
    try:
        text = chat_completion(messages, role="enrich", temperature=0.2, max_tokens=60)
    except Exception as exc:  # noqa: BLE001
        logger.warning("LLM summary call failed: %s", exc)
        text = ""
    summary = (text or "").strip().strip('"\'')
    if summary:
        return summary, "llm"
    return "", "none"


def enrich_rows(articles: list[dict], retry_rules: bool = False) -> list[dict[str, Any]]:
    """Classify each article with a single-label LLM call, rules as fallback.

    Locality stays keyword-based (already in the row); sentiment is rule-based.
    LLM summaries are produced only for govt_scheme articles.
    Returns enriched rows with tag_source and summary_source set.
    """
    enriched: list[dict[str, Any]] = []
    llm_tagged = 0
    rules_used = 0
    failed_calls = 0
    per_article_retries = 0

    for article in articles:
        title = article.get("title") or ""
        snippet = article.get("snippet") or ""
        source = article.get("source") or ""

        category, tag_source, retries = _label_category(title, snippet)
        per_article_retries += retries
        if tag_source == "llm":
            llm_tagged += 1
        else:
            rules_used += 1

        summary = ""
        summary_source = "none"
        if category == "govt_scheme":
            summary, summary_source = _label_summary(title, source, snippet)
            if summary_source != "llm":
                failed_calls += 1

        enriched.append(
            {
                "id": article["id"],
                "category": category,
                "locality": article.get("locality") or "Goa-wide",
                "sentiment": sentiment(title, snippet),
                "summary": summary,
                "tag_source": tag_source,
                "summary_source": summary_source,
            }
        )

    logger.info(
        "Enrichment: LLM tagged %d, rules %d, failed LLM calls %d, per-article retries %d",
        llm_tagged, rules_used, failed_calls, per_article_retries,
    )
    return enriched


def enrich(db_path: str | None = None, retry_rules: bool = False) -> int:
    """Enrich articles: upgrade rule-based tags via single-label LLM classification.

    Default: rows with tag_source IS NULL OR tag_source='rules'.
    --retry-rules: rows with tag_source='rules'.
    """
    from tapal.config import db_path as _db_path

    db_path = db_path or _db_path()
    conn = connect(db_path)
    try:
        if retry_rules:
            rows = conn.execute(
                "SELECT id, title, snippet, source, category, tag_source FROM articles WHERE tag_source = 'rules'"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, title, snippet, source, category, tag_source FROM articles "
                "WHERE tag_source IS NULL OR tag_source = 'rules'"
            ).fetchall()
    finally:
        conn.close()
    if not rows:
        return 0

    data = [
        {"id": r[0], "title": r[1] or "", "snippet": r[2] or "", "source": r[3] or ""}
        for r in rows
    ]
    enriched = enrich_rows(data, retry_rules=retry_rules)

    conn = connect(db_path)
    try:
        conn.executemany(
            """
            UPDATE articles
            SET category = ?, tag_source = ?, summary_source = ?, sentiment = ?, summary = ?
            WHERE id = ?
            """,
            [
                (
                    e["category"], e["tag_source"], e["summary_source"],
                    e["sentiment"], e["summary"], e["id"],
                )
                for e in enriched
            ],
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


def eval_tagger(db_path: str | None = None) -> str:
    """Compare the LLM single-label classifier vs keyword rules on the DB.

    Returns a report string: agreement %, category confusion table, and up to
    5 disagreement examples.
    """
    from tapal.config import db_path as _db_path
    from tapal.store import connect

    db_path = db_path or _db_path()
    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT id, title, snippet, category, tag_source FROM articles"
        ).fetchall()
    finally:
        conn.close()
    if not rows:
        return "eval-tagger: no articles to evaluate."

    agree = 0
    total = 0
    confusion: dict[tuple[str, str], int] = {}
    disagreements: list[tuple[int, str, str, str]] = []
    for rid, title, snippet, cat_rules, _tag_source in rows:
        cat_llm, _tag_source_llm, _retries = _label_category(title, snippet)
        total += 1
        key = (cat_rules or "none", cat_llm)
        confusion[key] = confusion.get(key, 0) + 1
        if (cat_rules or "none") == cat_llm:
            agree += 1
        else:
            disagreements.append((rid, title or "", cat_rules or "none", cat_llm))

    agreement = (agree / total * 100) if total else 0.0
    lines = [f"eval-tagger: {total} articles, agreement {agreement:.1f}%"]
    lines.append("Confusion table (rules -> llm):")
    for (r, l), n in sorted(confusion.items()):
        lines.append(f"  {r} -> {l}: {n}")
    lines.append("Disagreement examples (up to 5):")
    for rid, title, r, l in disagreements[:5]:
        lines.append(f"  id={rid} rules={r} llm={l}: {title[:90]}")
    return "\n".join(lines)

