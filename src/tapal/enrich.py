"""Enrichment: per-article single-label classification via the LLM (ENRICH_MODEL
only), rule-based locality/sentiment, LLM summaries only for govt_scheme articles.

Every article keeps a provenance: tag_source ('llm'|'rules') and
summary_source ('llm'|'rules'|'none').  Rules are the fallback when the small
local model cannot produce a usable label.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from tapal.classify_rules import classify, sentiment
from tapal.config import BATCH_SIZE, CATEGORIES, ENRICH_MODEL, LLM_TIMEOUT, OLLAMA_API_BASE
from tapal.index import add_articles as index_add
from tapal.llm import chat_completion
from tapal.store import connect, get_articles

import litellm
import requests

logger = logging.getLogger("tapal.enrich")

litellm.drop_params = True

THINK_RE = re.compile(r"```.*?```", re.S)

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


def _parse_label(text: str, categories: list[str] | None = None) -> str | None:
    """Parse a model output into a single category label.

    Tolerant: lowercase, strips punctuation/quotes, accepts "Category: crime",
    "crime.", "**crime**", and a sentence containing exactly one allowed label.
    Takes the first allowed word found; rejects if two different labels appear.
    Returns the category or None if unparsable.
    """
    if not text:
        return None
    if categories is None:
        categories = CATEGORIES
    cat_set = set(categories)
    # Normalize: replace non-alphanumeric (except underscore) with spaces,
    # then split.  Underscores are kept so "govt_scheme" stays intact.
    normalized = re.sub(r"[^a-z0-9_\s]", " ", text.lower())
    words = normalized.split()
    found = [w for w in words if w in cat_set]
    if not found:
        return None
    unique = set(found)
    if len(unique) > 1:
        return None  # ambiguous: two different labels
    return unique.pop()


def _label_category(title: str, snippet: str) -> tuple[str, str, int]:
    """Return (category, tag_source, per_article_retries).

    LLM single-label classification with tolerant parsing; anything unusable
    falls back to rules.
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
    label = _parse_label(text)
    if label is None:
        retries += 1
        try:
            text = chat_completion(messages, role="enrich", temperature=0, max_tokens=16)
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM classify retry failed: %s", exc)
            text = ""
        label = _parse_label(text)
    if label is not None:
        return label, "llm", retries
    return classify(title, snippet), "rules", retries


def _call_llm(messages: list[dict], model: str, temperature: float, max_tokens: int) -> str:
    """Call litellm.completion directly with a given model; return text or raise."""
    kwargs = dict(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        api_base=OLLAMA_API_BASE,
        api_key=None,
        timeout=LLM_TIMEOUT,
    )
    resp = litellm.completion(**kwargs)
    return _extract_text(resp.choices[0].message)


def _extract_text(message) -> str:
    """Combine content + reasoning_content and strip think blocks."""
    content = getattr(message, "content", None) or ""
    reasoning = getattr(message, "reasoning_content", None) or ""
    text = (content + "\n" + reasoning).strip()
    return THINK_RE.sub("", text).strip()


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

    Evaluates ONLY articles where the LLM returned a valid label (never reports
    rule-vs-rule agreement). Returns a report string: total, LLM valid, LLM
    failed (with %), agreement among valid ones, confusion table, and up to
    10 disagreement examples (title, rules label, llm label).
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

    total = len(rows)
    llm_valid = 0
    llm_failed = 0
    agree = 0
    confusion: dict[tuple[str, str], int] = {}
    disagreements: list[tuple[int, str, str, str]] = []
    for rid, title, snippet, cat_rules, _tag_source in rows:
        cat_llm, tag_source_llm, _retries = _label_category(title, snippet)
        if tag_source_llm == "llm":
            llm_valid += 1
            key = (cat_rules or "none", cat_llm)
            confusion[key] = confusion.get(key, 0) + 1
            if (cat_rules or "none") == cat_llm:
                agree += 1
            else:
                disagreements.append((rid, title or "", cat_rules or "none", cat_llm))
        else:
            llm_failed += 1

    failed_pct = (llm_failed / total * 100) if total else 0.0
    agreement = (agree / llm_valid * 100) if llm_valid else 0.0
    lines = [
        f"eval-tagger: {total} articles",
        f"LLM valid labels: {llm_valid}",
        f"LLM failed: {llm_failed} ({failed_pct:.1f}%)",
    ]
    if llm_valid == 0:
        lines.append("no valid LLM labels, agreement undefined")
        return "\n".join(lines)
    lines.append(f"agreement among valid: {agreement:.1f}%")
    lines.append("Confusion table (rules -> llm):")
    for (r, l), n in sorted(confusion.items()):
        lines.append(f"  {r} -> {l}: {n}")
    lines.append("Disagreement examples (up to 10):")
    for rid, title, r, l in disagreements[:10]:
        lines.append(f"  id={rid} rules={r} llm={l}: {title[:90]}")
    return "\n".join(lines)


def _raise_if_no_valid_llm(report: str) -> str:
    """Exit non-zero when eval-tagger found no valid LLM labels."""
    if "no valid LLM labels, agreement undefined" in report:
        raise SystemExit(1)
    return report


def debug_tag(db_path: str | None = None, n: int = 10) -> str:
    """Debug the LLM tagger on the first n articles.

    For each article, prints the exact prompt, the raw model output (repr),
    and the parsed label or parse error.  Also reports valid-label rate and,
    if more than half the articles fail, switches to rules-first mode in the
    log.  If two Ollama models are installed, prints valid-label rates side
    by side for comparison.
    """
    from tapal.config import db_path as _db_path
    from tapal.store import connect

    db_path = db_path or _db_path()
    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT id, title, snippet FROM articles ORDER BY id LIMIT ?", (n,)
        ).fetchall()
    finally:
        conn.close()
    if not rows:
        return "debug-tag: no articles to debug."

    lines = [f"debug-tag: first {len(rows)} articles with model {ENRICH_MODEL}"]
    valid = 0
    total = len(rows)
    for rid, title, snippet in rows:
        prompt = _classify_prompt(title, snippet)
        messages = [
            {"role": "system", "content": "You classify Goa news headlines into one category word."},
            {"role": "user", "content": prompt},
        ]
        text = ""
        try:
            text = chat_completion(messages, role="enrich", temperature=0, max_tokens=16)
        except Exception as exc:  # noqa: BLE001
            text = f"<ERROR: {exc}>"
        label = _parse_label(text)
        status = label if label is not None else "PARSE-FAIL"
        if label is not None:
            valid += 1
        lines.append("")
        lines.append(f"--- article id={rid}: {title[:80]}")
        lines.append(f"PROMPT:\n{prompt}")
        lines.append(f"RAW OUTPUT (repr): {text!r}")
        lines.append(f"PARSED LABEL: {status}")

    rate = valid / total * 100 if total else 0.0
    lines.append("")
    lines.append(f"valid-label rate: {valid}/{total} ({rate:.1f}%)")
    if rate > 50:
        lines.append(
            f"RULES-FIRST MODE: {ENRICH_MODEL} fails on more than half of articles "
            f"({rate:.1f}% valid); falling back to rules-based tagging."
        )
        logger.warning(
            "ENRICH_MODEL %s fails on >half of articles (%.1f%% valid); rules-first mode",
            ENRICH_MODEL, rate,
        )

    # Compare two installed Ollama models side by side if available.
    model_rates = _compare_installed_models(rows[: min(len(rows), 5)])
    if model_rates:
        lines.append("")
        lines.append("Model comparison (valid-label rate on first 5 articles):")
        for m, v, t in model_rates:
            lines.append(f"  {m}: {v}/{t} ({v/t*100:.1f}%)")

    return "\n".join(lines)


def _compare_installed_models(rows: list[tuple]) -> list[tuple[str, int, int]]:
    """If two Ollama models are installed, return (model, valid, total) for each."""
    try:
        r = requests.get(f"{OLLAMA_API_BASE.rstrip('/')}/api/tags", timeout=5)
        tags = r.json().get("models", [])
    except Exception:  # noqa: BLE001
        return []
    model_names = [m.get("name", "") for m in tags if m.get("name")]
    if len(model_names) < 2:
        return []
    results = []
    for model in model_names[:2]:
        valid = 0
        for rid, title, snippet in rows:
            prompt = _classify_prompt(title, snippet)
            messages = [
                {"role": "system", "content": "You classify Goa news headlines into one category word."},
                {"role": "user", "content": prompt},
            ]
            try:
                text = _call_llm(messages, model, temperature=0, max_tokens=16)
            except Exception:  # noqa: BLE001
                text = ""
            if _parse_label(text) is not None:
                valid += 1
        results.append((model, valid, len(rows)))
    return results


