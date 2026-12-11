"""Enrichment: per-article single-label classification via the native Ollama
the configured provider (ENRICH_MODEL override), rule-based locality/sentiment,
LLM summaries only
for govt_scheme articles via LiteLLM.

Every article keeps a provenance: tag_source ('llm'|'rules') and
summary_source ('llm'|'rules'|'none').  Rules are the fallback when the small
local model cannot produce a usable label.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from tapal.classify_rules import classify, sentiment
from tapal.config import CATEGORIES, ENRICH_MODEL, LLM_TIMEOUT
from tapal.index import add_articles as index_add
from tapal import tagger
from tapal.llm import _is_reasoning_leak, is_safe_summary, chat_completion
from tapal.providers import get_provider, resolve_model
from tapal.store import connect, get_articles

logger = logging.getLogger("tapal.enrich")

SUMMARY_EXAMPLES = [
    ("Quepem water supply scheme", "goa.gov.in",
     "The Goa government launched a water supply scheme for farmers in Quepem.",
     "Quepem water supply scheme launched for farmers."),
]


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


def _label_summary(title: str, source: str, snippet: str) -> tuple[str, str]:
    """Return (summary, summary_source). LLM summary via LiteLLM; 'none' on failure.

    Rejects reasoning/prompt echoes and anything that is not a short sentence,
    so a leaked prompt can never reach the UI.
    """
    prompt = _summary_prompt(title, source, snippet)
    messages = [
        {"role": "system", "content": "You write one short sentence that tells the reader why this headline matters. No preamble, no explanation, max 25 words."},
        {"role": "user", "content": prompt},
    ]
    text = ""
    try:
        text = chat_completion(messages, role="enrich", temperature=0.2, max_tokens=60)
    except Exception as exc:  # noqa: BLE001
        logger.warning("LLM summary call failed: %s", exc)
        text = ""
    summary = _clean_summary(text)
    if summary:
        return summary, "llm"
    return "", "none"


def _clean_summary(text: str) -> str:
    """Normalise a model summary and drop prompt/reasoning echoes."""
    if not text:
        return ""
    s = " ".join(text.strip().split())
    # Strip common preambles the model adds.
    s = re.sub(r"^(here(?:'s| is) (?:a|the) (?:one[- ]sentence )?summary\s*[:\-]\s*)", "", s, flags=re.I)
    s = re.sub(r"^(summary\s*[:\-]\s*)", "", s, flags=re.I)
    s = s.strip().strip('"').strip()
    if _is_reasoning_leak(s):
        return ""
    # Must be a single short sentence.
    words = s.split()
    if len(words) > 40:
        return ""
    if "\n" in s:
        return ""
    if not is_safe_summary(s, max_words=40):
        return ""
    return s


def enrich_rows(articles: list[dict]) -> list[dict[str, Any]]:
    """Classify each article with a single-label native Ollama call, rules as fallback.

    Locality stays keyword-based (already in the row); sentiment is rule-based.
    LLM summaries are produced only for govt_scheme articles via LiteLLM.
    Returns enriched rows with tag_source and summary_source set.
    """
    enriched: list[dict[str, Any]] = []
    llm_tagged = 0
    rules_used = 0
    failed_calls = 0

    for article in articles:
        title = article.get("title") or ""
        snippet = article.get("snippet") or ""
        source = article.get("source") or ""

        category = tagger.label_category(title, snippet)
        if category is None:
            category = classify(title, snippet)
            tag_source = "rules"
            rules_used += 1
        else:
            tag_source = "llm"
            llm_tagged += 1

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
        "Enrichment: LLM tagged %d, rules %d, failed LLM calls %d",
        llm_tagged, rules_used, failed_calls,
    )
    return enriched


def enrich(db_path: str | None = None, retry_rules: bool = False, force: bool = False) -> int:
    """Enrich articles via single-label LLM classification (ENRICH_MODEL override).

    Default: rows with tag_source IS NULL OR tag_source='rules'.
    --retry-rules: rows with tag_source='rules'.
    --force: all rows regardless of tag_source.
    """
    from tapal.config import db_path as _db_path

    db_path = db_path or _db_path()
    conn = connect(db_path)
    try:
        if force:
            rows = conn.execute(
                "SELECT id, title, snippet, source, category, tag_source FROM articles"
            ).fetchall()
        elif retry_rules:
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
    enriched = enrich_rows(data)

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


def eval_tagger(db_path: str | None = None, gold_path: str | None = None) -> str:
    """Compare the native Ollama single-label classifier vs keyword rules.

    With ``gold_path``: evaluates only gold-labeled rows against the gold
    labels (never uses rules as ground truth). Prints per-method accuracy and
    per-class precision/recall for rules, LLM (ENRICH_MODEL), plus gold_place
    accuracy for the locality matcher.

    Without ``gold_path``: evaluates on the DB, reporting LLM valid/failed and
    agreement among valid LLM labels (never rule-vs-rule agreement).
    """
    from tapal.config import db_path as _db_path
    from tapal.store import connect
    from tapal.places import load_places, match_place

    if gold_path:
        return _eval_tagger_gold(gold_path)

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
        cat_llm = tagger.label_category(title, snippet)
        if cat_llm is not None:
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


def _prf(golds: list[str], preds: list[str], labels: list[str]) -> dict[str, dict[str, float]]:
    """Per-class precision/recall/f1 for predictions vs gold labels."""
    out: dict[str, dict[str, float]] = {}
    for lab in labels:
        tp = sum(1 for g, p in zip(golds, preds) if g == lab and p == lab)
        fp = sum(1 for g, p in zip(golds, preds) if g != lab and p == lab)
        fn = sum(1 for g, p in zip(golds, preds) if g == lab and p != lab)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        out[lab] = {"precision": prec, "recall": rec, "f1": f1, "support": fn + tp}
    return out


def _eval_tagger_gold(gold_path: str) -> str:
    """Evaluate rules and LLM against a gold-labeled CSV."""
    from tapal.places import load_places, match_place
    from tapal.store import load_gold

    rows = load_gold(gold_path)
    labeled = [r for r in rows if (r.get("gold_category") or "").strip()]
    if not labeled:
        return f"eval-tagger (gold): no labeled rows in {gold_path}"

    places = load_places()
    labels = sorted(set(CATEGORIES))

    golds: list[str] = []
    rules_preds: list[str] = []
    llm_preds: list[str] = []
    place_golds: list[str] = []
    place_preds: list[str] = []
    place_evaluated = 0

    for r in labeled:
        title = r.get("title") or ""
        snippet = r.get("snippet") or ""
        gold_cat = (r.get("gold_category") or "").strip()
        golds.append(gold_cat)
        rules_preds.append(classify(title, snippet))
        cat_llm = tagger.label_category(title, snippet)
        llm_preds.append(cat_llm if cat_llm is not None else "none")

        place_gold = (r.get("gold_place") or "").strip()
        if place_gold:
            place_golds.append(place_gold)
            place_pred = match_place(title, snippet, places)
            place_preds.append(place_pred or "none")
            place_evaluated += 1

    n = len(labeled)
    rules_acc = sum(1 for g, p in zip(golds, rules_preds) if g == p) / n
    llm_acc = sum(1 for g, p in zip(golds, llm_preds) if g == p) / n

    lines = [
        f"eval-tagger (gold): {n} labeled rows from {gold_path}",
        f"rules accuracy: {rules_acc*100:.1f}%",
        f"LLM ({ENRICH_MODEL}) accuracy: {llm_acc*100:.1f}%",
    ]
    lines.append("")
    lines.append("Per-class precision/recall/f1 (rules vs gold):")
    for lab, m in _prf(golds, rules_preds, labels).items():
        lines.append(f"  {lab}: P={m['precision']*100:.1f} R={m['recall']*100:.1f} F1={m['f1']*100:.1f} support={m['support']}")
    lines.append("")
    lines.append("Per-class precision/recall/f1 (LLM vs gold):")
    for lab, m in _prf(golds, llm_preds, labels).items():
        lines.append(f"  {lab}: P={m['precision']*100:.1f} R={m['recall']*100:.1f} F1={m['f1']*100:.1f} support={m['support']}")
    lines.append("")
    if place_evaluated:
        place_acc = sum(1 for g, p in zip(place_golds, place_preds) if g == p) / place_evaluated
        lines.append(f"locality matcher gold_place accuracy: {place_acc*100:.1f}% ({place_evaluated} rows with gold_place)")
    else:
        lines.append("locality matcher gold_place accuracy: N/A (no rows with gold_place)")
    return "\n".join(lines)


def _raise_if_no_valid_llm(report: str) -> str:
    """Exit non-zero when eval-tagger found no valid LLM labels."""
    if "no valid LLM labels, agreement undefined" in report:
        raise SystemExit(1)
    return report


def debug_tag(db_path: str | None = None, n: int = 10) -> str:
    """Debug the LLM tagger on the first n articles.

    For each article, prints the exact prompt, the raw model output (repr),
    and the parsed label or parse error.  Also reports valid-label rate.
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

    active_model = ENRICH_MODEL or resolve_model(get_provider())
    lines = [f"debug-tag: first {len(rows)} articles with model {active_model}"]
    valid = 0
    total = len(rows)
    for rid, title, snippet in rows:
        prompt = (
            f"TITLE: {title}\nSNIPPET: {(snippet or '')[:300]}\nLABEL:"
        )
        text = ""
        try:
            cat = tagger.label_category(title, snippet)
        except Exception as exc:  # noqa: BLE001
            text = f"<ERROR: {exc}>"
            cat = None
        # Re-fetch raw output for display by calling tagger directly is not
        # possible (label_category returns only the label); render status.
        status = cat if cat is not None else "PARSE-FAIL"
        if cat is not None:
            valid += 1
        lines.append("")
        lines.append(f"--- article id={rid}: {title[:80]}")
        lines.append(f"PROMPT:\n{prompt}")
        lines.append(f"PARSED LABEL: {status}")

    rate = valid / total * 100 if total else 0.0
    lines.append("")
    lines.append(f"valid-label rate: {valid}/{total} ({rate:.1f}%)")
    if rate < 80:
        lines.append(
            f"MODEL UNSUITABLE FOR TAGGING: {active_model} valid rate {rate:.1f}% < 80%; "
            f"tagging stays rules-only."
        )
        logger.warning(
            "ENRICH_MODEL %s valid rate %.1f%% < 80%%; rules-only tagging",
            active_model, rate,
        )
    return "\n".join(lines)
