"""Reproducible model benchmark.

Compares candidate models on the same curated dataset and reports:

* valid JSON rate            - did the answer parse as the requested shape?
* classification accuracy    - category against the curated label
* precision / recall / F1    - per class and macro
* location extraction accuracy- locality against the curated place
* summary factual consistency- claims in the summary that the source does
                                not support (hallucinated numbers, entities)
* latency                    - seconds per call (median and p95)
* token generation speed     - completion tokens per second
* memory consumption         - resident memory of the serving process

Ground truth comes from ``data/bench_gold.csv``, whose labels were assigned
by reading the articles, not by a model and not by the keyword rules.

The benchmark never changes the configured model.  It reports; a human
decides.
"""

from __future__ import annotations

import csv
import json
import os
import re
import statistics
import subprocess
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from tapal.config import CATEGORIES
from tapal.llm import _is_reasoning_leak
from tapal.providers import Provider, ProviderError, get_provider, resolve_model

DEFAULT_GOLD = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "..", "data", "bench_gold.csv",
)

CATEGORY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": list(CATEGORIES)},
        "place": {"type": "string"},
    },
    "required": ["category", "place"],
    "additionalProperties": False,
}

SUMMARY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"summary": {"type": "string"}},
    "required": ["summary"],
    "additionalProperties": False,
}

CATEGORY_PROMPT = (
    "Classify the Goa news item into exactly one category and name the "
    "locality it happened in.\n"
    f"Allowed categories: {', '.join(CATEGORIES)}.\n"
    "Use an empty place when the item names no single locality.\n"
    "Answer with JSON only."
)

SUMMARY_PROMPT = (
    "Write one short sentence (max 25 words) that says what happened, using "
    "only the title and snippet. Do not add facts that are not in them.\n"
    "Answer with JSON only."
)


# --------------------------------------------------------------------- data


@dataclass
class GoldRow:
    id: int
    title: str
    snippet: str
    gold_category: str
    gold_place: str
    gold_taluka: str
    gold_source: str = "curated"


def load_gold(path: str | None = None) -> list[GoldRow]:
    """Load the curated benchmark dataset."""
    path = path or DEFAULT_GOLD
    rows: list[GoldRow] = []
    with open(path, newline="", encoding="utf-8") as fh:
        for raw in csv.DictReader(fh):
            rows.append(
                GoldRow(
                    id=int(raw["id"]),
                    title=raw.get("title") or "",
                    snippet=raw.get("snippet") or "",
                    gold_category=(raw.get("gold_category") or "").strip(),
                    gold_place=(raw.get("gold_place") or "").strip(),
                    gold_taluka=(raw.get("gold_taluka") or "").strip(),
                    gold_source=raw.get("gold_source") or "curated",
                )
            )
    return rows


def _normalise_place(name: str) -> str:
    """Normalise a place name for comparison.

    Strips the "(CT)" style suffixes used in places.json, lowercases,
    removes diacritics (so "Penha de França" matches "Penha-de-Franca") and
    collapses whitespace.
    """
    import unicodedata

    text = (name or "").strip().lower()
    text = re.sub(r"\s*\((?:ct|m cl|mcl|tal|cl)\)\s*$", "", text)
    text = text.replace("-", " ").replace("’", "'")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", text).strip()


# Answers that mean "no single locality", whatever the model called them.
_NO_LOCALITY = {"", "goa", "goa wide", "goa wide state", "statewide", "state", "none", "null", "n a"}


def _best_known_place(prediction: str, known: set[str]) -> str:
    """Reduce a free-text answer to the longest known place it contains.

    "Pedda Dumottem, Varca" contains the known place "Varca"; the longest
    match wins so "Santa Cruz" beats "Cruz".
    """
    if prediction in known:
        return prediction
    best = ""
    for place in known:
        if not place or len(place) <= len(best):
            continue
        if re.search(rf"\b{re.escape(place)}\b", prediction):
            best = place
    return best or prediction


def place_matches(
    predicted: str,
    gold: GoldRow,
    place_taluka: dict[str, str],
    known_places: set[str] | None = None,
) -> bool:
    """True when the extracted locality is acceptable for this row.

    An exact (normalised) match is correct.  A locality in the same taluka is
    also accepted, because a neighbouring town names the same event.  An
    empty prediction is correct only when the gold place is empty: a
    non-Goa place cannot be pinned on the Goa map, so it counts as wrong.
    """
    pred = _normalise_place(predicted)
    want = _normalise_place(gold.gold_place)
    if pred in _NO_LOCALITY:
        pred = ""
    if known_places:
        pred = _best_known_place(pred, known_places)

    if not want:
        return pred == ""
    if not pred:
        return False
    if pred == want:
        return True
    pred_taluka = place_taluka.get(pred)
    gold_taluka = place_taluka.get(want) or gold.gold_taluka
    return bool(pred_taluka and gold_taluka and pred_taluka.lower() == gold_taluka.lower())



def place_taluka_map() -> dict[str, str]:
    """Normalised place name -> taluka, from places.json."""
    from tapal.places import load_places

    mapping: dict[str, str] = {}
    for place in load_places():
        key = _normalise_place(place["name"])
        if key:
            mapping[key] = place.get("taluka") or ""
    return mapping


# ------------------------------------------------------------------- scoring


def _parse_json(text: str) -> dict | None:
    if not text:
        return None
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = candidate.strip("`")
        if candidate.lower().startswith("json"):
            candidate = candidate[4:]
    try:
        obj = json.loads(candidate)
        return obj if isinstance(obj, dict) else None
    except Exception:  # noqa: BLE001
        pass
    start, end = candidate.find("{"), candidate.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(candidate[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except Exception:  # noqa: BLE001
            return None
    return None


def classification_scores(
    pairs: list[tuple[str, str]]
) -> dict[str, Any]:
    """Accuracy plus per-class and macro precision / recall / F1."""
    if not pairs:
        return {"n": 0, "accuracy": 0.0, "per_class": {}, "macro": {}}
    tp: dict[str, int] = {}
    fp: dict[str, int] = {}
    fn: dict[str, int] = {}
    correct = 0
    for gold, pred in pairs:
        if gold == pred:
            correct += 1
            tp[gold] = tp.get(gold, 0) + 1
        else:
            if pred:
                fp[pred] = fp.get(pred, 0) + 1
            if gold:
                fn[gold] = fn.get(gold, 0) + 1

    per_class: dict[str, Any] = {}
    precisions, recalls, f1s = [], [], []
    for label in sorted(set(list(tp) + list(fp) + list(fn))):
        t = tp.get(label, 0)
        precision = t / (t + fp.get(label, 0)) if (t + fp.get(label, 0)) else 0.0
        recall = t / (t + fn.get(label, 0)) if (t + fn.get(label, 0)) else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )
        per_class[label] = {
            "support": t + fn.get(label, 0),
            "predicted": t + fp.get(label, 0),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
    n = len(pairs)
    return {
        "n": n,
        "accuracy": round(correct / n, 4),
        "correct": correct,
        "per_class": per_class,
        "macro": {
            "precision": round(statistics.fmean(precisions), 4) if precisions else 0.0,
            "recall": round(statistics.fmean(recalls), 4) if recalls else 0.0,
            "f1": round(statistics.fmean(f1s), 4) if f1s else 0.0,
        },
    }


_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:%|percent|crore|lakh|million|billion|kg|km|hours?|days?)?\b", re.I)


def factual_consistency(summary: str, source: str) -> dict[str, Any]:
    """Check that a summary does not invent facts.

    Two checks, both conservative:
    * every number in the summary appears in the source;
    * every proper-noun-ish capitalised token in the summary appears in the
      source (a summary may not introduce a new named entity).
    Returns the two ratios plus the offending tokens.
    """
    summary = (summary or "").strip()
    source = (source or "").strip()
    if not summary:
        return {"score": 0.0, "numeric_hallucinations": [], "entity_hallucinations": [], "grounded": False}

    source_lower = source.lower()

    numbers = {m.group(0).strip().lower() for m in _NUMBER_RE.finditer(summary)}
    numeric_bad = sorted(n for n in numbers if n and n not in source_lower)

    source_words = set(re.findall(r"[a-z]+", source_lower))
    source_capitals = set(re.findall(r"\b[A-Z][a-z]{2,}\b", source))
    entity_tokens = {
        w for w in re.findall(r"\b[A-Z][a-z]{2,}\b", summary) if w not in source_capitals
    }
    # A token is a hallucination only when it is not a known place or a word
    # that appears in the source in any case.
    entity_bad = sorted(
        w for w in entity_tokens if w.lower() not in source_words
    )

    penalties = 0.0
    if numbers:
        penalties += len(numeric_bad) / len(numbers)
    if entity_tokens:
        penalties += len(entity_bad) / len(entity_tokens)
    score = max(0.0, 1.0 - penalties)
    return {
        "score": round(score, 4),
        "numeric_hallucinations": numeric_bad,
        "entity_hallucinations": entity_bad,
        "grounded": not numeric_bad and not entity_bad,
    }


# ----------------------------------------------------------------- resources


# ------------------------------------------------------------------ runner


@dataclass
class ModelResult:
    provider: str
    model: str
    reachable: bool = False
    error: str | None = None

    json_schema_supported: bool | None = None
    json_schema_valid: bool = False

    n: int = 0
    valid_json_rate: float = 0.0
    accuracy: float = 0.0
    macro_precision: float = 0.0
    macro_recall: float = 0.0
    macro_f1: float = 0.0
    per_class: dict[str, Any] = field(default_factory=dict)

    locality_accuracy: float = 0.0
    locality_n: int = 0
    locality_correct: int = 0
    no_locality_accuracy: float = 0.0
    no_locality_n: int = 0
    no_locality_correct: int = 0

    summary_consistency: float = 0.0
    summary_grounded_rate: float = 0.0
    summary_leak_rate: float = 0.0

    latency_median_s: float = 0.0
    latency_p95_s: float = 0.0
    latency_mean_s: float = 0.0
    tokens_per_second: float = 0.0
    completion_tokens_total: int = 0

    model_memory_mb: float | None = None
    process_memory_mb: float | None = None
    errors: list[str] = field(default_factory=list)
    samples: list[dict] = field(default_factory=list)


def run_model(
    provider: Provider,
    model: str,
    rows: list[GoldRow],
    *,
    talukas: dict[str, str],
    known_places: set[str] | None = None,
    limit: int | None = None,
    with_summary: bool = True,
    max_tokens: int = 96,
    progress=None,
) -> ModelResult:
    """Run the whole benchmark for one model."""
    result = ModelResult(provider=provider.name, model=model)
    subset = rows[:limit] if limit else rows

    probe = provider.json_schema(model)
    result.json_schema_supported = probe.get("supported")
    result.json_schema_valid = bool(probe.get("valid"))

    valid_json = 0
    cat_pairs: list[tuple[str, str]] = []
    place_hits = 0
    place_total = 0
    no_place_hits = 0
    no_place_total = 0
    consistency_scores: list[float] = []
    grounded = 0
    leaks = 0
    latencies: list[float] = []
    tokens_total = 0
    tps_values: list[float] = []

    for index, row in enumerate(subset):
        if progress:
            progress(index, len(subset), row)
        messages = [
            {"role": "system", "content": CATEGORY_PROMPT},
            {
                "role": "user",
                "content": f"TITLE: {row.title}\nSNIPPET: {row.snippet[:300]}",
            },
        ]
        try:
            completion = provider.complete(
                messages,
                model=model,
                json_schema=CATEGORY_SCHEMA,
                temperature=0.0,
                max_tokens=max_tokens,
            )
        except Exception as exc:  # noqa: BLE001
            result.errors.append(f"id={row.id}: {exc}")
            latencies.append(0.0)
            continue

        latencies.append(completion.latency_s)
        tokens_total += completion.completion_tokens
        if completion.tokens_per_second:
            tps_values.append(completion.tokens_per_second)

        parsed = _parse_json(completion.text)
        if parsed is None:
            result.samples.append(
                {"id": row.id, "valid_json": False, "raw": completion.text[:200]}
            )
            cat_pairs.append((row.gold_category, ""))
            if row.gold_place:
                place_total += 1
            else:
                no_place_total += 1
            continue
        valid_json += 1

        predicted_category = str(parsed.get("category") or "").strip().lower()
        predicted_place = str(parsed.get("place") or "").strip()
        cat_pairs.append((row.gold_category, predicted_category))

        if row.gold_place:
            place_total += 1
            if place_matches(predicted_place, row, talukas, known_places):
                place_hits += 1
        else:
            # No Goa locality is expected.  Naming a non-Goa place means the
            # story cannot be pinned on the Goa map, so it counts as a miss.
            no_place_total += 1
            if place_matches(predicted_place, row, talukas, known_places):
                no_place_hits += 1

        if with_summary:
            summary_messages = [
                {"role": "system", "content": SUMMARY_PROMPT},
                {
                    "role": "user",
                    "content": f"TITLE: {row.title}\nSNIPPET: {row.snippet[:400]}",
                },
            ]
            try:
                summary_completion = provider.complete(
                    summary_messages,
                    model=model,
                    json_schema=SUMMARY_SCHEMA,
                    temperature=0.2,
                    max_tokens=96,
                )
                summary_obj = _parse_json(summary_completion.text) or {}
                summary = str(summary_obj.get("summary") or "").strip()
            except Exception as exc:  # noqa: BLE001
                result.errors.append(f"summary id={row.id}: {exc}")
                summary = ""
            if summary:
                if _is_reasoning_leak(summary):
                    leaks += 1
                consistency = factual_consistency(summary, f"{row.title} {row.snippet}")
                consistency_scores.append(consistency["score"])
                if consistency["grounded"]:
                    grounded += 1

        result.samples.append(
            {
                "id": row.id,
                "valid_json": True,
                "gold_category": row.gold_category,
                "predicted_category": predicted_category,
                "gold_place": row.gold_place,
                "predicted_place": predicted_place,
            }
        )

    n = len(subset)
    result.n = n
    result.valid_json_rate = round(valid_json / n, 4) if n else 0.0
    scores = classification_scores(cat_pairs)
    result.accuracy = scores["accuracy"]
    result.macro_precision = scores["macro"]["precision"]
    result.macro_recall = scores["macro"]["recall"]
    result.macro_f1 = scores["macro"]["f1"]
    result.per_class = scores["per_class"]
    result.locality_n = place_total
    result.locality_correct = place_hits
    result.locality_accuracy = round(place_hits / place_total, 4) if place_total else 0.0
    result.no_locality_n = no_place_total
    result.no_locality_correct = no_place_hits
    result.no_locality_accuracy = (
        round(no_place_hits / no_place_total, 4) if no_place_total else 0.0
    )
    if consistency_scores:
        result.summary_consistency = round(statistics.fmean(consistency_scores), 4)
        result.summary_grounded_rate = round(grounded / len(consistency_scores), 4)
        result.summary_leak_rate = round(leaks / len(consistency_scores), 4)
    real_latencies = [x for x in latencies if x > 0]
    if real_latencies:
        result.latency_mean_s = round(statistics.fmean(real_latencies), 4)
        result.latency_median_s = round(statistics.median(real_latencies), 4)
        ordered = sorted(real_latencies)
        index = max(0, min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1)))))
        result.latency_p95_s = round(ordered[index], 4)
    if tps_values:
        result.tokens_per_second = round(statistics.fmean(tps_values), 2)
    result.completion_tokens_total = tokens_total
    try:
        result.model_memory_mb = provider.memory_mb(model)
    except Exception:  # noqa: BLE001
        result.model_memory_mb = None
    try:
        result.process_memory_mb = provider.process_memory_mb()
    except Exception:  # noqa: BLE001
        result.process_memory_mb = None
    result.reachable = True
    return result


def compare(results: list[ModelResult], baseline: str | None = None) -> dict[str, Any]:
    """Compare candidate models against a baseline.

    The comparison is advisory only: nothing is switched automatically.
    """
    if not results:
        return {"baseline": baseline, "rows": [], "recommendation": "no results"}
    base = next((r for r in results if r.model == baseline), None)
    if base is None:
        base = results[0]

    rows = []
    for result in results:
        deltas = {
            "accuracy": round(result.accuracy - base.accuracy, 4),
            "valid_json_rate": round(result.valid_json_rate - base.valid_json_rate, 4),
            "macro_f1": round(result.macro_f1 - base.macro_f1, 4),
            "locality_accuracy": round(result.locality_accuracy - base.locality_accuracy, 4),
            "no_locality_accuracy": round(
                result.no_locality_accuracy - base.no_locality_accuracy, 4
            ),
            "summary_consistency": round(result.summary_consistency - base.summary_consistency, 4),
            "latency_median_s": round(
                result.latency_median_s - base.latency_median_s, 4
            ),
            "tokens_per_second": round(
                result.tokens_per_second - base.tokens_per_second, 2
            ),
        }
        wins = [k for k, v in deltas.items() if v > 0]
        losses = [k for k, v in deltas.items() if v < 0]
        rows.append(
            {
                "model": result.model,
                "provider": result.provider,
                "accuracy": result.accuracy,
                "valid_json_rate": result.valid_json_rate,
                "macro_f1": result.macro_f1,
                "locality_accuracy": result.locality_accuracy,
                "no_locality_accuracy": result.no_locality_accuracy,
                "summary_consistency": result.summary_consistency,
                "latency_median_s": result.latency_median_s,
                "tokens_per_second": result.tokens_per_second,
                "model_memory_mb": result.model_memory_mb,
                "process_memory_mb": result.process_memory_mb,
                "delta_vs_baseline": deltas,
                "better_than_baseline": (
                    result.accuracy > base.accuracy
                    and result.valid_json_rate >= base.valid_json_rate
                ),
                "wins": wins,
                "losses": losses,
            }
        )

    improved = [r for r in rows if r["better_than_baseline"]]
    if improved:
        best = max(improved, key=lambda r: r["accuracy"])
        recommendation = (
            f"{best['model']} improves classification accuracy over {base.model} "
            f"({best['accuracy']:.1%} vs {base.accuracy:.1%}). Switching MODEL_NAME "
            "is still a manual decision."
        )
    else:
        # No candidate is strictly better, but the trade-offs still matter and
        # should be reported rather than hidden behind a single verdict.
        detail = []
        for row in rows:
            if row["model"] == base.model:
                continue
            wins = [w for w in row["wins"] if w != "latency_median_s"]
            losses = [lo for lo in row["losses"] if lo != "latency_median_s"]
            if wins or losses:
                detail.append(
                    f"{row['model']} wins on {', '.join(wins) or 'nothing'} "
                    f"and loses on {', '.join(losses) or 'nothing'}"
                )
        extra = ("; " + "; ".join(detail)) if detail else ""
        recommendation = (
            f"No candidate beats the baseline {base.model} on classification "
            f"accuracy with an equal or better valid-JSON rate{extra}. "
            "Keep the current model, or weigh the trade-offs above yourself."
        )
    return {"baseline": base.model, "rows": rows, "recommendation": recommendation}


def save_results(
    results: list[ModelResult],
    comparison: dict,
    out_dir: str,
    gold_path: str,
) -> str:
    """Save the benchmark in a structured, machine-readable format."""
    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = os.path.join(out_dir, f"benchmark-{stamp}.json")
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "gold_dataset": os.path.abspath(gold_path),
        "gold_source": "curated (manually labelled; not model-generated)",
        "n_rows": results[0].n if results else 0,
        "results": [asdict(r) for r in results],
        "comparison": comparison,
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)

    latest = os.path.join(out_dir, "benchmark-latest.json")
    with open(latest, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)
    return path


def format_report(results: list[ModelResult], comparison: dict) -> str:
    """Human-readable summary of a benchmark run."""
    lines = ["", "=" * 78, "MODEL BENCHMARK", "=" * 78]
    header = (
        f"{'model':30s} {'JSON':>7s} {'acc':>7s} {'P':>7s} {'R':>7s} "
        f"{'F1':>7s} {'place':>7s} {'no-plc':>7s} {'consist':>8s} {'p50 s':>7s} {'tok/s':>7s}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for r in results:
        lines.append(
            f"{r.model[:30]:30s} {r.valid_json_rate:7.1%} {r.accuracy:7.1%} "
            f"{r.macro_precision:7.1%} {r.macro_recall:7.1%} {r.macro_f1:7.1%} "
            f"{r.locality_accuracy:7.1%} {r.no_locality_accuracy:7.1%} "
            f"{r.summary_consistency:8.1%} "
            f"{r.latency_median_s:7.2f} {r.tokens_per_second:7.1f}"
        )
        if r.model_memory_mb:
            lines.append(f"{'':30s} model weights: {r.model_memory_mb} MB")
        if r.process_memory_mb:
            lines.append(f"{'':30s} server process RSS: {r.process_memory_mb} MB")
        if r.errors:
            lines.append(f"{'':30s} errors: {len(r.errors)} (first: {r.errors[0][:90]})")
    lines.append("-" * len(header))
    lines.append(f"baseline: {comparison.get('baseline')}")
    lines.append(f"verdict : {comparison.get('recommendation')}")
    lines.append("=" * 78)
    lines.append("No model was changed automatically. Switch MODEL_NAME by hand.")
    lines.append("")
    return "\n".join(lines)


def run_benchmark(
    candidates: list[tuple[str, str]],
    *,
    gold_path: str | None = None,
    out_dir: str | None = None,
    limit: int | None = None,
    baseline: str | None = None,
    with_summary: bool = True,
    progress=None,
) -> tuple[list[ModelResult], dict]:
    """Run the benchmark for a list of (provider, model) candidates."""
    gold_path = gold_path or DEFAULT_GOLD
    out_dir = out_dir or os.path.join(
        os.path.dirname(os.path.abspath(gold_path)), "..", ".cache", "benchmarks"
    )
    rows = load_gold(gold_path)
    talukas = place_taluka_map()
    known_places = set(talukas)

    results: list[ModelResult] = []
    for provider_name, model in candidates:
        try:
            provider = get_provider(provider_name, model)
        except ProviderError as exc:
            results.append(ModelResult(provider=provider_name, model=model, error=str(exc)))
            continue
        health = provider.health()
        if not health.ok:
            results.append(
                ModelResult(
                    provider=provider_name, model=model, error=health.error or health.detail
                )
            )
            continue
        try:
            results.append(
                run_model(
                    provider, model, rows, talukas=talukas,
                    known_places=known_places, limit=limit,
                    with_summary=with_summary, progress=progress,
                )
            )
        except Exception as exc:  # noqa: BLE001
            results.append(
                ModelResult(provider=provider_name, model=model, error=str(exc))
            )
    comparison = compare(results, baseline)
    return results, comparison
