"""Tapal CLI: scrape, enrich, ask, brief, demo, index."""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys

import requests
import typer

from tapal.config import BASE_DIR, CATEGORIES, DEMO_DB, DEMO_MODE, DEMO_SAMPLE, ENRICH_MODEL, ROUTER_MODEL, ANSWER_MODEL, FALLBACK_MODEL, OLLAMA_API_BASE, db_path, chroma_dir
from tapal.scrapers import run_all
from tapal.store import clean_and_store, connect
from tapal.enrich import enrich as run_enrich
from tapal import index as tapal_index
from tapal.llm import ollama_reachable, chat_completion

app = typer.Typer(help="Tapal - Goa's news, dispatched on a map")


@app.command()
def scrape(limit: int = 10):
    """Scrape all Goan news sources and store new articles."""
    articles = run_all(limit=limit)
    inserted = clean_and_store(articles)
    try:
        tapal_index.add_articles(inserted)
    except Exception as exc:  # noqa: BLE001
        typer.echo(f"Indexing skipped: {exc}")
    typer.echo(f"fetched {len(articles)} articles, inserted {len(inserted)} new")


@app.command()
def index():
    """Rebuild the Chroma vector collection from SQLite (cosine space)."""
    indexed, count, metric = tapal_index.rebuild()
    typer.echo(f"indexed {indexed} documents; collection count {count}; metric {metric}")


@app.command()
def backfill(
    all_rows: bool = typer.Option(False, "--all", help="Recompute location/category for all rows, not only missing ones."),
):
    """Backfill locations and categories for stored articles using keyword rules."""
    from tapal.store import backfill_locations, repair_summaries
    n = backfill_locations(all_rows=all_rows)
    repaired = repair_summaries()
    typer.echo(f"backfilled location/category for {n} articles")
    typer.echo(f"repaired {repaired} leaked/oversized summaries")


@app.command()
def search(
    text: str,
    debug: bool = typer.Option(False, "--debug", help="Show raw distances, threshold, and embedder name for calibration."),
):
    """Semantic search over article titles and snippets (vector + keyword fallback)."""
    from tapal import index as tapal_index
    if debug:
        res = tapal_index.search_debug(text)
        typer.echo(f"query: {res['query']}")
        typer.echo(f"embedder: {res['embedder']}")
        typer.echo(f"strict: {res['strict']}   loose: {res['loose']}")
        typer.echo(f"metric: {res['metric']}")
        if "error" in res:
            typer.echo(f"error: {res['error']}")
            return
        typer.echo(f"collection count: {res.get('count', '?')}")
        typer.echo(f"top {res['top_k']} hits (raw distances):")
        for h in res["hits"]:
            m = h["metadata"]
            dist = h["distance"]
            dist_str = f"{dist:.4f}" if dist is not None else "N/A"
            flag = " ACCEPTED" if h.get("accepted") else " dropped"
            typer.echo(
                f"  {dist_str}{flag} | {m.get('title') or ''} | "
                f"{m.get('locality') or 'Goa-wide'} | {m.get('source') or ''}"
            )
        return
    results = tapal_index.search(text)
    if not results:
        typer.echo("no relevant articles")
        return
    for res in results[:5]:
        m = res["metadata"]
        dist = res.get("distance")
        dist_str = f"{dist:.4f}" if dist is not None else "N/A"
        src = res.get("source", "vector")
        typer.echo(
            f"[{src}] {dist_str} | {m.get('title') or ''} | "
            f"{m.get('locality') or 'Goa-wide'} | {m.get('source') or ''} | "
            f"{m.get('link') or ''}"
        )


@app.command()
def calibrate_rag(
    probes: str = typer.Option("data/rag_probes.json", "--probes", help="Path to rag probes JSON."),
    demo: str = typer.Option("data/sample_articles.csv", "--demo", help="Path to demo CSV."),
    top_k: int = typer.Option(10, "--top-k", help="Top-K hits per probe."),
):
    """Probe RAG distances using demo data and suggest RAG_STRICT."""
    from tapal import index as tapal_index
    typer.echo(tapal_index.calibrate_rag(probes_path=probes, demo_csv=demo, top_k=top_k))


@app.command()
def enrich(
    retry_rules: bool = typer.Option(False, "--retry-rules", help="Re-tag rows whose tag_source is 'rules'."),
    force: bool = typer.Option(False, "--force", help="Re-tag all rows regardless of tag_source."),
):
    """Tag stored articles via single-label LLM classification (ENRICH_MODEL only)."""
    n = run_enrich(retry_rules=retry_rules, force=force)
    typer.echo(f"enriched {n} articles")


@app.command()
def eval_tagger(
    gold: str = typer.Option(None, "--gold", help="Path to gold CSV (from tapal export-gold) for accuracy evaluation."),
):
    """Compare the LLM single-label classifier vs keyword rules on the DB (or on a gold set)."""
    from tapal.enrich import eval_tagger as _eval, _raise_if_no_valid_llm
    report = _eval(gold_path=gold)
    typer.echo(report)
    _raise_if_no_valid_llm(report)


@app.command()
def export_gold(
    n: int = typer.Option(120, "--n", help="Approximate number of rows to sample."),
    out: str = typer.Option(None, "--out", help="Output CSV path (default .cache/gold.csv)."),
):
    """Export a stratified random sample of articles to a gold CSV for manual labeling."""
    from tapal.store import export_gold as _export_gold
    path = _export_gold(n=n, out_path=out)
    typer.echo(f"exported {n}-row stratified sample to {path}")


@app.command()
def debug_tag(n: int = typer.Option(10, "--n", help="Number of articles to debug.")):
    """Debug the LLM tagger: print prompts, raw outputs, and parsed labels."""
    from tapal.enrich import debug_tag as _debug
    typer.echo(_debug(n=n))


@app.command()
def ask(q: str):
    """Ask a question about Goa news (SQL / RAG / both)."""
    from tapal import router, sqlqa, index
    from tapal.llm import ollama_reachable

    if not ollama_reachable():
        typer.echo("Notice: no LLM reachable — Ask uses keyword routing only; SQL generation needs an LLM.")
    r = router.route(q)
    typer.echo(f"route: {r}")
    sql_returned_rows = False
    if r in ("sql", "both"):
        try:
            sql, params, path = sqlqa.generate_sql(q)
            typer.echo(f"path: {path}")
            typer.echo(sql)
            columns, rows = sqlqa.run_sql(sql, params)
            if rows:
                sql_returned_rows = True
                for row in rows[:20]:
                    typer.echo(dict(zip(columns, row)))
            else:
                place, taluka = sqlqa.extract_place(q)
                place_name = place or taluka
                if place_name:
                    typer.echo(f"No articles for {place_name}.")
                # relaxed count + explanation
                cat = next((c for c in CATEGORIES if c in q.lower()), None)
                if cat:
                    c2, r2 = sqlqa.run_sql("SELECT COUNT(*) AS n FROM articles WHERE category = ?", (cat,))
                    overall = r2[0][0]
                    c3, r3 = sqlqa.run_sql(
                        "SELECT COUNT(*) AS n FROM articles WHERE category = ? AND taluka IS NOT NULL", (cat,)
                    )
                    with_taluka = r3[0][0]
                    tw = ""
                    if "this week" in q.lower():
                        tw = " in the last 7 days"
                    elif "this month" in q.lower():
                        tw = " in the last 30 days"
                    typer.echo(
                        f"0 {cat} articles{tw} ({overall} overall, {with_taluka} with a taluka)"
                    )
                else:
                    typer.echo("No results.")
        except ValueError as exc:
            # show the generated SQL and the reason on guard/SQLite failure
            typer.echo(f"SQL path failed: {exc}")
        except Exception as exc:  # noqa: BLE001
            typer.echo(f"SQL path failed: {exc}")
    if r in ("rag", "both"):
        try:
            results = index.search(q, allow_fallback=not sql_returned_rows)
            if not results:
                typer.echo("no relevant articles")
            else:
                fallback = any(res.get("_fallback") for res in results)
                if fallback:
                    typer.echo("Chroma unavailable/empty — using keyword fallback on title + snippet:")
                for res in results[:5]:
                    m = res["metadata"]
                    dist = res.get("distance")
                    dist_str = f"{dist:.4f}" if dist is not None else "fallback"
                    typer.echo(
                        f"{m.get('title') or ''} | {m.get('locality') or 'Goa-wide'} | "
                        f"{m.get('source') or ''} | {m.get('published') or ''} | "
                        f"{m.get('link') or ''} | {dist_str}"
                    )
        except Exception as exc:  # noqa: BLE001
            typer.echo(f"RAG path failed: {exc}")


@app.command()
def brief(
    lang: str = "en",
    as_json: bool = typer.Option(
        False, "--json", help="Emit the briefing as structured JSON."),
):
    """Print a briefing grouped by category (en|hi|mr)."""
    from tapal.brief import brief as _brief, briefing_payload
    from tapal.llm import ollama_reachable
    if lang != "en" and not ollama_reachable():
        typer.echo("Notice: no LLM reachable — briefing shown in English only.")
    if as_json:
        import json as _json

        typer.echo(_json.dumps(briefing_payload(), indent=2, default=str))
        return
    typer.echo(_brief(lang))


@app.command()
def progress(
    reset: bool = typer.Option(False, "--reset", help="Clear stored XP and badges."),
):
    """Show player progress: XP, level, streak and badges."""
    from tapal import progress as progress_mod

    if reset:
        progress_mod.reset()
        typer.echo("Progress reset.")
        return
    summary = progress_mod.progress_summary()
    typer.echo(f"XP: {summary['xp']}")
    typer.echo(f"Level: {summary['level']} ({summary['level_name']})")
    typer.echo(f"Streak: {summary['streak']} day(s)")
    typer.echo(
        f"Localities explored: {summary['localities']}  "
        f"articles opened: {summary['articles_opened']}"
    )
    typer.echo(
        f"Badges: {summary['earned_count']}/{summary['total_badges']}"
    )
    for badge in summary["badges"]:
        mark = "x" if badge["earned"] else " "
        typer.echo(f"  [{mark}] {badge['label']} — {badge['hint']}")


@app.command()
def insights(
    as_json: bool = typer.Option(False, "--json", help="Emit insights as JSON."),
):
    """Show dashboard insights: hotspots, category mix, timeline, source health."""
    import json as _json

    from tapal import insights as insights_mod

    snapshot = insights_mod.dashboard_snapshot()
    if as_json:
        typer.echo(_json.dumps(snapshot, indent=2, default=str))
        return
    overview = snapshot["overview"]
    typer.echo(f"Articles: {overview['total']}  located: {overview['located']} "
               f"({overview['located_pct']}%)")
    typer.echo(f"Sources: {overview['sources']}  localities: {overview['localities']}")
    typer.echo("")
    typer.echo("Hotspots:")
    for row in snapshot["hotspots"]:
        typer.echo(f"  {row['taluka']}: {row['count']} ({row['category']})")
    typer.echo("")
    typer.echo("Category mix:")
    for row in snapshot["category_mix"]:
        typer.echo(f"  {row['category']}: {row['count']} ({row['pct']}%)")
    typer.echo("")
    typer.echo("Sources:")
    for row in snapshot["sources"]:
        typer.echo(f"  {row['source']}: {row['count']} articles, "
                   f"latest {row['latest'] or '-'}")



@app.command()
def demo(
    port: int = typer.Option(8501, "--port", help="Port to serve the dashboard on."),
):
    """Load the synthetic sample into .cache/demo.db and start the dashboard on it (demo mode, no LLM/scraping)."""
    os.environ["DEMO_MODE"] = "1"
    os.environ["DB_PATH"] = DEMO_DB
    os.environ["CHROMA_DIR"] = os.path.join(os.path.dirname(DEMO_DB), "chroma_demo")
    os.environ["TAPAL_PROGRESS_DB"] = os.path.join(os.path.dirname(DEMO_DB), "progress_demo.db")
    if not os.path.exists(DEMO_SAMPLE):
        typer.echo(f"Sample file not found: {DEMO_SAMPLE}")
        raise typer.Exit(1)
    rows = []
    with open(DEMO_SAMPLE, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append(r)
    inserted = clean_and_store(rows)
    typer.echo(f"Loaded {len(inserted)} demo articles into {DEMO_DB}")
    typer.echo(f"Starting dashboard in demo mode on http://localhost:{port} (Ctrl-C to stop)...")
    env = dict(os.environ)
    env["DEMO_MODE"] = "1"
    env["DB_PATH"] = DEMO_DB
    env["CHROMA_DIR"] = os.path.join(os.path.dirname(DEMO_DB), "chroma_demo")
    env["TAPAL_PROGRESS_DB"] = os.path.join(os.path.dirname(DEMO_DB), "progress_demo.db")
    # Absolute path so the dashboard starts from any working directory.
    app_path = os.path.join(BASE_DIR, "src", "tapal", "app.py")
    result = subprocess.run(
        [
            sys.executable, "-m", "streamlit", "run", app_path,
            f"--server.port={port}", "--server.headless=true",
        ],
        env=env,
    )
    if result.returncode != 0:
        typer.echo(f"Dashboard exited with code {result.returncode}")
        raise typer.Exit(result.returncode)


@app.command(name="check-models")
def check_models():
    """Check the configured provider is reachable and each role can get a JSON answer."""
    # Read the role overrides at call time so an environment change takes
    # effect without restarting the process.
    from tapal.config import (
        ANSWER_MODEL, ENRICH_MODEL, FALLBACK_MODEL, ROUTER_MODEL,
    )
    from tapal.providers import get_provider, provider_health, resolve_model

    ok = True
    health = provider_health()
    typer.echo(health.summary())
    if not health.ok:
        ok = False
        typer.echo(
            "Hint: LM Studio -> start it and load a model; Ollama -> `ollama serve`."
        )
        raise typer.Exit(1)

    provider = get_provider()
    default_model = resolve_model(provider)
    typer.echo(f"default model: {default_model or '(unset)'}")
    roles = [
        ("enrich", ENRICH_MODEL),
        ("router", ROUTER_MODEL),
        ("answer", ANSWER_MODEL),
    ]
    # The fallback is only used when it is configured explicitly.
    if FALLBACK_MODEL:
        roles.append(("fallback", FALLBACK_MODEL))
    for role, override in roles:
        model = override or default_model
        if not model:
            typer.echo(f"FAIL: {role} has no model configured")
            ok = False
            continue
        if health.models and model not in health.models:
            typer.echo(
                f"FAIL: {role} model '{model}' is not served by {health.provider} "
                f"(available: {', '.join(health.models)})"
            )
            ok = False
            continue
        test_msg = [{"role": "user", "content": 'Return only JSON: {"ok": true}'}]
        try:
            result = provider.complete(
                test_msg, model=model, temperature=0.0, max_tokens=60
            )
            typer.echo(f"OK: {role} ({model}) -> {result.text[:60]}")
        except Exception as exc:  # noqa: BLE001
            typer.echo(f"FAIL: {role} ({model}) -> {exc}")
            ok = False
    if ok:
        typer.echo("All models OK.")
    else:
        raise typer.Exit(1)


@app.command()
def bench(
    models: list[str] = typer.Option(
        [], "--model", help="Model to benchmark as provider:model (repeatable)."
    ),
    limit: int = typer.Option(0, "--limit", help="Only benchmark the first N rows."),
    baseline: str = typer.Option("", "--baseline", help="Model id used as the comparison baseline."),
    gold: str = typer.Option("", "--gold", help="Path to the curated gold CSV."),
    out_dir: str = typer.Option("", "--out-dir", help="Where to write the JSON results."),
    no_summary: bool = typer.Option(False, "--no-summary", help="Skip the summary consistency task."),
):
    """Benchmark candidate models on the curated dataset.

    Candidates are given as ``provider:model`` (for example
    ``lmstudio:google/gemma-4-e2b`` or ``ollama:lfm3:1.7b``).  Results are
    written as JSON and printed as a table.  No model is ever switched
    automatically.
    """
    from tapal.benchmark import (
        DEFAULT_GOLD, format_report, run_benchmark, save_results,
    )

    candidates: list[tuple[str, str]] = []
    for entry in models:
        if ":" in entry:
            provider_name, model = entry.split(":", 1)
        else:
            provider_name, model = "", entry
        candidates.append((provider_name, model))
    if not candidates:
        typer.echo(
            "No candidates given. Example:\n"
            "  tapal bench --model lmstudio:google/gemma-4-e2b "
            "--model ollama:lfm3:1.7b"
        )
        raise typer.Exit(1)

    gold_path = gold or DEFAULT_GOLD
    out = out_dir or os.path.join(
        os.path.dirname(os.path.abspath(gold_path)), "..", ".cache", "benchmarks"
    )

    def progress(index: int, total: int, row) -> None:
        typer.echo(f"  [{index + 1}/{total}] id={row.id} {row.title[:52]}", err=True)

    results, comparison = run_benchmark(
        candidates,
        gold_path=gold_path,
        out_dir=out,
        limit=limit or None,
        baseline=baseline or None,
        with_summary=not no_summary,
        progress=progress,
    )
    typer.echo(format_report(results, comparison))
    path = save_results(results, comparison, out, gold_path)
    typer.echo(f"results written to {path}")
    unreachable = [r for r in results if not r.reachable]
    if unreachable:
        for r in unreachable:
            typer.echo(f"note: {r.provider}:{r.model} was not reachable - {r.error}")
        raise typer.Exit(1)


@app.command(name="bench-gold")
def bench_gold(
    db: str = typer.Option("", "--db", help="Article database to draw the sample from."),
    out: str = typer.Option("data/bench_gold.csv", "--out", help="Output CSV path."),
):
    """Rebuild the curated benchmark dataset from the article database."""
    from tapal.store import connect

    db_path = db or db_path_default()
    conn = connect(db_path)
    try:
        count = conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
    finally:
        conn.close()
    typer.echo(f"{db_path}: {count} articles")
    typer.echo(
        "The curated labels live in scripts/build_bench_gold.py; run:\n"
        f"  python scripts/build_bench_gold.py --db {db_path} --out {out}"
    )


def db_path_default() -> str:
    from tapal.config import db_path as _db_path

    return _db_path()


@app.command()
def models(
    set_model: str = typer.Option(
        "", "--set", help="Save this model as the active one for the app and the CLI."
    ),
    provider: str = typer.Option("", "--provider", help="Provider to list (default: the configured one)."),
):
    """List the models the active provider serves, and choose one.

    The choice is saved, so the dashboard's model picker and the CLI always
    use the same model.
    """
    from tapal import providers, settings

    try:
        active = providers.get_provider(provider or None)
    except Exception as exc:  # noqa: BLE001
        typer.echo(f"FAIL: {exc}")
        raise typer.Exit(1)

    health = active.health()
    typer.echo(health.summary())
    if not health.ok:
        raise typer.Exit(1)

    available = health.models or ([active.model] if active.model else [])
    current = providers.active_model()
    typer.echo("")
    typer.echo(f"available models ({len(available)}):")
    for name in available:
        marker = "*" if name == current else " "
        typer.echo(f"  {marker} {name}")
    typer.echo(f"active: {current}")

    if set_model:
        if set_model not in available:
            typer.echo(f"FAIL: '{set_model}' is not served by {health.provider}")
            raise typer.Exit(1)
        providers.set_active_model(set_model)
        settings.set_selected_model(set_model)
        typer.echo(f"active model set to {set_model} (saved for the app and the CLI)")


@app.command()
def providers(
    as_json: bool = typer.Option(False, "--json", help="Emit provider health as JSON."),
):
    """Show the health of every configured inference provider."""
    import json as _json

    from tapal.providers import all_provider_health
    from tapal.config import MODEL_PROVIDER

    results = all_provider_health()
    if as_json:
        typer.echo(
            _json.dumps(
                {
                    "active_provider": MODEL_PROVIDER,
                    "providers": [
                        {
                            "provider": h.provider,
                            "base_url": h.base_url,
                            "ok": h.ok,
                            "detail": h.detail,
                            "models": h.models,
                            "error": h.error,
                        }
                        for h in results
                    ],
                },
                indent=2,
            )
        )
        return
    typer.echo(f"active provider: {MODEL_PROVIDER}")
    for health in results:
        typer.echo(health.summary())
    if not any(h.ok for h in results):
        raise typer.Exit(1)


@app.command(name="schema-check")
def schema_check(
    provider: str = typer.Option("", "--provider", help="Provider to test (default: configured one)."),
    model: str = typer.Option("", "--model", help="Model id to test."),
    as_json: bool = typer.Option(False, "--json", help="Emit the probe results as JSON."),
):
    """Probe whether a provider honours a JSON Schema.

    Structured output is not universal: this command measures it instead of
    assuming it, for every model that the provider serves.
    """
    import json as _json

    from tapal.providers import get_provider

    try:
        active = get_provider(provider or None, model or None)
    except Exception as exc:  # noqa: BLE001
        typer.echo(f"FAIL: {exc}")
        raise typer.Exit(1)

    health = active.health()
    if not as_json:
        typer.echo(health.summary())
    if not health.ok:
        raise typer.Exit(1)

    targets = [model] if model else (health.models or [active.model])
    if not targets:
        typer.echo("FAIL: no model to test")
        raise typer.Exit(1)

    results = []
    for candidate in targets:
        if not candidate:
            continue
        probe = active.json_schema(candidate)
        results.append(probe)
        state = "OK" if probe["valid"] else "FAIL"
        if not as_json:
            typer.echo(
                f"[{state}] {candidate}: json_schema "
                f"supported={probe['supported']} valid={probe['valid']}"
            )
            if probe.get("error"):
                typer.echo(f"       {probe['error']}")
    if as_json:
        typer.echo(_json.dumps(results, indent=2))
    if not any(r["valid"] for r in results):
        raise typer.Exit(1)



@app.command()
def reset(
    yes: bool = False,
    keep_progress: bool = typer.Option(
        False, "--keep-progress", help="Do not delete the XP / badge database."),
):
    """Delete .cache/tapal.db and .cache/chroma. Pass --yes to confirm."""
    if not yes:
        typer.echo("Refusing: pass --yes to confirm deletion.")
        raise typer.Exit(1)
    from tapal.progress import progress_db_path

    targets = [db_path(), chroma_dir()]
    if not keep_progress:
        targets.append(progress_db_path())
    removed = []
    for p in targets:
        if os.path.exists(p):
            if os.path.isdir(p):
                shutil.rmtree(p)
            else:
                os.remove(p)
            removed.append(p)
    typer.echo(f"reset: removed {len(removed)} path(s): {', '.join(removed) or 'none'}")


@app.command()
def doctor():
    """Print database and index health summary."""
    from tapal import index as tapal_index
    from tapal.llm import llm_available, ollama_reachable
    from tapal.progress import progress_db_path, progress_summary
    from tapal.store import get_articles

    df = get_articles()
    total = len(df)
    with_cat = int(df["category"].notna().sum()) if total else 0
    with_sum = int(df["summary"].notna().sum()) if total else 0
    tag_counts = {}
    if total:
        for src, n in df["tag_source"].fillna("none").value_counts().items():
            tag_counts[str(src)] = int(n)
    summary_counts = {}
    if total:
        for src, n in df["summary_source"].fillna("none").value_counts().items():
            summary_counts[str(src)] = int(n)
    loc_src_counts = {}
    if total:
        for src, n in df["locality_source"].fillna("none").value_counts().items():
            loc_src_counts[str(src)] = int(n)
    dateline_counts = {}
    if total:
        dn = df["dateline_place"].dropna()
        if len(dn):
            for src, n in dn.value_counts().items():
                dateline_counts[str(src)] = int(n)
    fixture_like = bool(df["title"].astype(str).str.contains("New farmer scheme", case=False, na=False).any())
    try:
        col = tapal_index.get_collection()
        chroma_count = col.count()
    except Exception as exc:  # noqa: BLE001
        chroma_count = f"error: {exc}"
    reachable = ollama_reachable()
    summary = progress_summary()
    typer.echo(f"DB: {db_path()}")
    typer.echo(f"articles: {total}")
    typer.echo(f"with category: {with_cat}")
    typer.echo(f"with summary: {with_sum}")
    typer.echo(f"tag_source: {tag_counts or 'none'}")
    typer.echo(f"summary_source: {summary_counts or 'none'}")
    typer.echo(f"locality_source: {loc_src_counts or 'none'}")
    typer.echo(f"dateline_place: {dateline_counts or 'none'}")
    typer.echo(f"Chroma: {chroma_dir()}")
    typer.echo(f"chroma count: {chroma_count}")
    typer.echo(f"ChromaDB importable: {tapal_index.chroma_available()}")
    typer.echo(f"LiteLLM importable: {llm_available()}")
    typer.echo(f"fixture-like row present: {fixture_like}")
    typer.echo(f"Ollama reachable: {reachable}")
    typer.echo(f"Progress DB: {progress_db_path()}")
    typer.echo(f"XP: {summary['xp']} (level {summary['level']} {summary['level_name']}), "
               f"badges {summary['earned_count']}/{summary['total_badges']}")


if __name__ == "__main__":
    app()
