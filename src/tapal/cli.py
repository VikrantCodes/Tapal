"""Tapal CLI: scrape, enrich, ask, brief."""

from __future__ import annotations

import typer

from tapal.scrapers import run_all
from tapal.store import clean_and_store
from tapal.enrich import enrich as run_enrich

app = typer.Typer(help="Tapal - Goa's news, dispatched on a map")


@app.command()
def scrape(limit: int = 10):
    """Scrape all Goan news sources and store new articles."""
    articles = run_all(limit=limit)
    inserted = clean_and_store(articles)
    typer.echo(f"fetched {len(articles)} articles, inserted {inserted} new")


@app.command()
def backfill():
    """Backfill locations and categories for stored articles using keyword rules."""
    from tapal.store import backfill_locations
    n = backfill_locations()
    typer.echo(f"backfilled location/category for {n} articles")


@app.command()
def enrich():
    """Tag stored articles with category, locality, sentiment, summary via LiteLLM/NIM."""
    n = run_enrich()
    typer.echo(f"enriched {n} articles")


@app.command()
def ask(q: str):
    """Ask a question about Goa news (SQL / RAG / both)."""
    from tapal import router, sqlqa, index

    r = router.route(q)
    typer.echo(f"route: {r}")
    if r in ("sql", "both"):
        try:
            sql = sqlqa.generate_sql(q)
            if not sqlqa.is_select_only(sql):
                typer.echo("Generated query failed the safety guard.")
            else:
                typer.echo(sql)
                columns, rows = sqlqa.run_sql(sql)
                for row in rows[:20]:
                    typer.echo(dict(zip(columns, row)))
        except Exception as exc:  # noqa: BLE001
            typer.echo(f"SQL path failed: {exc}")
    if r in ("rag", "both"):
        try:
            results = index.search(q)
            for res in results[:5]:
                m = res["metadata"]
                typer.echo(f"- {m.get('locality') or 'Goa-wide'} | {m.get('source')}: {res['document'][:300]}")
        except Exception as exc:  # noqa: BLE001
            typer.echo(f"RAG path failed: {exc}")


@app.command()
def brief(lang: str = "en"):
    """Print a briefing grouped by category (en|hi|mr)."""
    from tapal.brief import brief as _brief
    typer.echo(_brief(lang))
