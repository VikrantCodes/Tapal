"""Scraper package: run all sources and collect articles."""

from __future__ import annotations

import importlib
import logging

from tapal.config import SOURCES

logger = logging.getLogger("tapal.scrapers")

_SOURCE_CLASS = {
    "herald_goa": "tapal.scrapers.herald:HeraldGoaScraper",
    "the_goan": "tapal.scrapers.thegoan:TheGoanScraper",
    "navhind_times": "tapal.scrapers.navhind:NavhindTimesScraper",
    "toi_goa": "tapal.scrapers.toi_goa:ToiGoaScraper",
    "gov_goa": "tapal.scrapers.govgoa:GovGoaScraper",
}


def _load(source: dict):
    spec = _SOURCE_CLASS.get(source["id"])
    if not spec:
        logger.warning("No scraper class for source %s", source["id"])
        return None
    mod_name, cls_name = spec.split(":")
    mod = importlib.import_module(mod_name)
    return getattr(mod, cls_name)()


def run_all(limit: int | None = None) -> list[dict]:
    """Run every source; failures are isolated and logged. Returns article dicts."""
    all_articles: list[dict] = []
    for source in SOURCES:
        try:
            scraper = _load(source)
            if scraper is None:
                continue
            articles = scraper.run(limit=limit)
            for a in articles:
                a["source"] = a.get("source", source["name"])
                all_articles.append(dict(a))
        except Exception as exc:  # noqa: BLE001
            logger.exception("Source %s failed: %s", source["name"], exc)
    return all_articles
