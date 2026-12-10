"""Herald Goa scraper - RSS feed (feedparser). Expects the site to be slow/blocked."""

from __future__ import annotations

import feedparser

from tapal.scrapers.base import Article, ScraperBase, fetch


class HeraldGoaScraper(ScraperBase):
    def __init__(self):
        super().__init__("herald_goa", "Herald Goa")
        self.rss_url = "https://www.heraldgoa.in/feed/"

    def entry_url(self) -> str:
        return self.rss_url

    def parse(self, html_or_xml: str, url: str) -> list[Article]:
        feed = feedparser.parse(html_or_xml or "")
        articles: list[Article] = []
        for entry in feed.entries:
            articles.append(
                Article(
                    title=(entry.get("title") or "").strip(),
                    link=(entry.get("link") or "").strip(),
                    snippet=(entry.get("summary") or entry.get("description") or "").strip(),
                    source=self.name,
                    published=entry.get("published") or "",
                )
            )
        return articles

    def scrape(self, limit: int | None = None) -> list[Article]:
        resp = fetch(self.rss_url)
        if resp is None:
            return []
        articles = self.parse(resp.text, self.rss_url)
        if limit:
            articles = articles[:limit]
        return articles
