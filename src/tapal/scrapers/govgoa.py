"""goa.gov.in scraper - /know-goa/news/ listing + article page for real date.

Each listing item links to an item page whose body carries the real publish
date ("Panaji : December 10, 2026").  We fetch every item page, parse that
date, keep only items from the last 60 days, and drop items whose date cannot
be parsed (logging how many were dropped).
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone
from html import unescape

from bs4 import BeautifulSoup

from tapal.scrapers.base import Article, ScraperBase, fetch

logger = logging.getLogger("tapal.scrapers.govgoa")

_ITEM_DATE_RE = re.compile(r":\s*([A-Za-z]+ \d{1,2}, \d{4})")


class GovGoaScraper(ScraperBase):
    def __init__(self):
        super().__init__("gov_goa", "goa.gov.in")
        self.news_url = "https://www.goa.gov.in/know-goa/news/"

    def entry_url(self) -> str:
        return self.news_url

    def parse(self, html_or_xml: str, url: str) -> list[Article]:
        """Extract title, link and snippet from the news listing (no date yet)."""
        soup = BeautifulSoup(html_or_xml or "", "html.parser")
        articles: list[Article] = []
        seen = set()
        for article in soup.find_all("article"):
            h2 = article.find("h2")
            if not h2:
                continue
            a = h2.find("a", href=True)
            if not a:
                continue
            href = a["href"]
            if href in seen:
                continue
            seen.add(href)
            title = unescape(a.get_text(" ", strip=True))
            snippet = _first_paragraph(article)
            articles.append(
                Article(
                    title=title,
                    link=href,
                    snippet=snippet,
                    source=self.name,
                    published="",
                )
            )
        return articles

    def scrape(self, limit: int | None = 12) -> list[Article]:
        resp = fetch(self.news_url)
        if resp is None:
            return []
        articles = self.parse(resp.text, self.news_url)

        kept: list[Article] = []
        dropped = 0
        cutoff = datetime.now(timezone.utc) - timedelta(days=60)
        for art in articles:
            page = fetch(art["link"])
            if page is None:
                dropped += 1
                continue
            published = _parse_item_date(page.text)
            if published is None:
                dropped += 1
                continue
            dt = datetime.strptime(published, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            if dt < cutoff:
                dropped += 1
                continue
            art["published"] = published
            kept.append(art)

        logger.info("goa.gov.in: kept %d, dropped %d (older than 60 days or undatable)", len(kept), dropped)
        return kept[: limit or len(kept)]


def _parse_item_date(text: str) -> str | None:
    """Parse the real publish date from an item page ("Panaji : December 10, 2026")."""
    if not text:
        return None
    m = _ITEM_DATE_RE.search(text)
    if not m:
        return None
    try:
        dt = datetime.strptime(m.group(1), "%B %d, %Y")
        dt = dt.replace(tzinfo=timezone.utc)
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return None


def _first_paragraph(article_el) -> str:
    from html import unescape

    for p in article_el.find_all("p"):
        t = unescape(p.get_text(" ", strip=True))
        if len(t) > 20:
            return t[:400]
    return ""
