"""Times of India Goa scraper - city page listing + article page for date/snippet."""

from __future__ import annotations

import re
from html import unescape

from bs4 import BeautifulSoup

from tapal.scrapers.base import Article, ScraperBase, fetch


class ToiGoaScraper(ScraperBase):
    def __init__(self):
        super().__init__("toi_goa", "Times of India Goa")
        self.city_url = "https://timesofindia.indiatimes.com/city/goa"

    def entry_url(self) -> str:
        return self.city_url

    def parse(self, html_or_xml: str, url: str) -> list[Article]:
        soup = BeautifulSoup(html_or_xml or "", "html.parser")
        articles: list[Article] = []
        seen = set()
        for figure in soup.find_all("figure"):
            a = figure.find("a", href=True)
            if not a:
                continue
            href = a["href"]
            if "/articleshow/" not in href or "city/goa" not in href:
                continue
            if href in seen:
                continue
            seen.add(href)
            cap = figure.find("figcaption")
            title = unescape(cap.get_text(" ", strip=True)) if cap else ""
            if not title:
                continue
            articles.append(Article(title=title, link=href, snippet="", source=self.name, published=""))
        return articles

    def scrape(self, limit: int | None = 12) -> list[Article]:
        resp = fetch(self.city_url)
        if resp is None:
            return []
        articles = self.parse(resp.text, self.city_url)
        enriched: list[Article] = []
        for art in articles[: max(limit or len(articles), 0)]:
            page = fetch(art["link"])
            if page is not None:
                art["published"] = _to_iso(_date_published(page.text)) or art["published"]
                art["snippet"] = _snippet(page.text) or art["snippet"]
            enriched.append(art)
        return enriched


def _date_published(html: str) -> str | None:
    m = re.search(r'"datePublished"\s*:\s*"([^"]+)"', html)
    return m.group(1) if m else None


def _to_iso(iso_with_tz: str | None) -> str | None:
    if not iso_with_tz:
        return None
    try:
        from datetime import datetime, timezone

        dt = datetime.fromisoformat(iso_with_tz)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return iso_with_tz


def _snippet(html: str) -> str | None:
    m = re.search(r'<meta name="description"\s+content="([^"]+)"', html, re.I)
    if not m:
        m = re.search(r'<meta property="og:description"\s+content="([^"]+)"', html, re.I)
    if not m:
        return None
    return unescape(m.group(1)).strip()
