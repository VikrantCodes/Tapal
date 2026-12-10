"""goa.gov.in scraper - /know-goa/news/ listing + article page for snippet."""

from __future__ import annotations

import re
from datetime import datetime
from html import unescape

from bs4 import BeautifulSoup

from tapal.scrapers.base import Article, ScraperBase, fetch


class GovGoaScraper(ScraperBase):
    def __init__(self):
        super().__init__("gov_goa", "goa.gov.in")
        self.news_url = "https://www.goa.gov.in/know-goa/news/"

    def entry_url(self) -> str:
        return self.news_url

    def parse(self, html_or_xml: str, url: str) -> list[Article]:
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
            date_span = h2.find("span", class_="date")
            published = ""
            if date_span:
                published = _to_iso(date_span.get_text(" ", strip=True))
            snippet = _first_paragraph(article)
            articles.append(
                Article(
                    title=title,
                    link=href,
                    snippet=snippet,
                    source=self.name,
                    published=published,
                )
            )
        return articles

    def scrape(self, limit: int | None = 12) -> list[Article]:
        resp = fetch(self.news_url)
        if resp is None:
            return []
        articles = self.parse(resp.text, self.news_url)
        return articles[: limit or len(articles)]


def _to_iso(date_str: str) -> str:
    """'10 Dec' -> current year ISO UTC."""
    if not date_str:
        return ""
    try:
        dt = datetime.strptime(date_str.strip(), "%d %b")
        dt = dt.replace(year=datetime.now().year)
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return date_str


def _first_paragraph(article_el) -> str:
    from html import unescape

    for p in article_el.find_all("p"):
        t = unescape(p.get_text(" ", strip=True))
        if len(t) > 20:
            return t[:400]
    return ""
