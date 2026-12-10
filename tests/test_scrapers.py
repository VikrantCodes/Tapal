"""Scraper parsing tests on saved HTML fixtures (never live sites)."""

from __future__ import annotations

from tapal.scrapers.govgoa import GovGoaScraper
from tapal.scrapers.navhind import NavhindTimesScraper
from tapal.scrapers.toi_goa import ToiGoaScraper, _date_published, _snippet, _to_iso


def _fixture(name: str) -> str:
    with open(f"tests/fixtures/{name}", encoding="utf-8") as fh:
        return fh.read()


def test_navhind_parse_fixture():
    art = NavhindTimesScraper().parse(_fixture("navhind_feed.xml"), "https://www.navhindtimes.in/feed/")
    assert len(art) == 2
    assert all(a["title"] and a["link"] and a["source"] == "Navhind Times" for a in art)
    assert art[0]["link"].startswith("http")


def test_toi_listing_parse():
    arts = ToiGoaScraper().parse(_fixture("toi_listing.html"), "https://timesofindia.indiatimes.com/city/goa")
    assert len(arts) == 6
    assert all("/city/goa/" in a["link"] and "/articleshow/" in a["link"] for a in arts)
    assert all(a["title"] for a in arts)
    assert arts[0]["title"] == "Panaji plans alternative water supply"


def test_toi_article_date_and_snippet():
    html = _fixture("toi_article.html")
    dp = _date_published(html)
    assert dp == "2026-12-10T03:53:00+05:30"
    iso = _to_iso(dp)
    assert iso == "2026-12-09 22:23:00"
    snip = _snippet(html)
    assert snip and "Sanquelim" in snip


def test_govgoa_parse_fixture():
    arts = GovGoaScraper().parse(_fixture("govgoa_news.html"), "https://www.goa.gov.in/know-goa/news/")
    assert len(arts) == 3
    assert all(a["title"] and a["link"].startswith("https://www.goa.gov.in/") for a in arts)
    assert all(a["source"] == "goa.gov.in" for a in arts)
