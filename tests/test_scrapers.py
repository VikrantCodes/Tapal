"""Scraper parsing tests on saved HTML fixtures (never live sites)."""

from __future__ import annotations

from tapal.scrapers.govgoa import GovGoaScraper, _parse_item_date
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
    # parse() sets no date; date comes from the item page in scrape()
    assert all(a["published"] == "" for a in arts)


def _make_fetch(listing_html, item_map):
    """Return a fake fetch that serves listing_html for the listing URL and
    item_map[link] for item pages (None if not present)."""

    class _Resp:
        def __init__(self, text):
            self.text = text

    def fake_fetch(url, retries=3):
        if url == "https://www.goa.gov.in/know-goa/news/":
            return _Resp(listing_html)
        return _Resp(item_map.get(url)) if url in item_map else None

    return fake_fetch


def test_govgoa_scrape_keeps_recent_drops_old(monkeypatch):
    listing = _fixture("govgoa_news.html")
    item_recent = _fixture("govgoa_item.html")   # Panaji : December 10, 2026
    item_old = _fixture("govgoa_item_old.html")   # Panaji : January 5, 2016
    power_link = "https://www.goa.gov.in/power-shutdown-dip-nb-axp-sag-ub-sk-2026-906/"

    # Recent item page -> kept; old item page -> dropped; unfetched links -> dropped
    item_map = {power_link: item_recent}
    monkeypatch.setattr("tapal.scrapers.govgoa.fetch", _make_fetch(listing, item_map))
    arts = GovGoaScraper().scrape()
    titles = [a["title"] for a in arts]
    assert "Power Shutdown DIP/NB/AXP/SAG/UB/SK/2026/906" in titles
    assert all(a["published"] for a in arts)


def test_govgoa_scrape_drops_older_than_60_days(monkeypatch):
    listing = _fixture("govgoa_news.html")
    item_old = _fixture("govgoa_item_old.html")   # Panaji : January 5, 2016
    power_link = "https://www.goa.gov.in/power-shutdown-dip-nb-axp-sag-ub-sk-2026-906/"

    item_map = {power_link: item_old}
    monkeypatch.setattr("tapal.scrapers.govgoa.fetch", _make_fetch(listing, item_map))
    arts = GovGoaScraper().scrape()
    assert arts == []


def test_govgoa_parse_item_date():
    from tapal.scrapers.govgoa import _parse_item_date
    html = _fixture("govgoa_item.html")
    assert _parse_item_date(html) == "2026-12-10 00:00:00"
    html_old = _fixture("govgoa_item_old.html")
    assert _parse_item_date(html_old) == "2016-01-05 00:00:00"
    assert _parse_item_date("no date here") is None
    assert _parse_item_date("") is None
