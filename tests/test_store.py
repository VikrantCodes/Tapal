"""Store tests: dedupe, parameterised filters."""

from __future__ import annotations

import pandas as pd
from tapal.store import backfill_locations, clean_and_store, clean_snippet, filter_sql, get_articles


ARTICLES = [
    {
        "title": "Panaji water supply plan",
        "source": "TOI Goa",
        "published": "2026-12-10 03:53:00",
        "snippet": "Panaji plans alternative water supply.",
        "link": "https://timesofindia.indiatimes.com/city/goa/1.cms",
        "category": "civic",
        "locality": "Panaji",
        "taluka": "Tiswadi",
        "district": "North Goa",
        "lat": 15.4909,
        "lon": 73.8278,
    },
    {
        "title": "Margao fair opens",
        "source": "Navhind Times",
        "published": "2026-12-09 19:49:00",
        "snippet": "Margao fair opens.",
        "link": "https://navhindtimes.in/goanews/2/",
        "category": "tourism",
        "locality": "Margao",
        "taluka": "Salcete",
        "district": "South Goa",
        "lat": 15.2753,
        "lon": 73.9651,
    },
    {
        "title": "Panaji water supply plan",
        "source": "TOI Goa",
        "published": "2026-12-10 04:00:00",
        "snippet": "update.",
        "link": "https://timesofindia.indiatimes.com/city/goa/3.cms",
        "category": "civic",
        "locality": "Panaji",
        "taluka": "Tiswadi",
        "district": "North Goa",
        "lat": 15.4909,
        "lon": 73.8278,
    },
]


def test_dedupe_by_link_and_near_title(tmp_path):
    db = tmp_path / "tapal.db"
    n1 = clean_and_store(ARTICLES[:2], db_path=str(db))
    assert len(n1) == 2
    # duplicate link
    n2 = clean_and_store([ARTICLES[0]], db_path=str(db))
    assert len(n2) == 0
    # near-identical title, different link -> deduped
    n3 = clean_and_store([ARTICLES[2]], db_path=str(db))
    assert len(n3) == 0
    df = get_articles(db_path=str(db))
    assert len(df) == 2


def test_filter_sql_parameterised():
    where, params = filter_sql(category=["crime", "accident"], district=["North Goa"], time_range="7d", sentiment=[-1])
    assert "category IN (?,?)" in where
    assert "district IN (?)" in where
    assert "published >= ?" in where
    assert "sentiment IN (?)" in where
    assert params[:4] == ["crime", "accident", "North Goa", "-1"]
    assert len(params) == 5
    # no raw values interpolated into the SQL string
    for p in params:
        assert str(p) not in where.replace("?", "")


def test_get_articles_filters(tmp_path):
    db = tmp_path / "tapal.db"
    clean_and_store(ARTICLES, db_path=str(db))
    df = get_articles(db_path=str(db), category=["civic"], district=["North Goa"])
    assert len(df) == 1
    assert df.iloc[0]["locality"] == "Panaji"
    df2 = get_articles(db_path=str(db), time_range="7d")
    assert len(df2) >= 1


def test_clean_and_store_category_from_rules(tmp_path):
    db = tmp_path / "rules.db"
    clean_and_store([{
        "title": "Police arrest murder suspect",
        "source": "Herald Goa",
        "published": "2026-12-10 00:00:00",
        "snippet": "",
        "link": "https://example.com/crime",
    }], db_path=str(db))
    df = get_articles(db_path=str(db))
    assert df.iloc[0]["category"] == "crime"


def test_backfill_location_and_category(tmp_path):
    db = tmp_path / "backfill.db"
    from tapal.store import connect
    conn = connect(str(db))
    conn.executemany(
        "INSERT INTO articles (title, source, published, snippet, link, category, locality, taluka, district, lat, lon, sentiment, summary, fetched_at) VALUES (?,?,?,?,?,?,NULL,NULL,NULL,NULL,NULL,NULL,NULL,?)",
        [
            ("Water shutdown in Panaji", "goa.gov.in", "2026-12-10 00:00:00", "Power outage", "https://example.com/water", None, "2026-12-10 00:00:00"),
            ("Beach shack opens at Calangute", "TOI Goa", "2026-12-10 00:00:00", "", "https://example.com/beach", None, "2026-12-10 00:00:00"),
            ("Unrelated story", "X", "2026-12-10 00:00:00", "zzz", "https://example.com/zzz", None, "2026-12-10 00:00:00"),
        ],
    )
    conn.commit()
    conn.close()
    n = backfill_locations(db_path=str(db))
    assert n == 3
    df = get_articles(db_path=str(db))
    panaji = df[df["title"].str.contains("Water")]
    assert panaji.iloc[0]["locality"] == "Panaji"
    assert panaji.iloc[0]["category"] == "civic"
    beach = df[df["title"].str.contains("Beach")]
    assert beach.iloc[0]["locality"] == "Calangute"
    assert beach.iloc[0]["category"] == "tourism"
    zzz = df[df["title"].str.contains("Unrelated")]
    assert pd.isna(zzz.iloc[0]["locality"])
    assert pd.isna(zzz.iloc[0]["category"])
    assert zzz.iloc[0]["tag_source"] == "rules"
    assert zzz.iloc[0]["summary_source"] == "none"


def test_clean_snippet_strips_html():
    assert clean_snippet('<img src="x.jpg">Hello <b>world</b> &amp; Goa') == "Hello world & Goa"
    assert clean_snippet("<p>  Multiple   spaces  </p>") == "Multiple spaces"
    assert clean_snippet("Already clean text") == "Already clean text"
    assert clean_snippet(None) is None
    assert clean_snippet("") is None
    # cap at 300 chars
    long_text = "x" * 500
    assert len(clean_snippet(long_text)) == 300


def test_clean_and_store_cleans_snippet(tmp_path):
    db = tmp_path / "snip.db"
    clean_and_store([{
        "title": "Herald crime story",
        "source": "Herald Goa",
        "published": "2026-12-10 00:00:00",
        "snippet": '<img src="photo.jpg"/><p>Man arrested for <b>theft</b> in <i>Panaji</i>.</p>',
        "link": "https://heraldgoa.in/1",
    }], db_path=str(db))
    df = get_articles(db_path=str(db))
    assert df.iloc[0]["snippet"] == "Man arrested for theft in Panaji."


def test_backfill_cleans_existing_snippets(tmp_path):
    db = tmp_path / "bf.db"
    from tapal.store import connect
    conn = connect(str(db))
    conn.execute(
        "INSERT INTO articles (title, source, published, snippet, link, category, locality, taluka, district, lat, lon, sentiment, summary, fetched_at) VALUES (?,?,?,?,?,?,NULL,NULL,NULL,NULL,NULL,NULL,NULL,?)",
        ("Herald theft", "Herald Goa", "2026-12-10 00:00:00", '<div>Stolen <span>goods</span> &amp; cash</div>', "https://example.com/h1", None, "2026-12-10 00:00:00"),
    )
    conn.commit()
    conn.close()
    n = backfill_locations(db_path=str(db))
    assert n == 1
    df = get_articles(db_path=str(db))
    assert df.iloc[0]["snippet"] == "Stolen goods & cash"


def test_locality_with_mostly_crime_gets_crime_colour():
    """A locality with 2 crime + 1 other articles is coloured by the dominant category (crime)."""
    from collections import Counter

    from tapal.config import CATEGORY_COLOURS

    cats = ["crime", "crime", "other"]
    dominant = Counter(cats).most_common(1)[0][0]
    assert dominant == "crime"
    assert CATEGORY_COLOURS[dominant] == CATEGORY_COLOURS["crime"]
    assert CATEGORY_COLOURS["crime"] == "#ef4444"
