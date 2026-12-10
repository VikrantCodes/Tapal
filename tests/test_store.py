"""Store tests: dedupe, parameterised filters."""

from __future__ import annotations

from tapal.store import clean_and_store, filter_sql, get_articles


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
    assert n1 == 2
    # duplicate link
    n2 = clean_and_store([ARTICLES[0]], db_path=str(db))
    assert n2 == 0
    # near-identical title, different link -> deduped
    n3 = clean_and_store([ARTICLES[2]], db_path=str(db))
    assert n3 == 0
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
    df2 = get_articles(db_path=str(db), time_range="24h")
    assert len(df2) >= 1
