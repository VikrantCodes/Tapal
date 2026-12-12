"""SQL template and extraction tests."""

from __future__ import annotations

from tapal.sqlqa import DEFAULT_LIMIT, extract_place, extract_sql, is_select_only, run_sql, template_sql


def test_extract_sql_strips_fences():
    text = "Here is the query:\n```sql\nSELECT taluka, COUNT(*) AS n FROM articles WHERE category = 'crime';\n```\n"
    assert extract_sql(text) == "SELECT taluka, COUNT(*) AS n FROM articles WHERE category = 'crime'"


def test_extract_sql_takes_first_select():
    text = "Some prose. SELECT id FROM articles WHERE locality = 'Panaji'; SELECT * FROM articles"
    assert extract_sql(text) == "SELECT id FROM articles WHERE locality = 'Panaji'"


def test_extract_sql_trims_semicolon():
    text = "SELECT title FROM articles WHERE locality = 'Margao' LIMIT 5; DROP TABLE articles;"
    assert extract_sql(text) == "SELECT title FROM articles WHERE locality = 'Margao' LIMIT 5"


def test_template_top_n_by_group():
    sql, params = template_sql("which taluka had the most crime news this week")
    assert sql.startswith("SELECT taluka, COUNT(*) AS n FROM articles WHERE category = ?")
    assert "date(published) >= date('now', '-6 days')" in sql
    assert "GROUP BY taluka ORDER BY n DESC LIMIT 10" in sql
    assert params == ("crime",)


def test_template_count_by_category():
    sql, params = template_sql("how many accident news")
    assert sql == "SELECT COUNT(*) AS n FROM articles WHERE category = ? AND COALESCE(is_local, 1) = 1"
    assert params == ("accident",)


def test_template_sentiment_by_category():
    sql, params = template_sql("sentiment for tourism")
    assert sql == "SELECT sentiment, COUNT(*) AS n FROM articles WHERE category = ? AND COALESCE(is_local, 1) = 1 GROUP BY sentiment"
    assert params == ("tourism",)


def test_template_latest_locality():
    sql, params = template_sql("latest 5 articles for panaji")
    assert sql == "SELECT title, source, published FROM articles WHERE locality = ? AND COALESCE(is_local, 1) = 1 ORDER BY published DESC LIMIT ?"
    assert params == ("Panaji", 5)


def test_template_top_n_district_govt_scheme():
    sql, params = template_sql("top 3 district by govt scheme")
    assert sql.startswith("SELECT district, COUNT(*) AS n FROM articles WHERE category = ?")
    assert "GROUP BY district ORDER BY n DESC LIMIT 3" in sql
    assert params == ("govt scheme",)


def test_template_no_match():
    assert template_sql("tell me about goa news") is None
    assert template_sql("") is None


def test_run_sql_empty_result(tmp_path):
    from tapal.store import clean_and_store
    db = tmp_path / "t.db"
    clean_and_store([{
        "title": "x", "source": "s", "published": "2026-12-10 00:00:00",
        "snippet": "s", "link": "https://example.in/1",
    }], db_path=str(db))
    columns, rows = run_sql("SELECT title FROM articles WHERE locality = ?", ("Nowhere",), db_path=str(db))
    assert columns == ["title"]
    assert rows == []


def test_locality_latest_param_order_and_limit(tmp_path):
    from tapal.store import clean_and_store
    db = tmp_path / "t.db"
    clean_and_store([
        {"title": "Panaji story 1", "source": "s", "published": "2026-12-10 09:00:00",
         "snippet": "s", "link": "https://example.in/1", "category": "crime",
         "locality": "Panaji", "taluka": "Tiswadi", "district": "North Goa", "lat": 15.49, "lon": 73.83},
        {"title": "Bicholim story", "source": "s", "published": "2026-12-10 08:00:00",
         "snippet": "s", "link": "https://example.in/2", "category": "crime",
         "locality": "Bicholim", "taluka": "Bicholim", "district": "North Goa", "lat": 15.58, "lon": 73.96},
        {"title": "Goa-wide story", "source": "s", "published": "2026-12-10 07:00:00",
         "snippet": "s", "link": "https://example.in/3", "category": "crime",
         "locality": "Goa-wide", "taluka": None, "district": None, "lat": None, "lon": None},
    ], db_path=str(db))
    sql, params = template_sql("latest articles for panaji")
    assert sql == ("SELECT title, source, published FROM articles WHERE locality = ? "
                   "AND COALESCE(is_local, 1) = 1 ORDER BY published DESC LIMIT ?")
    # param order: locality first, limit second; LIMIT binds as a parameter
    assert params == ("Panaji", DEFAULT_LIMIT)
    columns, rows = run_sql(sql, params, db_path=str(db))
    assert columns == ["title", "source", "published"]
    assert [r[0] for r in rows] == ["Panaji story 1"]
    assert len(rows) == 1  # LIMIT 1 binds correctly


def test_taluka_filter():
    sql, params = template_sql("crime news in Bardez")
    assert sql == ("SELECT title, source, published FROM articles WHERE category = ? AND taluka = ? "
                   "AND COALESCE(is_local, 1) = 1 ORDER BY published DESC LIMIT ?")
    assert params == ("crime", "Bardez", DEFAULT_LIMIT)


def test_extract_place():
    assert extract_place("latest articles for panaji") == ("Panaji", None)
    # Bardez is a taluka and is in the gazetteer, so it resolves to both.
    assert extract_place("crime news in Bardez") == ("Bardez", "Bardez")
    assert extract_place("goa news today") == (None, None)
