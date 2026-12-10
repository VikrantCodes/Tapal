"""SQL guard tests."""

from __future__ import annotations

from tapal.sqlqa import is_select_only, run_sql


def test_select_allowed():
    assert is_select_only("SELECT title FROM articles WHERE category = 'crime'") is True
    assert is_select_only("select count(*) from articles") is True
    assert is_select_only("  SELECT * FROM articles ;") is True


def test_dml_blocked():
    for bad in [
        "DELETE FROM articles",
        "INSERT INTO articles (title) VALUES ('x')",
        "UPDATE articles SET category = 'crime'",
        "DROP TABLE articles",
        "ALTER TABLE articles ADD COLUMN x TEXT",
        "ATTACH DATABASE 'x.db' AS o",
        "PRAGMA table_info(articles)",
    ]:
        assert is_select_only(bad) is False, bad


def test_multiple_statements_blocked():
    assert is_select_only("SELECT * FROM articles; DELETE FROM articles") is False


def test_comments_stripped():
    assert is_select_only("-- comment\nSELECT title FROM articles") is True


def test_run_sql_parameterised(tmp_path):
    from tapal.store import clean_and_store
    db = tmp_path / "guard.db"
    clean_and_store([{
        "title": "Panaji crash", "source": "TOI Goa", "published": "2026-12-10 00:00:00",
        "snippet": "A crash in Panaji", "link": "https://example.com/1",
        "category": "accident", "locality": "Panaji", "taluka": "Tiswadi", "district": "North Goa",
        "lat": 15.4909, "lon": 73.8278,
    }], db_path=str(db))
    columns, rows = run_sql(
        "SELECT title FROM articles WHERE locality = ? AND category = ?", ("Panaji", "accident"), db_path=str(db))
    assert "title" in columns
    assert len(rows) == 1
    assert rows[0][0] == "Panaji crash"
    # injection attempt in parameter is treated as a literal value
    _, rows2 = run_sql("SELECT title FROM articles WHERE locality = ?", ("Panaji' OR '1'='1",), db_path=str(db))
    assert len(rows2) == 0
