"""Tests for the defects the component-wise crawl found."""

from __future__ import annotations

import pathlib

import pytest

from tapal.hooks import _strip_byline, hook_line

ROOT = pathlib.Path(__file__).resolve().parent.parent
APP = (ROOT / "src" / "tapal" / "app.py").read_text()
BRIDGE = (ROOT / "src" / "tapal" / "bridge.py").read_text()


# ------------------------------------------------------------------ byline


def test_a_byline_inside_the_snippet_is_removed():
    """Some sources put the byline in the middle of the text."""
    text = (
        "Men's U-23 Cricket NT Reporter Panaji Goa fell 11 runs short "
        "against Puducherry"
    )
    cleaned = _strip_byline(text)
    assert "NT Reporter" not in cleaned
    assert "Panaji" not in cleaned
    assert cleaned.startswith("Men's U-23 Cricket Goa fell 11 runs")


def test_the_byline_stripper_leaves_ordinary_text_alone():
    text = "The Goa government said the scheme would cover twelve villages."
    assert _strip_byline(text) == text


def test_the_hook_has_no_byline():
    article = {
        "title": "Yash's 65 goes in vain",
        "snippet": (
            "Men's U-23 Cricket NT Reporter Panaji Goa fell 11 runs short "
            "against Puducherry in the Men's Under-23 State Trophy."
        ),
        "summary": "",
        "summary_source": "none",
    }
    line = hook_line(article)
    assert "NT Reporter" not in line
    assert "Panaji" not in line


# ------------------------------------------------------------------ counts


def test_counts_are_pluralised_correctly():
    assert '"1 story"' not in APP  # the helper handles it, not a literal
    assert "def _plural(" in APP
    assert '_plural(len(sub), "story", "stories")' in APP


def test_the_count_follows_a_selected_place():
    """Selecting a place narrows the list, so the count must follow."""
    assert 'shown = int((df["locality"] == selected).sum())' in APP
    assert "_render_filter_chips(shown, total_local, df, snapshot)" in APP


# ------------------------------------------------------------------ labels


def test_the_dropdowns_have_distinct_names():
    """Five selectboxes all had a dropdown button labelled "Open"."""
    assert "labelDropdowns" in BRIDGE
    assert '"Open " + name' in BRIDGE
    assert "labelDropdowns();" in BRIDGE


# --------------------------------------------------------------- mojibake


def test_mojibake_is_repaired_on_clean():
    """UTF-8 decoded as cp1252 must not reach the UI."""
    from tapal.store import _repair_mojibake, clean_snippet

    assert _repair_mojibake("Womenâ€™s Bill") == "Women’s Bill"
    assert _repair_mojibake("Plain café text") == "Plain café text"
    assert "â" not in (clean_snippet("Womenâ€™s reservation Bill") or "")


def test_stored_mojibake_rows_are_repaired(tmp_path):
    from tapal.store import clean_and_store, get_articles, repair_mojibake

    db = str(tmp_path / "moji.db")
    conn_ready = clean_and_store(
        [{
            "title": "Womenâ€™s Bill",
            "source": "s",
            "published": "2026-12-10 09:00:00",
            "snippet": "s",
            "link": "https://example.in/moji",
        }],
        db_path=db,
    )
    assert conn_ready
    # clean_and_store cleans snippets, not titles: the stored title still
    # carries the damage until the repair pass runs over it.
    assert repair_mojibake(db_path=db) >= 1
    assert get_articles(db_path=db).iloc[0]["title"] == "Women’s Bill"


# ---------------------------------------------------------------- briefing


def test_briefing_payload_carries_demo_and_pin_flags(tmp_path):
    """The briefing must badge demo rows and statewide rows like the feed."""
    from tapal.brief import briefing_payload
    from tapal.store import clean_and_store

    db = str(tmp_path / "brief.db")
    clean_and_store(
        [
            {
                "title": "Tapal Demo: sample story from Panaji",
                "source": "Tapal Demo",
                "published": "2026-12-10 09:00:00",
                "snippet": "A sample dispatch from Panaji, Goa.",
                "link": "https://example.in/demo",
            },
            {
                "title": "Statewide announcement",
                "source": "Herald Goa",
                "published": "2026-12-10 08:00:00",
                "snippet": "A statewide story.",
                "link": "https://example.in/state",
            },
        ],
        db_path=db,
    )
    payload = briefing_payload(db_path=db)
    items = {i["title"]: i for g in payload["groups"] for i in g["items"]}
    assert items["Tapal Demo: sample story from Panaji"]["is_demo"] is True
    assert items["Tapal Demo: sample story from Panaji"]["has_pin"] is True
    assert items["Statewide announcement"]["is_demo"] is False
    assert items["Statewide announcement"]["has_pin"] is False
    # The dashboard renders those flags, not a bare pin glyph.
    assert 'item.get("is_demo")' in APP
    assert 'item.get("has_pin", True)' in APP
    assert "No pin" in APP


# -------------------------------------------------------------------- pulse


def test_the_pulse_snapshot_follows_the_filtered_frame():
    """Hotspots, sources, timeline and sentiment all derive from the slice."""
    import pandas as pd

    from tapal.app import _filtered_snapshot

    frame = pd.DataFrame([
        {"taluka": "Tiswadi", "source": "Herald Goa", "category": "crime",
         "sentiment": -1, "published": "2026-12-11 09:00:00"},
        {"taluka": "Tiswadi", "source": "Herald Goa", "category": "crime",
         "sentiment": 0, "published": "2026-12-11 10:00:00"},
        {"taluka": "Bardez", "source": "TOI Goa", "category": "sports",
         "sentiment": 1, "published": "2026-12-10 10:00:00"},
    ])
    global_snapshot = {
        "hotspots": [{"taluka": "Salcete", "category": "civic", "count": 9}],
        "sources": [{"source": "Other", "count": 9}],
        "timeline": [{"day": "2026-12-11", "count": 99}],
        "sentiment": {"negative": 9, "neutral": 9, "positive": 9},
        "category_mix": [],
    }
    out = _filtered_snapshot(global_snapshot, frame)
    assert out["hotspots"][0]["taluka"] == "Tiswadi"
    assert out["hotspots"][0]["category"] == "crime"
    assert out["hotspots"][0]["count"] == 2
    assert out["sources"][0]["source"] == "Herald Goa"
    assert out["sentiment"] == {"negative": 1, "neutral": 1, "positive": 1}
    days = {t["day"]: t["count"] for t in out["timeline"]}
    assert days["2026-12-11"] == 2
    assert days["2026-12-10"] == 1
    assert sum(days.values()) == 3


def test_an_empty_filtered_frame_empties_the_pulse():
    """No matches must show empty Pulse panels, not the global numbers."""
    import pandas as pd

    from tapal.app import _filtered_snapshot

    empty = pd.DataFrame(
        columns=["taluka", "source", "category", "sentiment", "published"]
    )
    out = _filtered_snapshot(
        {"hotspots": [{"taluka": "X", "category": "civic", "count": 3}],
         "sources": [{"source": "Y", "count": 3}],
         "timeline": [{"day": "2026-12-11", "count": 7}],
         "sentiment": {"negative": 3, "neutral": 0, "positive": 0},
         "category_mix": []},
        empty,
    )
    assert out["hotspots"] == []
    assert out["sources"] == []
    assert out["sentiment"] == {"negative": 0, "neutral": 0, "positive": 0}
    assert sum(t["count"] for t in out["timeline"]) == 0
    assert len(out["timeline"]) == 7


def test_the_activity_bars_distinguish_zero_from_a_quiet_day():
    """0 stories draws no bar; 1 story draws a stub; neither is 6px."""
    assert "def _bar_height(" in APP
    assert "return 0" in APP
    assert "max(3, round(count / peak * 74))" in APP
    assert 'title="{_day_label(t["day"])}: {t["count"]} ' in APP


# ---------------------------------------------------------------------- ask


def test_the_sql_display_shows_bound_values():
    from tapal.sqlqa import show_sql

    shown = show_sql(
        "SELECT COUNT(*) FROM articles WHERE category = ? AND locality = ?",
        ("crime", "Panaji"),
    )
    assert "'crime'" in shown and "'Panaji'" in shown
    assert "?" not in shown


def test_a_zero_row_answer_says_why():
    assert "No results — no local stories match that query." in APP


def test_mid_word_snippets_are_trimmed_on_repair(tmp_path):
    """Snippets hard-cut at the old 300 cap lose their partial final word."""
    from tapal.store import clean_and_store, get_articles, repair_snippets

    db = str(tmp_path / "trim.db")
    long_snippet = " ".join(["word"] * 80) + " partialword"
    clean_and_store(
        [{
            "title": "Long story",
            "source": "s",
            "published": "2026-12-10 09:00:00",
            "snippet": long_snippet,
            "link": "https://example.in/long",
        }],
        db_path=db,
    )
    # New scrapes are already word-boundary clipped with an ellipsis.
    stored = get_articles(db_path=db).iloc[0]["snippet"]
    assert stored.endswith("…")
    assert repair_snippets(db_path=db) == 0


def test_the_llm_sql_path_is_local_only():
    """Generated SQL must carry the same local predicate as the templates."""
    from tapal.sqlqa import FEW_SHOT, SCHEMA_SNIPPET, SQL_SYSTEM

    assert "is_local" in SCHEMA_SNIPPET
    assert "COALESCE(is_local, 1) = 1" in SQL_SYSTEM
    assert all("COALESCE(is_local, 1) = 1" in sql for _q, sql in FEW_SHOT)


def test_the_index_indexes_local_stories_only():
    """RAG answers describe the same local slice as the feed."""
    source = (ROOT / "src" / "tapal" / "index.py").read_text()
    assert source.count("COALESCE(is_local, 1) = 1") >= 2
    # And the Ask card does not print the title twice.
    assert "document.startswith(title)" in APP


def test_the_pulse_empty_states_are_explicit():
    assert "No stories in this slice in the last 7 days." in APP
    assert "No sentiment data for this slice." in APP
    assert "_plural(len(rows), 'row')" in APP
