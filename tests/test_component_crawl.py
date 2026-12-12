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


# ------------------------------------------------------------------ the map


def test_the_map_pane_is_filled_by_the_chart():
    """The chart must not sit in the top half of the pane.

    Streamlit gives the chart's element container a fixed 450px flex basis
    (Plotly's default height), which left the map in the top half of the
    pane with a band of empty canvas below it.
    """
    assert '[data-testid="stElementContainer"]' in APP
    assert "flex: 0 0 auto !important" in APP
    assert "height: var(--tp-map-h) !important" in APP


def test_the_map_axes_are_not_letterboxed():
    """constrain="domain" shrank the plot into a narrow strip."""
    source = (ROOT / "src" / "tapal" / "mapview.py").read_text()
    assert 'constrain="domain"' not in source
    # The scale lock stays, so the shapes are never distorted.
    assert 'scaleanchor="x"' in source


def test_no_trace_carries_an_automatic_name():
    """Plotly names an unnamed trace "trace N", which leaked onto the canvas."""
    source = (ROOT / "src" / "tapal" / "mapview.py").read_text()
    assert "trace.name = \"\"" in source
    assert "trace.showlegend = False" in source


# ------------------------------------------------------------- demo records


def test_a_synthetic_record_never_credits_a_real_outlet():
    """The banner says the records are synthetic; the source must agree."""
    from tapal.app import DEMO_SOURCE_LABEL, _source_label

    demo = {"source": "Herald Goa", "title": "Demo: invented story"}
    assert _source_label(demo) == DEMO_SOURCE_LABEL
    live = {"source": "Herald Goa", "title": "A real story"}
    assert _source_label(live) == "Herald Goa"


def test_the_demo_banner_follows_the_data_not_the_flag():
    """DEMO_MODE=1 pointed at the live database must not claim to be demo."""
    from tapal.app import _corpus_is_demo

    assert _corpus_is_demo([{"source": "Tapal Demo", "title": "Demo: x"}]) is True
    assert _corpus_is_demo([{"source": "Herald Goa", "title": "Real story"}]) is False
    assert _corpus_is_demo([]) is False


# ------------------------------------------------------------------ counters


def test_the_counters_do_not_contradict_each_other():
    """The header counts local stories; the feed counts the same set."""
    source = APP[APP.index("def _render_header("):]
    source = source[: source.index("def _render_corpus_metrics")]
    assert "local stories" in source
    assert 'title="Corpus:' in source
    # The strip below only adds a line when a filter actually narrows.
    chips = APP[APP.index("def _render_filter_chips("):]
    chips = chips[: chips.index("def _render_sidebar(")]
    assert "if not narrowing:" in chips
    assert "Showing <b>" in chips


# ------------------------------------------------------------ dark controls


def test_the_popover_and_selectbox_are_themed_in_dark_mode():
    """They are not st.button widgets, so the button rule never reached them."""
    assert "[data-testid=\"stPopoverButton\"]" in APP
    assert ".react-aria-ComboBox > div" in APP
    assert "[data-testid=\"stSidebarCollapseButton\"]" in APP


def test_the_deploy_control_is_hidden():
    assert "stAppDeployButton" in APP
    assert "stToolbarDeployButton" in APP
    assert 'a[href*="streamlit.app"]' in APP


# ------------------------------------------------------------ sidebar stack


def test_the_legend_does_not_crowd_the_filters():
    """The key sat between Category and District, squeezing the stack."""
    sidebar = APP[APP.index("def _render_sidebar("):]
    sidebar = sidebar[: sidebar.index("def _render_insights")]
    legend_at = sidebar.index("_render_legend()")
    # After every filter and the actions, not in the middle of them.
    for marker in ("st.multiselect(\n            \"Category\"", "st.selectbox(",
                   "st.toggle(\"Compact cards\""):
        assert sidebar.index(marker) < legend_at, marker
    assert "grid-template-columns: 1fr 1fr" in APP


def test_the_controls_have_a_visible_border_and_a_focus_ring():
    """A 1px #1A1A1A border is 1.2:1 on the #0A0A0A surface."""
    # The muted token at 70% clears 3:1 on the surface in both themes.
    assert "_alpha(theme.muted, 0.7)" in APP
    assert "focus-within" in APP
    assert "min-height: 40px" in APP


def test_the_disclaimer_is_readable():
    """The fine print was muted grey on a long block."""
    assert "tp-note" in APP
    assert ".tp-note {" in APP
    assert "opacity: .78" in APP


# ------------------------------------------------------------------ ticker


def test_the_ticker_items_are_clickable():
    """pointer-events: none made every headline inert."""
    rule = APP[APP.index(".tp-marquee-item {{"):]
    rule = rule[: rule.index("}}")]
    assert "pointer-events: none" not in rule
    assert ".tp-marquee-item:hover" in APP
    assert "focus-visible" in APP
    bridge = (ROOT / "src" / "tapal" / "bridge.py").read_text()
    assert "onMarqueeClick" in bridge
    # The link must still open the source: the handler must not swallow it.
    handler = bridge[bridge.index("function onMarqueeClick"):]
    handler = handler[: handler.index("\n  function ")]
    assert "preventDefault" not in handler


def test_the_ticker_pauses_under_the_pointer():
    """The strip is scrolled by script, so the CSS pause never applied."""
    bridge = (ROOT / "src" / "tapal" / "bridge.py").read_text()
    assert 'matches(":hover")' in bridge


# ---------------------------------------------------------------- provider


def test_the_provider_status_is_a_live_check():
    """A passive 'Using X with Y' did not say whether the server answered."""
    assert "def _render_provider_status" in APP
    assert "tp-status" in APP
    assert "model loaded" in APP
    assert "unreachable" in APP


def test_the_timestamps_are_parsed_in_one_place():
    """A stored timestamp must never read as '05:58 :50'."""
    from tapal.app import _format_timestamp

    assert _format_timestamp("2026-12-11 05:58:50") == "11 Dec 2026, 05:58"
    assert _format_timestamp("2026-12-11 05:58 :50") == "11 Dec 2026, 05:58"
    assert _format_timestamp("2026-12-11T05:58:50") == "11 Dec 2026, 05:58"
    assert _format_timestamp("2026-12-11 05:58:50", compact=True) == "11 Dec 05:58"
    assert _format_timestamp("") == ""


def test_a_clipped_excerpt_is_marked_as_one():
    """A snippet that stops mid-sentence is an excerpt, not a report."""
    from tapal.store import _clip_document

    assert _clip_document("a b c", 300) == "a b c"
    long_text = "word " * 100 + "tail"
    assert _clip_document(long_text, 50).endswith("…")
    source = (ROOT / "src" / "tapal" / "store.py").read_text()
    assert "_SENTENCE_END" in source
    assert "Excerpt ends here" in APP


# -------------------------------------------------------------------- pins


def test_the_pins_are_spread_by_their_size():
    """A fixed distance in map units left the big markers overlapping."""
    from tapal.mapview import _pin_size, _spread_pins

    # Two big pins need more room than two small ones.
    close = _spread_pins([(0.0, 0.0), (0.005, 0.0)], [16.0, 16.0])
    far = _spread_pins([(0.0, 0.0), (0.005, 0.0)], [2.0, 2.0])
    assert abs(close[0][0] - close[1][0]) > abs(far[0][0] - far[1][0])
    # The markers are small: a busy pin must not swallow its neighbours.
    assert _pin_size(20, 20) <= 24
    assert _pin_size(1, 20) < _pin_size(20, 20)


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
