"""Tests for the new backend modules: hooks, insights and progress."""

from __future__ import annotations

import os

import pytest

from tapal import insights, progress
from tapal.hooks import hook_line, safe_summary
from tapal.store import clean_and_store


# --------------------------------------------------------------------- hooks


def test_hook_prefers_safe_llm_summary():
    art = {
        "summary": "Water scheme launched for farmers in Quepem.",
        "summary_source": "llm",
        "snippet": "A longer snippet that should not win.",
        "title": "Headline",
    }
    assert hook_line(art) == "Water scheme launched for farmers in Quepem."


def test_hook_rejects_leaked_summary():
    """A prompt/reasoning echo must never surface; fall back to the snippet."""
    art = {
        "summary": "We need to classify the given headline snippet into a category.",
        "summary_source": "llm",
        "snippet": "Two people were injured in a collision on the highway.",
        "title": "Crash on highway",
    }
    hook = hook_line(art)
    assert "classify" not in hook.lower()
    assert hook == "Two people were injured in a collision on the highway."


@pytest.mark.parametrize(
    "leak",
    [
        "According to the prompt, the answer is civic.",
        "Let's parse the instructions carefully.",
        "Task: write a one sentence summary.",
        "I will produce a summary of the article.",
        "The user asks for the category.",
        "Step by step: first we find the place.",
    ],
)
def test_hook_blocks_all_known_leaks(leak):
    art = {
        "summary": leak,
        "summary_source": "llm",
        "snippet": "Water supply scheme inaugurated at Quepem.",
        "title": "Scheme inaugurated",
    }
    hook = hook_line(art)
    assert hook == "Water supply scheme inaugurated at Quepem."


def test_hook_ignores_non_llm_summary():
    """A summary not produced by the LLM is not trusted."""
    art = {
        "summary": "Stored but not LLM sourced.",
        "summary_source": "none",
        "snippet": "Actual snippet text here.",
        "title": "Title",
    }
    assert hook_line(art) == "Actual snippet text here."


def test_hook_falls_back_to_title():
    art = {"summary": None, "summary_source": "none", "snippet": "", "title": "Just a headline"}
    # A headline is used verbatim: no sentence punctuation is invented.
    assert hook_line(art) == "Just a headline"


def test_hook_is_capped():
    art = {
        "summary": None,
        "summary_source": "none",
        "snippet": "word " * 200,
        "title": "Long",
    }
    hook = hook_line(art)
    assert len(hook) <= 132
    assert len(hook.split()) <= 22
    assert "\n" not in hook
    assert not hook.endswith(" ")


def test_safe_summary_rejects_empty_and_json():
    assert safe_summary("", "llm") == ""
    assert safe_summary(None, "llm") == ""
    assert safe_summary('{"category": "crime"}', "llm") == ""
    assert safe_summary("Fine summary.", "rules") == ""


# ----------------------------------------------------------------- insights


@pytest.fixture()
def seeded(tmp_path, monkeypatch):
    db = tmp_path / "articles.db"
    monkeypatch.setenv("DB_PATH", str(db))
    rows = [
        {
            "title": "Panaji water supply scheme launched for farmers",
            "snippet": "The scheme was launched in Quepem.",
            "link": "https://x.test/1", "source": "Navhind",
            "category": "govt_scheme", "locality": "Quepem", "taluka": "Quepem",
            "district": "South Goa", "sentiment": 1, "published": "2026-12-10 10:00:00",
        },
        {
            "title": "Two hurt in Margao crash",
            "snippet": "A car and scooter collided.",
            "link": "https://x.test/2", "source": "TOI",
            "category": "accident", "locality": "Margao", "taluka": "Salcete",
            "district": "South Goa", "sentiment": -1, "published": "2026-12-10 12:00:00",
        },
        {
            "title": "Panaji beach gets new lifeguard towers",
            "snippet": "Four towers installed.",
            "link": "https://x.test/3", "source": "Herald",
            "category": "tourism", "locality": "Panaji", "taluka": "Tiswadi",
            "district": "North Goa", "sentiment": 1, "published": "2026-12-11 08:00:00",
        },
    ]
    clean_and_store(rows)
    return str(db)


def test_overview_counts(seeded):
    ov = insights.overview(seeded)
    assert ov["total"] == 3
    assert ov["located"] == 3
    assert ov["located_pct"] == 100.0
    assert ov["sources"] == 3
    assert ov["localities"] == 2


def test_hotspots_ordered(seeded):
    spots = insights.hotspots(5, seeded)
    assert [s["count"] for s in spots] == sorted(
        (s["count"] for s in spots), reverse=True
    )
    assert all("category" in s for s in spots)


def test_category_mix(seeded):
    mix = insights.category_mix(seeded)
    names = {m["category"] for m in mix}
    assert {"govt_scheme", "accident", "tourism"} <= names
    assert sum(m["count"] for m in mix) == 3


def test_timeline_length(seeded):
    tl = insights.timeline(7, seeded)
    assert len(tl) == 7
    assert tl[-1]["day"] >= tl[0]["day"]


def test_source_health(seeded):
    srcs = insights.source_health(seeded)
    assert {s["source"] for s in srcs} == {"Navhind", "TOI", "Herald"}
    assert sum(s["count"] for s in srcs) == 3


def test_sentiment_split(seeded):
    sent = insights.sentiment_split(seeded)
    assert sent["positive"] == 2
    assert sent["negative"] == 1


def test_dashboard_snapshot_shape(seeded):
    snap = insights.dashboard_snapshot(seeded)
    for key in ("overview", "hotspots", "category_mix", "timeline", "sources",
                "localities", "sentiment"):
        assert key in snap


# ----------------------------------------------------------------- progress


@pytest.fixture()
def progress_db(tmp_path, monkeypatch):
    path = str(tmp_path / "progress.db")
    monkeypatch.setenv("TAPAL_PROGRESS_DB", path)
    return path


def test_progress_roundtrip(progress_db):
    state = progress.load_state(progress_db)
    assert state["xp"] == 0
    state["xp"] = 42
    progress.save_state(state, progress_db)
    assert progress.load_state(progress_db)["xp"] == 42


def test_first_pin_awards_badge(progress_db):
    state, earned = progress.record_event("pin", "Panaji", progress_db)
    assert "first_pin" in earned
    assert state["xp"] > 0


def test_badges_are_not_awarded_twice(progress_db):
    _state, first = progress.record_event("pin", "Panaji", progress_db)
    _state, second = progress.record_event("pin", "Panaji", progress_db)
    assert "first_pin" in first
    assert "first_pin" not in second


def test_map_hopper_needs_five_localities(progress_db):
    earned_all = []
    for i in range(5):
        _state, earned = progress.record_event("locality", f"Place{i}", progress_db)
        earned_all.extend(earned)
    assert "map_hopper" in earned_all


def test_levels_and_summary(progress_db):
    state, _ = progress.record_event("pin", "Panaji", progress_db)
    summary = progress.progress_summary(state)
    assert summary["level"] >= 1
    assert summary["level_name"]
    assert 0 <= summary["level_pct"] <= 100
    assert summary["total_badges"] == len(progress.BADGES)


def test_progress_survives_reload(progress_db):
    progress.record_event("pin", "Panaji", progress_db)
    reloaded = progress.load_state(progress_db)
    assert reloaded["xp"] > 0
    assert "first_pin" in reloaded["badges"]


def test_reset_clears_progress(progress_db):
    progress.record_event("pin", "Panaji", progress_db)
    progress.reset(progress_db)
    assert progress.load_state(progress_db)["xp"] == 0
