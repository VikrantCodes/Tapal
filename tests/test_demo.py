"""Demo mode tests: sample loads and localities exist in places.json."""

from __future__ import annotations

import csv
import os

from tapal.config import DEMO_SAMPLE
from tapal.store import clean_and_store, get_articles
from tapal.places import load_places


def test_sample_localities_exist_in_places():
    places = {p["name"] for p in load_places()}
    rows = list(csv.DictReader(open(DEMO_SAMPLE, newline="", encoding="utf-8")))
    assert len(rows) >= 60
    assert len({r["locality"] for r in rows}) >= 10
    talukas = {r["taluka"] for r in rows}
    assert {"Pernem", "Bardez", "Tiswadi", "Bicholim", "Sattari", "Ponda", "Mormugao",
            "Salcete", "Quepem", "Sanguem", "Canacona", "Dharbandora"} <= talukas
    assert {"crime", "accident", "govt_scheme", "tourism", "civic", "environment",
            "politics", "economy", "weather", "other"} <= {r["category"] for r in rows}
    bad = [r["locality"] for r in rows if r["locality"] not in places]
    assert not bad, bad


def test_demo_loads_into_temp_db(tmp_path):
    db = tmp_path / "demo.db"
    rows = list(csv.DictReader(open(DEMO_SAMPLE, newline="", encoding="utf-8")))
    inserted = clean_and_store(rows, db_path=str(db))
    assert len(inserted) == len(rows)
    df = get_articles(db_path=str(db))
    assert len(df) == len(rows)
    places = {p["name"] for p in load_places()}
    assert set(df["locality"].dropna()) <= places
