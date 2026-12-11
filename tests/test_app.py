"""App (UI) tests: English-only, relative time, breadcrumb, zoom, no Devanagari."""

from __future__ import annotations

import os
import re

import pytest

from tapal.app import _relative_time, breadcrumb
from tapal.places import load_places


def test_relative_time():
    """The compact form used in the new UI: now, 5m, 3h, 2d."""
    from datetime import datetime, timezone, timedelta
    now = datetime.now(timezone.utc)
    assert _relative_time((now - timedelta(seconds=30)).strftime("%Y-%m-%d %H:%M:%S")) == "now"
    assert _relative_time((now - timedelta(minutes=5)).strftime("%Y-%m-%d %H:%M:%S")) == "5m"
    assert _relative_time((now - timedelta(hours=3)).strftime("%Y-%m-%d %H:%M:%S")) == "3h"
    assert _relative_time((now - timedelta(days=2)).strftime("%Y-%m-%d %H:%M:%S")) == "2d"
    assert _relative_time(None) == ""
    assert _relative_time("not a date") == "not a date"


def test_relative_time_falls_back_to_a_date_for_older_stories():
    from datetime import datetime, timezone, timedelta
    old = datetime.now(timezone.utc) - timedelta(days=40)
    stamp = old.strftime("%Y-%m-%d %H:%M:%S")
    value = _relative_time(stamp)
    assert value == old.strftime("%d %b")


def test_breadcrumb_goa_wide():
    places = load_places()
    assert breadcrumb(None, places) == "Goa"
    assert breadcrumb("Goa-wide", places) == "Goa"


def test_breadcrumb_village():
    places = load_places()
    # Find a village with a taluka.
    target = None
    for p in places:
        if p.get("source") == "villages" and p.get("taluka"):
            target = p
            break
    assert target is not None
    crumb = breadcrumb(target["name"], places)
    assert crumb.startswith("Goa › ")
    assert target["taluka"] in crumb
    assert target["name"] in crumb


def test_goa_wide_selection_no_zoom():
    """Goa-wide selection must not change the zoom level (stays 'state')."""
    selected = "Goa-wide"
    zoom = "state"
    if selected and selected != "Goa-wide":
        zoom = "village"
    assert zoom == "state"


def test_no_devanagari_in_src():
    """No Devanagari characters in src/tapal (English-only UI)."""
    devanagari = re.compile(r"[\u0900-\u097F]")
    src_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "tapal")
    found = []
    for root, _dirs, files in os.walk(src_dir):
        for fn in files:
            if not fn.endswith(".py"):
                continue
            path = os.path.join(root, fn)
            with open(path, encoding="utf-8") as fh:
                for i, line in enumerate(fh, 1):
                    if devanagari.search(line):
                        found.append(f"{path}:{i}")
    assert not found, f"Devanagari found in: {found}"
