"""Tests for geo.py: fallback load, projection, bounds, place validation."""

from __future__ import annotations

import math

from tapal.config import GOA_LAT_MAX, GOA_LAT_MIN, GOA_LON_MAX, GOA_LON_MIN
from tapal.geo import bounds, load_geojson, polygons, project, validate_point


def test_load_geojson_returns_feature_collection():
    gj = load_geojson()
    assert gj.get("type") == "FeatureCollection"
    assert len(gj.get("features", [])) >= 1


def test_polygons_closed_rings():
    gj = load_geojson()
    rings = polygons(gj)
    assert len(rings) >= 1
    for xs, ys in rings:
        assert len(xs) == len(ys) and len(xs) >= 4
        assert xs[0] == xs[-1] and ys[0] == ys[-1]


def test_project_is_equirectangular():
    x, y = project(74.0, 15.35)
    assert abs(x - 74.0 * math.cos(math.radians(15.35))) < 1e-9
    assert abs(y - 15.35) < 1e-9


def test_bounds_contain_all_rings():
    gj = load_geojson()
    b = bounds(gj)
    for xs, ys in polygons(gj):
        assert b["xmin"] <= min(xs) and max(xs) <= b["xmax"]
        assert b["ymin"] <= min(ys) and max(ys) <= b["ymax"]


def test_validate_point_inside_goa():
    assert validate_point(15.35, 74.0) is True
    assert validate_point(15.49, 73.83) is True  # Panaji


def test_validate_point_outside_goa():
    assert validate_point(19.0, 73.0) is False  # Mumbai
    assert validate_point(13.0, 74.0) is False  # below Goa
    assert validate_point(15.35, 70.0) is False


def test_places_within_goa_bounds():
    import json

    with open("data/places.json", encoding="utf-8") as fh:
        places = json.load(fh)["places"]
    assert len(places) >= 20
    for p in places:
        assert GOA_LAT_MIN <= p["lat"] <= GOA_LAT_MAX, p
        assert GOA_LON_MIN <= p["lon"] <= GOA_LON_MAX, p
