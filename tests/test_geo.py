"""Tests for geo.py: real boundary load, projection, simplification, bounds."""

from __future__ import annotations

import math

from tapal.config import GOA_CENTER_LAT, GOA_LAT_MAX, GOA_LAT_MIN, GOA_LON_MAX, GOA_LON_MIN
from tapal.geo import (
    bounds,
    load_districts,
    load_state,
    load_talukas,
    project,
    projected_rings,
    simplify_ring,
    validate_point,
)

EXPECTED_TALUKAS = [
    "Pernem", "Bardez", "Tiswadi", "Bicholim", "Sattari", "Ponda",
    "Mormugao", "Salcete", "Quepem", "Sanguem", "Canacona", "Dharbandora",
]


def test_load_state_returns_one_feature():
    feats = load_state()
    assert len(feats) == 1
    assert feats[0]["geometry"]["type"] == "Polygon"


def test_state_bounds_within_goa_extents():
    b = bounds(load_state())
    assert GOA_LAT_MIN - 0.05 <= b["latmin"] and b["latmax"] <= GOA_LAT_MAX + 0.02
    assert GOA_LON_MIN - 0.05 <= b["lonmin"] and b["lonmax"] <= GOA_LON_MAX + 0.02


def test_state_has_at_least_one_ring():
    feats = load_state()
    from tapal.geo import rings_for_features
    rings = rings_for_features(feats)
    assert len(rings) >= 1


def test_talukas_twelve_with_expected_names():
    feats = load_talukas()
    assert len(feats) == 12
    names = sorted(f.get("properties", {}).get("sdtname") for f in feats)
    assert names == sorted(EXPECTED_TALUKAS), names


def test_talukas_have_district_property():
    feats = load_talukas()
    districts = {f.get("properties", {}).get("dtname") for f in feats}
    assert districts == {"North Goa", "South Goa"}


def test_project_is_equirectangular():
    x, y = project(74.0, 15.35)
    assert abs(x - 74.0 * math.cos(math.radians(GOA_CENTER_LAT))) < 1e-9
    assert abs(y - 15.35) < 1e-9


def test_simplify_reduces_points():
    feats = load_state()
    from tapal.geo import rings_for_features
    ring = rings_for_features(feats)[0]
    assert len(ring) > 200
    simp = simplify_ring(ring, tol=0.0005)
    assert len(simp) < len(ring)
    # simplified ring still closed
    assert simp[0] == simp[-1]


def test_projected_rings_close():
    feats = load_state()
    pr = projected_rings(feats, tol=0.0005)
    assert len(pr) >= 1
    for xs, ys in pr:
        assert xs[0] == xs[-1] and ys[0] == ys[-1]


def test_state_height_width_ratio():
    b = bounds(load_state())
    lat0 = math.radians(GOA_CENTER_LAT)
    height_km = (b["latmax"] - b["latmin"]) * 111
    width_km = (b["lonmax"] - b["lonmin"]) * 111 * math.cos(lat0)
    ratio = height_km / width_km
    assert 1.3 <= ratio <= 2.2, ratio


def test_validate_point():
    assert validate_point(15.35, 74.0) is True
    assert validate_point(15.49, 73.83) is True  # Panaji
    assert validate_point(19.0, 73.0) is False
    assert validate_point(15.35, 70.0) is False
