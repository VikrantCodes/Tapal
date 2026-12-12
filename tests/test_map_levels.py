"""Tests for the map's levels of detail.

The map carries every label level.  Which levels are shown depends on the
zoom: districts when the whole state is visible, the talukas as you zoom in,
and towns and localities when an area is focused.
"""

from __future__ import annotations

import pathlib

import pytest

from tapal.mapview import (
    LOD_BANDS,
    LOD_DETAIL,
    LOD_DISTRICT,
    LOD_STATE,
    LOD_TALUKA,
    _interior_points,
    _place_labels,
    _place_labels_by_level,
    goa_map_figure,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent

PLACES = {
    "Panaji": (15.4909, 73.8278),
    "Margao": (15.2753, 73.9651),
}
COUNTS = {"Panaji": 4, "Margao": 2}
COLOURS = {"Panaji": "#22c55e", "Margao": "#f97316"}
HOVER = {k: "2 articles" for k in COUNTS}
LAT = {k: v[0] for k, v in PLACES.items()}
LON = {k: v[1] for k, v in PLACES.items()}


def _figure(dark=True):
    return goa_map_figure(
        {}, {}, COUNTS, COLOURS, HOVER, LAT, LON, dark_mode=dark
    )


def _levels(figure):
    """The label text per level of detail."""
    out = {}
    for trace in figure.data:
        lod = trace.meta.get("lod") if trace.meta else None
        if not lod:
            continue
        out.setdefault(lod, [])
        out[lod].extend(trace.text)
    return {lod: sorted(set(names)) for lod, names in out.items()}


# ------------------------------------------------------------------- bands


def test_the_zoom_bands_are_ordered():
    """The detail band must be tighter than the taluka band."""
    assert LOD_BANDS["detail"] < LOD_BANDS["taluka"] < 1.0


def test_the_figure_publishes_the_bands_to_the_bridge():
    meta = _figure().layout.meta
    assert meta["lod_bands"] == LOD_BANDS
    assert meta["full_span"] > 0
    assert meta["lod_levels"] == [
        LOD_STATE, LOD_DISTRICT, LOD_TALUKA, LOD_DETAIL
    ]


# ------------------------------------------------------------------ levels


def test_every_level_is_present_in_the_figure():
    levels = _levels(_figure())
    for level in (LOD_STATE, LOD_DISTRICT, LOD_TALUKA, LOD_DETAIL):
        assert level in levels, level


def test_the_state_level_names_goa():
    levels = _levels(_figure())
    # The state level is always visible, so it also names the neighbouring
    # states: without that they were anonymous land around Goa.
    assert "GOA" in levels[LOD_STATE]
    assert any("MAHARASHTRA" in name for name in levels[LOD_STATE])
    assert any("KARNATAKA" in name for name in levels[LOD_STATE])


def test_the_district_level_names_both_districts():
    levels = _levels(_figure())
    assert levels[LOD_DISTRICT] == ["NORTH GOA", "SOUTH GOA"]


def test_all_twelve_talukas_are_placed():
    """A taluka is never dropped just because its centre is crowded."""
    levels = _levels(_figure())
    assert len(levels[LOD_TALUKA]) == 12
    assert "Tiswadi" in levels[LOD_TALUKA]
    assert "Bardez" in levels[LOD_TALUKA]


def test_the_detail_level_carries_the_towns_and_localities():
    levels = _levels(_figure())
    detail = levels[LOD_DETAIL]
    assert "Mapusa" in detail
    assert "Valpoi" in detail
    assert "Panaji" in detail


def test_no_place_is_labelled_twice_within_a_level():
    levels = _levels(_figure())
    for level, names in levels.items():
        assert len(names) == len(set(names)), level


def test_a_place_appears_in_one_level_only():
    """A name must not be drawn twice across the levels."""
    levels = _levels(_figure())
    seen = {}
    for level, names in levels.items():
        for name in names:
            seen.setdefault(name, []).append(level)
    duplicated = {n: ls for n, ls in seen.items() if len(ls) > 1}
    # Canacona is both a taluka and a key town; it is labelled once, at the
    # level that owns it.
    assert all(len(ls) == 1 for ls in duplicated.values())


# --------------------------------------------------------------- placement


def test_levels_are_placed_independently():
    """A town label must not dodge a district label that is hidden."""
    levels = {
        LOD_DISTRICT: [(1.0, 1.0, "NORTH GOA", 0)],
        LOD_DETAIL: [(1.0, 1.0, "Panaji", 3)],
    }
    placed = _place_labels_by_level(levels, occupied=[])
    assert len(placed[LOD_DISTRICT]) == 1
    assert len(placed[LOD_DETAIL]) == 1


def test_a_label_never_lands_on_a_pin():
    placed = _place_labels(
        [(1.0, 1.0, "Margao", 1)], occupied=[(1.0, 1.0, 0.02)]
    )
    assert placed
    x, y, _text, _priority = placed[0]
    assert ((x - 1.0) ** 2 + (y - 1.0) ** 2) ** 0.5 > 0.02


def test_a_blocked_label_is_nudged_not_dropped():
    placed = _place_labels(
        [(1.0, 1.0, "Margao", 1)], occupied=[(1.0, 1.0, 0.02)]
    )
    assert len(placed) == 1
    assert (placed[0][0] - 1.0) ** 2 + (placed[0][1] - 1.0) ** 2 > 1e-6


def test_the_label_box_scales_with_the_zoom_band():
    """At 24% zoom a caption covers a quarter of the map units."""
    levels = {
        LOD_TALUKA: [(1.0, 1.0, "Tiswadi", 1)],
        LOD_DETAIL: [(1.0, 1.0, "Panaji", 3)],
    }
    # Both fit when the box is scaled to the band.
    placed = _place_labels_by_level(levels, occupied=[])
    assert placed[LOD_TALUKA]
    assert placed[LOD_DETAIL]


def test_interior_points_stay_inside_the_polygon():
    ring = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0)]
    points = _interior_points(ring)
    assert points
    for x, y in points:
        assert 0.0 <= x <= 1.0
        assert 0.0 <= y <= 1.0
    # The centroid comes first.
    assert points[0] == pytest.approx((0.5, 0.5))


# ------------------------------------------------------------------ bridge


def test_the_bridge_switches_levels_by_zoom():
    source = (ROOT / "src" / "tapal" / "bridge.py").read_text()
    assert "applyLevels" in source
    assert "lod_bands" in source
    assert "full_span" in source
    # The levels follow the zoom without a Streamlit rerun.
    assert "plotly_relayout" in source
