"""Geo utilities: load real Goa boundary GeoJSON (state / districts / talukas),
equirectangular projection, and Douglas-Peucker simplification for drawing.

Full-resolution geometry stays in the data files; only the drawing copy is
simplified so Plotly stays fast.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any

from tapal.config import (
    GOA_CENTER_LAT,
    GOA_CONTEXT_STATES,
    GOA_DISTRICTS,
    GOA_HIGHWAYS,
    GOA_STATE,
    GOA_TALUKAS,
)

_COS_LAT = math.cos(math.radians(GOA_CENTER_LAT))


def load_state() -> list[dict[str, Any]]:
    """Load data/goa_state.geojson; return its feature dicts (1 feature)."""
    with open(GOA_STATE, encoding="utf-8") as fh:
        return json.load(fh).get("features", [])


def load_context_states() -> list[dict[str, Any]]:
    """Load the neighbouring states (Maharashtra, Karnataka) used as map context.

    The file is optional: when it is missing the map simply draws Goa on its
    own, so a fresh clone without the context data still renders.
    """
    if not os.path.exists(GOA_CONTEXT_STATES):
        return []
    with open(GOA_CONTEXT_STATES, encoding="utf-8") as fh:
        return json.load(fh).get("features", [])


def load_highways() -> list[dict[str, Any]]:
    """Load the national highways through Goa (map context, optional).

    The file is optional: when it is missing the map simply draws without
    the roads, so a fresh clone without the highway data still renders.
    """
    if not os.path.exists(GOA_HIGHWAYS):
        return []
    with open(GOA_HIGHWAYS, encoding="utf-8") as fh:
        return json.load(fh).get("features", [])


def load_districts() -> list[dict[str, Any]]:
    """Load data/goa_districts.geojson; return its feature dicts (2 features)."""
    with open(GOA_DISTRICTS, encoding="utf-8") as fh:
        return json.load(fh).get("features", [])


def load_talukas() -> list[dict[str, Any]]:
    """Load data/goa_talukas.geojson; return its feature dicts (12 features)."""
    with open(GOA_TALUKAS, encoding="utf-8") as fh:
        return json.load(fh).get("features", [])


def project(lon: float, lat: float) -> tuple[float, float]:
    """Equirectangular projection: x = lon * cos(lat0), y = lat."""
    return lon * _COS_LAT, lat


def unproject(x: float, y: float) -> tuple[float, float]:
    """Inverse of project."""
    return x / _COS_LAT, y


def _rings_from_geometry(geom: dict[str, Any]) -> list[list[tuple[float, float]]]:
    """Extract all outer rings [[(lon, lat), ...], ...] from a geometry.

    Handles Polygon and MultiPolygon; only the outer ring of each polygon.
    """
    gtype = geom.get("type")
    coords = geom.get("coordinates", [])
    rings: list[list[tuple[float, float]]] = []
    if gtype == "Polygon":
        rings.append([(float(c[0]), float(c[1])) for c in coords[0]])
    elif gtype == "MultiPolygon":
        for poly in coords:
            rings.append([(float(c[0]), float(c[1])) for c in poly[0]])
    return rings


def rings_for_features(features: list[dict[str, Any]]) -> list[list[tuple[float, float]]]:
    """Flatten all outer rings from a list of GeoJSON features."""
    rings: list[list[tuple[float, float]]] = []
    for feature in features:
        rings.extend(_rings_from_geometry(feature.get("geometry", {})))
    return rings


# ---------------------------------------------------------------- simplify


def _dp_dist(p, a, b) -> float:
    """Perpendicular distance from point p to segment a-b (in deg units)."""
    (x, y), (x1, y1), (x2, y2) = p, a, b
    dx = x2 - x1
    dy = y2 - y1
    if dx == 0 and dy == 0:
        return math.hypot(x - x1, y - y1)
    t = ((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    px = x1 + t * dx
    py = y1 + t * dy
    return math.hypot(x - px, y - py)


def _dp_simplify(points: list[tuple[float, float]], tol: float) -> list[tuple[float, float]]:
    """Douglas-Peucker line simplification (tolerance in degrees)."""
    if len(points) < 3:
        return list(points)
    # find the point farthest from the segment (first, last)
    dmax = 0.0
    idx = 0
    for i in range(1, len(points) - 1):
        d = _dp_dist(points[i], points[0], points[-1])
        if d > dmax:
            dmax = d
            idx = i
    if dmax > tol:
        left = _dp_simplify(points[: idx + 1], tol)
        right = _dp_simplify(points[idx:], tol)
        return left[:-1] + right
    return [points[0], points[-1]]


def simplify_ring(ring: list[tuple[float, float]], tol: float = 0.0005) -> list[tuple[float, float]]:
    """Simplify a closed ring; keeps it closed (first == last)."""
    if not ring:
        return ring
    closed = ring[0] == ring[-1]
    pts = ring[:-1] if closed else list(ring)
    if len(pts) < 3:
        return list(ring)
    simp = _dp_simplify(pts, tol)
    if closed:
        simp.append(simp[0])
    return simp


def projected_rings(features: list[dict[str, Any]], tol: float | None = None
                    ) -> list[tuple[list[float], list[float]]]:
    """Return (xs, ys) projected rings for drawing.

    If tol is given, rings are Douglas-Peucker simplified before projection
    (drawing copy only; files keep full detail).
    """
    out: list[tuple[list[float], list[float]]] = []
    for ring in rings_for_features(features):
        if tol is not None:
            ring = simplify_ring(ring, tol)
    xs, ys = [], []
    for lon, lat in ring:
        x, y = project(lon, lat)
        xs.append(x)
        ys.append(y)
    # close the ring for fill="toself"
    if xs:
        xs.append(xs[0])
        ys.append(ys[0])
    out.append((xs, ys))
    return out


def bounds(features: list[dict[str, Any]]) -> dict[str, float]:
    """Lat/lon bounds of all rings (unprojected degrees)."""
    lats: list[float] = []
    lons: list[float] = []
    for ring in rings_for_features(features):
        for lon, lat in ring:
            lons.append(lon)
            lats.append(lat)
    return {"latmin": min(lats), "latmax": max(lats), "lonmin": min(lons), "lonmax": max(lons)}


def validate_point(lat: float, lon: float) -> bool:
    """True if lat/lon fall within Goa's expected bounds."""
    from tapal.config import GOA_LAT_MAX, GOA_LAT_MIN, GOA_LON_MAX, GOA_LON_MIN

    return GOA_LAT_MIN <= lat <= GOA_LAT_MAX and GOA_LON_MIN <= lon <= GOA_LON_MAX
