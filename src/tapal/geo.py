"""Geo utilities: load Goa GeoJSON (or fallback), equirectangular projection."""

from __future__ import annotations

import json
import math
import os
from typing import Any

from tapal.config import GOA_CENTER_LAT, GOA_FALLBACK, GOA_GEOJSON

_COS_LAT = math.cos(math.radians(GOA_CENTER_LAT))


def load_geojson() -> dict[str, Any]:
    """Load data/goa.geojson if present, otherwise the fallback outline."""
    path = GOA_GEOJSON if os.path.exists(GOA_GEOJSON) else GOA_FALLBACK
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def project(lon: float, lat: float) -> tuple[float, float]:
    """Equirectangular projection: x = lon * cos(lat0), y = lat."""
    return lon * _COS_LAT, lat


def unproject(x: float, y: float) -> tuple[float, float]:
    """Inverse of project."""
    return x / _COS_LAT, y


def polygons(geojson: dict[str, Any] | None = None) -> list[tuple[list[float], list[float]]]:
    """Return list of (xs, ys) projected rings from GeoJSON features."""
    if geojson is None:
        geojson = load_geojson()
    rings: list[tuple[list[float], list[float]]] = []
    for feature in geojson.get("features", []):
        geom = feature.get("geometry", {})
        gtype = geom.get("type")
        coords = geom.get("coordinates", [])
        if gtype == "Polygon":
            rings.append(_ring(coords[0]))
        elif gtype == "MultiPolygon":
            for poly in coords:
                rings.append(_ring(poly[0]))
    return rings


def _ring(coords: list[list[float]]) -> tuple[list[float], list[float]]:
    xs, ys = [], []
    for lon, lat in coords:
        x, y = project(lon, lat)
        xs.append(x)
        ys.append(y)
    # close the ring
    if xs:
        xs.append(xs[0])
        ys.append(ys[0])
    return xs, ys


def bounds(geojson: dict[str, Any] | None = None) -> dict[str, float]:
    """Projected bounds of all rings."""
    if geojson is None:
        geojson = load_geojson()
    xs: list[float] = []
    ys: list[float] = []
    for ring_xs, ring_ys in polygons(geojson):
        xs.extend(ring_xs)
        ys.extend(ring_ys)
    return {"xmin": min(xs), "xmax": max(xs), "ymin": min(ys), "ymax": max(ys)}


def validate_point(lat: float, lon: float) -> bool:
    """True if lat/lon fall within Goa's expected bounds."""
    from tapal.config import GOA_LAT_MAX, GOA_LAT_MIN, GOA_LON_MAX, GOA_LON_MIN

    return GOA_LAT_MIN <= lat <= GOA_LAT_MAX and GOA_LON_MIN <= lon <= GOA_LON_MAX
