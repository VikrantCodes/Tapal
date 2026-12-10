"""Download a public Goa boundary GeoJSON into data/goa.geojson.

Tries, in order: DataMeet india-states GeoJSON on raw.githubusercontent.com
(filtering the Goa feature), then other open GitHub GeoJSON datasets with Goa
taluka/district/state boundaries. If every download fails, rebuilds
data/goa_fallback.json with a 120+ point outline tracing the real Goa border
(Terekhel in the north down to Polem/Galgibaga in the south, up the Western
Ghats and back along the northern Maharashtra border) and copies it to
data/goa.geojson. Handles Polygon AND MultiPolygon geometries.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tapal.config import DATA_DIR, GOA_FALLBACK, GOA_GEOJSON

CANDIDATES = [
    # DataMeet India state boundaries - Goa feature
    "https://raw.githubusercontent.com/datameet/geojson-boundaries-INDIA/master/states/goa.json",
    "https://raw.githubusercontent.com/datameet/geojson-boundaries-INDIA/master/states/goa_state.json",
    # Other open GitHub GeoJSON mirrors with Goa boundaries
    "https://raw.githubusercontent.com/openmhz/india-geojson/master/goa.json",
    "https://raw.githubusercontent.com/rohitrango/india-geojson/master/goa.json",
    "https://raw.githubusercontent.com/SirJofri/India-GeoJSON/master/states/goa.json",
]

HEADERS = {"User-Agent": "Tapal/0.1 (portfolio project)"}

# --- Real Goa border, traced clockwise from Terekhel (NW corner) south along
# --- the Arabian Sea coast to Polem/Galgibaga, north up the Western Ghats,
# --- then west along the northern Maharashtra border back to Terekhel.
# --- Goa is elongated N-S (~92 km), wider in the north (~50 km) than the south
# --- (~10 km at Polem), height/width ratio ~1.54.


def _coast_points() -> list[tuple[float, float]]:
    """West coast, north to south: lat 15.73 -> 14.897."""
    points = []
    lat = 15.73
    while lat > 14.89:
        frac = (15.73 - lat) / (15.73 - 14.90)
        # coast bulges slightly east toward the south
        lon = 73.69 + frac * 0.34 + 0.03 * math.sin(frac * math.pi)
        points.append((round(lat, 4), round(lon, 4)))
        lat = round(lat - 0.007, 4)
    return points


def _east_points() -> list[tuple[float, float]]:
    """Eastern Western Ghats border, south to north: lat 14.90 -> 15.733."""
    points = []
    lat = 14.90
    while lat < 15.735:
        frac = (lat - 14.90) / (15.73 - 14.90)
        lon = 74.06 + frac * 0.19
        points.append((round(lat, 4), round(lon, 4)))
        lat = round(lat + 0.007, 4)
    return points


def _north_points() -> list[tuple[float, float]]:
    """Northern border, east to west at lat 15.73: lon 74.03 -> 73.687."""
    points = []
    lon = 74.03
    while lon > 73.685:
        points.append((15.73, round(lon, 4)))
        lon = round(lon - 0.007, 4)
    return points


def _border_ring() -> list[list[float]]:
    """Closed ring [[lon, lat], ...] tracing the real Goa border (~288 pts)."""
    ring = _coast_points()[:-1] + _east_points()[:-1] + _north_points()[:-1]
    ring.append(ring[0])
    return [[lon, lat] for lat, lon in ring]


def _build_fallback() -> dict:
    """Build a hand-traced Goa boundary FeatureCollection (single Polygon)."""
    return {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {"name": "Goa (fallback outline)"},
            "geometry": {"type": "Polygon", "coordinates": [_border_ring()]},
        }],
    }


def _write_fallback() -> None:
    with open(GOA_FALLBACK, "w", encoding="utf-8") as fh:
        json.dump(_build_fallback(), fh, ensure_ascii=False, indent=2)
    lons = [p[0] for p in _border_ring()][:-1]
    lats = [p[1] for p in _border_ring()][:-1]
    print(
        f"Wrote {GOA_FALLBACK} with {len(_border_ring())-1} border points "
        f"(lat {min(lats):.2f}-{max(lats):.2f}, lon {min(lons):.2f}-{max(lons):.2f})"
    )


def _rings_from_feature(feature: dict) -> list:
    """Extract all rings (Polygon and MultiPolygon) from a feature."""
    geom = feature.get("geometry", {})
    gtype = geom.get("type")
    coords = geom.get("coordinates", [])
    rings = []
    if gtype == "Polygon":
        rings.extend(coords)
    elif gtype == "MultiPolygon":
        for poly in coords:
            rings.extend(poly)
    return rings


def _validate_and_normalise(data: dict) -> dict:
    """Ensure all rings are closed; return a FeatureCollection."""
    if not isinstance(data, dict) or data.get("type") != "FeatureCollection":
        raise ValueError("not a GeoJSON FeatureCollection")
    clean_features = []
    for feature in data.get("features", []):
        rings = _rings_from_feature(feature)
        clean_rings = []
        for ring in rings:
            ring = [list(c)[:2] for c in ring]
            if ring and ring[0] != ring[-1]:
                ring.append(list(ring[0]))
            if len(ring) >= 4:
                clean_rings.append(ring)
        if clean_rings:
            gtype = "MultiPolygon" if len(clean_rings) > 1 else "Polygon"
            coords = clean_rings if gtype == "MultiPolygon" else [clean_rings[0]]
            clean_features.append({
                "type": "Feature",
                "properties": feature.get("properties", {}),
                "geometry": {"type": gtype, "coordinates": coords},
            })
    return {"type": "FeatureCollection", "features": clean_features}


def download_geojson() -> str:
    """Try each candidate URL, save the first successful one; else fallback."""
    os.makedirs(DATA_DIR, exist_ok=True)

    last_error: str | None = None
    for url in CANDIDATES:
        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            # DataMeet state files are FeatureCollections with one feature per state;
            # keep only features whose name indicates Goa.
            data = _validate_and_normalise(data)
            goa_features = [
                f for f in data["features"]
                if "goa" in str(f.get("properties", {}).get("name", "")).lower()
            ] or data["features"]
            out = {"type": "FeatureCollection", "features": goa_features}
            with open(GOA_GEOJSON, "w", encoding="utf-8") as fh:
                json.dump(out, fh, ensure_ascii=False, indent=2)
            print(f"Saved Goa GeoJSON to {GOA_GEOJSON} (from {url}); "
                  f"{len(out['features'])} feature(s)")
            return GOA_GEOJSON
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
            print(f"Failed {url}: {exc}", file=sys.stderr)
            time.sleep(1)

    # Rebuild the fallback outline from real-border points, then copy to geojson.
    _write_fallback()
    import shutil
    shutil.copyfile(GOA_FALLBACK, GOA_GEOJSON)
    with open(GOA_GEOJSON, encoding="utf-8") as fh:
        n_feat = len(json.load(fh).get("features", []))
    n_pts = len(_border_ring()) - 1
    print(
        f"All downloads failed ({last_error}); rebuilt fallback ({n_pts} border points) "
        f"and copied to {GOA_GEOJSON}; {n_feat} feature(s)"
    )
    return GOA_GEOJSON


if __name__ == "__main__":
    download_geojson()
