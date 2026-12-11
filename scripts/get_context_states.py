"""Build data/goa_context_states.geojson: Maharashtra and Karnataka around Goa.

Downloads the same public boundary data the Goa files come from
(datta07/INDIAN-SHAPEFILES), clips each state to a window around Goa and
simplifies the result, so the map can show neighbouring land without
shipping four megabytes of coastline.

Clipping uses Sutherland-Hodgman against the (convex) window rectangle.
The result is a context backdrop, not survey data: the boundary against
Goa's own border is not meant to be exact.

Usage:
    python scripts/get_context_states.py [--out data/goa_context_states.geojson]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import requests

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from tapal.geo import simplify_ring  # noqa: E402

BASE = "https://raw.githubusercontent.com/datta07/INDIAN-SHAPEFILES/master/STATES"
SOURCES = {
    "Maharashtra": f"{BASE}/MAHARASHTRA/MAHARASHTRA_STATE.geojson",
    "Karnataka": f"{BASE}/KARNATAKA/KARNATAKA_STATE.geojson",
}
HEADERS = {"User-Agent": "Tapal/0.1 (portfolio project)"}

# The window the map shows: Goa plus a margin of neighbouring land.
WINDOW = {"lon_min": 72.85, "lon_max": 75.65, "lat_min": 13.95, "lat_max": 16.75}
SIMPLIFY_TOL = 0.0015


def _clip_edge(inside, intersect):
    def _run(subject):
        out = []
        previous = subject[-1]
        previous_inside = inside(previous)
        for current in subject:
            current_inside = inside(current)
            if current_inside:
                if not previous_inside:
                    out.append(intersect(previous, current))
                out.append(current)
            elif previous_inside:
                out.append(intersect(previous, current))
            previous = current
            previous_inside = current_inside
        return out

    return _run


def clip_ring(ring, window=WINDOW):
    """Sutherland-Hodgman clip of a closed ring to the window rectangle."""
    x0, x1 = window["lon_min"], window["lon_max"]
    y0, y1 = window["lat_min"], window["lat_max"]

    def _lerp(a, b, t):
        return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)

    def _x_edge(value, keep_greater):
        def _intersect(a, b):
            if abs(b[0] - a[0]) < 1e-12:
                return (value, a[1])
            t = (value - a[0]) / (b[0] - a[0])
            return (value, a[1] + (b[1] - a[1]) * t)

        return _intersect

    def _y_edge(value, keep_greater):
        def _intersect(a, b):
            if abs(b[1] - a[1]) < 1e-12:
                return (a[0], value)
            t = (value - a[1]) / (b[1] - a[1])
            return (a[0] + (b[0] - a[0]) * t, value)

        return _intersect

    subject = list(ring)
    if subject and subject[0] == subject[-1]:
        subject = subject[:-1]

    # left, right, bottom, top
    subject = _clip_edge(lambda p: p[0] >= x0, _x_edge(x0, True))(subject)
    if not subject:
        return []
    subject = _clip_edge(lambda p: p[0] <= x1, _x_edge(x1, False))(subject)
    if not subject:
        return []
    subject = _clip_edge(lambda p: p[1] >= y0, _y_edge(y0, True))(subject)
    if not subject:
        return []
    subject = _clip_edge(lambda p: p[1] <= y1, _y_edge(y1, False))(subject)
    if not subject:
        return []
    return subject + [subject[0]]


def _walk(coords):
    if isinstance(coords[0], (int, float)):
        yield (float(coords[0]), float(coords[1]))
    else:
        for part in coords:
            yield from _walk(part)


def build(out_path: str) -> str:
    features = []
    for name, url in SOURCES.items():
        print(f"fetching {name} ...")
        response = requests.get(url, headers=HEADERS, timeout=120)
        response.raise_for_status()
        payload = response.json()
        for feature in payload.get("features", []):
            geometry = feature.get("geometry", {})
            coords = geometry.get("coordinates", [])
            rings = []
            if geometry.get("type") == "Polygon":
                raw_rings = [coords[0]]
            elif geometry.get("type") == "MultiPolygon":
                raw_rings = [poly[0] for poly in coords]
            else:
                continue
            for raw in raw_rings:
                ring = list(_walk(raw))
                clipped = clip_ring(ring)
                if len(clipped) < 4:
                    continue
                clipped = simplify_ring(clipped, SIMPLIFY_TOL)
                if len(clipped) < 4:
                    continue
                rings.append([[round(x, 6), round(y, 6)] for x, y in clipped])
            if not rings:
                continue
            features.append(
                {
                    "type": "Feature",
                    "properties": {"name": name, "role": "neighbour"},
                    "geometry": {"type": "Polygon", "coordinates": rings},
                }
            )
            print(f"  {name}: {len(rings)} ring(s)")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "type": "FeatureCollection",
                "features": features,
                "properties": {
                    "window": WINDOW,
                    "source": "datta07/INDIAN-SHAPEFILES (public boundary data), "
                              "clipped and simplified for map context",
                },
            },
            fh,
            ensure_ascii=False,
        )
    size = os.path.getsize(out_path)
    print(f"wrote {len(features)} feature(s) -> {out_path} ({size / 1024:.0f} KB)")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default=os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data", "goa_context_states.geojson",
        ),
    )
    args = parser.parse_args()
    build(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
