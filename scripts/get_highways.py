"""Build data/goa_highways.geojson: the national highways through Goa.

Downloads the public national-highway line data, keeps only the parts that
fall inside the map window around Goa, and simplifies the result, so the
map can show the main roads without shipping a hundred megabytes of
network.

Clipping is a bounding-box clip of each line: the segments are cut at the
window edge and the surviving pieces are joined again.  The result is map
context, not survey data.

Usage:
    python scripts/get_highways.py [--out data/goa_highways.geojson]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import requests

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from tapal.geo import simplify_ring  # noqa: E402

SOURCE = (
    "https://raw.githubusercontent.com/datta07/INDIAN-SHAPEFILES/master/"
    "INDIA/INDIA_NATIONAL_HIGHWAY.geojson"
)

# The window the map frames, with a margin so the roads do not stop at the
# edge of the canvas.
WINDOW = {"lon_min": 73.35, "lon_max": 74.95, "lat_min": 14.55, "lat_max": 16.05}


def _clip_segment(x0, y0, x1, y1, box) -> tuple | None:
    """Liang-Barsky clip of one segment against the window."""
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, x0 - box["lon_min"]),
        (dx, box["lon_max"] - x0),
        (-dy, y0 - box["lat_min"]),
        (dy, box["lat_max"] - y0),
    ):
        if p == 0:
            if q < 0:
                return None
            continue
        r = q / p
        if p < 0:
            if r > t1:
                return None
            t0 = max(t0, r)
        else:
            if r < t0:
                return None
            t1 = min(t1, r)
    if t0 > t1:
        return None
    return (x0 + t0 * dx, y0 + t0 * dy, x0 + t1 * dx, y0 + t1 * dy)


def clip_line(coords: list, box) -> list[list[float]]:
    """The parts of a line that fall inside the window."""
    if len(coords) < 2:
        return []
    runs: list[list[list[float]]] = []
    current: list[list[float]] = []
    for (x0, y0), (x1, y1) in zip(coords, coords[1:]):
        clipped = _clip_segment(x0, y0, x1, y1, box)
        if clipped is None:
            if len(current) > 1:
                runs.append(current)
            current = []
            continue
        ax, ay, bx, by = clipped
        if not current:
            current = [[round(ax, 6), round(ay, 6)]]
        current.append([round(bx, 6), round(by, 6)])
    if len(current) > 1:
        runs.append(current)
    return runs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/goa_highways.geojson")
    parser.add_argument("--source", default=SOURCE)
    args = parser.parse_args()

    print(f"downloading {args.source}")
    if args.source.startswith("http"):
        response = requests.get(args.source, timeout=600)
        response.raise_for_status()
        payload = response.json()
    else:
        with open(args.source, encoding="utf-8") as handle:
            payload = json.load(handle)

    features = []
    seen: set[str] = set()
    for feature in payload.get("features", []):
        geometry = feature.get("geometry") or {}
        if geometry.get("type") != "LineString":
            continue
        coords = geometry.get("coordinates") or []
        name = str((feature.get("properties") or {}).get("Name") or "").strip()
        for run in clip_line(coords, WINDOW):
            if len(run) < 2:
                continue
            simplified = simplify_ring(run, 0.00025)
            if len(simplified) < 2:
                continue
            key = name or f"road-{len(features)}"
            if key not in seen:
                seen.add(key)
                features.append({
                    "type": "Feature",
                    "properties": {"name": key},
                    "geometry": {"type": "LineString", "coordinates": simplified},
                })
                break

    out = {
        "type": "FeatureCollection",
        "features": features,
    }
    path = args.out
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(out, handle)
    size = os.path.getsize(path)
    print(f"wrote {path}: {len(features)} highway(s), {size / 1024:.1f} KB")
    for feature in features:
        print("   ", feature["properties"]["name"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
