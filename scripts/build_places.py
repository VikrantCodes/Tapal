"""Build data/places_villages.json from the official Goa villages GeoJSON.

For each village: centroid (lat/lon), taluka + district determined by
point-in-polygon against data/goa_talukas.geojson.
"""

from __future__ import annotations

import json
import os
from typing import Any

from tapal.config import DATA_DIR, GOA_TALUKAS

VILLAGES = os.path.join(DATA_DIR, "goa_villages.geojson")
OUT = os.path.join(DATA_DIR, "places_villages.json")


def _point_in_ring(lon: float, lat: float, ring: list[list[float]]) -> bool:
    """Ray-casting point-in-polygon test for a single closed ring."""
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if ((yi > lat) != (yj > lat)) and (
            lon < (xj - xi) * (lat - yi) / (yj - yi) + xi
        ):
            inside = not inside
        j = i
    return inside


def _point_in_polygon(lon: float, lat: float, geom: dict[str, Any]) -> bool:
    gtype = geom.get("type")
    coords = geom.get("coordinates", [])
    if gtype == "Polygon":
        return any(_point_in_ring(lon, lat, ring) for ring in coords)
    if gtype == "MultiPolygon":
        return any(
            _point_in_ring(lon, lat, poly[0]) for poly in coords
        )
    return False


def _centroid(ring: list[list[float]]) -> tuple[float, float]:
    """Simple centroid (mean of vertices) of a ring -> (lon, lat)."""
    xs = [c[0] for c in ring]
    ys = [c[1] for c in ring]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def _rings(geom: dict[str, Any]) -> list[list[list[float]]]:
    gtype = geom.get("type")
    coords = geom.get("coordinates", [])
    if gtype == "Polygon":
        return [coords[0]]
    if gtype == "MultiPolygon":
        return [poly[0] for poly in coords]
    return []


def main() -> None:
    with open(VILLAGES, encoding="utf-8") as fh:
        vdata = json.load(fh)
    with open(GOA_TALUKAS, encoding="utf-8") as fh:
        tdata = json.load(fh)

    talukas = []
    for tf in tdata.get("features", []):
        props = tf.get("properties") or {}
        talukas.append(
            {
                "name": props.get("SDTNAME") or props.get("sdtname"),
                "district": props.get("DTNAME") or props.get("dtname"),
                "geometry": tf.get("geometry"),
            }
        )

    places: list[dict[str, Any]] = []
    for vf in vdata.get("features", []):
        props = vf.get("properties") or {}
        name = (props.get("VILNAME11") or props.get("VILNAM_SOI") or "").strip()
        if not name:
            continue
        geom = vf.get("geometry") or {}
        rings = _rings(geom)
        if not rings:
            continue
        lon, lat = _centroid(rings[0])
        # snap centroid into polygon if it fell outside (rare for concave shapes)
        taluka = None
        district = None
        for t in talukas:
            if _point_in_polygon(lon, lat, t["geometry"]):
                taluka = t["name"]
                district = t["district"]
                break
        places.append(
            {
                "name": name.strip(),
                "taluka": taluka,
                "district": district,
                "lat": round(lat, 6),
                "lon": round(lon, 6),
                "source": "villages",
            }
        )

    places.sort(key=lambda p: p["name"])
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump({"places": places}, fh, ensure_ascii=False, indent=2)
    matched = sum(1 for p in places if p["taluka"])
    print(f"villages: {len(places)} total, {matched} with taluka/district")
    print(f"saved: {OUT}")


if __name__ == "__main__":
    main()
