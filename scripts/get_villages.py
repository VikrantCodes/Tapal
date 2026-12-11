"""Download the official Goa villages GeoJSON.

Source: datta07/INDIAN-SHAPEFILES, STATES/GOA/GOA_VILLAGES.geojson (public boundary data).
Writes data/goa_villages.geojson and prints property names + feature count.
"""

from __future__ import annotations

import json
import os
import sys

import requests

from tapal.config import DATA_DIR

URL = "https://raw.githubusercontent.com/datta07/INDIAN-SHAPEFILES/master/STATES/GOA/GOA_VILLAGES.geojson"
HEADERS = {"User-Agent": "Tapal/0.1 (portfolio project)"}


def download_villages() -> str:
    os.makedirs(DATA_DIR, exist_ok=True)
    out = os.path.join(DATA_DIR, "goa_villages.geojson")
    resp = requests.get(URL, headers=HEADERS, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, dict) or data.get("type") != "FeatureCollection":
        raise ValueError("not a GeoJSON FeatureCollection")
    feats = data.get("features", [])
    props = sorted({k for f in feats for k in (f.get("properties") or {}).keys()})
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
    print(f"URL: {URL}")
    print(f"status: {resp.status_code}, bytes: {len(resp.content)}")
    print(f"features: {len(feats)}")
    print(f"property names: {props}")
    print(f"saved: {out}")
    return out


if __name__ == "__main__":
    download_villages()
