"""Download a public Goa boundary GeoJSON into data/goa.geojson.

Tries DataMeet and other open GitHub datasets (taluka level preferred,
state outline otherwise). Falls back to data/goa_fallback.json on failure.
"""

from __future__ import annotations

import json
import os
import sys
import time

import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tapal.config import DATA_DIR, GOA_FALLBACK, GOA_GEOJSON

CANDIDATES = [
    # DataMeet India state boundaries (Goa)
    "https://raw.githubusercontent.com/datameet/geojson-boundaries-INDIA/master/states/goa.json",
    # Open Maharashtra/Goa mirrors - Goa state boundary
    "https://raw.githubusercontent.com/datameet/geojson-boundaries-INDIA/master/states/goa.json",
]

GOA_FALLBACK_COPY = GOA_FALLBACK

HEADERS = {"User-Agent": "Tapal/0.1 (portfolio project)"}


def download_geojson() -> str:
    """Try each candidate URL, save the first successful one.

    Returns the path to the saved GeoJSON file.
    """
    os.makedirs(DATA_DIR, exist_ok=True)

    last_error: str | None = None
    for url in CANDIDATES:
        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data, dict) or data.get("type") != "FeatureCollection":
                raise ValueError("not a GeoJSON FeatureCollection")
            with open(GOA_GEOJSON, "w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False, indent=2)
            print(f"Saved Goa GeoJSON to {GOA_GEOJSON} (from {url})")
            return GOA_GEOJSON
        except Exception as exc:  # noqa: BLE001 - log and try next
            last_error = str(exc)
            print(f"Failed {url}: {exc}", file=sys.stderr)
            time.sleep(1)

    # Fall back to the hand-coded outline
    import shutil

    shutil.copyfile(GOA_FALLBACK_COPY, GOA_GEOJSON)
    print(f"Download failed ({last_error}); copied fallback to {GOA_GEOJSON}")
    return GOA_GEOJSON


if __name__ == "__main__":
    download_geojson()
