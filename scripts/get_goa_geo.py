"""Download real Goa boundary GeoJSON files (no synthesized outlines).

Downloads from datta07/INDIAN-SHAPEFILES (public boundary data, ~1 MB total):
  GOA_STATE.geojson      -> data/goa_state.geojson      (1 polygon, ~4000+ pts)
  GOA_DISTRICTS.geojson  -> data/goa_districts.geojson  (property: dtname)
  GOA_SUBDISTRICTS.geojson -> data/goa_talukas.geojson  (properties: sdtname, dtname)

Fallback: udit-001/india-maps-data (district level, 2 features).
If everything fails, raises a clear error. Never invents an outline.
Taluka names are normalised: "Satari" -> "Sattari".
"""

from __future__ import annotations

import json
import os
import sys
import time

import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tapal.config import DATA_DIR

PRIMARY = "https://raw.githubusercontent.com/datta07/INDIAN-SHAPEFILES/master/STATES/GOA/"
FALLBACK = "https://raw.githubusercontent.com/udit-001/india-maps-data/main/geojson/states/goa.geojson"

FILES = {
    "goa_state.geojson": "GOA_STATE.geojson",
    "goa_districts.geojson": "GOA_DISTRICTS.geojson",
    "goa_talukas.geojson": "GOA_SUBDISTRICTS.geojson",
}

HEADERS = {"User-Agent": "Tapal/0.1 (portfolio project)"}


def _normalise_talukas(path: str) -> None:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    changed = 0
    for feat in data.get("features", []):
        props = feat.get("properties", {})
        name = props.get("sdtname")
        if name == "Satari":
            props["sdtname"] = "Sattari"
            changed += 1
    if changed:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
        print(f"Normalised {changed} taluka name(s) in {path} (Satari -> Sattari)")


def _count_points(coords) -> int:
    n = 0
    if isinstance(coords, list) and coords and isinstance(coords[0], (int, float)):
        return len(coords)
    for part in coords:
        n += _count_points(part)
    return n


def _fetch_one(url: str, out_path: str, label: str) -> None:
    resp = requests.get(url, headers=HEADERS, timeout=60)
    print(f"URL: {url}")
    print(f"  status: {resp.status_code}, bytes: {len(resp.content)}")
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, dict) or data.get("type") != "FeatureCollection":
        raise ValueError(f"{label}: not a GeoJSON FeatureCollection")
    feats = data.get("features", [])
    points = sum(_count_points(f.get("geometry", {}).get("coordinates", [])) for f in feats)
    print(f"  features: {len(feats)}, total points: {points}")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
    print(f"  saved: {out_path}")


def download_boundaries() -> None:
    """Download all three Goa boundary files; fallback if primary fails."""
    os.makedirs(DATA_DIR, exist_ok=True)

    primary_ok = True
    last_error: str | None = None
    for local_name, remote_name in FILES.items():
        url = PRIMARY + remote_name
        out_path = os.path.join(DATA_DIR, local_name)
        try:
            _fetch_one(url, out_path, local_name)
        except Exception as exc:  # noqa: BLE001
            primary_ok = False
            last_error = str(exc)
            print(f"  FAILED {url}: {exc}", file=sys.stderr)
            time.sleep(1)

    if not primary_ok:
        # Fallback: district-level state boundary only.
        print("Primary download failed; trying fallback", file=sys.stderr)
        try:
            _fetch_one(FALLBACK, os.path.join(DATA_DIR, "goa_state.geojson"), "goa_state.geojson (fallback)")
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "Could not download real Goa boundary data. Tried datta07/INDIAN-SHAPEFILES "
                f"({PRIMARY}*) and fallback {FALLBACK}. Last error: {last_error or exc}"
            ) from exc

    # Normalise taluka names if the taluka file exists.
    taluka_path = os.path.join(DATA_DIR, "goa_talukas.geojson")
    if os.path.exists(taluka_path):
        _normalise_talukas(taluka_path)


if __name__ == "__main__":
    download_boundaries()
