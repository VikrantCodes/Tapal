"""Generate data/bench_gold.csv from the article database plus a curated label map.

The labels in ``CURATED_LABELS`` were assigned by reading each title and
snippet directly.  They are NOT produced by ``classify_rules`` and NOT by any
model, so they are genuine ground truth for the benchmark.

Run:
    python scripts/build_bench_gold.py [--db .cache/tapal.db] [--out data/bench_gold.csv]

Articles that are not listed here are simply not part of the benchmark.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

# id -> (category, place, taluka)
#
# category: one of tapal.config.CATEGORIES.
# place:    the locality named in the title/snippet, or "" when the story
#           names no single locality.
# taluka:   the taluka the place belongs to, used to score a near miss as
#           correct (e.g. Seraulim and Colva are both Salcete).
#
# Every entry was labelled by reading the article text, not by a model and
# not by the keyword rules.
CURATED_LABELS: dict[int, tuple[str, str, str]] = {
    1: ("crime", "Colva", "Salcete"),
    2: ("politics", "", ""),
    3: ("crime", "Panaji", "Tiswadi"),
    4: ("environment", "", ""),
    5: ("crime", "", ""),
    6: ("accident", "", ""),
    7: ("culture_sports", "Penha-de-Franca", "Tiswadi"),
    8: ("culture_sports", "", ""),
    9: ("civic", "Margao", "Salcete"),
    10: ("environment", "", ""),
    11: ("politics", "", ""),
    13: ("economy", "", ""),
    14: ("crime", "", ""),
    15: ("politics", "Panaji", "Tiswadi"),
    16: ("politics", "Mapusa", "Bardez"),
    17: ("environment", "Panaji", "Tiswadi"),
    18: ("politics", "Panaji", "Tiswadi"),
    19: ("crime", "Pernem", "Pernem"),
    20: ("civic", "Panaji", "Tiswadi"),
    21: ("politics", "", ""),
    22: ("politics", "", ""),
    23: ("crime", "Seraulim", "Salcete"),
    24: ("politics", "", ""),
    25: ("crime", "Molem", "Ponda"),
    26: ("politics", "", ""),
    27: ("crime", "Varca", "Salcete"),
    28: ("crime", "Chicalim", "Tiswadi"),
    29: ("accident", "Assagao", "Bardez"),
    31: ("civic", "Bicholim", "Bicholim"),
    32: ("govt_scheme", "", ""),
    33: ("govt_scheme", "", ""),
    34: ("govt_scheme", "", ""),
    35: ("govt_scheme", "", ""),
    36: ("govt_scheme", "Sancoale", "Cansaulim"),
    37: ("govt_scheme", "", ""),
    38: ("govt_scheme", "", ""),
    39: ("govt_scheme", "", ""),
    40: ("politics", "Molem", "Ponda"),
    41: ("crime", "Mapusa", "Bardez"),
    42: ("politics", "", ""),
    43: ("politics", "", ""),
    44: ("politics", "", ""),
    45: ("environment", "Margao", "Salcete"),
    46: ("politics", "", ""),
    47: ("accident", "Candolim", "Bardez"),
    48: ("politics", "", ""),
    49: ("politics", "", ""),
    50: ("crime", "Molem", "Ponda"),
    51: ("politics", "", ""),
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=os.environ.get("DB_PATH", ".cache/tapal.db"))
    parser.add_argument("--out", default="data/bench_gold.csv")
    args = parser.parse_args()

    from tapal.store import connect

    conn = connect(args.db)
    try:
        rows = conn.execute(
            "SELECT id, title, snippet FROM articles WHERE id IN "
            f"({','.join(str(i) for i in sorted(CURATED_LABELS))})"
        ).fetchall()
    finally:
        conn.close()

    found = {r[0]: r for r in rows}
    missing = sorted(set(CURATED_LABELS) - set(found))
    if missing:
        print(f"WARNING: {len(missing)} curated ids are not in {args.db}: {missing}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["id", "title", "snippet", "gold_category", "gold_place",
             "gold_taluka", "gold_source"]
        )
        written = 0
        for rid in sorted(CURATED_LABELS):
            if rid not in found:
                continue
            _id, title, snippet = found[rid]
            category, place, taluka = CURATED_LABELS[rid]
            writer.writerow(
                [rid, title or "", snippet or "", category, place, taluka, "curated"]
            )
            written += 1
    print(f"wrote {written} curated rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
