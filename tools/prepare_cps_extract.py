"""Turn a raw IPUMS-CPS download into the file the CPS loader expects.

    data/cps/cps_asec_2011_wage.csv.gz   <- ASEC 2011, needs INCWAGE   (cps.load_cps_frame)

Usage (from the repo root):
    python tools/prepare_cps_extract.py ~/Downloads/cps_00001.csv.gz
    python tools/prepare_cps_extract.py ~/Downloads/cps_00001.dat.gz --ddi ~/Downloads/cps_00001.xml

Rows of other years are ignored. Request the extract in CSV format; a fixed-width .dat file also works but needs `pip install ipumspy` and the
DDI .xml codebook IPUMS ships alongside it.

After writing, the script runs the loader and compares the frame size with the expected
one (204,983 persons -> 90,290 workers).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "project"))
from src import config as C, cps  # noqa: E402

OUT_DIR = C.DATA_DIR / "cps"
BASE = ["YEAR", "AGE", "SEX", "RACE", "HISPAN", "MARST", "EDUC"]
TARGETS = {
    2011: dict(file="cps_asec_2011_wage.csv.gz", needs=["INCWAGE"], persons=204_983),
}


def read_extract(path: Path, ddi: Path | None) -> pd.DataFrame:
    if ddi is not None:
        try:
            from ipumspy import readers
        except ImportError:
            sys.exit("A .dat extract needs ipumspy (pip install ipumspy), "
                     "or re-download the extract in CSV format.")
        return readers.read_microdata(readers.read_ipums_ddi(ddi), path)
    return pd.read_csv(path, low_memory=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("extract", type=Path, help="IPUMS download (.csv, .csv.gz or .dat.gz)")
    ap.add_argument("--ddi", type=Path, help="DDI .xml codebook (only for .dat extracts)")
    args = ap.parse_args()

    d = read_extract(args.extract, args.ddi)
    d.columns = [c.upper() for c in d.columns]
    missing = [c for c in BASE if c not in d.columns]
    if missing:
        sys.exit(f"Extract is missing required variables: {missing}")
    # A mixed extract (basic monthly + ASEC) carries ASECFLAG; keep the ASEC rows only.
    if "ASECFLAG" in d.columns:
        d = d[d["ASECFLAG"] == 1]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    found = sorted(d["YEAR"].unique())
    print(f"read {len(d):,} ASEC person rows; years in extract: {found}")

    for year, spec in TARGETS.items():
        part = d[d["YEAR"] == year]
        if part.empty:
            print(f"[{year}] not in this extract -- skipped")
            continue
        lacking = [c for c in spec["needs"] if c not in part.columns]
        if lacking:
            print(f"[{year}] missing {lacking} -- add it to the extract; skipped")
            continue
        out = OUT_DIR / spec["file"]
        part.to_csv(out, index=False, compression="gzip")
        print(f"[{year}] wrote {len(part):,} rows -> {out.relative_to(REPO)}")
        if len(part) != spec["persons"]:
            print(f"  WARNING: expected {spec['persons']:,} persons, got {len(part):,}")

    # Check the loader reproduces the expected frame.
    checks = [(C.CPS_FILE, lambda: cps.load_cps_frame(), 90_290, "2011 workers 18-65, INCWAGE>0")]
    for path, load, expected, label in checks:
        if not path.exists():
            continue
        n = len(load())
        status = "OK" if n == expected else f"MISMATCH (expected {expected:,})"
        print(f"loader check, {label}: {n:,} -> {status}")


if __name__ == "__main__":
    main()
