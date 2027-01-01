#!/bin/bash
# Download the two third-party baselines whose upstream repos carry no license file, so
# this repo does not redistribute them. Files are fetched unmodified at the exact commits
# the paper's runs used and dropped next to our wrappers:
#   not-MIWAE  (Ipsen, Mattei & Frellsen, ICLR 2021)  github.com/nbip/notMIWAE
#   OT imputer (Muzellec, Josse, Boyer & Cuturi, ICML 2020)  github.com/BorisMuzellec/MissingDataOT
# Run once from anywhere:  bash project/baselines/fetch_vendored.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"

fetch() {  # fetch <owner/repo> <commit> <dest dir> <file...>
  local repo="$1" sha="$2" dir="$3"; shift 3
  for f in "$@"; do
    curl -fsSL "https://raw.githubusercontent.com/$repo/$sha/$f" -o "$HERE/$dir/$f"
    echo "fetched $dir/$f"
  done
}

fetch nbip/notMIWAE ed90ac39892426eeb8143d5e25393a880754c08b notmiwae notMIWAE.py trainer.py utils.py
fetch BorisMuzellec/MissingDataOT 6417eacfde1c1052a63568350dfec2d0373ac056 ot_imputer imputers.py utils.py
