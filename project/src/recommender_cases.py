"""ACS income loader shared by the ACS sub-cases (age, education, employment, worker class)
and by real_rates.py.

Income recipients (PINCP > 0) of the ACS 2022 California person file; R_Y = 1 where the
Census allocated the income (FPINCP = 1, a real item non-response); target log1p(PINCP).
Needs data/acs_pums/acs_ca_2022_multi.csv.gz (tools/download_public_data.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

_ACS_FILE = C.DATA_DIR / "acs_pums" / "acs_ca_2022_multi.csv.gz"
_ACS_COVS = ["AGEP", "SCHL", "ESR"]


def load_acs_income() -> pd.DataFrame:
    df = pd.read_csv(_ACS_FILE, low_memory=False)
    x = pd.to_numeric(df["PINCP"], errors="coerce")
    d = df[x > 0].copy()                       # recipients only (flag = real non-response)
    d["R_Y"] = (pd.to_numeric(d["FPINCP"], errors="coerce").fillna(0) == 1).astype(float)
    val = pd.to_numeric(d["PINCP"], errors="coerce")
    d["total_score"] = np.sign(val) * np.log1p(np.abs(val))
    d["y_true"] = d["total_score"]
    d["subgroup"] = "all"                      # the sub-cases set their own subgroup column
    for c in _ACS_COVS:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d[d[_ACS_COVS].notna().all(axis=1)]
