"""Fourth case study: imputing WAGE & SALARY income (INCWAGE) from IPUMS-CPS, with
a U-SHAPED MNAR mechanism ANCHORED to survey-to-administrative linkage.

This mirrors `acs.py` / `income.py` so the SAME imputation/evaluation code runs
unchanged. What makes this case special:
  1. the self-masking is MEASURED, not elicited -- Bollinger, Hirsch, Hokayem &
     Ziliak (2019, JPE 127(5), "Trouble in the Tails") link the CPS ASEC to SSA
     Detailed Earnings Records (DER, 2005-2010) and measure P(nonresponse | true
     earnings). It is NOT computable from the public file (needs the admin column)
     -> non-circular, the MNAR non-identifiability the method rests on;
  2. the mechanism is NON-MONOTONE (U-shaped): nonresponse is high in BOTH tails
     (low "strugglers" ~40% and high "stars" ~31%) and flat in the middle (~18%).
     A single scalar alpha1 (monotone) cannot express this; the oracle uses a banded
     P(missing) curve (see evaluation.mask_mnar "p_bands"). The U is exactly the
     regime MGI is built for: it truncates BOTH tails, leaving the observed pool too
     narrow on both sides, so a residual-resampling imputer that preserves spread
     (MGI) beats a posterior that shrinks it (MICE).

Subgroups here are the THREE U bands (low / middle / high earnings), because that is
where the measured heterogeneity of the self-masking lives (unlike race, for which no
measured per-group earnings-nonresponse gradient exists). Race/sex are kept as
covariates in the Y-model, not as the subgroup axis.

CAVEAT (stated): IPUMS has NO INCWAGE allocation flag for 2011 (QINCWAGE ends 1987),
so R_Y is set to 0 for all workers with INCWAGE>0. A small allocated fraction may
remain; it DILUTES the injected signal -> if anything we UNDER-state MGI's advantage.

Key facts (verified on the 2011 ASEC extract):
  - 204,983 persons -> 90,290 workers 18-65 with INCWAGE > 0.
  - INCWAGE right-skewed with LONG tails ($600..$1.7M), modelled as log(INCWAGE),
    sd ~1.13 (WIDE) -- the regime where MGI's spread-preservation matters.

The oracle (evaluation.py) removes INCWAGE values under the U-shaped mechanism and
re-imputes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

# IPUMS RACE -> readable groups (kept as a Y-model covariate, not the subgroup axis).
_CPS_RACE = {100: "White", 200: "Black", 651: "Asian"}


def _to_num(s):
    return pd.to_numeric(s, errors="coerce")


def load_cps_frame(path=None, working_age_only: bool = True) -> pd.DataFrame:
    """Wage & salary workers with the target, R_Y, subgroup (U band) and covariates.

    Shared interface used by imputation.py / evaluation.py:
      R_Y          0 for all workers (no INCWAGE allocation flag exists for 2011 --
                   see the module caveat). The oracle re-injects MNAR synthetically.
      total_score  log(INCWAGE) -- the modelled target [= Y]
      income_raw   raw INCWAGE dollars (for reporting)
      subgroup     the U band the row's earnings fall in: "low" (<10th pct),
                   "middle" (10-95th), "high" (>=95th). This is the axis where the
                   measured self-masking is heterogeneous.
      race, female, educ, married, age   covariates for the Y-model
      race_code    compact 1..k race code (patsy-safe, sample-robust)

    `working_age_only` (default True): keep 18 <= AGE <= 65 (the BHHZ sample).
    """
    path = path or C.CPS_FILE
    cols = [C.COL_CPS_AGE, C.COL_CPS_SEX, C.COL_CPS_RACE, C.COL_CPS_HISPAN,
            C.COL_CPS_EDUC, C.COL_CPS_MARST, C.COL_CPS_INCWAGE]
    d = pd.read_csv(path, usecols=lambda c: c in cols, low_memory=False)

    age = _to_num(d[C.COL_CPS_AGE])
    if working_age_only:
        lo, hi = C.CPS_WORK_AGE
        d = d[(age >= lo) & (age <= hi)].copy()

    inc = _to_num(d[C.COL_CPS_INCWAGE])
    # keep wage & salary EARNERS with a real amount (drop NIU/sentinels and 0)
    d = d[(inc > 0) & (inc < C.CPS_INCWAGE_NIU)].copy()
    inc = _to_num(d[C.COL_CPS_INCWAGE])
    d["income_raw"] = inc.astype(float)
    d["total_score"] = np.log(inc.clip(lower=1))            # modelled target Y

    # No allocation flag for INCWAGE in 2011 -> all earners treated as complete cases
    # (caveat: a small allocated fraction may remain, diluting the injected signal).
    d["R_Y"] = 0.0

    # subgroup = U band, by quantiles of the whole frame's log-earnings.
    lo_edge, hi_edge = d["total_score"].quantile([C.CPS_UBAND[0][1],
                                                  C.CPS_UBAND[2][0]]).to_numpy()
    band = np.where(d["total_score"] < lo_edge, "low",
                    np.where(d["total_score"] >= hi_edge, "high", "middle"))
    d["subgroup"] = band

    # covariates for the Y-model
    race = _to_num(d[C.COL_CPS_RACE]).map(_CPS_RACE).fillna("Other")
    hisp = _to_num(d[C.COL_CPS_HISPAN]).fillna(0) > 0
    d["race"] = np.where(hisp, "Hispanic", race)
    _codes = {lbl: i for i, lbl in enumerate(sorted(d["race"].unique()), start=1)}
    d["race_code"] = d["race"].map(_codes).astype(int)
    d["female"] = (_to_num(d[C.COL_CPS_SEX]) == 2).astype(float)
    d["educ"] = _to_num(d[C.COL_CPS_EDUC]).astype(float)
    mar = _to_num(d[C.COL_CPS_MARST])
    d["married"] = mar.isin([1, 2]).astype(float)
    d["age"] = _to_num(d[C.COL_CPS_AGE]).astype(float)
    d[C.COL_GENDER] = _to_num(d[C.COL_CPS_SEX])
    return d.reset_index(drop=True)
