"""PHQ-9 case (NHANES 2017-18): the analysis frame.

load_corrected_frame builds it from the raw DEMO_J / DPQ_J files: codes 7/9 -> NaN,
only the deterministic proxy-interview cases removed, and the observed causes of the
missingness (citizenship, proxy interview, interpreter) added as covariates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

# Demographic columns the corrected frame needs beyond the basic ones.
_EXTRA_DEMO = ["RIDSTATR", "MIAPROXY", "SIAPROXY", "SIAINTRP", "DMDCITZN", "INDFMPIR"]


def load_corrected_frame() -> pd.DataFrame:
    """Adults 18+, R_Y defined, MEC-proxy removed; with observed causes.

    Returns one row per person with: R_Y (1=PHQ-9 section not completed),
    total_score (sum of 9 items, NaN unless all present), race, gender,
    subgroup, and the binary observed causes cit / assist / intrp plus pir.
    """
    import pyreadstat
    dpq, _ = pyreadstat.read_xport(str(C.DPQ_FILE))
    demo, _ = pyreadstat.read_xport(str(C.DEMO_FILE))

    items = C.PHQ9_ITEMS
    d = dpq[[C.COL_SEQN] + items].copy()
    d[items] = d[items].replace(C.PHQ9_MISSING_CODES, np.nan)
    allmiss = d[items].isna().all(axis=1)
    allobs = d[items].notna().all(axis=1)
    d["R_Y"] = np.where(allmiss, 1.0, np.where(allobs, 0.0, np.nan))
    d["total_score"] = d[items].sum(axis=1, min_count=len(items))

    keep = [C.COL_SEQN, C.COL_GENDER, C.COL_AGE, C.COL_RACE] + _EXTRA_DEMO
    m = demo[keep].merge(d[[C.COL_SEQN, "R_Y", "total_score"]], on=C.COL_SEQN)

    m = m[m[C.COL_AGE] >= 18]
    m = m.dropna(subset=["R_Y"])
    # remove ONLY the deterministic MEC-proxy cases (PHQ-9 not administered by design)
    m = m[m["MIAPROXY"] != 1].copy()

    m["race"] = m[C.COL_RACE].map(C.RACE_MAP)
    m["gender"] = m[C.COL_GENDER].map(C.GENDER_MAP)
    m["subgroup"] = m["race"].astype(str) + " (" + m["gender"].astype(str) + ")"
    # observed causes of R_Y
    m["cit"] = (m["DMDCITZN"] == 2).astype(int)        # non-citizen
    m["assist"] = (m["SIAPROXY"] == 1).astype(int)     # household proxy -> impairment
    m["intrp"] = (m["SIAINTRP"] == 1).astype(int)      # household interpreter -> language barrier
    m["pir"] = m["INDFMPIR"]
    m["age"] = m[C.COL_AGE]
    return m.reset_index(drop=True)


# ---------------------------------------------------------------------------
# alpha_1 from the expert's plain-number answer.
#
# Selection model for a referred subgroup:
#     P(R_Y = 1 | Y) = sigmoid( a0 + a1 * Y )
# The expert states a RELATIVE LIKELIHOOD k of non-completion for a clinically
# depressed patient (Y = cut, default 10) versus a non-depressed one (Y = 0),
# expressed as an ODDS ratio between those two anchor points. With the logit
# link that ratio is exactly:
#     odds(cut) / odds(0) = exp(a1 * cut)        =>     a1 = ln(k) / cut
# a0 is then calibrated so the model reproduces the subgroup's observed missing
# rate (the marginal constraint), using the observed Y distribution as p(Y).
# ---------------------------------------------------------------------------

