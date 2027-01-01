"""Third case study (large-scale): imputing personal INCOME from Census ACS PUMS.

This mirrors `hitl.py` / `income.py` so the SAME imputation/evaluation code runs on
ACS, but it is the LARGE dataset (California 2022, ~317k adults) used to make the
comparison with deep-learning imputers (GAIN, not-MIWAE) fair.

Key facts (verified in exploration):
  - Y = PINCP, person total income, continuous and NOT top-coded (0..1.5M),
    unlike NHANES INDFMPIR (capped at 5). The high tail of the rich is visible.
  - R_acs = 1 when FPINCP = 1 (income was ALLOCATED by the Census) = the true
    non-response. The ~33% rate is FLAT across employment / age / income, so it is
    genuine MNAR (people decline to state income), NOT skip-logic.
  - Income is heavily right-skewed -> the modelled target is log1p(income), so the
    linear Y-model and the Gaussian-residual assumptions are reasonable.

Evaluation choice (decided with the user): the ORACLE (remove-and-reimpute) is run on
the genuine RESPONDERS (FPINCP=0, real reported income = ground truth), NOT on the
Census-allocated values (which are themselves a MAR-ish estimate, not truth). The
Census hot-deck allocation is instead kept as a real BASELINE competitor.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

# ACS RAC1P (detailed race) collapsed to readable groups for the subgroup label.
_ACS_RACE = {1: "White", 2: "Black", 3: "AIAN", 4: "AIAN", 5: "AIAN",
             6: "Asian", 7: "NHPI", 8: "Other", 9: "Multi"}
_ACS_SEX = {1: "Male", 2: "Female"}


def load_acs_frame(path=None, positive_income_only: bool = True) -> pd.DataFrame:
    """Adults 18+ with the income target, R_Y, subgroup, and observed covariates.

    Shared interface used by imputation.py / evaluation.py:
      R_Y          1 = income allocated by Census (non-response), 0 = reported
      total_score  log1p(PINCP) -- the modelled target [= Y]
      income_raw   the raw PINCP (for reporting in dollars)
      race, sex, subgroup
      educ         years-of-schooling recode (SCHL, ordinal)
      married      1 if currently married
      employed     1 if employed (ESR in {1,2})
      age

    `positive_income_only` (default True): keep only people with PINCP > 0, i.e. with
    an income TO model. Rationale: the raw distribution of personal income is BIMODAL
    -- a 14.2% spike at exactly $0 (adults with no personal income: many retirees,
    students, non-earners) plus the bell of earners (log-income ~10.5, sd 1.30). This
    is two distinct populations stacked together. MGI imputes mu + empirical-residual
    with a LINEAR mu, i.e. a single conditional mode; a one-mode model cannot
    reproduce two modes, so on the full data it correctly recovers mean and sd but
    blurs the shape (it averages the zero-spike and the earner-bell into the middle).
    The question here is imputing the income LEVEL of earners under self-masking, not
    predicting who has zero income (a separate participation question, better handled
    by a two-part / hurdle model). Restricting to PINCP > 0 makes the target unimodal
    -- the regime MGI is designed for -- and keeps 87% of adults (276k; 182k
    responders for the oracle), with every Race x Sex subgroup still well populated
    (min n = 274). Set False to recover the full bimodal frame.
    """
    path = path or C.ACS_FILE
    d = pd.read_csv(path, low_memory=False)
    d = d[d[C.COL_ACS_AGE] >= C.ADULT_MIN_AGE].copy()

    inc = d[C.COL_ACS_INCOME].astype(float)
    if positive_income_only:
        d = d[inc > 0].copy()
        inc = d[C.COL_ACS_INCOME].astype(float)
    d["income_raw"] = inc
    # log1p on a floor of 0 (a few negative incomes -> clipped to 0 for the log)
    d["total_score"] = np.log1p(inc.clip(lower=0))
    d["R_Y"] = (d[C.COL_ACS_ALLOC] == 1).astype(float)

    d["race"] = d["RAC1P"].map(_ACS_RACE).fillna("Other")     # raw detailed race
    d["sex"] = d[C.COL_ACS_SEX].map(_ACS_SEX)
    d["subgroup"] = d["race"].astype(str) + " (" + d["sex"].astype(str) + ")"
    # a compact, sample-robust race code (the 7 mapped groups -> 1..7) for the
    # models, so subsampling never drops a rare RAC1P level that patsy expects.
    _codes = {lbl: i for i, lbl in enumerate(sorted(d["race"].unique()), start=1)}
    d["race_code"] = d["race"].map(_codes).astype(int)

    d["educ"] = d[C.COL_ACS_EDUC].astype(float)        # ordinal schooling
    d["married"] = (d[C.COL_ACS_MARITAL] == 1).astype(float)
    d["employed"] = d[C.COL_ACS_EMPLOY].isin([1, 2]).astype(int)
    d["age"] = d[C.COL_ACS_AGE]
    # gender column under the name the shared models expect (2 = female)
    d[C.COL_GENDER] = d[C.COL_ACS_SEX]
    return d.reset_index(drop=True)


