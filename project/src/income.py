"""Second case study: imputing family INCOME (NHANES INDFMPIR).

This mirrors `hitl.py` (the PHQ-9 case) so the SAME imputation/evaluation code
(`imputation.py`, `evaluation.py`) runs unchanged on income. The contract is the
shared frame interface:

    R_Y          1 = income missing (true non-response), 0 = observed
    total_score  the target Y -> here the income-to-poverty ratio (0..5)
    subgroup     Race x Gender label (the routing unit)
    pir          a PARENT of Y used by the Y-model; here NOT income (income is Y)
                 but a stand-in continuous predictor is not available, so the
                 income Y-model uses race+female only (see note below)
    race/gender  via C.COL_RACE / C.COL_GENDER (used by the models)

Differences from the PHQ-9 case, by design:
  - Y is the income ratio itself, so income canNOT be a predictor of Y. The
    observed parents of Y were screened from the data:
    education, marital status, citizenship, age, race and gender all predict
    income (R^2 ~= 0.27, far stronger than the PHQ-9 Y-model's ~0.06).
  - R_income is true non-response (refused / not ascertained), NOT skip-logic:
    INDFMPIR is asked of every adult, unlike the alcohol-quantity items.
  - Observed causes of R_income (screened from the data): the
    four minority race groups, non-citizenship, education and marital status.
  - Several variables (education, married, citizenship, race) cause BOTH Y and
    R_income -> they are confounders, conditioned on in the Y-model; what remains
    unexplained is the candidate self-masking (alpha1, elicited from the expert).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

# Demographic columns we read beyond the basics, for the income frame.
_EXTRA = ["DMDCITZN", "DMDEDUC2", "DMDMARTL", "INDFMPIR", "INDHHIN2"]


def load_income_frame() -> pd.DataFrame:
    """Adults 18+ with the income target, R_income, subgroup, and observed causes.

    Returns one row per adult with the shared interface used by imputation.py /
    evaluation.py:
      R_Y          1 = INDFMPIR missing (income non-response), 0 = observed
      total_score  the income-to-poverty ratio (0..5), NaN where missing  [= Y]
      race, gender, subgroup
      educ         education level (1..5), NaN if refused/don't know
      married      1 if currently married, 0 otherwise
      noncit       1 = non-citizen
      age
    """
    import pyreadstat
    demo, _ = pyreadstat.read_xport(str(C.DEMO_FILE))

    keep = [C.COL_SEQN, C.COL_GENDER, C.COL_AGE, C.COL_RACE] + _EXTRA
    m = demo[keep].copy()
    m = m[m[C.COL_AGE] >= C.ADULT_MIN_AGE].copy()

    # target Y = income-to-poverty ratio; R_Y = 1 where it is missing
    inc = m[C.COL_INCOME]
    m["total_score"] = inc                      # the Y to impute (kept name for reuse)
    m["R_Y"] = m["total_score"].isna().astype(float)

    m["race"] = m[C.COL_RACE].map(C.RACE_MAP)
    m["gender"] = m[C.COL_GENDER].map(C.GENDER_MAP)
    m["subgroup"] = m["race"].astype(str) + " (" + m["gender"].astype(str) + ")"

    # observed causes / predictors
    educ = m[C.COL_EDUC].replace(C.EDUC_MISSING_CODES, np.nan)
    m["educ"] = educ
    mar = m[C.COL_MARITAL].replace(C.MARITAL_MISSING_CODES, np.nan)
    m["married"] = (mar == 1).astype(float)     # 1 = married, else 0
    m["noncit"] = (m[C.COL_CITIZEN] == 2).astype(int)
    m["age"] = m[C.COL_AGE]
    return m.reset_index(drop=True)


