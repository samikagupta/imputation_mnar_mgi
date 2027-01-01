"""ESS case: household income decile, with self-masking that differs by country.

  data       European Social Survey, Round 4 (2008), data/ess/ESS4.csv (see data/README.md)
  target Y   household income decile (hinctnta, 1-10)
  R_Y        1 = the decile is refused, "don't know" or not answered (77 / 88 / 99)
  subgroup   country: the 22 countries where 10-70% skip the question
  covariates age, female, education years

Per-country alpha1: estimate_alpha1_by_country (anchored to how much more often a country
skips than the lowest-skipping one).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

# ESS Round-4 target: HOUSEHOLD INCOME DECILE (hinctnta), 1-10. Chosen because it is
# the ESS variable with (a) strong REAL item non-response (22.1% on the 22 usable
# countries; the 27.5% of the raw file counts BG/CY/SK, where it was never asked)
# and (b) non-response that varies ENORMOUSLY by country -- 11% to 58% (~5x).
# Income non-response is the textbook MNAR mechanism (rich/poor decline to state), and
# its STRENGTH differs by country -- exactly the heterogeneous-per-group alpha1 regime
# the case is built to test, on GENUINE missing values (not under-reporting).
ESS_TARGET = "hinctnta"
# ESS missing sentinels: 77 = Refusal, 88 = Don't know, 99 = No answer.
ESS_ITEM_MISSING = {77, 88, 99}
# usable countries: keep those with a missing rate in this band (drop 0%/100% degenerate
# and near-total-missing countries where the per-country model is unstable).
ESS_MISS_BAND = (0.10, 0.70)


def _read_any(path):
    p = str(path)
    if p.endswith(".sav"):
        import pyreadstat
        df, _ = pyreadstat.read_sav(p)
        return df
    return pd.read_csv(p, low_memory=False)


def load_ess_frame(path=None, min_country_n: int = 200) -> pd.DataFrame:
    """ESS respondents with the income-decile target, R_Y, subgroup (country), covariates.

    Shared interface used by imputation.py / evaluation.py:
      R_Y          1 = the income decile is missing (refused / don't know / no answer)
      total_score  the income decile (1-10) on the answered rows [= Y], NaN if missing
      subgroup     country (the group axis, heterogeneous alpha1)
      race_code    integer country code (patsy-safe, for the models)
      female, educ, age   covariates for the Y-model
    `min_country_n`: drop countries with fewer than this many complete cases (keeps the
    per-country alpha1 estimates stable).
    """
    path = path or C.ESS_FILE
    d = _read_any(path).copy()
    # the target: household income decile (1-10), ESS sentinels -> NaN = real missing
    y = pd.to_numeric(d[ESS_TARGET], errors="coerce")
    y = y.mask(y.isin(list(ESS_ITEM_MISSING)))
    d["total_score"] = y                                  # income decile 1-10
    d["R_Y"] = y.isna().astype(float)                     # 1 = item missing (DK/Refuse)

    d["subgroup"] = d["cntry"].astype(str)
    _codes = {c: i for i, c in enumerate(sorted(d["subgroup"].unique()), start=1)}
    d["race_code"] = d["subgroup"].map(_codes).astype(int)

    d["female"] = (pd.to_numeric(d["gndr"], errors="coerce") == 2).astype(float)
    d[C.COL_GENDER] = np.where(d["female"] == 1, 2, 1)    # gender slot the models expect
    age = pd.to_numeric(d["agea"], errors="coerce")
    d["age"] = age.mask(age > 120)                        # ESS 999 = missing age
    edu = pd.to_numeric(d["eduyrs"], errors="coerce")
    d["educ"] = edu.mask(edu > 40)                        # ESS 77/88/99 -> drop
    d = d[(d["age"] >= 15) & d["educ"].notna()].copy()

    # keep countries whose item-missing rate is in the usable band AND populated enough.
    rate = d.groupby("subgroup")["R_Y"].mean()
    n_obs = d.loc[d["R_Y"] == 0].groupby("subgroup").size()
    lo, hi = ESS_MISS_BAND
    keep = [c for c in rate.index
            if lo <= rate[c] <= hi and n_obs.get(c, 0) >= min_country_n]
    d = d[d["subgroup"].isin(keep)].copy()
    return d.reset_index(drop=True)


def estimate_alpha1_by_country(df: pd.DataFrame) -> dict:
    """Per-country self-masking coefficient alpha1 of the ESS case.

    P(missing | Y) cannot be estimated from the data (Y is unobserved exactly where it is
    missing), so alpha1 is anchored to an observable proxy: the country's skip rate above
    the lowest country's, relative to the spread of its income deciles,
        alpha1_c = 8 x (rate_c - min rate) / sd_c,
    with a positive sign (higher incomes skip more). The lowest-skipping country gets 0.
    """
    obs = df[df["R_Y"] == 0]
    rates = df.groupby("subgroup")["R_Y"].mean()
    lo = float(rates.min())
    out = {}
    for c in rates.index:
        sd_c = float(obs.loc[obs["subgroup"] == c, "total_score"].std() or 2.0)
        # anchor: the country's item-missing rate above the lowest, normalised by the
        # income-decile spread -> a HETEROGENEOUS per-country alpha1 (11%..58% missing
        # gives a wide range). Sign positive (Korinek: the rich decline more), on the
        # decile scale. The lowest-missing country gets alpha1~0 (near-MAR).
        excess = float(rates[c] - lo)
        a1 = (excess / max(sd_c, 0.5)) * 8.0
        out[c] = round(float(a1), 4)
    return out


