"""Mechanism-Guided Imputation (MGI).

  - the Y-model is a linear regression of Y on the case's predictors (CaseSpec.y_formula),
    fitted on all observed rows;
  - the missingness model g(X) is a logistic regression of R_Y on observed covariates;
  - the elicited self-masking coefficient alpha1 of each subgroup gives the hiding
    probability p = sigmoid(g(X) + alpha1 * Y) and the weights w = 1 / (1 - p).

Imputed value = prediction + an observed residual drawn within the subgroup, corrected
according to mnar_mode: reweighting (weighted draw, spread rescaled by the adaptive
k = max(1, sd_weighted / sd_pool)) or level shift (empirical mean shift). Subgroups
with alpha1 = 0 get regular resampling. Values are clipped to the range of Y and
rounded where Y is an integer score. Single imputation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from . import config as C

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _kadapt(res, w, k_max=4.0):
    """Adaptive variance-rescaling factor k = sd_target / sd_pool for a subgroup.

    sd_pool  = plain sd of the observed residuals (the truncated pool);
    sd_target= weighted sd (weights w = 1/(1-p) restore the high tail the
               self-masking stripped out) -> the spread the mechanism implies.
    k >= 1 exactly when the pool is truncated; k = 1 when w is uniform (MAR).
    Clipped to [1, k_max] so a few huge weights can't blow up the residual.
    """
    res = np.asarray(res, float)
    w = np.asarray(w, float)
    if len(res) < 2:
        return 1.0
    sd_pool = res.std()
    if sd_pool <= 0:
        return 1.0
    wmean = np.average(res, weights=w)
    sd_target = np.sqrt(np.average((res - wmean) ** 2, weights=w))
    return float(np.clip(sd_target / sd_pool, 1.0, k_max))


def _name_seed(name) -> int:
    """Deterministic 32-bit seed from a subgroup name, stable across processes
    (Python's built-in hash() is randomised per-process, so we use blake2b)."""
    import hashlib
    h = hashlib.blake2b(str(name).encode("utf-8"), digest_size=4)
    return int.from_bytes(h.digest(), "big")


class CaseSpec:
    """What changes between case studies (PHQ-9 vs income), so the SAME MGI code
    runs on both. Defaults reproduce the PHQ-9 case exactly (backward compatible).

      gx_terms   : observed parents of R_Y for g(X) (without the optional CIT arc);
      y_formula  : the Y-model (parents of Y), an statsmodels formula on `total_score`;
      required   : columns that must be non-NaN for a row to be modelled/imputed
                   (rows missing any are 'declared out', left un-imputed);
      y_lo, y_hi : clip range for the imputed Y, then rounded.
    """
    def __init__(self, *, gx_terms, y_formula, required, y_lo, y_hi,
                 round_y=True, race_col=None, gender_col=None, female_val=2):
        self.gx_terms = gx_terms
        self.y_formula = y_formula
        self.required = required
        self.y_lo, self.y_hi = y_lo, y_hi
        self.round_y = round_y
        # which raw columns hold race / gender for this case (default = NHANES);
        # female_val is the gender code that means "female".
        self.race_col = race_col or C.COL_RACE
        self.gender_col = gender_col or C.COL_GENDER
        self.female_val = female_val


# PHQ-9 case (default): predictors include income (pir); score in [0, 27].
PHQ9_SPEC = CaseSpec(
    gx_terms=["race", "female", "pir", "assist", "intrp"],
    y_formula="total_score ~ race + female + pir",
    required=["pir"], y_lo=0, y_hi=27,
)
# Income case: income IS the target, so its predictors are demographic only
# (race x gender, education, marital status); ratio in [0, 5].
INCOME_SPEC = CaseSpec(
    gx_terms=["race", "female", "noncit", "educ"],
    y_formula="total_score ~ race + female + educ + married",
    required=["educ"], y_lo=0, y_hi=5, round_y=False,   # income ratio is continuous
)
# ACS case (large-scale): target = log1p(person income), strong Y-model (R^2~0.33 on
# the PINCP>0 subset; was ~0.47 on the full bimodal frame, before scoping out income=0).
# Race = RAC1P, gender = SEX (2 = female). log-income is continuous and ~unbounded.
ACS_SPEC = CaseSpec(
    gx_terms=["race", "female", "educ", "married", "employed"],
    y_formula="total_score ~ race + female + educ + married + employed + age",
    required=["educ"], y_lo=0.0, y_hi=20.0, round_y=False,
    race_col=C.COL_ACS_RACE, gender_col=C.COL_ACS_SEX, female_val=2,
)


# CPS case (fourth, BHHZ-anchored): target = log(wage & salary income), workers
# 18-65. The self-masking edge Y->R_Y is the measured U-shaped earnings-nonresponse
# curve (BHHZ Figure 9), applied by the oracle as a banded P(missing) -- it is not a
# scalar alpha1. The Y-model uses the demographic parents of the wage (race, sex,
# education, age, marital). g(X) here has no fitted non-response side (no allocation
# flag), so it carries the Y-model covariates; the MNAR correction magnitude used by
# heckman/kadapt comes from the per-band alpha1 the decisions record.
CPS_SPEC = CaseSpec(
    gx_terms=["race", "female", "educ", "age"],
    y_formula="total_score ~ race + female + educ + age + married",
    required=["educ"], y_lo=0.0, y_hi=20.0, round_y=False,
    race_col=C.COL_ACS_RACE, gender_col=C.COL_GENDER, female_val=2,
)


# ESS case (fifth): target = welfare-attitude score (0-10), groups = countries.
# The Y-model parents are demographic (age, sex, education); race_col carries the
# integer country code (unused by the formula -> harmless), gender via `female`.
ESS_SPEC = CaseSpec(
    gx_terms=["female", "age", "educ"],
    y_formula="total_score ~ female + age + educ",
    required=["educ"], y_lo=0.0, y_hi=10.0, round_y=False,
    race_col=C.COL_ACS_RACE, gender_col=C.COL_GENDER, female_val=2,
)


# ACS multi-target case: target = signed-log of an ACS income component, single global
# alpha1 (race is not the heterogeneity axis for income). The Y-model uses the SAME
# covariates the recommender's mu(X) proxy uses (age, education, employment) so the
# oracle evaluation and the recommendation are on one footing.
ACS_MULTI_SPEC = CaseSpec(
    gx_terms=["AGEP", "SCHL", "ESR"],
    y_formula="total_score ~ AGEP + SCHL + ESR",
    required=["AGEP"], y_lo=-1.0, y_hi=20.0, round_y=False,
    race_col="RAC1P", gender_col="SEX", female_val=2,
)


def heckman_shift_empirical(gX, mu, alpha1, res):
    """Level shift: the expected residual of the MISSING rows under self-masking,
    estimated from the empirical residual distribution (no normality assumption).

    We estimate the shift directly from the EMPIRICAL residual distribution.
    Under P(R_Y=1 | Y) = sigmoid(g(X) + alpha1*Y), the MISSING rows over-represent
    residuals in proportion to their removal probability. For each missing row i (with
    its own mu_i, gX_i) the expected residual among the removed is the weighted mean of
    the observed residuals, weight_j proportional to sigmoid(gX_i + alpha1*(mu_i+res_j)):

        delta_i = sum_j w_ij * res_j / sum_j w_ij,   w_ij = sigmoid(gX_i + alpha1*(mu_i+res_j)).

    This is auto-calibrating to the true residual shape (no normality assumption), so
    the oracle's W-minimum returns to factor 1 (correct alpha1). alpha1 = 0 -> uniform
    weights -> delta = mean(res) ~ 0 (no shift), as required.
    """
    res = np.asarray(res, float)
    mu = np.asarray(mu, float)
    gX = np.asarray(gX, float)
    if alpha1 == 0 or len(res) == 0:
        return np.zeros_like(mu)
    # The exact delta is O(n_miss x n_pool). On large frames (ACS ~182k) cap the
    # residual grid: a few thousand residuals estimate the weighted mean to well
    # within Monte-Carlo noise. Deterministic subsample keeps reproducibility.
    _CAP = 4000
    if len(res) > _CAP:
        res = res[np.linspace(0, len(res) - 1, _CAP).astype(int)]
    # z_ij = gX_i + alpha1 * (mu_i + res_j)  -> weights via sigmoid; vectorised over i
    # (rows = missing i, cols = observed residuals j). mu_i+res_j is the candidate Y.
    z = gX[:, None] + alpha1 * (mu[:, None] + res[None, :])
    w = _sigmoid(z)
    wsum = w.sum(axis=1)
    delta = (w * res[None, :]).sum(axis=1) / np.where(wsum > 0, wsum, 1.0)
    return delta


def fit_gx(df: pd.DataFrame, kept_arcs: dict | None = None,
           spec: CaseSpec = PHQ9_SPEC):
    """g(X): logistic regression of R_Y on the observed parents of R_Y.

    kept_arcs lets the expert's Q4 choices drop a borderline arc (e.g. CIT).
    Returns the fitted model and the design columns it used.
    """
    kept_arcs = kept_arcs or {}
    d = df.dropna(subset=spec.required).copy()
    d["race"] = d[spec.race_col].astype("Int64").astype(str)
    d["female"] = (d[spec.gender_col] == spec.female_val).astype(int)
    terms = list(spec.gx_terms)
    if kept_arcs.get("CIT", False):          # only if the expert kept CIT -> R_Y
        terms.append("cit")
    formula = "R_Y ~ " + " + ".join(terms)
    model = smf.logit(formula, data=d).fit(disp=0)
    return model, d.index


def add_weights(df: pd.DataFrame, gx_model, decisions: dict,
                spec: CaseSpec = PHQ9_SPEC) -> pd.DataFrame:
    """Attach the importance weight w_i to every OBSERVED row.

    w_i = 1/(1 - sigmoid(g(X_i) + alpha1(subgroup_i) * Y_i)). For MAR subgroups
    alpha1 = 0 so w_i = 1/(1 - sigmoid(g(X_i))) -> ordinary IPW (here only used to
    keep the machinery uniform; the MAR Y-model is effectively unweighted within
    its own fit because g(X) is roughly constant inside a subgroup).
    """
    d = df.copy()
    d["race"] = d[spec.race_col].astype("Int64").astype(str)
    d["female"] = (d[spec.gender_col] == spec.female_val).astype(int)
    # g(X) on the logit scale for every row the model can score
    gX = gx_model.predict(d, which="linear")
    a1 = d["subgroup"].map(
        {sg: info.get("alpha1", 0.0) for sg, info in decisions["subgroups"].items()}
    ).fillna(0.0)
    d["gX"] = gX
    d["alpha1"] = a1.values
    # weights defined for observed rows (need Y); NaN for missing rows
    p = _sigmoid(d["gX"] + d["alpha1"] * d["total_score"])
    d["w"] = np.where(d["R_Y"] == 0, 1.0 / (1.0 - p), np.nan)
    return d


def impute(df: pd.DataFrame, decisions: dict, *, seed: int = 0,
           mnar_mode: str = "weighted_kadapt", spec: CaseSpec = PHQ9_SPEC) -> pd.DataFrame:
    """Run MGI single imputation. Returns the frame with an added column
    `y_imputed` (observed score where present, imputed where it was missing) and
    `is_imputed` (bool).

    `spec` selects the case study (PHQ9_SPEC default, INCOME_SPEC for income):
    it sets the g(X)/Y-model formulas, the required columns, and the clip range.

    mnar_mode chooses the correction for the subgroups with alpha1 != 0 (subgroups with
    alpha1 = 0 get regular resampling: predicted mean + a uniformly drawn observed residual):
      - "weighted_kadapt" (default), reweighting: predicted mean + an observed residual
                          drawn WEIGHTED by w = 1/(1-p), rescaled by an ADAPTIVE factor
                          k = sd_target / sd_pool per subgroup, so the reconstructed spread
                          is re-inflated to the spread the self-masking implies. sd_target
                          is the WEIGHTED residual sd, sd_pool the plain sd; k >= 1 exactly
                          when the pool is truncated.
      - "heckman_emp", level shift: shift the predicted MEAN by the empirical shift
                          delta (heckman_shift_empirical) and add an UNWEIGHTED observed
                          residual; delta's sign follows alpha1.
    """
    if mnar_mode not in ("weighted_kadapt", "heckman_emp"):
        raise ValueError(f"mnar_mode must be 'weighted_kadapt' or 'heckman_emp', not {mnar_mode!r}")
    kept = decisions.get("arcs", {}).get("kept", {})

    gx_model, _ = fit_gx(df, kept_arcs=kept, spec=spec)
    d = add_weights(df, gx_model, decisions, spec=spec)

    # --- base Y-model (parents of Y), UNWEIGHTED, on all observed cases ----------
    # The graph structure is estimated on everyone, so it is stable and the MNAR
    # groups do NOT distort it. This is exactly the MICE baseline.
    req = d[spec.required].notna().all(axis=1)
    obs = d[(d["R_Y"] == 0) & req & d["total_score"].notna()].copy()
    obs["educ"] = obs.get("educ")        # ensure column exists for the formula eval
    ymodel = smf.ols(spec.y_formula, data=obs).fit()
    obs["resid"] = obs["total_score"] - ymodel.fittedvalues

    a1_by_sg = {sg: info.get("alpha1", 0.0)
                for sg, info in decisions["subgroups"].items()}

    d["y_imputed"] = d["total_score"]
    d["is_imputed"] = False
    miss = d[(d["R_Y"] == 1) & d[spec.required].notna().all(axis=1)].copy()

    # impute group by group so the MNAR correction stays confined to its subgroup.
    # Each subgroup draws from its OWN rng, seeded from `seed` + a stable hash of the
    # subgroup name. This makes a subgroup's imputation independent of the loop order
    # and of how other (MNAR) subgroups consumed the generator -> reproducible, and
    # the three methods coincide exactly on the MAR subgroups (a1 = 0).
    for sg, gmiss in miss.groupby("subgroup", dropna=False):
        a1 = a1_by_sg.get(sg, 0.0)
        sg_seed = (seed * 1_000_003 + _name_seed(sg)) % (2**32)
        rng = np.random.default_rng(sg_seed)
        pool = obs[obs["subgroup"] == sg]
        if len(pool) == 0:                    # fallback: borrow the global pool
            pool = obs
        res = pool["resid"].to_numpy()
        mu = ymodel.predict(gmiss).to_numpy()

        if a1 != 0 and mnar_mode == "heckman_emp":
            # MNAR via Heckman: shift the mean by delta, add an UNWEIGHTED residual.
            # delta's sign follows alpha1 (a1 < 0 -> the LOW-Y side is the one
            # not responding, and the shift is downward), so BOTH self-masking
            # directions are corrected -- the elicitation allows k < 1 / a1 < 0.
            gX = gx_model.predict(gmiss, which="linear").to_numpy()
            delta = heckman_shift_empirical(gX, mu, a1, res)   # distribution-free shift
            mu = mu + delta
            eps = rng.choice(res, size=len(gmiss), replace=True)
        elif a1 != 0 and mnar_mode == "weighted_kadapt":
            # MNAR via weighted resampling + ADAPTIVE residual amplification (k).
            #     y_hat = mu(X) + k * eps,  k = max(1, sigma_full / sigma_pool)
            # eps is drawn from the observed pool WITH importance weights; sigma_pool
            # is the spread of the residuals surviving the truncated pool and
            # sigma_full the spread they would have on the untruncated population
            # (estimated by the WEIGHTED residual sd, weights w = 1/(1-p) restoring
            # the stripped cases). k >= 1 grows with the truncation and reduces to 1
            # (identity) where the pool is not truncated (ACS / MAR alpha1=0).
            w = pool["w"].to_numpy()
            eps = rng.choice(res, size=len(gmiss), p=w / w.sum(), replace=True)
            eps = _kadapt(res, w) * eps
        else:                                 # MAR: uniform residual (= MICE)
            eps = rng.choice(res, size=len(gmiss), replace=True)

        yhat = mu + eps
        yhat = np.round(yhat) if spec.round_y else yhat
        d.loc[gmiss.index, "y_imputed"] = np.clip(yhat, spec.y_lo, spec.y_hi)
        d.loc[gmiss.index, "is_imputed"] = True

    return d


