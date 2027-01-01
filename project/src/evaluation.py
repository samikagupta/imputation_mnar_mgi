"""Evaluation of Mechanism-Guided Imputation (MGI) by synthetic masking.

We cannot measure imputation error on the truly-missing PHQ-9 scores (the true Y
is never observed). So we run an oracle / sanity-check benchmark on the COMPLETE
CASES, where Y is known:

  1. take the complete cases (Y observed);
  2. REMOVE some Y under the causal MNAR mechanism the expert elicited:
        P(remove | Y) = sigmoid(a0(group) + a1(group) * Y),
     so within each group more depressed patients are removed more often (MAR
     groups use a1 = 0); a0 is calibrated so each group loses ~`mask_rate` of its
     cases;
  3. IMPUTE the removed values with the METHODS list and compare to the truth:
        (1) MICE-sklearn   : IterativeImputer, unaware of the mechanism;
        (2) NARFCS         : MAR draw + elicited sensitivity-parameter shift (the
                             MNAR-aware baseline; knows a1 like MGI, uses it as a flat
                             mean shift on a parametric draw);
        (3) MGI-no-weights : a1 = 0, regular resampling of observed residuals (no MNAR fix);
        (4) MGI-kadapt     : reweighting + adaptive residual amplification k (DEFAULT);
        (5) MGI-heckman-emp: level shift, the empirical Heckman-type mean shift.
  4. score each method against the truth on the masked rows;
  5. repeat over many seeds -> mean +/- sd.

Metrics (see _dist_errs): the PRIMARY one is sd_err -- how well the spread of the
subgroup distribution (the part self-masking truncates) is recovered. RMSE is a
per-row metric that rewards regression-to-the-mean and penalises reproducing the
true variability, so it is reported but is NOT the criterion the paper turns on.
mean_err / prev_err are the clinical targets; wasserstein / cov_err the
whole-distribution and calibration checks.

Reading the table:
  (3) vs (1) = the gain from distribution-preserving imputation;
  (4)-(5) vs (3) = the gain from the MNAR correction (the core claim).

NOTE on the "oracle": removal and the MGI correction use the SAME a1, so MGI is expected
to win when a1 != 0. That is the intended sanity check -- "if the expert's belief is
correct, MGI recovers the truth".
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

from . import config as C
from . import imputation as mgi


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


try:
    from scipy.stats import wasserstein_distance as _wasserstein
except ImportError:  # pragma: no cover - scipy is a hard dep elsewhere, keep robust
    def _wasserstein(u, v):
        """W1 distance = area between the two empirical CDFs (numpy fallback)."""
        u = np.sort(np.asarray(u, float)); v = np.sort(np.asarray(v, float))
        grid = np.concatenate([u, v]); grid.sort()
        cu = np.searchsorted(u, grid, side="right") / len(u)
        cv = np.searchsorted(v, grid, side="right") / len(v)
        return float(np.sum(np.abs(cu[:-1] - cv[:-1]) * np.diff(grid)))


def _calibrate_a0(a1, y, target_rate, lo=-25.0, hi=25.0, iters=60):
    """a0 such that mean sigmoid(a0 + a1*y) == target_rate (bisection)."""
    y = np.asarray(y, float)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if _sigmoid(mid + a1 * y).mean() < target_rate:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _p_uband(y, bands, group_y=None):
    """P(missing | Y) for a U-shaped, banded mechanism (the wage case). `bands` is a
    list of (lo_q, hi_q, prob): rows whose Y falls in the [lo_q, hi_q) quantile band
    (quantiles taken over `group_y`, default y) get masking probability `prob`. The
    last band is inclusive at the top. Unlisted regions get the first band that
    contains them; overlaps resolve to the last matching band. This represents the
    measured non-monotone (U) nonresponse curve directly, which the scalar alpha1
    (monotone) cannot: the low tail AND the high tail self-mask, the middle does not.
    """
    yv = np.asarray(y, float)
    ref = np.asarray(group_y if group_y is not None else y, float)
    edges = {q: np.quantile(ref, q) for b in bands for q in (b[0], b[1])}
    p = np.zeros_like(yv)
    for lo_q, hi_q, prob in bands:
        lo, hi = edges[lo_q], edges[hi_q]
        m = (yv >= lo) & (yv <= hi if hi_q >= 1.0 else yv < hi)
        p[m] = prob
    return p


def mask_mnar(complete: pd.DataFrame, decisions: dict, mask_rate: float,
              rng: np.random.Generator) -> pd.DataFrame:
    """Return a copy of `complete` with R_Y/total_score set to missing for the
    rows removed under the per-group MNAR mechanism. Keeps `y_true`.

    Three mechanisms, chosen per subgroup by which key its decisions carry:
      - "p_bands": a U-shaped banded curve (wage case) -- list of (lo_q, hi_q, prob)
        giving P(missing) by quantile band of Y. Non-monotone; the scalar alpha1
        cannot express it. Quantiles are taken over the WHOLE frame so bands are
        comparable across subgroups.
      - "target_rate": the per-group mask rate (e.g. the real non-response rate),
        with the alpha1-sigmoid shape.
      - otherwise: a0 calibrated so the group loses `mask_rate` of its rows, with the
        alpha1-sigmoid shape. Absent both extra keys the behaviour is byte-identical
        to the original -- the consistency checker guards this.
    """
    d = complete.copy()
    d["y_true"] = d["total_score"]
    subs = decisions["subgroups"]
    a1_by_sg = {sg: info.get("alpha1", 0.0) for sg, info in subs.items()}
    rate_by_sg = {sg: info.get("target_rate", mask_rate) for sg, info in subs.items()}
    bands_by_sg = {sg: info.get("p_bands") for sg, info in subs.items()}
    all_y = d["y_true"].to_numpy()                    # frame-wide quantiles for bands
    removed = np.zeros(len(d), dtype=bool)
    for sg, g in d.groupby("subgroup", dropna=False):
        y = g["y_true"].to_numpy()
        bands = bands_by_sg.get(sg)
        if bands:                                     # U-shaped banded mechanism
            p = _p_uband(y, bands, group_y=all_y)
        else:                                         # alpha1-sigmoid mechanism
            a1 = a1_by_sg.get(sg, 0.0)
            rate = rate_by_sg.get(sg, mask_rate)
            a0 = _calibrate_a0(a1, y, target_rate=rate)
            p = _sigmoid(a0 + a1 * y)
        drop = rng.random(len(g)) < p
        removed[d.index.get_indexer(g.index[drop])] = True
    d["R_Y"] = np.where(removed, 1.0, 0.0)
    d.loc[removed, "total_score"] = np.nan
    return d


def _rmse(pred, true):
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    ok = ~np.isnan(pred) & ~np.isnan(true)
    return float(np.sqrt(np.mean((pred[ok] - true[ok]) ** 2)))


# Covariates the sklearn baseline gets per case (besides race/female + the y hole).
# PHQ-9: income + the household assist/interpreter flags. Income: the demographic
# predictors of income (education, marital, citizenship) -- income is the target.
_SKLEARN_COVARS = {
    "phq9": ["pir", "assist", "intrp"],
    "income": ["educ", "married", "noncit"],
    "acs": ["educ", "married", "employed", "age"],
    "cps": ["educ", "age", "married"],                # CPS Social Security predictors
    "ess": ["female", "age", "educ"],                 # ESS attitude predictors
    "acs_multi": ["AGEP", "SCHL", "ESR"],             # ACS multi-target Y-model (recommender covs)
}
# raw race / gender columns per case (default = NHANES)
_RACE_GENDER = {
    "phq9": (C.COL_RACE, C.COL_GENDER),
    "income": (C.COL_RACE, C.COL_GENDER),
    "acs": (C.COL_ACS_RACE, C.COL_ACS_SEX),
    "cps": (C.COL_ACS_RACE, C.COL_GENDER),            # race_code + RIAGENDR slot
    "ess": (C.COL_ACS_RACE, C.COL_GENDER),            # country_code + gndr slot
    "acs_multi": ("RAC1P", "SEX"),                    # ACS PUMS raw race/sex
}


def _design_matrix(masked: pd.DataFrame, case: str):
    """The covariate + holed-Y matrix shared by sklearn and GAIN, with the missing
    Y entries set to NaN. Returns (X dataframe, miss mask)."""
    d = masked.copy()
    race_col, gender_col = _RACE_GENDER[case]
    cols = {"race": d[race_col].astype(float),
            "female": (d[gender_col] == 2).astype(float)}
    for cov in _SKLEARN_COVARS[case]:
        cols[cov] = d[cov].astype(float)
    y = d["total_score"].astype(float).copy()
    miss = (d["R_Y"] == 1).to_numpy()
    y[miss] = np.nan
    cols["y"] = y
    return pd.DataFrame(cols), miss


def _impute_gain(masked: pd.DataFrame, *, case: str = "acs",
                 y_lo=0.0, y_hi=20.0, round_y=False, iterations=3000,
                 seed=0) -> pd.Series:
    """GAIN deep imputer (assumes MCAR; the DL competitor). Only sensible on the
    large ACS data where a GAN has enough rows. Returns y_imputed on masked rows."""
    from . import gain
    X, miss = _design_matrix(masked, case)
    M = (~X.isna()).astype(float).to_numpy()
    Xhat = gain.gain_impute(np.nan_to_num(X.to_numpy()), M,
                            iterations=iterations, seed=seed)
    y = np.clip(Xhat[:, -1], y_lo, y_hi)
    if round_y:
        y = np.round(y)
    out = pd.Series(np.nan, index=masked.index)
    out[miss] = y[miss]
    return out


_BASELINES_DIR = Path(__file__).resolve().parents[1] / "baselines"


def _impute_ot(masked: pd.DataFrame, *, case: str = "phq9",
               y_lo=0.0, y_hi=27.0, round_y=True, niter=3000,
               seed=0) -> pd.Series:
    """Optimal-transport imputer (OTimputer, Algorithm 1, Muzellec et al. 2020):
    matches batch distributions via Sinkhorn divergence, blind to the
    missingness mechanism. Included because its training objective is a
    Wasserstein-family divergence, the same family as the primary
    metric, W1. In practice it
    underperforms MICE here: it's an unsupervised batch-matching objective
    competing against MICE's direct supervised regression on a design matrix
    with a weak covariate signal, so it has less to work with (see wrapper.py
    for the z-scoring / pick_epsilon fixes needed just to make it competitive
    with GAIN, let alone MICE)."""
    import sys
    sys.path.insert(0, str(_BASELINES_DIR / "ot_imputer"))
    from wrapper import ot_impute
    X, miss = _design_matrix(masked, case)
    Xhat = ot_impute(X.to_numpy(), niter=niter, seed=seed)
    y = np.clip(Xhat[:, -1], y_lo, y_hi)
    if round_y:
        y = np.round(y)
    out = pd.Series(np.nan, index=masked.index)
    out[miss] = y[miss]
    return out


def _impute_notmiwae(masked: pd.DataFrame, *, case: str = "phq9",
                     y_lo=0.0, y_hi=27.0, round_y=True, max_iter=5000,
                     seed=0) -> pd.Series:
    """not-MIWAE (Ipsen, Mattei, Frellsen, ICLR 2021), missing_process=
    'selfmasking': a deep generative MNAR baseline that models p(mask | z) as
    a function of the reconstructed value itself -- the deep-learning
    analogue of MGI's alpha1 self-masking correction.

    Run in an ISOLATED SUBPROCESS, not imported in-process. Importing this
    project's sklearn/pandas-based modules and then not-MIWAE's TF1-compat
    stack in the SAME process deadlocks -- reproduced consistently, independent
    of data or scale (see run_subprocess.py's docstring for the diagnosis: an
    Accelerate-BLAS/TensorFlow thread-pool conflict). subprocess.run sidesteps
    it entirely by giving not-MIWAE a fresh process that never imports sklearn.
    """
    import subprocess
    import sys
    import tempfile as _tempfile

    X, miss = _design_matrix(masked, case)
    with _tempfile.TemporaryDirectory() as tmp:
        in_path = Path(tmp) / "in.npy"
        out_path = Path(tmp) / "out.npy"
        np.save(in_path, X.to_numpy())
        result = subprocess.run(
            [sys.executable, "run_subprocess.py", str(in_path), str(out_path),
             "--max_iter", str(max_iter), "--seed", str(seed)],
            cwd=str(_BASELINES_DIR / "notmiwae"),
            capture_output=True, text=True, timeout=600,
        )
        if result.returncode != 0:
            raise RuntimeError(f"notMIWAE subprocess failed:\n{result.stderr[-2000:]}")
        Xhat = np.load(out_path)

    y = np.clip(Xhat[:, -1], y_lo, y_hi)
    if round_y:
        y = np.round(y)
    out = pd.Series(np.nan, index=masked.index)
    out[miss] = y[miss]
    return out


def _impute_narfcs(masked: pd.DataFrame, decisions: dict, *, case: str = "phq9",
                   y_lo: int = 0, y_hi: int = 27, round_y: bool = True,
                   seed: int = 0) -> pd.Series:
    """NARFCS baseline (Not-At-Random Fully Conditional Specification): a MAR draw
    plus a per-subgroup SENSITIVITY-PARAMETER shift on the imputed rows.

    NOT the published NARFCS procedure -- this is a delta-adjusted MICE in its
    spirit. NARFCS (Tompsett, Leacy, Moreno-Betancur, Heron & Carpenter 2018, Stat
    Med 37(15):2338-2353) is an ITERATIVE FCS in which the delta term enters every
    univariate imputation model at every cycle, with delta a linear predictor that
    may depend on covariates, elicited (or calibrated) on the conditional scale and
    swept over a grid. Here: one MAR draw (the sklearn draw) plus a constant delta
    added to the imputed values, delta derived from our alpha1 rather than elicited.
    Report it as "delta-adjusted MICE (NARFCS-style)". In the
    selection-model view delta corresponds to alpha1 * Var(residual), so we anchor delta to the SAME
    elicited alpha1 that MGI uses -- a like-for-like comparison in which NARFCS
    "knows" the mechanism exactly as well as MGI, and only the WAY it uses it
    differs: NARFCS bolts a fixed mean shift onto a parametric draw (so it neither
    re-inflates the truncated spread nor adapts when the mechanism is mild), whereas
    MGI reshapes the imputation structurally and, via the recommender, decides
    WHETHER to shift at all.
    """
    y_mar = _impute_sklearn(masked, case=case, y_lo=y_lo, y_hi=y_hi, round_y=round_y)
    df = masked.copy()
    race_col, gender_col = _RACE_GENDER[case]
    cols = {"race": df[race_col].astype(float),
            "female": (df[gender_col] == 2).astype(float)}
    for cov in _SKLEARN_COVARS[case]:
        cols[cov] = df[cov].astype(float)
    X = pd.DataFrame(cols).to_numpy()
    y = df["total_score"].astype(float).to_numpy()
    miss = (df["R_Y"] == 1).to_numpy()
    obs = ~miss & ~np.isnan(y) & ~np.isnan(X).any(axis=1)
    Ao = np.column_stack([np.ones(int(obs.sum())), X[obs]])
    beta, *_ = np.linalg.lstsq(Ao, y[obs], rcond=None)
    resid_var = float(np.var(y[obs] - Ao @ beta)) or 1.0
    a1_by_sg = {sg: i.get("alpha1", 0.0) for sg, i in decisions["subgroups"].items()}
    sg = (df["subgroup"].astype(str).to_numpy() if "subgroup" in df
          else np.array(["all"] * len(df)))
    out = y_mar.copy()
    for i in np.flatnonzero(miss):
        a1 = a1_by_sg.get(sg[i], 0.0)
        if a1 and not np.isnan(out.iloc[i]):
            v = out.iloc[i] + a1 * resid_var          # NARFCS SP as a selection-model shift
            out.iloc[i] = np.clip(np.round(v) if round_y else v, y_lo, y_hi)
    return out


def _impute_sklearn(masked: pd.DataFrame, *, case: str = "phq9",
                    y_lo: int = 0, y_hi: int = 27, round_y: bool = True) -> pd.Series:
    """MICE-style baseline (sklearn IterativeImputer) on the observed covariates,
    blind to the missingness mechanism. Returns y_imputed on the masked rows."""
    d = masked.copy()
    race_col, gender_col = _RACE_GENDER[case]
    cols = {"race": d[race_col].astype(float),
            "female": (d[gender_col] == 2).astype(float)}
    for cov in _SKLEARN_COVARS[case]:
        cols[cov] = d[cov].astype(float)
    cols["y"] = d["total_score"].astype(float)   # the column with the holes
    X = pd.DataFrame(cols)
    imp = IterativeImputer(max_iter=1, random_state=0, sample_posterior=True)
    filled = imp.fit_transform(X)
    y = filled[:, -1]
    y = np.clip(np.round(y) if round_y else y, y_lo, y_hi)
    out = pd.Series(np.nan, index=d.index)
    miss = d["R_Y"] == 1
    out[miss] = y[miss.to_numpy()]
    return out


def _impute_missforest(masked: pd.DataFrame, *, case: str = "phq9",
                       y_lo: int = 0, y_hi: int = 27, round_y: bool = True,
                       n_estimators: int = 200, seed: int = 0) -> pd.Series:
    """MissForest baseline: same blind-to-the-mechanism MAR assumption as
    MICE_sklearn, but the per-column regressor is a random forest instead of
    BayesianRidge, so it captures nonlinearities/interactions in the covariates
    that MICE cannot. Only "y" has holes here (same simplification _impute_sklearn
    relies on), so this reduces to one regression fit rather than
    sklearn's general round-robin IterativeImputer loop.

    Point predictions from a random forest have no analytic posterior std (unlike
    BayesianRidge's sample_posterior=True in _impute_sklearn), so a naive forest
    imputation is DETERMINISTIC -- zero draw noise, which would understate spread
    even more than MICE and make this an unfair strawman on the distributional
    metrics the paper turns on. We substitute an empirical residual bootstrap:
    fit with bootstrap=True, oob_score=True so sklearn gives an out-of-bag
    prediction per observed row (a prediction from trees that did NOT see that
    row), take the residual pool y_obs - oob_pred, and add a resampled residual to
    each missing row's point prediction. This is the standard way multiple
    imputation is done with random forests (cf. missRanger;
    quantile-regression-forest-style residual draws) and keeps the comparison to
    MGI's own donor/residual-based corrections apples-to-apples.
    """
    from sklearn.ensemble import RandomForestRegressor
    df = masked.copy()
    race_col, gender_col = _RACE_GENDER[case]
    cols = {"race": df[race_col].astype(float),
            "female": (df[gender_col] == 2).astype(float)}
    for cov in _SKLEARN_COVARS[case]:
        cols[cov] = df[cov].astype(float)
    X = pd.DataFrame(cols).to_numpy()
    y = df["total_score"].astype(float).to_numpy()
    miss = (df["R_Y"] == 1).to_numpy()

    obs = ~miss & ~np.isnan(y) & ~np.isnan(X).any(axis=1)
    Xo, yo = X[obs], y[obs]

    rf = RandomForestRegressor(n_estimators=n_estimators, bootstrap=True,
                               oob_score=True, random_state=seed, n_jobs=-1)
    rf.fit(Xo, yo)
    resid = yo - rf.oob_prediction_               # out-of-bag residual pool

    out = pd.Series(np.nan, index=df.index)
    rows = np.flatnonzero(miss & ~np.isnan(X).any(axis=1))
    if len(rows) == 0:
        return out
    yhat = rf.predict(X[rows])
    rng = np.random.default_rng(seed)
    val = yhat + rng.choice(resid, size=len(yhat), replace=True)
    val = np.clip(np.round(val) if round_y else val, y_lo, y_hi)
    out.iloc[rows] = val
    return out


def _decisions_no_weights(decisions: dict) -> dict:
    """Copy of the decisions with every alpha1 set to 0 (MGI without the MNAR fix)."""
    d = {k: v for k, v in decisions.items()}
    d["subgroups"] = {sg: {**info, "alpha1": 0.0, "mechanism": "MAR"}
                      for sg, info in decisions["subgroups"].items()}
    return d


PREVALENCE_CUT = getattr(C, "PHQ9_CLINICAL_CUT", 10)
METHODS = ["MICE_sklearn", "NARFCS", "MGI_no_weights", "MGI_kadapt", "MGI_heckman_emp"]
def _impute_all(masked: pd.DataFrame, decisions: dict, seed: int,
                spec: mgi.CaseSpec = mgi.PHQ9_SPEC, case: str = "phq9") -> dict:
    """One y_imputed series per METHODS entry, for one masked frame (shared by
    every view). METHODS is the single source of truth: the returned dict has
    exactly those keys, so the accumulators in the eval functions can never
    diverge from it (a method added here but not in METHODS is simply not run).
    """
    noy = masked.drop(columns=["y_true"])
    common = dict(case=case, y_lo=spec.y_lo, y_hi=spec.y_hi, round_y=spec.round_y)
    makers = {
        # blind MAR baseline: parametric draw (sklearn)
        "MICE_sklearn": lambda: _impute_sklearn(masked, **common),
        # MNAR-aware baseline: MAR draw + elicited sensitivity-parameter shift
        "NARFCS": lambda: _impute_narfcs(masked, decisions, seed=seed, **common),
        "MGI_no_weights": lambda: mgi.impute(noy, _decisions_no_weights(decisions),
                                             seed=seed, spec=spec)["y_imputed"],
        # + adaptive residual-amplification k
        "MGI_kadapt": lambda: mgi.impute(noy, decisions, seed=seed,
                                         mnar_mode="weighted_kadapt",
                                         spec=spec)["y_imputed"],
        # distribution-free Heckman shift (robust to skewed targets; the Gaussian
        # heckman over-corrects there). See heckman_shift_empirical in imputation.py.
        "MGI_heckman_emp": lambda: mgi.impute(noy, decisions, seed=seed,
                                              mnar_mode="heckman_emp",
                                              spec=spec)["y_imputed"],
    }
    return {name: makers[name]() for name in METHODS}



# ---------------------------------------------------------------------------
# Distributional metrics: they pool the truth/imputed over the whole masked set rather than averaging a
# per-row error, because the quantity of interest is the reconstructed
# DISTRIBUTION (sd, mean, prevalence), not the per-row hit.
# ---------------------------------------------------------------------------

def _dist_errs(full: np.ndarray, true: np.ndarray, prev_cut=PREVALENCE_CUT) -> dict:
    """Errors of a reconstructed population vs its truth: sd / mean / prevalence /
    Wasserstein / 90%-coverage. prev_cut is the threshold for the prevalence metric
    (PHQ-9 clinical cut by default; for income pass the relevant poverty/affluence cut).

    Two whole-distribution metrics complement the pointwise sd/mean/prev:
      wasserstein : W1 distance between reconstructed and true CDFs, in Y units. The
        "all thresholds at once" version of prev_err (area between the CDFs), so it
        does not depend on a single cut. Lower = the shapes match everywhere.
      cov_err     : |coverage - 0.90|. The central 90% interval [q05, q95] of the
        reconstructed population should contain 90% of the TRUE values; a method that
        squashes the spread builds too-narrow intervals -> under-coverage. This is the
        Rubin "proper imputation" calibration check (lower = better calibrated)."""
    full = np.asarray(full, float); true = np.asarray(true, float)
    lo, hi = np.nanpercentile(full, [5, 95])
    coverage = np.mean((true >= lo) & (true <= hi))
    # Some rows can stay un-imputed (a required covariate is missing -> MGI declares
    # them out, leaving NaN); wasserstein_distance propagates any NaN to NaN, while
    # nanstd/nanmean silently drop them. Drop the NaN cells here too so W is computed
    # on the same reconstructed population the other metrics use.
    fw = full[~np.isnan(full)]
    tw = true[~np.isnan(true)]
    return {
        "sd_err": abs(np.nanstd(full) - np.nanstd(true)),
        "mean_err": abs(np.nanmean(full) - np.nanmean(true)),
        "prev_err": abs((full >= prev_cut).mean()
                        - (true >= prev_cut).mean()) * 100,  # percentage points
        "wasserstein": float(_wasserstein(fw, tw)),
        "cov_err": abs(float(coverage) - 0.90),
    }


def _confusion(full: np.ndarray, true: np.ndarray, prev_cut=PREVALENCE_CUT) -> dict:
    """The 2x2 confusion of the "above clinical threshold" classification that
    prev_err summarises. Thresholding both the TRUE and the reconstructed
    (observed+imputed) population at prev_cut turns each person into above/below;
    counting the four cases makes prev_err transparent, since
        prev_err = |FP - FN| / N * 100.
    a = truly above, b = estimated above."""
    a = np.asarray(true) >= prev_cut          # really above the cut
    b = np.asarray(full) >= prev_cut          # above after imputation
    tp = int(np.sum(a & b)); fn = int(np.sum(a & ~b))
    fp = int(np.sum(~a & b)); tn = int(np.sum(~a & ~b))
    n = tp + fp + fn + tn
    # |FP-FN|/N*100 reproduces prev_err EXACTLY on this single population. We keep
    # the per-replicate net error so that, after averaging over reps, the table
    # still satisfies prev_err = net_err_pct: |mean(FP)-mean(FN)| would NOT, because
    # the sign of (FP-FN) can flip across reps and |.| does not commute with the
    # mean. net_err_pct is therefore the right column to put next to prev_err.
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "net_err_pct": abs(fp - fn) / n * 100}


