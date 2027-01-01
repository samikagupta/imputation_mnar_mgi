"""MGI method recommender — pick the imputation variant and the alpha1 policy.

The recommender runs in two stages:

  STAGE A  (data only, BEFORE elicitation): diagnose the SHAPE of the missingness
           mechanism from a proxy mu(X). Because Y is unknown where it is missing, we
           order rows by the predicted mu(X) (fit on the observed rows) and test, with
           a bootstrap, whether the missing rate in each tail is significantly above
           the middle. -> "U" / "monotone(up|down)" / "flat/MAR".
           This informs the expert elicitation (a scalar alpha1 is meaningless on a U).

  STAGE B  (data + the ELICITED alpha1, AFTER elicitation): pick the method and the
           alpha1 policy. The method needs the tail state k = sd_weighted/sd_pool
           (weights depend on alpha1); the policy needs the alpha1 spread across
           subgroups and the target ESTIMAND (asked, not measured).

Design notes established by validation on the case studies:
  - the mu(X) proxy recovers the true shape but ATTENUATED (2x-8x): use a SIGNIFICANCE
    test, not a fixed amplitude threshold. Sub-noise signals -> "flat/MAR" -> kadapt
    (the safe default), which is the correct call on the mild cases (income, phq9).
  - the per-subgroup missing-RATE spread gives the ORDERING of alpha1 but not its
    MAGNITUDE; the magnitude comes from the anchored alpha1 -> Stage B is post-elicitation.

Public API:
    diagnose_shape(df, spec, ...)        -> ShapeResult          (Stage A)
    recommend(df, decisions, spec, ...)  -> Recommendation       (Stage B, needs alpha1)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- config
N_DECILES = 10
BOOT_B = 400
BOOT_CI = 90          # %; the tail gap is "significant" if its CI excludes 0
STRONG_A1_SPREAD = 0.5    # |alpha1| spread above which heterogeneity is "strong"


# --------------------------------------------------------------------------- results
@dataclass
class ShapeResult:
    shape: str                     # "U" | "monotone_up" | "monotone_down" | "flat"
    r2: float                      # R^2 of the mu(X) proxy model (how trustworthy)
    low_gap_ci: tuple              # bootstrap CI of (low_tail - middle) missing rate
    high_gap_ci: tuple             # bootstrap CI of (high_tail - middle)
    confidence: str                # "high" | "medium" | "low"
    note: str

    @property
    def heckman_applicable(self) -> bool:
        return self.shape in ("monotone_up", "monotone_down")


@dataclass
class Recommendation:
    method: str                    # "MGI_kadapt" | "MGI_heckman_emp" | "MGI_no_weights"
    alpha1_policy: str             # "per_group" | "mean" | "n/a (single group)"
    shape: ShapeResult
    tail_state: str                # "conserved" | "emptied" | "n/a"
    k_median: float
    a1_spread: float
    estimand: str
    confidence: str
    reasons: list = field(default_factory=list)


# --------------------------------------------------------------------------- helpers
def _design(frame: pd.DataFrame, covs) -> np.ndarray:
    cols = [pd.to_numeric(frame[c], errors="coerce").fillna(0).to_numpy() for c in covs]
    return np.column_stack(cols)


def _fit_mu(masked: pd.DataFrame, covs, y_col="y_true"):
    """Fit mu(X) on the OBSERVED rows only, predict for every row. Returns (mu, r2)."""
    from sklearn.linear_model import LinearRegression
    obs = masked[masked["R_Y"] == 0]
    Xo = _design(obs, covs)
    yo = obs[y_col].to_numpy()
    reg = LinearRegression().fit(Xo, yo)
    return reg.predict(_design(masked, covs)), float(reg.score(Xo, yo))


def _tail_gap_ci(order_key: np.ndarray, mi: np.ndarray):
    """Bootstrap CIs of (low_tail - middle) and (high_tail - middle) missing rate,
    binning rows by decile of `order_key`."""
    n = len(mi)
    idx = np.arange(n)
    lo, hi = [], []
    for b in range(BOOT_B):
        s = np.random.default_rng(b).choice(idx, n, replace=True)
        q = pd.qcut(order_key[s], N_DECILES, labels=False, duplicates="drop")
        r = pd.Series(mi[s]).groupby(q).mean().values
        if len(r) < 5:
            continue
        mid = np.median(r[len(r) // 2 - 1: len(r) // 2 + 2])
        lo.append(r[0] - mid)
        hi.append(r[-1] - mid)
    a = (100 - BOOT_CI) / 2
    ci = lambda g: (float(np.percentile(g, a)), float(np.percentile(g, 100 - a)))
    return ci(lo), ci(hi)


# --------------------------------------------------------------------------- STAGE A
def diagnose_shape(masked: pd.DataFrame, covs, *, y_col="y_true") -> ShapeResult:
    """Stage A — diagnose the mechanism SHAPE from the mu(X) proxy (data only).

    `masked` must carry R_Y (0/1) and, on the observed rows, the target in `y_col`.
    `covs` are the Y-model covariates for the case (e.g. ev._SKLEARN_COVARS[case]).
    """
    mu, r2 = _fit_mu(masked, covs, y_col)
    mi = (masked["R_Y"] == 1).to_numpy()
    (lo_l, lo_h), (hi_l, hi_h) = _tail_gap_ci(mu, mi)
    lo_sig = lo_l > 0                        # low tail significantly above the middle
    hi_sig = hi_l > 0
    if lo_sig and hi_sig:
        shape, note = "U", "both tails self-mask (non-monotone) — no Heckman variant applies"
    elif hi_sig:
        shape, note = "monotone_up", "high values self-mask — Heckman family applicable"
    elif lo_sig:
        shape, note = "monotone_down", "low values self-mask — Heckman family applicable"
    else:
        shape, note = "flat", "no tail is significantly above the middle — treat as MAR"
    # confidence blends the proxy strength and how clear the significance is
    margin = min(lo_l if lo_sig else -lo_l, hi_l if hi_sig else -hi_l)
    if shape == "flat":
        conf = "high" if r2 >= 0.15 else "medium"   # confidently flat needs a decent proxy
    else:
        conf = "high" if (r2 >= 0.15 and margin > 0.02) else "medium" if r2 >= 0.08 else "low"
    return ShapeResult(shape, r2, (lo_l, lo_h), (hi_l, hi_h), conf, note)


# --------------------------------------------------------------------------- STAGE B
def _mean_shift_over_sd(y: np.ndarray, alpha1: float, miss_rate: float) -> float:
    """The mean shift the mechanism implies, normalised by sd(Y), estimated from the
    OBSERVED pool alone (no peeking at the missing values). Under
    P(R=1|Y)=sigmoid(a0+alpha1*Y), the removed rows over-represent Y in proportion to
    their removal odds p/(1-p); the implied gap between the missing-stratum mean and the
    observed mean is the importance-weighted mean of Y minus the plain observed mean:
        shift = |E_w[Y] - E_obs[Y]| / sd(Y),   w = p/(1-p),  p = sigmoid(a0+alpha1*Y).
    This is what decides whether the *level* is displaced (the thing heckman_emp fixes
    and kadapt does not) -- unlike the earlier sd-ratio k, which is blind to a shift that
    moves the mean without contracting the spread (e.g. a bounded discrete Y like the ESS
    income decile). Symmetric in the sign of alpha1: it catches an emptied LOW tail
    (alpha1<0) as well as an emptied HIGH tail (alpha1>0)."""
    y = np.asarray(y, float)
    sd = y.std()
    if sd <= 0 or len(y) < 2:
        return 0.0
    # a0 calibrated so mean p matches the missing rate (mirrors _weights / the real g(X))
    target = float(np.clip(miss_rate, 0.02, 0.9))
    lo, hi = -50.0, 50.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if np.mean(1.0 / (1.0 + np.exp(-(mid + alpha1 * y)))) < target:
            lo = mid
        else:
            hi = mid
    p = 1.0 / (1.0 + np.exp(-(0.5 * (lo + hi) + alpha1 * y)))
    odds = p / np.clip(1.0 - p, 1e-6, None)          # removal odds = missing-stratum reweight
    if odds.sum() <= 0:
        return 0.0
    shift = abs(np.average(y, weights=odds) - y.mean())
    return float(shift / sd)


def _tail_state(masked: pd.DataFrame, covs, decisions, y_col="y_true"):
    """Median mean-shift/sd over MNAR subgroups: large => the level is displaced (the
    mechanism emptied a tail and moved the mean -> heckman_emp), small => the pool still
    carries the mass kadapt resamples. Uses the mean shift, not the sd-ratio, because a
    monotone self-masking can displace the mean while leaving the spread intact (bounded
    or discrete Y), which the sd-ratio misses; and it is symmetric in sign(alpha1)."""
    obs = masked["R_Y"] == 0
    subs = decisions.get("subgroups", {})
    grp = masked["subgroup"] if "subgroup" in masked.columns else pd.Series("all", index=masked.index)
    vals = []
    for name, info in subs.items():
        a1 = info.get("alpha1", 0.0)
        if a1 == 0:
            continue
        sel = (grp == name).to_numpy() & obs.to_numpy()
        if sel.sum() < 30:
            continue
        y = masked.loc[sel, y_col].to_numpy()
        mr = float((grp[masked["R_Y"] == 1] == name).mean() if (grp == name).any() else 0.25)
        vals.append(_mean_shift_over_sd(y, a1, mr))
    if not vals:
        a1 = subs.get("all", {}).get("alpha1", 0.0)
        if a1:
            y = masked.loc[obs, y_col].to_numpy()
            mr = float((masked["R_Y"] == 1).mean())
            vals.append(_mean_shift_over_sd(y, a1, mr))
    return float(np.median(vals)) if vals else 0.0


def _alpha1_spread(decisions) -> tuple:
    a = [abs(i.get("alpha1", 0.0)) for i in decisions.get("subgroups", {}).values()]
    a = [x for x in a if x > 0]
    n = len(a)
    return (float(max(a) - min(a)) if n else 0.0), n


def recommend(masked: pd.DataFrame, decisions: dict, covs, *,
              estimand: str = "aggregate", shape: Optional[ShapeResult] = None,
              y_col: str = "y_true", shift_emptied: float = 0.5) -> Recommendation:
    """Stage B — recommend method + alpha1 policy, given the ELICITED alpha1 in
    `decisions` and the target `estimand` ("aggregate" | "per_subgroup").

    `shift_emptied`: mean-shift/sd threshold above which the tail is considered emptied
    (the mechanism displaces the level enough to need heckman_emp rather than kadapt).
    """
    if shape is None:
        shape = diagnose_shape(masked, covs, y_col=y_col)
    reasons = [f"Shape (mu(X) proxy): **{shape.shape}** — {shape.note} "
               f"(proxy R²={shape.r2:.2f}, {shape.confidence} confidence)."]

    a1_spread, n_mnar = _alpha1_spread(decisions)

    # ---- method, from shape + tail state ----
    if shape.shape == "U":
        method, tail, kmed = "MGI_no_weights", "n/a", float("nan")
        reasons.append("U mechanism → residual resampling rebuilds both tails; "
                       "**α₁ is redundant**, no Heckman variant applies.")
    elif shape.shape == "flat":
        method, tail, kmed = "MGI_kadapt", "n/a", float("nan")
        reasons.append("Signal below noise → treat as MAR; **kadapt** is the safe default "
                       "(degrades to plain resampling when there is nothing to correct).")
    else:  # monotone
        kmed = _tail_state(masked, covs, decisions, y_col)
        # The heckman shift δ recentres the missing rows — decisive on a monotone
        # mechanism because kadapt rescales the residual SPREAD but never moves the MEAN,
        # so an emptied/shifted tail leaves kadapt's mean wrong. BUT δ is a single shift:
        # with a strong per-group α₁ the per-country shifts are heterogeneous and deform
        # the mixture (a Simpson effect on the METHOD, verified: on ESS's per-group α₁
        # kadapt beats heckman_emp 0.10 vs 0.24; with a single global α₁ heckman_emp wins
        # 0.15 vs 0.48). So heckman_emp is right only when α₁ is applied UNIFORMLY.
        het_a1 = a1_spread >= STRONG_A1_SPREAD and n_mnar > 1
        if het_a1:
            method, tail = "MGI_kadapt", "conserved"
            reasons.append(f"Monotone but **strong per-group α₁ heterogeneity** "
                           f"(spread {a1_spread:.2f}): heckman_emp's heterogeneous shifts "
                           "deform the mixture (Simpson) → **kadapt** rescales the residuals "
                           "locally without a cross-group shift.")
        elif kmed >= shift_emptied:
            method, tail = "MGI_heckman_emp", "emptied"
            reasons.append(f"Monotone, uniform α₁, tail **emptied** (mean-shift/sd≈{kmed:.2f} ≥ "
                           f"{shift_emptied}) → **heckman_emp** recentres the missing rows and "
                           "recreates the tail from α₁ (distribution-free, no Gaussian "
                           "collapse on skewed Y).")
        else:
            method, tail = "MGI_kadapt", "conserved"
            reasons.append(f"Monotone, tail **conserved** (mean-shift/sd≈{kmed:.2f} < {shift_emptied}) → "
                           "the shift buys little; **kadapt** rescales the residuals that "
                           "are there.")

    # ---- alpha1 policy, from heterogeneity + estimand ----
    if n_mnar <= 1:
        policy = "n/a (single group)"
        reasons.append("Single MNAR group → per-group vs mean does not apply.")
    elif shape.shape == "U":
        policy = "mean"
        reasons.append("Non-monotone: per-group α₁ hurts (validated on earnings/U) → **mean α₁**.")
    elif estimand == "per_subgroup" and a1_spread >= STRONG_A1_SPREAD and shape.heckman_applicable:
        policy = "per_group"
        reasons.append(f"Per-subgroup estimand + strong α₁ heterogeneity (spread {a1_spread:.2f}) "
                       "+ monotone → **per-group α₁** (validated +52% on ESS).")
    elif estimand == "aggregate":
        policy = "mean"
        reasons.append("Aggregate estimand → **mean α₁** (per-group deforms the mixture — "
                       "the Simpson caveat).")
    else:
        policy = "mean"
        reasons.append(f"α₁ heterogeneity mild (spread {a1_spread:.2f}) → **mean α₁** "
                       "(per-group indistinguishable).")

    # overall confidence = the weakest link that actually drove the decision
    order = {"low": 0, "medium": 1, "high": 2}
    conf = shape.confidence
    if method in ("MGI_heckman_emp", "MGI_kadapt") and shape.heckman_applicable:
        # method also rests on k, which rests on the elicited alpha1
        conf = ["low", "medium", "high"][min(order[conf], 1)]  # cap at medium (alpha1-dependent)
    return Recommendation(method, policy, shape, tail, kmed, a1_spread,
                          estimand, conf, reasons)
