"""ACS education-band case — a third strongly-heterogeneous-alpha1 case for the
Simpson analysis, alongside ESS (countries) and ACS race x sex.

Groups = education bands (SCHL). Income rises monotonically with education, so the
anchored alpha1 (self-masking strength) is scaled to the group's median income:
higher education -> higher income -> stronger income self-masking. This yields a
strong per-group alpha1 spread (~1.6) on a demographic axis distinct from ESS's
national one, letting us test whether the Simpson effect (per-group wins the
subgroup estimand while the mean-alpha1 wins the pooled one) replicates.
"""
from __future__ import annotations


def _edu_band(schl) -> str:
    s = int(schl)
    if s <= 15:
        return "1_noHS"          # no high-school diploma
    if s <= 17:
        return "2_HS"            # high-school diploma
    if s <= 19:
        return "3_someCollege"
    if s <= 20:
        return "4_Associate"
    if s == 21:
        return "5_Bachelor"
    return "6_Graduate"          # master's and above


def load_education_frame(n_sample: int = 9000, seed: int = 0, exclude_allocated: bool = False):
    """Load the ACS frame, build education-band subgroups, return a frame ready for
    mask_mnar/impute (columns: total_score, subgroup, R_Y, AGEP, SCHL, ESR, ...)."""
    from src import recommender_cases as rc
    df = rc.load_acs_income()
    df = df[df.total_score.notna()].copy()
    df["subgroup"] = df.SCHL.map(_edu_band)
    if exclude_allocated:      # drop Census allocations (FPINCP = 1): imputed, not data
        df = df[df["R_Y"] == 0].copy()
    df["R_Y"] = 0
    df = df.dropna(subset=["total_score", "AGEP", "SCHL", "ESR"]).reset_index(drop=True)
    if len(df) > n_sample:
        df = df.sample(n_sample, random_state=seed).reset_index(drop=True)
    return df


def build_education_decisions(df, a1_lo: float = 0.10, a1_hi: float = 1.70) -> dict:
    """Anchor a per-group alpha1 scaled to each band's MEDIAN income (higher income ->
    stronger self-masking). Returns the decisions dict mask_mnar/impute consume."""
    med = df.groupby("subgroup").total_score.median()
    lo, hi = med.min(), med.max()
    a1 = {g: round(a1_lo + (a1_hi - a1_lo) * (med[g] - lo) / (hi - lo), 2)
          for g in df.subgroup.unique()}
    return {"subgroups": {g: {"alpha1": a1[g], "mechanism": "MNAR"} for g in a1},
            "arcs": {"kept": {}}}


