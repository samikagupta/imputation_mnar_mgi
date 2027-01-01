"""ACS class-of-worker case — a fourth strongly-heterogeneous-alpha1 case for the
Simpson + recommender analysis, alongside ESS (countries), ACS race x sex, and ACS
education bands.

Groups = class of worker (COW: private/gov/self-employed/family). Income varies
strongly across worker classes (spread ~2.3 in log-income, wider than education),
so the anchored alpha1 is scaled to each class's median income: higher income ->
stronger income self-masking. This is an economic/occupational axis distinct from
the demographic ones, testing whether the per-group-vs-mean pattern and the
recommender's verdict generalise.
"""
from __future__ import annotations

_COW = {1: "PrivProfit", 2: "PrivNonprof", 3: "LocalGov", 4: "StateGov",
        5: "FedGov", 6: "SelfInc", 7: "SelfNotInc", 8: "Family"}


def load_worker_frame(n_sample: int = 9000, seed: int = 0, min_group: int = 400,
                      exclude_allocated: bool = False):
    """Load the ACS frame, build class-of-worker subgroups, return a frame ready for
    mask_mnar/impute (columns: total_score, subgroup, R_Y, AGEP, SCHL, ESR, ...)."""
    from src import recommender_cases as rc
    df = rc.load_acs_income()
    df = df[df.total_score.notna() & df.COW.notna()].copy()
    df["subgroup"] = df.COW.map(lambda x: _COW.get(int(x), "Other"))
    vc = df.subgroup.value_counts()
    df = df[df.subgroup.isin(vc[vc >= min_group].index)].copy()
    if exclude_allocated:      # drop Census allocations (FPINCP = 1): imputed, not data
        df = df[df["R_Y"] == 0].copy()
    df["R_Y"] = 0
    df = df.dropna(subset=["total_score", "AGEP", "SCHL", "ESR"]).reset_index(drop=True)
    if len(df) > n_sample:
        df = df.sample(n_sample, random_state=seed).reset_index(drop=True)
    return df


def build_worker_decisions(df, a1_lo: float = 0.10, a1_hi: float = 1.70) -> dict:
    """Anchor a per-group alpha1 scaled to each worker class's MEDIAN income."""
    med = df.groupby("subgroup").total_score.median()
    lo, hi = med.min(), med.max()
    a1 = {g: round(a1_lo + (a1_hi - a1_lo) * (med[g] - lo) / (hi - lo), 2)
          for g in df.subgroup.unique()}
    return {"subgroups": {g: {"alpha1": a1[g], "mechanism": "MNAR"} for g in a1},
            "arcs": {"kept": {}}}


