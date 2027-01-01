"""Case settings computed from the data (the other cases read their elicited alpha1 per
subgroup from project/outputs/hitl_decisions*.json).

  acs_cut              the ACS prevalence cut used in the scores
  build_ess_decisions  the per-country alpha1 of the ESS case
"""
from __future__ import annotations


def acs_cut(df) -> float:
    """90th percentile of the OBSERVED log1p-income (~$145k)."""
    obs = df.loc[df["R_Y"] == 0, "total_score"]
    return float(obs.quantile(0.90))


def build_ess_decisions(df) -> dict:
    """Per-country alpha1 from ess.estimate_alpha1_by_country. Every country is a subgroup;
    alpha1 > 0 (higher incomes skip more); the lowest-skipping country gets 0 (MAR)."""
    from . import ess
    a1 = ess.estimate_alpha1_by_country(df)
    subs = {c: {"mechanism": "MNAR" if v > 0 else "MAR", "alpha1": float(v)}
            for c, v in a1.items()}
    return {"case": "ess", "source": "Kuha, Katsikatsou & Moustaki (2018), JRSS-A; "
            "per-country alpha1 anchored to each country's excess item-nonresponse",
            "subgroups": subs, "arcs": {"kept": {}}}
