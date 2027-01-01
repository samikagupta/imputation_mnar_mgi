"""Shared by every experiment driver (and the notebook): the case loaders for PHQ-9 and
ESS (load_case) and the metric set (score). The file name is historical.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "project"))

from src import config as C, evaluation as ev, imputation as mgi  # noqa: E402

MIN_GRP_MASKED = 5          # a subgroup enters wasserstein_grp only with this many masked rows


def load_case(case: str, alpha1: float):
    """(complete, decisions, spec, harness_case, prev_cut) for PHQ-9, ESS and ESS-Jab."""
    if case == "phq9":
        from src import hitl
        df = hitl.load_corrected_frame()
        complete = df[(df["R_Y"] == 0) & df["total_score"].notna() & df["pir"].notna()].copy()
        decisions = json.loads((C.OUTPUTS_DIR / "hitl_decisions.json").read_text())
        return complete, decisions, mgi.PHQ9_SPEC, "phq9", ev.PREVALENCE_CUT

    if not Path(C.ESS_FILE).exists():
        sys.exit(f"ESS data not found at {C.ESS_FILE} -- restore ESS4.csv first.")
    if case == "ess":
        from src import ess, case_config as cc
        df = ess.load_ess_frame()
        complete = df[(df["R_Y"] == 0) & df["total_score"].notna() & df["educ"].notna()].copy()
        decisions = cc.build_ess_decisions(df)
        decisions["subgroups"] = {c: v for c, v in decisions["subgroups"].items()
                                  if c in complete["subgroup"].unique()}
        return complete, decisions, mgi.ESS_SPEC, "ess", C.ESS_INCOME_CUT
    if case == "ess_jabkowski":
        from src import ess_jabkowski as ej
        complete = ej.load_ess_income_frame()
        decisions = ej.build_elicited_decisions(alpha1=alpha1)
        return complete, decisions, mgi.ESS_SPEC, "ess", C.ESS_INCOME_CUT
    raise ValueError(case)


def _grp_wasserstein(full, true, sg, mi) -> float:
    ws = [ev._wasserstein(full[(sg == g) & ~np.isnan(full)], true[sg == g])
          for g in np.unique(sg) if ((sg == g) & mi).sum() >= MIN_GRP_MASKED]
    return float(np.mean(ws)) if ws else float("nan")


def score(y: pd.Series, masked: pd.DataFrame, mi, true, sg, prev_cut) -> dict:
    """Every metric for one method on one replicate."""
    full = true.copy()
    full[mi] = y.to_numpy()[mi]
    out = ev._dist_errs(full, true, prev_cut)
    out.update(ev._confusion(full, true, prev_cut))
    out["wasserstein_grp"] = _grp_wasserstein(full, true, sg, mi)
    out["rmse"] = ev._rmse(y[mi], masked.loc[mi, "y_true"])
    return out
