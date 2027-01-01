"""Real non-response rate per subgroup, for every case of the real-rate benchmark.

For each case, the FULL frame (reporters and real non-reporters, real indicator R_Y) is
loaded and the share with R_Y = 1 is taken within every subgroup of the case's decisions.
What counts as non-response is the dataset's own indicator:

  phq9            not all nine PHQ-9 items answered               (NHANES 2017-18)
  income          INDFMPIR (income-to-poverty ratio) missing     (NHANES 2017-18)
  acs             person income allocated by the Census (FPINCP = 1)
  ess             household income decile (hinctnta) refused / don't know / no answer
  acs_age, acs_education, acs_employment, acs_worker
                  as acs, on income recipients (PINCP > 0), by the sub-case's axis

cps has no missingness flag in the IPUMS extract and is not included. ess_jabkowski uses
the ESS frame (same rates as ess).

Run:  python project/experiments/real_rate_benchmark/real_rates.py
Out:  project/outputs/real_rates.json
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "project"))
sys.path.insert(0, str(REPO / "project" / "baselines"))

from src import config as C  # noqa: E402
from run_stratified_check import load_any  # noqa: E402

CASES = ["phq9", "income", "acs", "ess",
         "acs_age", "acs_education", "acs_employment", "acs_worker"]
DEFINITION = {
    "phq9": "not all nine PHQ-9 items answered",
    "income": "income-to-poverty ratio (INDFMPIR) missing",
    "acs": "person income allocated by the Census (FPINCP = 1)",
    "ess": "household income decile (hinctnta) refused, don't know or no answer",
}
ACS_AXIS = {  # sub-case -> (module, subgroup mapper, column)
    "acs_age": ("acs_age", "_age_band", "AGEP"),
    "acs_education": ("acs_education", "_edu_band", "SCHL"),
    "acs_employment": ("acs_employment", "_ESR", "ESR"),
    "acs_worker": ("acs_worker", "_COW", "COW"),
}


def full_frame(case: str) -> pd.DataFrame:
    """Every unit of the case with its real indicator R_Y (1 = really missing)."""
    if case == "phq9":
        from src import hitl
        return hitl.load_corrected_frame()
    if case == "income":
        from src import income
        return income.load_income_frame()
    if case == "acs":
        from src import acs
        return acs.load_acs_frame()
    if case == "ess":
        from src import ess
        return ess.load_ess_frame()
    from src import recommender_cases as rc
    mod, mapper, col = ACS_AXIS[case]
    m = getattr(importlib.import_module(f"src.{mod}"), mapper)
    fmap = m if callable(m) else (lambda x, m=m: m.get(int(x), "Other"))
    df = rc.load_acs_income()            # income recipients; R_Y = FPINCP allocation flag
    df = df[df[col].notna()].copy()
    df["subgroup"] = df[col].map(fmap)
    return df


def main():
    out = {}
    for case in CASES:
        clean = case in ACS_AXIS
        complete, _, *_ = load_any(case, -0.6, exclude_allocated=clean)
        groups = sorted(complete["subgroup"].astype(str).unique())    # every evaluated subgroup
        df = full_frame(case)
        df = df[df["subgroup"].astype(str).isin(groups)]
        r = (df["R_Y"] == 1).groupby(df["subgroup"].astype(str))
        sub = {g: {"rate": float(r.mean()[g]), "n": int(r.size()[g]), "n_missing": int(r.sum()[g])}
               for g in groups}
        n, k = sum(v["n"] for v in sub.values()), sum(v["n_missing"] for v in sub.values())
        out[case] = {"definition": DEFINITION.get(case, DEFINITION["acs"] + ", income recipients"),
                     "overall": k / n, "n": n, "n_missing": k, "subgroups": sub}
        rates = [v["rate"] for v in sub.values()]
        print(f"{case:15s} groups {len(groups):2d}  overall {100 * k / n:5.1f}%  "
              f"range {100 * min(rates):5.1f}-{100 * max(rates):5.1f}%", flush=True)
    path = C.OUTPUTS_DIR / "real_rates.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"written: {path}")


if __name__ == "__main__":
    main()
