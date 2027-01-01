"""ESS country experiment behind the paper's Figure 2: MICE and MGI, every country.

Values are hidden from the ESS complete cases (income decile 1-10 reported). In each country:
  alpha1_c   the value its observed data support: proxy pattern-mixture at phi = 1
             (tools/ess_alpha1_country_check.py -> project/outputs/ess_alpha1_country_check.csv)
  alpha0_c   calibrated so the country loses its REAL income non-response rate
Arms:
  MICE
  moderate   MGI (reweighting) told the expert's answer "moderate": 1 log-odds per SD of Y,
             with the sign of the country's alpha1_c
The NARFCS arms and the one-value-for-all arm are in run_ess_focus_narfcs.py (same masks).
Per country and replicate: W1 of the country's rebuilt decile distribution (observed +
imputed) against its true one, and the mean error of the imputed deciles (masked rows only).
Run:    python project/experiments/alpha1_direction/run_ess_focus_country.py --reps 32
Output: project/experiments/alpha1_direction/outputs/ess_focus_country.json
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

import run_direction as rd
from run_direction import ev, mgi
from src import ess

CSV = rd.PROJECT / "outputs" / "ess_alpha1_country_check.csv"
OUT = rd.OUT / "ess_focus_country.json"
LADDER = {"weak": 0.3, "moderate": 1.0, "strong": 3.0}   # the expert's answers, log-odds per SD of Y


def per_country(y_imp, true, mi, sg):
    out = {}
    for g in np.unique(sg):
        m = sg == g
        full = true[m].copy()
        mm = mi[m]
        full[mm] = y_imp[m][mm]
        out[g] = {"w1": float(ev._wasserstein(full, true[m])),
                  "mean_err": float(np.mean(y_imp[m][mm] - true[m][mm])) if mm.any() else float("nan")}
    return out


def setup():
    """Shared by both scripts of the experiment: the complete cases, the case settings, how the
    values are hidden (true alpha1 and real rate per country) and the value MGI and NARFCS are
    told for each country (the answer "moderate")."""
    mgi.add_weights = rd._safe_add_weights
    complete, decisions, spec, hc, prev_cut = rd.load("ess")
    full = ess.load_ess_frame()
    rate = full.groupby("subgroup")["R_Y"].mean().to_dict()
    chk = pd.read_csv(CSV).set_index("code")
    a1 = {g: float(chk.loc[g, "alpha1_phi1"]) for g in decisions["subgroups"]}
    for g, info in decisions["subgroups"].items():
        info["target_rate"] = float(rate[g])
    sd_y = float(complete["total_score"].std())
    truth = rd.with_alpha1(decisions, a1)
    own = rd.with_alpha1(decisions, {g: float(np.sign(a)) * LADDER["moderate"] / sd_y for g, a in a1.items()})
    return dict(complete=complete, decisions=decisions, spec=spec, hc=hc, rate=rate, a1=a1,
                sd_y=sd_y, truth=truth, own=own, mode=rd.MODE[rd.DEFAULT_REF["ess"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=32)
    args = ap.parse_args()
    s = setup()
    complete, spec, hc, mode = s["complete"], s["spec"], s["hc"], s["mode"]
    res = {"config": {"reps": args.reps, "mode": mode, "alpha1_true": s["a1"], "target_rate": s["rate"],
                      "ladder": LADDER, "sd_y": s["sd_y"],
                      "n_complete_by_country": complete.groupby("subgroup").size().to_dict()},
           "per_rep": []}
    t0 = time.time()
    for seed in range(args.reps):
        masked = ev.mask_mnar(complete, s["truth"], rd.MASK, np.random.default_rng(seed))
        mi = (masked["R_Y"] == 1).to_numpy()
        true = masked["y_true"].to_numpy()
        sg = masked["subgroup"].astype(str).to_numpy()
        noy = masked.drop(columns=["y_true"])
        row = {}
        yc = ev._impute_sklearn(masked, case=hc, y_lo=spec.y_lo, y_hi=spec.y_hi, round_y=spec.round_y)
        row["MICE"] = per_country(np.asarray(yc, float), true, mi, sg)
        y, _ = rd.run_mgi(noy, s["own"], seed, mode, spec)
        row["moderate"] = per_country(y.to_numpy(float), true, mi, sg)
        res["per_rep"].append(row)
        OUT.write_text(json.dumps(res))
        print(f"rep {seed + 1}/{args.reps} ({time.time() - t0:.0f}s)", flush=True)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
