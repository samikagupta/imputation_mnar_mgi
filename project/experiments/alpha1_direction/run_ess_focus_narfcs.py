"""ESS country experiment behind the paper's Figure 2: the NARFCS arms and the one-value-for-all
arm, on the SAME masks as run_ess_focus_country.py (same truth, real rates and seeds).

Arms:
  NARFCS_moderate       delta-adjusted MICE (NARFCS-style, ev._impute_narfcs; one pooled MICE
                        draw and residual variance over all countries) told each country's own
                        value, the answer "moderate" (as in run_ess_focus_country.py)
  NARFCS_column_pooled  the same, told one value for every country: +0.015 per decile, what the
                        22 countries pooled together support (proxy pattern-mixture at phi = 1)
  MGI_column_pooled     MGI (reweighting) told that one value for every country
Per country and replicate: W1 of the rebuilt decile distribution and the mean error of the
imputed deciles, exactly as in run_ess_focus_country.py.
Run:    python project/experiments/alpha1_direction/run_ess_focus_narfcs.py --reps 32
Output: project/experiments/alpha1_direction/outputs/ess_focus_narfcs.json
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import run_direction as rd
from run_direction import ev
from run_ess_focus_country import per_country, setup

OUT = rd.OUT / "ess_focus_narfcs.json"
A1_COLUMN_POOLED = 0.015   # one value for the whole income column (pooled 22-country PPMA, phi = 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=32)
    args = ap.parse_args()
    s = setup()
    complete, spec, hc, mode = s["complete"], s["spec"], s["hc"], s["mode"]
    one = rd.with_alpha1(s["decisions"], {g: A1_COLUMN_POOLED for g in s["a1"]})
    common = dict(case=hc, y_lo=spec.y_lo, y_hi=spec.y_hi, round_y=spec.round_y)
    res = {"config": {"reps": args.reps, "alpha1_column_pooled": A1_COLUMN_POOLED,
                      "arms": ["NARFCS_moderate", "NARFCS_column_pooled", "MGI_column_pooled"]},
           "per_rep": []}
    t0 = time.time()
    for seed in range(args.reps):
        masked = ev.mask_mnar(complete, s["truth"], rd.MASK, np.random.default_rng(seed))
        mi = (masked["R_Y"] == 1).to_numpy()
        true = masked["y_true"].to_numpy()
        sg = masked["subgroup"].astype(str).to_numpy()
        noy = masked.drop(columns=["y_true"])
        row = {}
        for name, dec in [("moderate", s["own"]), ("column_pooled", one)]:
            yn = ev._impute_narfcs(masked, dec, seed=seed, **common)
            row[f"NARFCS_{name}"] = per_country(np.asarray(yn, float), true, mi, sg)
        y, _ = rd.run_mgi(noy, one, seed, mode, spec)
        row["MGI_column_pooled"] = per_country(y.to_numpy(float), true, mi, sg)
        res["per_rep"].append(row)
        OUT.write_text(json.dumps(res))
        print(f"rep {seed + 1}/{args.reps} ({time.time() - t0:.0f}s)", flush=True)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
