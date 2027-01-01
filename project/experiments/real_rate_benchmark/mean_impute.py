"""Mean imputation on the exact masks of the real-rate benchmark.

Every hidden value gets the mean of the observed values in that replicate (one number for
the whole frame), rounded and clipped like every other method (spec.round_y, y_lo, y_hi).
The masks are rebuilt from the seed exactly as run_stratified_check builds them
(setup_case + ev.mask_mnar with default_rng(seed)), and the metrics come from the same
score function, so the numbers pair replicate by replicate with the saved methods.

Check: on seed 0 of every run, MICE (deterministic) is recomputed and must equal the saved
per_rep value, which confirms that the masks and the scoring match.

Output: project/outputs/mean_impute_<case><tag>.json  (config incl. y_sd, per_rep, summary)
Run:    python project/experiments/real_rate_benchmark/mean_impute.py [--only ess_mreal ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "project" / "baselines"))
import run_stratified_check as R  # noqa: E402
from run_gain_check import score  # noqa: E402

ev, C = R.ev, R.C
SUB = ["acs_age", "acs_education", "acs_employment", "acs_worker"]
METRICS = [m for m in R.METRICS if m != "sec"]
RUNS = ([(c, "_mreal", True, False) for c in ["phq9", "income", "acs", "ess"]]
        + [(c, "_mreal_clean", True, True) for c in SUB]
        + [("cps", "", False, False)]    # CPS: measured U-band mask (no real rate)
        + [("ess_jabkowski", "_mreal", True, False)])  # optional level-shift case (run.sh jab)


def run(case, tag, real_rates, exclude_allocated):
    saved = json.loads((C.OUTPUTS_DIR / f"stratified_check_{case}{tag}.json").read_text())
    reps = saved["config"]["reps"]
    args = argparse.Namespace(case=case, alpha1=-0.6, mask=0.25, real_rates=real_rates,
                              exclude_allocated=exclude_allocated)
    complete, decisions, spec, hcase, prev_cut = R.setup_case(args)
    acc = {k: [] for k in METRICS}
    check = None
    for seed in range(reps):
        masked = ev.mask_mnar(complete, decisions, args.mask, np.random.default_rng(seed))
        mi = (masked["R_Y"] == 1).to_numpy()
        true = masked["y_true"].to_numpy()
        sg = masked["subgroup"].astype(str).to_numpy()
        fill = np.full(len(masked), np.nanmean(masked["total_score"].to_numpy(float)[~mi]))
        y = R._finish(fill, mi, masked.index, spec)
        for k, v in score(y, masked, mi, true, sg, prev_cut).items():
            if k in acc:
                acc[k].append(float(v))
        if seed == 0:   # masks + scoring check against the saved run
            p = ev._impute_sklearn(masked, case=hcase, y_lo=spec.y_lo, y_hi=spec.y_hi,
                                   round_y=spec.round_y)
            mine = score(p, masked, mi, true, sg, prev_cut)["wasserstein"]
            ref = saved["per_rep"]["MICE_sklearn"]["wasserstein"][0]
            check = {"mice_seed0_recomputed": mine, "saved": ref, "ok": abs(mine - ref) < 1e-9}
    tq = stats.t.ppf(0.975, reps - 1)
    row = {"method": "Mean"}
    for k, a in acc.items():
        a = np.asarray(a, float)
        row[k] = float(np.nanmean(a))
        row[k + "_sd"] = float(np.nanstd(a, ddof=1))
        row[k + "_ci95"] = tq * row[k + "_sd"] / np.sqrt(reps)
    out = {"config": {"case": case, "tag": tag, "reps": reps, "real_rates": real_rates,
                      "exclude_allocated": exclude_allocated, "mask": args.mask,
                      "y_sd": float(complete["total_score"].astype(float).std()),
                      "y_min": float(complete["total_score"].min()),
                      "y_max": float(complete["total_score"].max()),
                      "method": "overall mean of the observed values, rounded/clipped as spec"},
           "check": check, "per_rep": {"Mean": acc}, "summary": [row]}
    path = C.OUTPUTS_DIR / f"mean_impute_{case}{tag}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"{case + tag:28s} reps {reps}  W {row['wasserstein']:.4f}  Wgrp {row['wasserstein_grp']:.4f}"
          f"  y_sd {out['config']['y_sd']:.3f}  check {'PASS' if check['ok'] else 'FAIL'}"
          f" ({check['mice_seed0_recomputed']:.6f} vs {check['saved']:.6f})", flush=True)
    return check["ok"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="case+tag to run, e.g. ess_jabkowski_mreal")
    only = ap.parse_args().only
    todo = [r for r in RUNS if not only or r[0] + r[1] in only]
    ok = []
    for r in todo:                 # the masks are read from the benchmark run, which must exist
        if not (C.OUTPUTS_DIR / f"stratified_check_{r[0]}{r[1]}.json").exists():
            print(f"skipped {r[0]}{r[1]}: run the benchmark for it first", flush=True)
            continue
        ok.append(run(*r))
    print("ALL CHECKS PASS" if all(ok) else "SOME CHECKS FAILED")
    sys.exit(0 if all(ok) else 1)
