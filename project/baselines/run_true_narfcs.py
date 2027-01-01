"""True NARFCS on every case: R mice, method "mnar.norm" (baselines/narfcs/narfcs_mice.R).

This is the published procedure (Tompsett et al. 2018), unlike ev._impute_narfcs, our
delta-adjusted MICE. What we still have to supply is delta, which NARFCS leaves to the
analyst. Main result (grid factor c = 1): delta derived from the same alpha1 MGI gets,
per subgroup,
    delta_g = alpha1_g * sigma2_g,
sigma2_g = variance, within subgroup g, of the observed-row residuals of the pooled
imputation regression (the exponential-tilt identity, per group). The subgroup-varying
delta enters through mice's ums/umx term, which the published specification allows.
Sensitivity grid: delta = c * delta_g for c in GRID (c = 0 is MAR; NARFCS is meant to be
read over such a grid). The best c in hindsight is an oracle, reported as an upper bound.

Each replicate: M = 5 imputations; every metric is computed on each completed dataset and
averaged over the M. Masking is identical to run_stratified_check.py (same seeds), so the
results pair with every other method's table. Imputed values get the same clip/round as
the other baselines (spec.y_lo / y_hi / round_y).

Resumable: replicates are appended to outputs/true_narfcs_logs/<case>.jsonl.
At a mask rate other than 0.25, log and output names get the _m<pct> tag (rate_suffix).

Run:
  python project/baselines/run_true_narfcs.py --case phq9 --reps 50 --real-rates
Output: project/outputs/true_narfcs_<case><tag>.json (tag as in run_stratified_check.py)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
sys.path.insert(0, str(HERE))

from src import config as C, evaluation as ev  # noqa: E402
from run_gain_check import score  # noqa: E402
from run_stratified_check import CASES, add_rate_flags, run_suffix, setup_case  # noqa: E402

R_SCRIPT = HERE / "narfcs" / "narfcs_mice.R"
GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
M = 5
METRICS = ["wasserstein", "wasserstein_grp", "rmse", "sd_err", "mean_err", "prev_err", "cov_err"]
LOG_DIR = C.OUTPUTS_DIR / "true_narfcs_logs"


def deltas(X: pd.DataFrame, miss, sg, decisions) -> np.ndarray:
    """Per-row delta_g = alpha1_g * Var(observed residuals in g) from the pooled OLS."""
    y = X["y"].to_numpy(float)
    P = X.drop(columns="y").to_numpy(float)
    obs = ~miss & ~np.isnan(y)
    A = np.column_stack([np.ones(len(P)), P])
    beta, *_ = np.linalg.lstsq(A[obs], y[obs], rcond=None)
    res = y - A @ beta
    a1 = {str(k): v.get("alpha1", 0.0) for k, v in decisions["subgroups"].items()}
    d = np.zeros(len(y))
    for g in np.unique(sg):
        rows = sg == g
        r = res[rows & obs]
        var = float(np.var(r)) if len(r) > 1 else float(np.var(res[obs]))
        d[rows] = a1.get(g, 0.0) * var
    return d


def run_r(X, dlt, seed, workdir) -> pd.DataFrame:
    inp, out = Path(workdir) / "in.csv", Path(workdir) / "out.csv"
    X.assign(dlt=dlt).to_csv(inp, index=False)
    for attempt in range(10):                      # fork can be refused (EAGAIN), retry
        try:
            r = subprocess.run(["Rscript", str(R_SCRIPT), str(inp), str(out), str(M),
                                str(seed), ",".join(map(str, GRID))],
                               capture_output=True, text=True, timeout=3600)
            break
        except BlockingIOError:
            time.sleep(min(30 * 2 ** attempt, 600))
    else:
        raise RuntimeError("could not start Rscript (process table full)")
    if r.returncode != 0:
        raise RuntimeError(f"R failed:\n{r.stderr[-2000:]}")
    return pd.read_csv(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--case", required=True, choices=CASES)
    ap.add_argument("--reps", type=int, default=32)
    ap.add_argument("--mask", type=float, default=0.25)
    ap.add_argument("--alpha1", type=float, default=-0.6, help="ess_jabkowski only")
    add_rate_flags(ap)
    args = ap.parse_args()

    complete, decisions, spec, hcase, prev_cut = setup_case(args)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = LOG_DIR / f"{args.case}{run_suffix(args)}.jsonl"
    done = {json.loads(l)["seed"]: json.loads(l) for l in log.read_text().splitlines()} \
        if log.exists() else {}
    print(f"case={args.case} complete={len(complete)} reps={args.reps} M={M} "
          f"grid={GRID} already done={len(done)}", flush=True)

    for seed in range(args.reps):
        if seed in done:
            continue
        t0 = time.time()
        rng = np.random.default_rng(seed)
        masked = ev.mask_mnar(complete, decisions, args.mask, rng)
        mi = (masked["R_Y"] == 1).to_numpy()
        true = masked["y_true"].to_numpy()
        sg = masked["subgroup"].astype(str).to_numpy()
        X, miss = ev._design_matrix(masked, hcase)
        dlt = deltas(X, miss, sg, decisions)
        with tempfile.TemporaryDirectory() as tmp:
            imp = run_r(X, dlt, seed, tmp)
        rec = {"seed": seed, "grid": {}}
        for cf in GRID:
            per_m = []
            for m in range(1, M + 1):
                col = f"c{cf:g}_m{m}"
                vals = np.full(len(masked), np.nan)
                vals[miss] = imp[col].to_numpy(float)
                vals = np.clip(np.round(vals) if spec.round_y else vals, spec.y_lo, spec.y_hi)
                y = pd.Series(vals, index=masked.index)
                per_m.append(score(y, masked, mi, true, sg, prev_cut))
            rec["grid"][f"{cf:g}"] = {k: float(np.mean([p[k] for p in per_m])) for k in METRICS}
        with log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        done[seed] = rec
        g1 = rec["grid"]["1"]
        print(f"rep {seed + 1}/{args.reps} ({time.time() - t0:.0f}s)  c=1: W {g1['wasserstein']:.3f} "
              f"Wgrp {g1['wasserstein_grp']:.3f}", flush=True)

    recs = [done[s] for s in range(args.reps)]
    n = len(recs)
    tq = stats.t.ppf(0.975, n - 1) if n > 1 else np.nan
    summary = []
    for cf in GRID:
        row = {"c": cf}
        for k in METRICS:
            v = np.array([r["grid"][f"{cf:g}"][k] for r in recs])
            row[k] = float(v.mean())
            row[k + "_ci95"] = float(tq * v.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
        summary.append(row)
        print(f"c={cf:<5g} W {row['wasserstein']:.4f}±{row['wasserstein_ci95']:.4f}  "
              f"Wgrp {row['wasserstein_grp']:.4f}  RMSE {row['rmse']:.3f}", flush=True)
    best = {k: min(summary, key=lambda r: r[k])["c"] for k in ("wasserstein", "wasserstein_grp")}
    out = C.OUTPUTS_DIR / f"true_narfcs_{args.case}{run_suffix(args)}.json"
    out.write_text(json.dumps({
        "config": {"case": args.case, "reps": n, "mask": args.mask, "M": M, "grid": GRID,
                   "real_rates": args.real_rates, "exclude_allocated": args.exclude_allocated,
                   "delta": "c * alpha1_g * Var(observed residuals in g), pooled OLS",
                   "implementation": "R mice mnar.norm, ums='0+1*dlt', maxit=1",
                   "masking": "identical to stratified_check (same seeds)"},
        "summary": summary, "best_c_oracle": best}, indent=1))
    print(f"written: {out}  (best c in hindsight: {best})")


if __name__ == "__main__":
    main()
