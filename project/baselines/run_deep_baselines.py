"""Deep / non-parametric baselines on every case: GAIN, MissForest, OT (Sinkhorn), not-MIWAE.

Same masking as run_stratified_check.py (seed s -> np.random.default_rng(s) ->
ev.mask_mnar(complete, decisions, mask, rng)), so every replicate here is PAIRED with the
same replicate in outputs/stratified_check_<case>.json and the two tables can be merged.
Scored with run_gain_check.score (W, per-subgroup W, RMSE, sd/mean/prev/cov error, ...).

Resumable: each finished replicate is appended to outputs/deep_baselines_logs/<case>.jsonl
and skipped on restart (a method missing from a logged replicate is run and the log
rewritten). --methods runs a subset; at a mask rate other than 0.25, log and output names
get the _m<pct> tag (rate_suffix). A method that raises on a replicate is recorded as failed (NaN) and
the run continues. `collapsed` counts replicates whose imputations are (near-)constant --
the GAIN dead-network failure seen on ESS seeds 9 and 16.

Run:
  python project/baselines/run_deep_baselines.py --case ess --reps 32 --real-rates
Output: project/outputs/deep_baselines_<case><tag>.json (tag as in run_stratified_check.py)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
sys.path.insert(0, str(HERE))

from src import config as C, evaluation as ev  # noqa: E402
from run_gain_check import score  # noqa: E402
from run_stratified_check import CASES, add_rate_flags, run_suffix, setup_case  # noqa: E402

DEEP = ["GAIN", "MissForest", "OT", "notMIWAE"]
METRICS = ["wasserstein", "wasserstein_grp", "rmse", "sd_err", "mean_err", "prev_err",
           "cov_err", "sec"]
LOG_DIR = C.OUTPUTS_DIR / "deep_baselines_logs"


FORK_RETRIES = 10   # BlockingIOError (EAGAIN) = per-user process table momentarily full


def impute(name, masked, spec, hcase, seed):
    """Retry when the OS refuses to fork (not-MIWAE runs in a subprocess). Seen on income
    reps 30 and 42-49: EAGAIN in <0.03 s, i.e. the per-user process limit
    (kern.maxprocperuid) was hit by other processes -- not a not-MIWAE error."""
    for attempt in range(FORK_RETRIES):
        try:
            return _impute(name, masked, spec, hcase, seed)
        except BlockingIOError:
            if attempt == FORK_RETRIES - 1:
                raise
            wait = min(30 * 2 ** attempt, 600)
            print(f"  {name}: fork refused (EAGAIN), retry {attempt + 1} in {wait}s", flush=True)
            time.sleep(wait)


def _impute(name, masked, spec, hcase, seed):
    common = dict(case=hcase, y_lo=spec.y_lo, y_hi=spec.y_hi, round_y=spec.round_y)
    if name == "GAIN":
        return ev._impute_gain(masked, iterations=3000, seed=seed, **common)
    if name == "MissForest":
        return ev._impute_missforest(masked, seed=seed, **common)
    if name == "OT":
        return ev._impute_ot(masked, niter=3000, seed=seed, **common)
    if name == "notMIWAE":
        return ev._impute_notmiwae(masked, max_iter=5000, seed=seed, **common)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--case", required=True, choices=CASES)
    ap.add_argument("--reps", type=int, default=32)
    ap.add_argument("--mask", type=float, default=0.25)
    ap.add_argument("--alpha1", type=float, default=-0.6, help="ess_jabkowski only")
    ap.add_argument("--retry-failed", action="store_true",
                    help="re-run only the (seed, method) pairs logged with an error")
    ap.add_argument("--methods", nargs="+", choices=DEEP, default=DEEP,
                    help="subset of the deep baselines to run (default: all four)")
    add_rate_flags(ap)
    args = ap.parse_args()
    methods = [n for n in DEEP if n in args.methods]

    complete, decisions, spec, hcase, prev_cut = setup_case(args)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = LOG_DIR / f"{args.case}{run_suffix(args)}.jsonl"
    done = {}
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            done[r["seed"]] = r
    print(f"case={args.case} complete={len(complete)} reps={args.reps} "
          f"already done={len(done)}", flush=True)

    retried = 0
    for seed in range(args.reps):
        # a method runs if this seed has no record of it yet (or, with --retry-failed, if its
        # record is an error); with all four already logged this is the old behaviour
        have = done[seed]["methods"] if seed in done else {}
        todo = [n for n in methods
                if n not in have or (args.retry_failed and "error" in have[n])]
        if not todo:
            continue
        t_rep = time.time()
        rng = np.random.default_rng(seed)
        masked = ev.mask_mnar(complete, decisions, args.mask, rng)
        mi = (masked["R_Y"] == 1).to_numpy()
        true = masked["y_true"].to_numpy()
        sg = masked["subgroup"].astype(str).to_numpy()
        rec = done.get(seed, {"seed": seed, "methods": {}})
        for name in todo:
            t0 = time.time()
            try:
                y = impute(name, masked, spec, hcase, seed)
                imp = y.to_numpy()[mi]
                m = score(y, masked, mi, true, sg, prev_cut)
                m = {k: float(v) for k, v in m.items()}
                m["sec"] = time.time() - t0
                m["collapsed"] = bool(np.nanstd(imp) < 1e-6)
                m["unfilled"] = int(np.isnan(imp).sum())
            except Exception as exc:  # recorded, run continues
                m = {"error": f"{type(exc).__name__}: {str(exc)[-300:]}",
                     "sec": time.time() - t0}
            rec["methods"][name] = m
        if seed in done:      # retried methods: rewrite the log with the updated record
            done[seed] = rec
            retried += 1
            log.write_text("".join(json.dumps(done[s]) + "\n" for s in sorted(done)))
        else:
            with log.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            done[seed] = rec
        w = {n: rec["methods"][n].get("wasserstein", float("nan")) for n in methods}
        print(f"rep {seed + 1}/{args.reps} ({time.time() - t_rep:.0f}s)  W: "
              + " | ".join(f"{n} {v:.3f}" for n, v in w.items()), flush=True)

    if args.retry_failed:
        print(f"retried failed methods on {retried} replicate(s)", flush=True)

    # ---- summary over the requested reps -------------------------------------------
    recs = [done[s] for s in range(args.reps)]
    rows = []
    for name in methods:
        ok = [r["methods"][name] for r in recs if "error" not in r["methods"][name]]
        row = {"method": name, "n_ok": len(ok), "n_failed": len(recs) - len(ok),
               "collapsed": sum(m["collapsed"] for m in ok),
               "unfilled": sum(m["unfilled"] for m in ok)}
        for k in METRICS:
            v = np.array([m[k] for m in ok], float)
            v = v[~np.isnan(v)]
            row[k] = float(v.mean()) if len(v) else float("nan")
            row[k + "_ci95"] = (float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1)
                                      / np.sqrt(len(v))) if len(v) > 1 else float("nan"))
        rows.append(row)
        print(f"{name:11s} W {row['wasserstein']:.4f}±{row['wasserstein_ci95']:.4f}  "
              f"Wgrp {row['wasserstein_grp']:.4f}  RMSE {row['rmse']:.3f}  "
              f"ok {row['n_ok']}/{len(recs)}  collapsed {row['collapsed']}", flush=True)
    out = C.OUTPUTS_DIR / f"deep_baselines_{args.case}{run_suffix(args)}.json"
    out.write_text(json.dumps({
        "config": {"case": args.case, "reps": args.reps, "mask": args.mask, "methods": methods,
                   "real_rates": args.real_rates, "exclude_allocated": args.exclude_allocated,
                   "n_complete": int(len(complete)), "prev_cut": float(prev_cut),
                   "masking": "identical to stratified_check (same seeds)"},
        "summary": rows}, indent=1))
    print(f"written: {out}")


if __name__ == "__main__":
    main()
