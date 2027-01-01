"""Main benchmark driver: MGI against MICE and NARFCS on one case, replicate by replicate.

Each replicate r hides values with seed r (ev.mask_mnar), every method imputes the same
masked data, and run_gain_check.score scores it.

Methods
  ev._impute_all: MICE_sklearn, NARFCS (delta-adjusted MICE), MGI_no_weights (regular
      resampling), MGI_kadapt (reweighting), MGI_heckman_emp (level shift)
  MICE_onehot   pooled MICE, subgroup code one-hot encoded instead of one number
  MICE_strat    MICE fitted separately within each subgroup
  NARFCS_strat  the delta-adjusted MICE within each subgroup (its MAR draw, residual
                variance and alpha1 shift all per subgroup)
  <ref>_meanA1  the reference MGI variant told the MEAN alpha1 instead of each
                subgroup's own (only when alpha1 differs across subgroups)

Metrics: the full set of run_gain_check.score (W, per-subgroup W, RMSE, sd/mean/prev/
cov error, confusion counts) + per-subgroup W for every subgroup. Then, for the
reference MGI variant against every baseline, paired over replicates on W and
per-subgroup W: difference (baseline - ref, >0 = MGI better), 95% CI, ratio,
reps won, Wilcoxon p.

Check (exit 1 if it fails): every baseline imputes every masked row (no NaN left).

Run:
  python project/baselines/run_stratified_check.py --case ess --reps 32 --real-rates
  python project/baselines/run_stratified_check.py --case cps --reps 32
Output: project/outputs/stratified_check_<case><tag>.json

--real-rates      each subgroup hides its REAL non-response rate (outputs/real_rates.json,
                  written by experiments/real_rate_benchmark/real_rates.py) instead of
                  --mask; alpha1 unchanged. Output tag _mreal.
--exclude-allocated  ACS sub-cases only: build the evaluation frame from reporters
                  (FPINCP = 0), so no Census allocation is scored as truth. Tag _clean.
Both flags are shared by run_true_narfcs.py and run_deep_baselines.py (same masking).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "project"))
sys.path.insert(0, str(HERE))

from src import config as C, evaluation as ev, imputation as mgi  # noqa: E402
from run_gain_check import load_case, score  # noqa: E402  same loaders + metric set

DEFAULT_REF = {"phq9": "MGI_kadapt", "ess": "MGI_kadapt", "ess_jabkowski": "MGI_heckman_emp",
               "income": "MGI_kadapt", "acs": "MGI_kadapt",
               "cps": "MGI_kadapt",
               "acs_age": "MGI_kadapt", "acs_education": "MGI_kadapt",
               "acs_employment": "MGI_kadapt", "acs_worker": "MGI_kadapt"}
# ACS sub-cases: module, loader, decisions builder
ACS_SUB = {"acs_age": ("acs_age", "load_age_frame", "build_age_decisions"),
           "acs_education": ("acs_education", "load_education_frame", "build_education_decisions"),
           "acs_employment": ("acs_employment", "load_employment_frame", "build_employment_decisions"),
           "acs_worker": ("acs_worker", "load_worker_frame", "build_worker_decisions")}
CASES = list(DEFAULT_REF)
MODE = {"MGI_kadapt": "weighted_kadapt", "MGI_heckman_emp": "heckman_emp"}
NEW_BASELINES = ["MICE_onehot", "MICE_strat", "NARFCS_strat"]
METRICS = ["wasserstein", "wasserstein_grp", "rmse", "sd_err", "mean_err", "prev_err",
           "cov_err", "TP", "FP", "FN", "TN", "net_err_pct", "sec"]
MIN_GRP_MASKED = 5


def rate_suffix(mask: float) -> str:
    """File-name tag for the mask rate: '' at the default 25%, '_m10', '_m50', ... otherwise."""
    return "" if abs(mask - 0.25) < 1e-12 else f"_m{round(mask * 100):02d}"


REAL_RATES = C.OUTPUTS_DIR / "real_rates.json"
RATE_KEY = {"ess_jabkowski": "ess"}  # ESS frame: same countries, same real rates


def run_suffix(args) -> str:
    """rate_suffix plus the real-rate / clean-frame tags: '_mreal' replaces the rate tag
    with --real-rates; '_clean' is appended with --exclude-allocated."""
    s = "_mreal" if getattr(args, "real_rates", False) else rate_suffix(args.mask)
    return s + ("_clean" if getattr(args, "exclude_allocated", False) else "")


def add_rate_flags(ap) -> None:
    ap.add_argument("--real-rates", action="store_true",
                    help="hide each subgroup's real non-response rate (outputs/real_rates.json)")
    ap.add_argument("--exclude-allocated", action="store_true",
                    help="ACS sub-cases: evaluation frame from reporters only (FPINCP = 0)")


def apply_real_rates(case: str, decisions: dict, groups) -> dict:
    """Copy of decisions with target_rate = the subgroup's real non-response rate, which
    ev.mask_mnar uses in place of the common mask rate. alpha1 is left as it is.
    A frame subgroup the decisions do not list (phq9 lists only its 6 referred groups)
    is added as MAR (alpha1 0, k 1): every method already reads a missing entry as
    alpha1 0, so imputation is unchanged, while the mask now hides its real rate instead
    of the common --mask rate."""
    rates = json.loads(REAL_RATES.read_text())[case]["subgroups"]
    dec = json.loads(json.dumps(decisions))
    for g in groups:
        dec["subgroups"].setdefault(g, {"mechanism": "MAR", "k": 1.0, "alpha1": 0.0,
                                        "added_for_real_rate": True})
    lost = [g for g in dec["subgroups"] if g not in rates]
    if lost:
        raise SystemExit(f"no real rate for subgroups {lost} of {case} in {REAL_RATES}")
    for g, info in dec["subgroups"].items():
        info["target_rate"] = float(rates[g]["rate"])
    return dec


def setup_case(args):
    """load_any + the two optional flags; returns load_any's tuple."""
    complete, decisions, spec, hcase, prev_cut = load_any(
        args.case, args.alpha1, exclude_allocated=args.exclude_allocated)
    if args.real_rates:
        groups = sorted(complete["subgroup"].astype(str).unique())
        decisions = apply_real_rates(RATE_KEY.get(args.case, args.case), decisions, groups)
    return complete, decisions, spec, hcase, prev_cut


def load_any(case: str, alpha1: float, exclude_allocated: bool = False):
    """run_gain_check.load_case plus the PIR, ACS and CPS cases. Returns the evaluation frame
    (complete cases), the decisions (alpha1 per subgroup), the imputation spec, the harness
    case name and the prevalence cut. exclude_allocated (ACS sub-cases only): drop Census
    allocations before sampling."""
    if exclude_allocated and case not in ACS_SUB:
        raise SystemExit("--exclude-allocated applies to the ACS sub-cases only "
                         "(the other frames already keep reporters only)")
    if case == "income":
        from src import income
        df = income.load_income_frame()
        complete = df[(df["R_Y"] == 0) & df["total_score"].notna() & df["educ"].notna()].copy()
        decisions = json.loads((C.OUTPUTS_DIR / "hitl_decisions_income.json").read_text())
        return complete, decisions, mgi.INCOME_SPEC, "income", 2.0
    if case == "acs":
        from src import acs, case_config
        df = acs.load_acs_frame()
        complete = df[(df["R_Y"] == 0) & df["educ"].notna()].copy()
        decisions = json.loads((C.OUTPUTS_DIR / "hitl_decisions_acs.json").read_text())
        return complete, decisions, mgi.ACS_SPEC, "acs", case_config.acs_cut(df)
    if case == "cps":
        from src import cps
        df = cps.load_cps_frame()
        complete = df[(df["R_Y"] == 0) & df["total_score"].notna() & df["educ"].notna()].copy()
        decisions = json.loads((C.OUTPUTS_DIR / "hitl_decisions_cps.json").read_text())
        return complete, decisions, mgi.CPS_SPEC, "cps", float(np.log(C.CPS_LOW_WAGE_CUT))
    if case in ACS_SUB:
        import importlib
        mod, loader, builder = ACS_SUB[case]
        M = importlib.import_module(f"src.{mod}")
        complete = getattr(M, loader)(exclude_allocated=exclude_allocated)
        decisions = getattr(M, builder)(complete)
        return complete, decisions, mgi.ACS_MULTI_SPEC, "acs_multi", 10.0
    return load_case(case, alpha1)


# --------------------------------------------------------------------------- baselines
def _finish(y, miss, index, spec) -> pd.Series:
    y = np.clip(np.round(y) if spec.round_y else y, spec.y_lo, spec.y_hi)
    out = pd.Series(np.nan, index=index)
    out[miss] = y[miss]
    return out


def _onehot_design(masked, case):
    """ev._design_matrix with the subgroup code one-hot encoded; y stays last."""
    X, miss = ev._design_matrix(masked, case)
    X = pd.get_dummies(X, columns=["race"], prefix="g", drop_first=True, dtype=float)
    return X[[c for c in X.columns if c != "y"] + ["y"]], miss


def mice_onehot(masked, case, spec) -> pd.Series:
    X, miss = _onehot_design(masked, case)
    # same imputer settings as ev._impute_sklearn
    imp = IterativeImputer(max_iter=1, random_state=0, sample_posterior=True)
    return _finish(imp.fit_transform(X)[:, -1], miss, masked.index, spec)


def stratified(fn, masked) -> pd.Series:
    """Apply fn(sub_frame, k) to each subgroup's rows separately and stitch back."""
    out = pd.Series(np.nan, index=masked.index)
    for k, (_, idx) in enumerate(masked.groupby("subgroup", dropna=False).groups.items()):
        sub = masked.loc[idx]
        if (sub["R_Y"] == 1).any():
            out.loc[idx] = fn(sub, k).reindex(idx)
    return out


def new_baselines(masked, decisions, case, spec, seed) -> dict:
    common = dict(case=case, y_lo=spec.y_lo, y_hi=spec.y_hi, round_y=spec.round_y)
    return {
        "MICE_onehot": lambda: mice_onehot(masked, case, spec),
        "MICE_strat": lambda: stratified(
            lambda sub, k: ev._impute_sklearn(sub, **common), masked),
        "NARFCS_strat": lambda: stratified(
            lambda sub, k: ev._impute_narfcs(sub, decisions, seed=seed * 1000 + k, **common),
            masked),
    }


def mean_a1_decisions(decisions):
    """Every MNAR subgroup gets the mean of the non-zero alpha1 (as in ess/06)."""
    a1 = [i.get("alpha1", 0.0) for i in decisions["subgroups"].values()]
    nz = [v for v in a1 if v != 0]
    if not nz or np.ptp(nz) == 0:
        return None, 0.0
    dm = json.loads(json.dumps(decisions))
    m = float(np.mean(nz))
    for info in dm["subgroups"].values():
        if info.get("alpha1", 0.0) != 0:
            info["alpha1"] = m
    return dm, m


def group_ws(full, true, sg, mi) -> dict:
    return {str(g): float(ev._wasserstein(full[(sg == g) & ~np.isnan(full)], true[sg == g]))
            for g in np.unique(sg) if ((sg == g) & mi).sum() >= MIN_GRP_MASKED}


# --------------------------------------------------------------------------- report
def paired(acc, ref, other, metric):
    a = np.asarray(acc[other][metric], float)
    b = np.asarray(acc[ref][metric], float)
    diff = a - b
    n = len(diff)
    ci = stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    try:
        p = float(stats.wilcoxon(a, b).pvalue) if n >= 6 and np.any(diff != 0) else np.nan
    except ValueError:
        p = np.nan
    return {"baseline": other, "metric": metric, "baseline_mean": float(a.mean()),
            "ref_mean": float(b.mean()), "diff": float(diff.mean()), "diff_ci95": float(ci),
            "ratio": float(a.mean() / b.mean()), "ref_wins": int((diff > 0).sum()),
            "n": n, "wilcoxon_p": p}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--case", default="ess", choices=CASES)
    ap.add_argument("--reps", type=int, default=32)
    ap.add_argument("--mask", type=float, default=0.25)
    ap.add_argument("--alpha1", type=float, default=-0.6, help="ess_jabkowski only")
    ap.add_argument("--ref", default=None, help="reference MGI variant (default per case)")
    add_rate_flags(ap)
    args = ap.parse_args()
    ref = args.ref or DEFAULT_REF[args.case]

    complete, decisions, spec, hcase, prev_cut = setup_case(args)
    dec_mean, a1_mean = mean_a1_decisions(decisions)
    mean_name = f"{ref}_meanA1"
    methods = (["MICE_sklearn", "MICE_onehot", "MICE_strat", "NARFCS", "NARFCS_strat"]
               + [m for m in ev.METHODS if m.startswith("MGI")]
               + ([mean_name] if dec_mean else []))
    print(f"case={args.case}  complete={len(complete)}  subgroups="
          f"{complete['subgroup'].nunique()}  reps={args.reps}  "
          f"mask={'real' if args.real_rates else args.mask}  ref={ref}"
          + (f"  mean alpha1={a1_mean:.3f}" if dec_mean else "  (alpha1 uniform: no meanA1 arm)"),
          flush=True)

    acc = {m: {k: [] for k in METRICS} for m in methods}
    grp = {m: [] for m in methods}
    unfilled = {m: 0 for m in NEW_BASELINES}

    for seed in range(args.reps):
        t_rep = time.time()
        rng = np.random.default_rng(seed)
        masked = ev.mask_mnar(complete, decisions, args.mask, rng)
        mi = (masked["R_Y"] == 1).to_numpy()
        true = masked["y_true"].to_numpy()
        sg = masked["subgroup"].astype(str).to_numpy()

        t0 = time.time()
        preds = ev._impute_all(masked, decisions, seed, spec, hcase)
        dt = (time.time() - t0) / len(preds)
        timed = {name: (y, dt) for name, y in preds.items()}
        for name, make in new_baselines(masked, decisions, hcase, spec, seed).items():
            t0 = time.time()
            y = make()
            timed[name] = (y, time.time() - t0)
            unfilled[name] += int(np.isnan(y.to_numpy()[mi]).sum())
        if dec_mean:
            t0 = time.time()
            y = mgi.impute(masked.drop(columns=["y_true"]), dec_mean, seed=seed,
                           mnar_mode=MODE[ref], spec=spec)["y_imputed"]
            timed[mean_name] = (y, time.time() - t0)

        for name in methods:
            y, sec = timed[name]
            for k, v in score(y, masked, mi, true, sg, prev_cut).items():
                acc[name][k].append(v)
            acc[name]["sec"].append(sec)
            full = true.copy()
            full[mi] = y.to_numpy()[mi]
            grp[name].append(group_ws(full, true, sg, mi))

        a = acc
        print(f"rep {seed + 1}/{args.reps} ({time.time() - t_rep:.0f}s)  W_grp: "
              f"{ref} {a[ref]['wasserstein_grp'][-1]:.3f} | MICE_strat "
              f"{a['MICE_strat']['wasserstein_grp'][-1]:.3f} | NARFCS_strat "
              f"{a['NARFCS_strat']['wasserstein_grp'][-1]:.3f}", flush=True)

    # ---- summary ----------------------------------------------------------------
    n = args.reps
    tq = stats.t.ppf(0.975, n - 1) if n > 1 else np.nan
    rows = []
    for m in methods:
        row = {"method": m}
        for k in METRICS:
            v = np.asarray(acc[m][k], float)
            row[k] = float(v.mean())
            row[k + "_ci95"] = float(tq * v.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
        rows.append(row)
    table = pd.DataFrame(rows)

    comps = [paired(acc, ref, o, metric) for metric in ("wasserstein_grp", "wasserstein")
             for o in methods if o != ref and not o.startswith("MGI_")] + \
            ([paired(acc, ref, mean_name, metric)
              for metric in ("wasserstein_grp", "wasserstein")] if dec_mean else [])
    comp = pd.DataFrame(comps)

    a1_of = {str(k): v.get("alpha1", 0.0) for k, v in decisions["subgroups"].items()}
    per_group = pd.DataFrame({m: pd.DataFrame(grp[m]).mean() for m in
                              [ref, "MICE_strat", "NARFCS_strat"]})
    per_group.insert(0, "alpha1", [a1_of.get(g, 0.0) for g in per_group.index])
    per_group = per_group.sort_values("alpha1", ascending=False)
    base_cols = ["MICE_strat", "NARFCS_strat"]
    per_group["ref_best"] = per_group[ref] < per_group[base_cols].min(axis=1)

    # ---- checks -----------------------------------------------------------------
    checks = {"filled": {"ok": sum(unfilled.values()) == 0, "unfilled_cells": unfilled}}

    # ---- print ------------------------------------------------------------------
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")
    cols = ["wasserstein", "wasserstein_grp", "rmse", "sd_err", "mean_err", "prev_err",
            "cov_err", "sec"]
    print(f"\n== mean over {n} reps ==")
    print(table[["method"] + cols].to_string(index=False))
    print(f"\n== paired vs {ref} (diff = baseline - {ref}; > 0 means {ref} is better) ==")
    show = comp.copy()
    show["diff"] = [f"{d:+.4f} +/- {c:.4f}" for d, c in zip(comp["diff"], comp["diff_ci95"])]
    show["ref_wins"] = [f"{w}/{k}" for w, k in zip(comp["ref_wins"], comp["n"])]
    print(show[["metric", "baseline", "baseline_mean", "ref_mean", "diff", "ratio",
                "ref_wins", "wilcoxon_p"]].to_string(index=False))
    print(f"\n== per-subgroup W (mean over reps), sorted by alpha1 ==")
    print(per_group.to_string())
    print(f"{ref} best in {int(per_group['ref_best'].sum())}/{len(per_group)} subgroups")
    print("\n== checks ==")
    print(f"filled         : {'PASS' if checks['filled']['ok'] else 'FAIL'}  {unfilled}")

    out = C.OUTPUTS_DIR / f"stratified_check_{args.case}{run_suffix(args)}.json"
    out.write_text(json.dumps({
        "config": {**vars(args), "ref": ref, "n_complete": int(len(complete)),
                   "alpha1_by_group": {str(g): i.get("alpha1", 0.0) for g, i in decisions["subgroups"].items()},
                   "target_rate": ({str(g): i["target_rate"] for g, i in decisions["subgroups"].items()}
                                   if args.real_rates else None),
                   "prev_cut": float(prev_cut), "mean_alpha1": a1_mean,
                   "min_grp_masked": MIN_GRP_MASKED},
        "summary": table.to_dict(orient="records"),
        "paired_vs_ref": comps,
        "per_group_w": per_group.reset_index(names="subgroup").to_dict(orient="records"),
        "per_rep": acc, "per_rep_group_w": grp, "checks": checks,
    }, indent=2, default=float))
    print(f"\nwritten: {out}")
    sys.exit(1 if checks["filled"]["ok"] is False else 0)


if __name__ == "__main__":
    main()
