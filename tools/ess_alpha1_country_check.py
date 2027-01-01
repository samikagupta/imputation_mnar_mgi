"""Per-country check: the 'true' alpha1 used by the alpha1_direction experiment (ESS case,
rate-anchored formula in src/ess.py) against what each country's observed data say.

For each of the 22 usable ESS Round 4 countries (Y = hinctnta decile, 77/88/99 = missing):
  - hincfel gradient: % income missing among "living comfortably" vs "difficult / very difficult"
  - proxy pattern-mixture (Andridge & Little 2011, phi form of Little et al. 2020): proxy for the
    decile fitted on reporters (hincfel, education, age, sex, household size, activity, domicile),
    gap between non-reporters' and reporters' predicted decile, and the alpha1 implied at phi = 1
    (nonresponse depends on income only; phi = 0 gives alpha1 = 0). The phi = 1 shift is turned
    into alpha1 by tilting the country's reporter decile distribution. 95% CI by bootstrap.
The true alpha1 is not identified; [0, alpha1(phi=1)] is the range the proxy supports when
phi is in [0, 1]. Output: project/outputs/ess_alpha1_country_check.csv
Run: python tools/ess_alpha1_country_check.py
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/project")
from src import ess  # noqa: E402

NAMES = {"BE": "Belgium", "CH": "Switzerland", "CZ": "Czech Republic", "DE": "Germany",
         "DK": "Denmark", "EE": "Estonia", "ES": "Spain", "GB": "United Kingdom", "GR": "Greece",
         "HR": "Croatia", "HU": "Hungary", "IE": "Ireland", "IL": "Israel", "LV": "Latvia",
         "NL": "Netherlands", "PL": "Poland", "PT": "Portugal", "RO": "Romania", "RU": "Russia",
         "SI": "Slovenia", "TR": "Turkey", "UA": "Ukraine"}
B = 300
rng = np.random.default_rng(0)

# the ESS benchmark's alpha1 per country (the same 22 countries; also fixes the bootstrap order)
a1_exp = {c: float(v) for c, v in ess.estimate_alpha1_by_country(ess.load_ess_frame()).items()}

cols = ["cntry", "hinctnta", "hincfel", "eduyrs", "agea", "gndr", "hhmmb", "mnactic", "domicil"]
raw = pd.read_csv(f"{ROOT}/data/ess/ESS4.csv", usecols=cols, low_memory=False)
d0 = raw[raw.cntry.isin(a1_exp)].copy()
d0["agea"] = d0.agea.mask(d0.agea > 120)
d0["eduyrs"] = d0.eduyrs.mask(d0.eduyrs > 40)
d0 = d0[(d0.agea >= 15) & d0.eduyrs.notna()].copy()        # same filter as ess.load_ess_frame
d0["miss"] = d0.hinctnta.isin([77, 88, 99])
d0["y"] = d0.hinctnta.where(~d0.miss)
d0["feel"] = d0.hincfel.where(d0.hincfel.between(1, 4))


def design(d):
    X = pd.get_dummies(d[["feel", "mnactic", "domicil"]].astype("category"), dummy_na=True, dtype=float)
    X["eduyrs"] = d.eduyrs
    X["age"] = d.agea
    X["age2"] = d.agea ** 2
    X["female"] = (d.gndr == 2).astype(float)
    X["hhmmb"] = d.hhmmb.where(d.hhmmb < 30).fillna(d.hhmmb.median())
    X.insert(0, "const", 1.0)
    return X.to_numpy(float)


def a1_tilt(vals, f, target):
    lo, hi = -3.0, 3.0
    for _ in range(70):
        m = (lo + hi) / 2
        w = f * np.exp(m * vals)
        if (w * vals).sum() / w.sum() < target:
            lo = m
        else:
            hi = m
    return (lo + hi) / 2


def ppma(X, y, r):
    beta, *_ = np.linalg.lstsq(X[r], y[r], rcond=None)
    xp = X @ beta
    rho = np.corrcoef(xp[r], y[r])[0, 1]
    sxx, syy = xp[r].var(ddof=1), y[r].var(ddof=1)
    gap = xp[~r].mean() - xp[r].mean()
    mnr1 = y[r].mean() + (1 / rho) * np.sqrt(syy / sxx) * gap      # phi = 1: g = 1 / rho
    mnr05 = y[r].mean() + np.sqrt(syy / sxx) * gap                  # phi = 0.5: g = 1
    vals, cnt = np.unique(y[r], return_counts=True)
    f = cnt / cnt.sum()
    return gap / np.sqrt(syy), a1_tilt(vals, f, mnr1), rho ** 2, a1_tilt(vals, f, mnr05)


rows = []
for c in sorted(a1_exp, key=lambda k: a1_exp[k]):
    d = d0[d0.cntry == c].reset_index(drop=True)
    X, y, r = design(d), d.y.to_numpy(float), (~d.miss).to_numpy()
    gap_sd, a1_phi1, r2, a1_phi05 = ppma(X, y, r)
    boot = []
    for _ in range(B):
        i = rng.integers(0, len(d), len(d))
        boot.append(ppma(X[i], y[i], r[i])[1])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    comf = d.loc[d.feel == 1, "miss"].mean()
    hard = d.loc[d.feel.isin([3, 4]), "miss"].mean()
    rows.append({"code": c, "country": NAMES[c], "n": len(d), "pct_missing": 100 * d.miss.mean(),
                 "alpha1_experiment": a1_exp[c], "proxy_R2": r2, "proxy_gap_sd": gap_sd,
                 "alpha1_phi05": a1_phi05, "alpha1_phi1": a1_phi1, "alpha1_phi1_lo": lo, "alpha1_phi1_hi": hi,
                 "pct_miss_comfortable": 100 * comf, "pct_miss_difficult": 100 * hard})

out = pd.DataFrame(rows)
out.to_csv(f"{ROOT}/project/outputs/ess_alpha1_country_check.csv", index=False)
pd.set_option("display.width", 200)
print(out.round(3).to_string(index=False))
sig = np.where(out.alpha1_phi1_lo > 0, "+", np.where(out.alpha1_phi1_hi < 0, "-", "0"))
print("\nsign of alpha1(phi=1) distinguishable from 0:", dict(zip(out.code, sig)))
print("Spearman(experiment alpha1, alpha1 phi=1) =",
      round(out[["alpha1_experiment", "alpha1_phi1"]].corr(method="spearman").iloc[0, 1], 3))
print("Spearman(experiment alpha1, % missing) =",
      round(out[["alpha1_experiment", "pct_missing"]].corr(method="spearman").iloc[0, 1], 3))
