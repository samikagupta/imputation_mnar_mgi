# Mechanism-Guided Imputation: Imputing Data for Missing Not at Random

Code and saved results for the paper *Mechanism-Guided Imputation: Imputing Data for Missing
Not at Random*.

## Abstract

Resolving missing values is a critical step in data cleaning. Imputation is typically used for this purpose, and tends to work well if the missing values are missing at random. However, missingness in data is often due to causes that make it not random. Imputation of values missing not at random (MNAR) is a much more demanding task as it attempts to identify and address human behaviors such as non-response. In this paper, we develop a method to handle MNAR with the help of just a little input from an expert, based on our observation that MNAR is typically based on membership in some subgroup. We show that a generalized statement from the expert of the group’s impact to non-response is enough for high quality imputation, even allowing for a large margin of error in the expert's statement.

## The method

Mechanism-Guided Imputation (MGI) is a pipeline for imputing a variable whose values go
missing *because of the values themselves* (self-masking, a form of missing-not-at-random).
The strength and direction of self-masking cannot be estimated from the observed data, so MGI
asks a domain expert for it and uses the answer to correct the imputations:

1. **Elicit.** For each subgroup *g*, the expert gives a self-masking coefficient α₁,g: its
   sign says which tail of the distribution goes missing, its size how strongly.
2. **Shape.** The shape of the missingness (rising, falling, U-shaped, flat) is diagnosed
   from the data, using the missingness rate across deciles of the predicted value μ(X).
3. **Correct.** A recommender uses the shape and α₁,g to pick one correction to the
   imputation model (predicted value μ(X) plus an observed residual drawn within the subgroup):
   **Reweighting** (residuals drawn with weights from the self-masking model, spread
   rescaled), **Level shift** (a per-subgroup shift of the predicted value), or
   **Regular resampling** (uniform draw, no correction).
4. **Evaluate.** Values are hidden from complete data under a known mechanism, then the
   imputations are scored with the Wasserstein-1 distance to the true values, on the whole
   dataset and within each subgroup.

## Repository layout

```
project/src/            the method and the datasets (a library: no experiments here)
  imputation.py         MGI: impute(df, decisions, mnar_mode=...)
  recommender.py        shape diagnosis (diagnose_shape) and correction choice (recommend)
  evaluation.py         masking (mask_mnar), baselines, metrics
  config.py, case_config.py, <dataset>.py    paths, loaders, per-dataset settings
project/baselines/      experiment drivers + baseline code
  run_stratified_check.py   MGI, MICE and NARFCS (delta-adjusted), pooled and per subgroup
  run_true_narfcs.py        NARFCS via R mice (narfcs/narfcs_mice.R)
  run_deep_baselines.py     GAIN, MissForest, not-MIWAE, OT imputer
  run_gain_check.py         case loaders and the metric set shared by all drivers
project/experiments/
  real_rate_benchmark/  the main benchmark: run.sh, the real non-response rates, mean imputation
  alpha1_direction/     the ESS country experiment (Russia)
project/outputs/        the elicited alpha per subgroup (hitl_decisions*.json); results are written here
project/notebooks/      ess_russia.ipynb: the ESS analyses (Russia, then all 22 countries), end to end
tools/                  data download and preparation, the ESS alpha range, the ESS figures
Appendix/               per-dataset and per-subgroup details, raw W1 and RMSE tables (CSV)
data/                   raw data, not included: see data/README.md
```

Names in the code and in the paper:

| Paper | Code |
|---|---|
| Reweighting | `mnar_mode="weighted_kadapt"`, method `MGI_kadapt` |
| Level shift | `mnar_mode="heckman_emp"`, method `MGI_heckman_emp` |
| Regular resampling | α₁ = 0 for every subgroup, method `MGI_no_weights` |
| PHQ-9, PIR, ESS, ESS-Jab, CPS | cases `phq9`, `income`, `ess`, `ess_jabkowski`, `cps` |
| ACS-Race, ACS-Age, ACS-Edu, ACS-Emp, ACS-Wkr | cases `acs`, `acs_age`, `acs_education`, `acs_employment`, `acs_worker` |
| results at the real non-response rates | file tag `_mreal` (`_mreal_clean`: ACS sub-cases scored on reporters only); CPS files have no tag (measured U-shaped masking) |

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash project/baselines/fetch_vendored.sh   # not-MIWAE and OT imputer code (not redistributed here)
```

NARFCS needs R (results produced with R 4.2.2) and the `mice` package (3.16.0):
`Rscript -e 'install.packages("mice")'`. The data are not included: see `data/README.md`.

## Run the experiments

Replicates: 50 for PHQ-9 and PIR, 32 elsewhere. Runtimes are for an 8-core laptop with 8 GB
of memory. Results are written to `project/outputs/` and `project/experiments/*/outputs/`.

Replicate *r* always uses seed *r*, so a rerun reproduces the per-replicate values exactly
for MGI, MICE, NARFCS, MissForest, GAIN and mean imputation. not-MIWAE and the OT imputer are
not deterministic given the seed: their values change a little from run to run (on one PHQ-9
replicate, W₁ ranged over 0.119–0.144 for not-MIWAE and 0.131–0.133 for OT).

**Main benchmark at the real non-response rates.** Each subgroup hides its own real
non-response rate, computed from the data by `real_rates.py` (the first step of `run.sh`):

```bash
bash project/experiments/real_rate_benchmark/run.sh       # all methods except OT (several hours, two parallel streams)
bash project/experiments/real_rate_benchmark/run.sh ot    # OT imputer (several hours)
bash project/experiments/real_rate_benchmark/run.sh jab   # optional ESS-Jab case (~70 min)
```

CPS has no non-response flag, so it keeps the measured U-shaped masking:

```bash
python project/baselines/run_stratified_check.py --case cps --reps 32
python project/baselines/run_true_narfcs.py     --case cps --reps 32
python project/baselines/run_deep_baselines.py  --case cps --reps 32
```

Mean imputation on the same masks, once the runs above have finished (runs not done yet, such
as the optional ESS-Jab case, are skipped):

```bash
python project/experiments/real_rate_benchmark/mean_impute.py
```

**ESS country experiment (Russia).** Every country hides its real skip rate, with the
alpha its data support; MGI and NARFCS are told the expert's answer:

```bash
python tools/ess_alpha1_country_check.py                  # alpha range per country (from the data)
python project/experiments/alpha1_direction/run_ess_focus_country.py
python project/experiments/alpha1_direction/run_ess_focus_narfcs.py
python tools/make_ess_story_figs.py                       # Figures 1a and 2 -> paper_images/
```

## Example notebook

`project/notebooks/ess_russia.ipynb` reruns the ESS analyses from the raw file. Part 1 covers
Russia: skip rates (Figure 1a), the evidence that richer households skip more, the alpha range
the data support, and the Figure 2 experiment with every baseline. Part 2 covers all 22
countries, the ESS case of the main benchmark, with every baseline. Every number is computed
when it runs; its check cells compare them with the results of the runs above, so those need
to exist for the checks. With the paper's 32 replicates it takes about 50 minutes per part. It
needs `data/ess/ESS4.csv`, the vendored baselines and R with `mice`. Open it with the
environment where `requirements.txt` is installed (`jupyter lab` from that environment, or
select it as the kernel in VS Code). The first cell checks this.

## Appendix

`Appendix/` holds the paper's results as CSV tables: for each dataset and subgroup, the real
non-response rate, the true alpha and the alpha given to MGI, and the correction used, plus
the raw W₁ and RMSE of every method. See `Appendix/README.md`.

## Using MGI on one dataset

```python
import sys; sys.path[:0] = ["project", "project/baselines"]
import numpy as np
from src import evaluation as ev, imputation as mgi
from run_stratified_check import load_any

complete, decisions, spec, case, cut = load_any("phq9", alpha1=None)   # data + elicited α₁ per subgroup
masked = ev.mask_mnar(complete, decisions, 0.25, np.random.default_rng(0))
out = mgi.impute(masked.drop(columns="y_true"), decisions, mnar_mode="weighted_kadapt", spec=spec)
# out["y_imputed"]: observed values where present, MGI imputations where missing
```

`decisions["subgroups"]` maps each subgroup to its elicited `alpha1` (0 = no self-masking).

## Third-party code

`project/baselines/fetch_vendored.sh` downloads, unmodified and at pinned commits:
not-MIWAE (Ipsen, Mattei & Frellsen, ICLR 2021; [nbip/notMIWAE](https://github.com/nbip/notMIWAE))
and the OT imputer (Muzellec, Josse, Boyer & Cuturi, ICML 2020;
[BorisMuzellec/MissingDataOT](https://github.com/BorisMuzellec/MissingDataOT)). Neither
upstream repository has a license, so their files are not included here. The wrappers in
`project/baselines/notmiwae/` and `project/baselines/ot_imputer/` are ours. GAIN
(`project/src/gain.py`) is our PyTorch implementation.
