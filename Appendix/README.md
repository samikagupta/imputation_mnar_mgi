# Appendix: datasets, subgroups, alpha and raw results

Every table here is generated from the saved results by `python tools/make_appendix.py`. No data
is needed.

| File | One row per | Contents |
|---|---|---|
| `subgroups.csv` | experiment × dataset × subgroup | non-response rate, true alpha, stated alpha, correction, W₁ of MGI and MICE in the subgroup |
| `datasets.csv` | dataset | source, outcome, subgroups, size, overall non-response rate, how values were hidden, where the true alpha comes from, correction, what alpha MGI was told |
| `w1.csv`, `w1_ci95.csv` | dataset × metric | raw W₁ (aggregate and per-subgroup) of every method, and its 95% half-width |
| `rmse.csv`, `rmse_ci95.csv` | dataset | raw RMSE of every method, and its 95% half-width |
| `results_long.csv` | dataset × method × metric | every number of the three tables above in one long table, with W₁ / sd(Y) as plotted in the figures |

## The two experiments in `subgroups.csv`

**Main benchmark** (the paper's real-rate figures). Each subgroup hides its real non-response
rate. CPS is the exception: it has no non-response flag, so its wage bands hide the shares
measured by Bollinger et al. (2019). MGI is told the alpha that hid the values, so in most rows
stated alpha = true alpha. Where the paper reports MGI with one shared alpha (the mean over the
self-masking subgroups: PHQ-9, PIR, ACS-Race), the stated alpha is that shared value. ESS-Jab is
the optional case of the `*_with_jab` figures.

**Figure 2 (ESS countries).** Each ESS country hides its real skip rate. The true alpha is the
upper end of the range the country's observed data support (proxy pattern-mixture analysis at
φ = 1, `tools/ess_alpha1_country_check.py`). MGI is told the expert's coarse answer instead,
"moderate" (1.0, with the sign of the true alpha), so here true and stated alpha differ by design.
`project/notebooks/ess_russia.ipynb` reruns this experiment.

## Columns

- **nonresponse rate (%)**: the share of the subgroup's survey sample whose outcome is missing in
  the real data (for the ACS datasets: income allocated by the Census). This is also the share
  hidden in each replicate. For CPS it is the share hidden by the U-shaped curve.
- **respondents**: the subgroup's size in the survey sample. The rows actually evaluated are the
  complete cases (`rows evaluated` in `datasets.csv`; 9,000 sampled reporters for the ACS
  sub-cases).
- **true alpha**: the self-masking strength that hid the values, in log-odds of being hidden per
  standard deviation of Y. This is the paper's scale: weak = 0.3, moderate = 1, strong = 3.
  Positive means higher values are more likely to be hidden, negative lower values; 0 means
  missing at random. To convert to the per-unit coefficient used in the code, divide by
  `sd of Y` in `datasets.csv`.
- **stated alpha**: what MGI was told for that subgroup, on the same scale. For the aggregate
  (pooled) W₁, the paper also reports MGI with the shared value for ESS and the ACS sub-cases;
  `datasets.csv` gives that value.
- **correction**: Reweighting (`MGI_kadapt`), Level shift (`MGI_heckman_emp`) or Regular
  resampling (`MGI_no_weights`). A subgroup with alpha = 0 always gets regular resampling.
- **W1 MGI / W1 MICE**: Wasserstein-1 distance between the subgroup's completed and true
  outcome distributions, in the units of Y, averaged over the replicates (50 for PHQ-9 and PIR,
  32 otherwise).
- In `w1.csv`, **aggregate W₁** is the same distance on the whole dataset. **Per-subgroup W₁** is
  its unweighted average over the subgroups with at least 5 hidden values. **RMSE** is the root mean
  squared error of the imputed values against the hidden ones. NARFCS is the published procedure
  run through R `mice` (`mnar.norm`, grid factor c = 1), told each subgroup's true alpha.
  MissForest, GAIN, OT, not-MIWAE, MICE and mean imputation do not use alpha.

**ACS-Wkr subgroup names.** `src/acs_worker.py` labels Census class-of-worker code 6 `SelfInc` and
code 7 `SelfNotInc`. In the Census coding, 6 is self-employed *not* incorporated and 7 incorporated.
The data agree: 89% of code 6 report self-employment income (median $32k), against a median of
$65k for code 7. The table uses the Census names. Only the labels are swapped; no result changes.
