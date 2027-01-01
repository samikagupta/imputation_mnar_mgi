"""Central configuration: paths, NHANES codebook mappings, and constants.

All NHANES variable encodings are kept here so they are auditable in one place.
Source: NHANES 2017-2018 codebooks (DEMO_J, DPQ_J).
"""

from pathlib import Path

# --- Paths -------------------------------------------------------------------
# project/src/config.py -> project/ -> repo root
PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = PROJECT_DIR.parent
DATA_DIR = REPO_DIR / "data"
OUTPUTS_DIR = PROJECT_DIR / "outputs"

DPQ_FILE = DATA_DIR / "DPQ_J.xpt"   # PHQ-9 depression screener
DEMO_FILE = DATA_DIR / "DEMO_J.xpt"  # demographics (also holds the income target)

# --- PHQ-9 items -------------------------------------------------------------
# The nine scored items that sum to the Total Score (range 0-27).
# DPQ100 ("difficulty" item) is NOT part of the Total Score and is excluded.
PHQ9_ITEMS = [f"DPQ0{n}0" for n in range(1, 10)]  # DPQ010 .. DPQ090

# In NHANES, 7 = Refused and 9 = Don't Know are missing-value indicators.
PHQ9_MISSING_CODES = [7, 9]

# Clinical severity thresholds on the Total Score (for reporting/plots).
# Prevalence cut used in the scores ("clinically significant depression").
PHQ9_CLINICAL_CUT = 10

# --- Demographics: column names ----------------------------------------------
COL_SEQN = "SEQN"
COL_GENDER = "RIAGENDR"
COL_AGE = "RIDAGEYR"
COL_RACE = "RIDRETH3"      # 6-category race/ethnicity incl. NH Asian


# --- Demographics: code -> label mappings ------------------------------------
GENDER_MAP = {1: "Male", 2: "Female"}

# RIDRETH3 (race/ethnicity, 6 categories). Code 5 is unused in this release.
RACE_MAP = {
    1: "Mexican American",
    2: "Other Hispanic",
    3: "NH White",
    4: "NH Black",
    6: "NH Asian",
    7: "Other/Multi",
}

# DMDBORN4: 1 = born in the 50 US states or DC, 2 = born elsewhere.
# 77 (Refused) and 99 (Don't know) are treated as missing.

# SIALANG: language of the sample-person interview.

# --- Income case (second dataset) --------------------------------------------
# Target Y = family income-to-poverty ratio (INDFMPIR), continuous, capped at 5.
# R_income = 1 when INDFMPIR is missing (true non-response, not skip-logic).
# Predictors of Y are demographic covariates OTHER than income itself: education
# and marital status (income is the target, so it cannot also be its own parent).
COL_INCOME = "INDFMPIR"        # income-to-poverty ratio (the target)
COL_EDUC = "DMDEDUC2"          # education level (1-5)
COL_MARITAL = "DMDMARTL"       # marital status
COL_CITIZEN = "DMDCITZN"       # 1 = citizen, 2 = non-citizen
EDUC_MISSING_CODES = [7, 9]    # refused / don't know
MARITAL_MISSING_CODES = [77, 99]

# --- ACS case (third dataset, large-scale: Census ACS PUMS) ------------------
# Target Y = person total income (PINCP), continuous and NOT top-coded (unlike
# NHANES INDFMPIR). R_acs = 1 when the income was ALLOCATED by the Census
# (FPINCP=1) = the true non-response. Verified to be genuine MNAR, not skip-logic
# (the ~33% non-response rate is flat across employment status / age / income).
# The Census's own hot-deck allocation is kept as a real baseline competitor.
ACS_FILE = DATA_DIR / "ACS_CA_2022_person.csv"
COL_ACS_INCOME = "PINCP"          # person total income (the target)
COL_ACS_ALLOC = "FPINCP"          # income allocation flag (1 = was missing -> R_Y)
COL_ACS_AGE = "AGEP"
COL_ACS_SEX = "SEX"               # 1 = male, 2 = female
COL_ACS_RACE = "race_code"        # compact 1-7 race code (sample-robust; from acs.py)
COL_ACS_EDUC = "SCHL"             # educational attainment (ordinal)
COL_ACS_MARITAL = "MAR"           # marital status (1 = married)
COL_ACS_EMPLOY = "ESR"            # employment status recode

# --- CPS case (fourth dataset: BHHZ-anchored EARNINGS nonresponse, U-shaped) -----
# Target Y = INCWAGE (annual wage & salary income), continuous, workers 18-65 with
# INCWAGE > 0. The MNAR mechanism is the U-SHAPED earnings nonresponse documented by
# Bollinger, Hirsch, Hokayem & Ziliak (2019, JPE 127(5), "Trouble in the Tails"),
# measured by linking the CPS ASEC to SSA Detailed Earnings Records (DER) 2005-2010:
# nonresponse is HIGH in both tails (low "strugglers" AND high "stars") and flat in
# the middle -- explicitly NMAR (their term). The mechanism is (a) MEASURED via admin
# linkage (non-circular), (b) STRONG, and (c) NON-MONOTONE -- a richer MNAR than a single
# alpha1 slope.
#
# Non-circularity: the U shape is P(nonresponse | true DER earnings), which needs the
# administrative earnings column, absent from the public file -> not recoverable from
# the data we impute on. We import the SHAPE (where in the distribution self-masking
# happens), not any statistic of our microdata.
#
# CAVEAT: no INCWAGE allocation flag for 2011 (QINCWAGE ends 1987), so a small
# allocated fraction may remain among complete cases -> DILUTES the injected signal,
# i.e. if anything we UNDER-state MGI's advantage. Stated as a caveat.
CPS_FILE = DATA_DIR / "cps" / "cps_asec_2011_wage.csv.gz"   # IPUMS extract (INCWAGE)

# IPUMS-CPS column names (rectangular person extract).
COL_CPS_AGE = "AGE"
COL_CPS_SEX = "SEX"            # 1 = male, 2 = female
COL_CPS_RACE = "RACE"         # IPUMS RACE (100=White, 200=Black, 651=Asian, ...)
COL_CPS_HISPAN = "HISPAN"     # 0 = not Hispanic; >0 = Hispanic (any race)
COL_CPS_EDUC = "EDUC"         # educational attainment (ordinal)
COL_CPS_MARST = "MARST"       # marital status (1,2 = married)
COL_CPS_INCWAGE = "INCWAGE"   # wage & salary income (the target Y)

# IPUMS INCWAGE uses large sentinel codes for "not in universe" / missing.
CPS_INCWAGE_NIU = 99999998    # >= this = NIU/missing sentinel -> treat as no data
CPS_WORK_AGE = (18, 65)       # BHHZ working-age sample


# Prevalence cut: a low-earnings threshold on the modelled log scale. We use the
# ASEC full-time full-year federal minimum-wage-equivalent floor for 2010 (~$15,080
# = 2080h * $7.25) as "working poor" -- the domain quantity analogous to the PHQ-9
# clinical cut. (Reported around the cut; direction is symmetric for prev_err.)
CPS_LOW_WAGE_CUT = 15080

# Bollinger, Hirsch, Hokayem & Ziliak (2019), Figure 9 (item nonresponse by DER wage
# percentile, full sample): the measured U. High in the bottom decile (~40%), flat in
# the middle (~18%), rising in the top ventile (~31%). Encoded as quantile bands
# (lo_q, hi_q, P(missing)) -> the U-shaped masking curve. The middle band's rate is
# tuned so the whole-sample mask is ~0.22 (BHHZ's ~20% ASEC item nonresponse).
CPS_UBAND = [
    (0.00, 0.10, 0.40),   # low tail: "strugglers" self-mask hard
    (0.10, 0.95, 0.18),   # flat middle: near-ignorable
    (0.95, 1.00, 0.31),   # high tail: "stars" self-mask
]

# --- ESS case (fifth dataset: MNAR attitude, alpha1 heterogeneous by country) ----
# Target Y = mean of 3 welfare-attitude items (0-10) from the European Social Survey
# Round 4. Groups = countries. The item non-response is non-ignorable (MNAR) with a
# per-country strength that varies substantially (Kuha, Katsikatsou & Moustaki 2018,
# JRSS-A 181(4):1169). This is the case built to test per-group vs mean alpha1: the
# heterogeneity is the paper's main result, not a by-product.
# Data: register-free download from https://ess.sikt.no (ESS4 integrated file), saved
# as data/ess/ESS4.csv (or .sav); see data/README.md.
ESS_FILE = DATA_DIR / "ess" / "ESS4.csv"
ESS_INCOME_CUT = 5.0        # prevalence cut: income decile >= 5 (upper half)

# --- Population filter --------------------------------------------------------
# The PHQ-9 section (DPQ) is administered to participants aged 18+.
ADULT_MIN_AGE = 18

# --- Reproducibility ---------------------------------------------------------
