# Data

No raw data is stored in this repository. The saved results in `project/outputs/` and
`project/experiments/*/outputs/` contain per-replicate metrics only, so most figures can be
redrawn without the data; the missingness-shapes figure reads `WHQ_J.xpt` and `BMX_J.xpt`,
the ESS skip-rate figure reads the ESS file. Rerunning an experiment needs the files below,
at the paths shown.

## Public: one command

```bash
python tools/download_public_data.py
```

| File | Source | Used by |
|---|---|---|
| `DEMO_J.xpt`, `DPQ_J.xpt` | NHANES 2017–2018, CDC: [demographics](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.xpt), [PHQ-9](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DPQ_J.xpt) | PHQ-9, PIR |
| `ACS_CA_2022_person.csv` | ACS 2022 1-year PUMS, California person file: `psam_p06.csv` from the Census Bureau's [`csv_pca.zip`](https://www2.census.gov/programs-surveys/acs/data/pums/2022/1-Year/csv_pca.zip), unchanged | ACS-Race |
| `WHQ_J.xpt`, `BMX_J.xpt` | NHANES 2017–2018, CDC: weight history and body measures | missingness-shapes figure (falling panel) |
| `acs_pums/acs_ca_2022_multi.csv.gz` | 27 columns of the same file (written by the script) | ACS-Age, ACS-Edu, ACS-Emp, ACS-Wkr |

## Free registration required

These cannot be redistributed. Download them yourself and save them as follows.

**European Social Survey, Round 4** (cases ESS and ESS-Jab, and the country figures).
Download the integrated Round 4 file, edition 4.6 (`ESS4e04_6`, 56,752 respondents, 29
countries) as CSV from <https://ess.sikt.no>, and save it as `data/ess/ESS4.csv`.

**IPUMS-CPS, ASEC 2011 and 2013** (case CPS). At <https://cps.ipums.org>, request one CSV
extract with the ASEC 2011 and ASEC 2013 samples and the variables `AGE SEX RACE HISPAN MARST
EDUC INCWAGE INCSS INCRETIR` (IPUMS adds the technical variables). Then split it into the
two files the loaders expect:

```bash
python tools/prepare_cps_extract.py path/to/cps_000NN.csv.gz
# -> data/cps/cps_asec_2011_wage.csv.gz (204,983 persons)
#    data/cps/cps_asec_2013_full.csv.gz
```

## Expected layout

```
data/
  DEMO_J.xpt
  DPQ_J.xpt
  WHQ_J.xpt
  BMX_J.xpt
  ACS_CA_2022_person.csv
  acs_pums/acs_ca_2022_multi.csv.gz
  ess/ESS4.csv
  cps/cps_asec_2011_wage.csv.gz
  cps/cps_asec_2013_full.csv.gz
```
