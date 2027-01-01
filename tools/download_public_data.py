"""Download the public datasets into data/ (NHANES 2017-18 and ACS PUMS California 2022).

    python tools/download_public_data.py

Writes
  data/DEMO_J.xpt, data/DPQ_J.xpt                 NHANES 2017-2018 demographics and PHQ-9 (CDC)
  data/ACS_CA_2022_person.csv                     ACS 2022 1-year PUMS, California persons
                                                  (psam_p06.csv from csv_pca.zip, unchanged)
  data/acs_pums/acs_ca_2022_multi.csv.gz          27-column subset of the same file, used by
                                                  the ACS sub-cases (age, education,
                                                  employment, worker class)
The ESS and IPUMS-CPS files need a (free) registration and are not downloaded here: see
data/README.md.
"""
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
NHANES = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/{}.xpt"
ACS_ZIP = "https://www2.census.gov/programs-surveys/acs/data/pums/2022/1-Year/csv_pca.zip"
MULTI_COLS = ["SERIALNO", "SPORDER", "PWGTP", "AGEP", "SEX", "RAC1P", "HISP", "COW", "ESR", "SCHL",
              "WKHP", "PINCP", "FPINCP", "WAGP", "FWAGP", "RETP", "FRETP", "INTP", "FINTP", "SEMP",
              "FSEMP", "SSP", "FSSP", "PAP", "FPAP", "OIP", "FOIP"]


def get(url: str) -> bytes:
    print(f"downloading {url}")
    with urllib.request.urlopen(url) as r:
        return r.read()


def main():
    DATA.mkdir(exist_ok=True)
    for name in ["DEMO_J", "DPQ_J"]:
        out = DATA / f"{name}.xpt"
        if not out.exists():
            out.write_bytes(get(NHANES.format(name)))
        print(f"ok  {out.relative_to(DATA.parent)}")

    person = DATA / "ACS_CA_2022_person.csv"
    if not person.exists():
        with zipfile.ZipFile(io.BytesIO(get(ACS_ZIP))) as z:
            person.write_bytes(z.read("psam_p06.csv"))
    print(f"ok  {person.relative_to(DATA.parent)}")

    multi = DATA / "acs_pums" / "acs_ca_2022_multi.csv.gz"
    if not multi.exists():
        multi.parent.mkdir(exist_ok=True)
        pd.read_csv(person, usecols=MULTI_COLS, low_memory=False)[MULTI_COLS].to_csv(multi, index=False)
    print(f"ok  {multi.relative_to(DATA.parent)}")


if __name__ == "__main__":
    main()
