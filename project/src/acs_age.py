"""ACS age-band case — fifth heterogeneous-alpha1 case (demographic/age axis).
Groups = age bands. Income varies with age (young low, mid-career high, 60+ decline);
anchored alpha1 scales with each band's median income. See src/acs_education.py for
the shared rationale.
"""
from __future__ import annotations

def _age_band(a):
    a=int(a)
    if a<30: return "1_under30"
    if a<45: return "2_30to44"
    if a<60: return "3_45to59"
    return "4_60plus"

def load_age_frame(n_sample=9000, seed=0, exclude_allocated=False):
    from src import recommender_cases as rc
    df=rc.load_acs_income(); df=df[df.total_score.notna()].copy()
    df["subgroup"]=df.AGEP.map(_age_band)
    if exclude_allocated: df=df[df["R_Y"]==0].copy()   # drop Census allocations (FPINCP = 1): imputed, not data
    df["R_Y"]=0
    df=df.dropna(subset=["total_score","AGEP","SCHL","ESR"]).reset_index(drop=True)
    if len(df)>n_sample: df=df.sample(n_sample,random_state=seed).reset_index(drop=True)
    return df

def build_age_decisions(df, a1_lo=0.10, a1_hi=1.70):
    med=df.groupby("subgroup").total_score.median(); lo,hi=med.min(),med.max()
    a1={g:round(a1_lo+(a1_hi-a1_lo)*(med[g]-lo)/(hi-lo),2) for g in df.subgroup.unique()}
    return {"subgroups":{g:{"alpha1":a1[g],"mechanism":"MNAR"} for g in a1},"arcs":{"kept":{}}}

