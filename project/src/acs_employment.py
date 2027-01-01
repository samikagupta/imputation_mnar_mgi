"""ACS employment-status case — sixth heterogeneous-alpha1 case (labor-status axis).
Groups = employment status (ESR: employed / unemployed / not-in-labor-force). Income
varies strongly with status; anchored alpha1 scales with each group's median income.
See src/acs_education.py for the shared rationale.
"""
from __future__ import annotations

_ESR={1:"Employed",2:"EmployedNotAtWork",3:"Unemployed",4:"ArmedForces",5:"ArmedNotAtWork",6:"NotInLaborForce"}

def load_employment_frame(n_sample=9000, seed=0, min_group=400, exclude_allocated=False):
    from src import recommender_cases as rc
    df=rc.load_acs_income(); df=df[df.total_score.notna() & df.ESR.notna()].copy()
    df["subgroup"]=df.ESR.map(lambda x:_ESR.get(int(x),"Other"))
    vc=df.subgroup.value_counts(); df=df[df.subgroup.isin(vc[vc>=min_group].index)].copy()
    if exclude_allocated: df=df[df["R_Y"]==0].copy()   # drop Census allocations (FPINCP = 1): imputed, not data
    df["R_Y"]=0
    df=df.dropna(subset=["total_score","AGEP","SCHL","ESR"]).reset_index(drop=True)
    if len(df)>n_sample: df=df.sample(n_sample,random_state=seed).reset_index(drop=True)
    return df

def build_employment_decisions(df, a1_lo=0.10, a1_hi=1.70):
    med=df.groupby("subgroup").total_score.median(); lo,hi=med.min(),med.max()
    a1={g:round(a1_lo+(a1_hi-a1_lo)*(med[g]-lo)/(hi-lo),2) for g in df.subgroup.unique()}
    return {"subgroups":{g:{"alpha1":a1[g],"mechanism":"MNAR"} for g in a1},"arcs":{"kept":{}}}

