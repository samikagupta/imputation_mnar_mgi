"""ESS income, Jabkowski self-masking — the canonical framework experiment on a
peer-reviewed, monotone, ESS-native mechanism.

PHENOMENON (documented, monotone, on ESS itself). Item non-response to the household
income question in the European Social Survey is **non-ignorable and correlated with
income**: refusal is highest among LOWER-income respondents, while the refuse/DK
probability is similar among higher-income groups. So P(missing | Y) DECREASES with
income -> a monotone self-masking with a NEGATIVE alpha1 on the income scale.
  Source: Jabkowski, P. & Piekut, A. (2024). "Not Random and Not Ignorable: An
  Examination of Nonresponse to the Income Question in the European Social Survey,
  2008-2018." Field Methods, 36(3), 213-228. (Also in Survey Research Methods.)
This differs in DIRECTION from the ACS/Korinek "rich refuse more" framing, and the
source is on the SAME dataset we mask -- no cross-dataset transfer to justify.

WHY WE ELICIT alpha1 RATHER THAN MEASURE IT. The true income of an ESS non-respondent
is not in the file (ESS is neither linked to administrative income nor a panel on
income), so alpha1 is not identifiable from the data (the premise of the method).
The expert elicits alpha1 in the direction Jabkowski documents (negative, low-income
refuse more), applies it to the ESS respondents (whose income IS the ground truth),
and we show MGI with that alpha1 beats the mechanism-blind baselines.

TARGET. ESS household net income decile (`total_score`, 1-10) -- real values are the
ground truth. Single group: the mechanism is on income itself.
"""
from __future__ import annotations


def load_ess_income_frame():
    """ESS respondents to the income question -- their reported income decile is the
    ground truth we re-mask under the elicited mechanism."""
    from src import ess
    df = ess.load_ess_frame()
    comp = df[(df.R_Y == 0) & df.total_score.notna() & df.educ.notna()].copy()
    return comp.reset_index(drop=True)


def build_elicited_decisions(alpha1: float = -0.6) -> dict:
    """The expert's elicited decision: a MONOTONE self-masking of strength |alpha1| in
    the Jabkowski direction (NEGATIVE alpha1 -> P(refuse) higher at LOW income). Applied
    uniformly (the mechanism is on income itself, not a subgroup axis), so the per-group
    heterogeneity that would trigger the Simpson caveat is absent."""
    df = load_ess_income_frame()
    return {"subgroups": {sg: {"alpha1": float(alpha1), "mechanism": "MNAR"}
                          for sg in df.subgroup.unique()},
            "arcs": {"kept": {}}}
