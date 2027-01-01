"""Helpers for the ESS country experiment (run_ess_focus_country.py, run_ess_focus_narfcs.py)
and the notebook project/notebooks/ess_russia.ipynb: loading a case, setting alpha1 per
subgroup, and running MGI with overflow-safe weights. The file name is historical.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "baselines"))

from src import config as C, evaluation as ev, imputation as mgi  # noqa: E402,F401
from run_stratified_check import DEFAULT_REF, MODE, load_any  # noqa: E402,F401

OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)   # git-ignored: absent in a fresh clone
MASK = 0.25
CACHE_ALPHA1 = -0.6        # load_any's alpha1 argument (only ess_jabkowski uses it)

# ------------------------------------------------------------------ overflow-safe weights
# With a large alpha1, 1 / (1 - p) overflows for the highest observed values; replace the
# non-finite weights by 1 + exp(z), capped, where z is the logit of the hiding probability.
_SRC_ADD_WEIGHTS = mgi.add_weights
_OVERFLOW = [0]


def _safe_add_weights(df, gx_model, decisions, spec=mgi.PHQ9_SPEC):
    d = _SRC_ADD_WEIGHTS(df, gx_model, decisions, spec=spec)
    bad = (d["R_Y"] == 0).to_numpy() & ~np.isfinite(d["w"].to_numpy())
    if bad.any():
        z = (d["gX"] + d["alpha1"] * d["total_score"]).to_numpy()[bad]
        d.loc[bad, "w"] = 1.0 + np.exp(np.minimum(z, 700.0))
        _OVERFLOW[0] += int(bad.sum())
    return d


# ------------------------------------------------------------------ helpers
def with_alpha1(decisions: dict, a1_by_sg: dict) -> dict:
    """Copy of the decisions with alpha1 set per subgroup (0 = MAR)."""
    d = json.loads(json.dumps(decisions))
    for g, info in d["subgroups"].items():
        info["alpha1"] = float(a1_by_sg.get(g, 0.0))
        info["mechanism"] = "MNAR" if info["alpha1"] != 0 else "MAR"
    return d


def run_mgi(noy, decisions, seed, mode, spec):
    """MGI imputation; returns (y_imputed, number of overflowing weights)."""
    _OVERFLOW[0] = 0
    y = mgi.impute(noy, decisions, seed=seed, mnar_mode=mode, spec=spec)["y_imputed"]
    return y, _OVERFLOW[0]


def load(case, exclude_allocated=False):
    """load_any for a case with a scalar alpha1 per subgroup (not the banded CPS mechanism)."""
    complete, decisions, spec, harness_case, prev_cut = load_any(case, CACHE_ALPHA1,
                                                                 exclude_allocated=exclude_allocated)
    if any(i.get("p_bands") for i in decisions["subgroups"].values()):
        sys.exit(f"{case}: banded (non-monotone) mechanism -- a scalar alpha1 has no sign to flip")
    return complete, decisions, spec, harness_case, prev_cut
