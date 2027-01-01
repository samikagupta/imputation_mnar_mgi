"""Integration wrapper around the vendored OTimputer (Muzellec, Josse, Boyer,
Cuturi, ICML 2020). Not part of the original repo -- written for this project,
to give the OT imputer the same call shape as gain.gain_impute(X, ...) so
evaluation.py's _impute_ot can call it the way _impute_gain calls GAIN.
imputers.py and utils.py are downloaded, unmodified, by project/baselines/fetch_vendored.sh.
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np
import torch
from imputers import OTimputer, RRimputer  # noqa: E402  (vendored, bare import by design)
from utils import pick_epsilon  # noqa: E402  (vendored file, bare import by design)


def ot_impute(X: np.ndarray, *, niter: int = 3000, batchsize: int = 128,
             n_pairs: int = 1, lr: float = 1e-2, seed: int = 0) -> np.ndarray:
    """X: float array, NaN at missing entries. Returns a same-shape array with
    the NaNs filled by round-trip Sinkhorn-divergence matching (Algorithm 1).

    OTimputer requires a torch.DoubleTensor (see imputers.py's own docstring --
    confirmed empirically: a float32 tensor raises a dtype mismatch inside
    fit_transform's index_put). batchsize is capped the same way the library
    caps it internally (len(X)//2) to avoid a silent shrink warning on small
    inputs. niter=3000 matches experiment.py's own default, not a number
    picked for this project.

    Two things this wrapper does that a naive `OTimputer().fit_transform(X)`
    call does not, both taken from the authors' OWN benchmark script
    (experiment.py), not invented here -- confirmed necessary empirically
    (see below):

    1. Columns are z-scored (mean/std from the OBSERVED entries) before
       fitting and un-scaled on the way out. experiment.py does the same via
       `sklearn.preprocessing.scale(...)`. The Sinkhorn ground cost is
       Euclidean, so on a design matrix mixing a 0-27 target with ~0-5 and
       near-binary covariates, an unscaled fit is dominated by whichever
       column has the largest raw variance and the target column barely
       moves.
    2. epsilon (the Sinkhorn regularization strength) is set via the vendored
       `pick_epsilon` heuristic (median pairwise distance x 0.05) rather than
       left at OTimputer's class default of 0.01 -- experiment.py always
       computes it this way (`pick_epsilon(X_nas, quant, mult)`) rather than
       using the class default; the default is not what the paper's own
       results are produced with.

    Without (1)+(2): sd_err/wasserstein came out WORSE than MICE and did not
    improve with 6x more iterations, on both the MNAR masking and a plain
    MCAR control -- an optimization/scale issue, not an MNAR difficulty.
    With both fixes wasserstein roughly halved at matched niter.
    """
    torch.manual_seed(seed)
    mu = np.nanmean(X, axis=0)
    sigma = np.nanstd(X, axis=0)
    sigma = np.where(sigma == 0, 1.0, sigma)
    Xs = (X - mu) / sigma

    bs = min(batchsize, max(2, len(X) // 2))
    Xt = torch.tensor(Xs, dtype=torch.double)
    eps = pick_epsilon(Xt)
    imputer = OTimputer(eps=eps, niter=niter, batchsize=bs, n_pairs=n_pairs, lr=lr)
    Xfilled = imputer.fit_transform(Xt, verbose=False)
    return Xfilled.detach().numpy() * sigma + mu


def ot_impute_rr(X: np.ndarray, *, model: str = "linear", max_iter: int = 10,
                 niter: int = 15, batchsize: int = 128, n_pairs: int = 10,
                 lr: float = 1e-2, seed: int = 0) -> np.ndarray:
    """RRimputer (Algorithm 3 in the paper): one regression model PER COLUMN,
    each predicting that column from the other d-1, trained with a batch-
    Sinkhorn loss instead of MICE's Bayesian-ridge closed form or
    MissForest's tree split criterion. This is structurally the closest of
    the three OT variants to MICE -- same round-robin, same per-column
    regression -- differing only in how the per-column model is fit, which
    makes it the fairer test of "does the Sinkhorn training signal help,
    holding the model class fixed" than the pure batch-matching OTimputer.

    model='linear' reproduces experiment.py's own "Linear RR" baseline
    (torch.nn.Linear(d-1, 1) per column, i.e. the same model class as
    MICE_sklearn's BayesianRidge, so this isolates the training-objective
    difference specifically). model='mlp' reproduces its "MLP RR" baseline
    (2-hidden-layer ReLU net per column, matching the authors' own
    architecture, not one invented here).

    Only the column(s) that actually have missing values get a gradient
    update per round-robin cycle (RRimputer skips fully-observed columns
    internally) -- in this project's design matrices that is always just the
    "y" column (_design_matrix leaves every covariate fully observed), so
    despite building d models only one is ever fit.

    Same z-scoring / pick_epsilon fixes as ot_impute (see its docstring for
    why) -- the ground cost is the same Sinkhorn distance, so the same scale
    issue applies here.
    """
    torch.manual_seed(seed)
    mu = np.nanmean(X, axis=0)
    sigma = np.nanstd(X, axis=0)
    sigma = np.where(sigma == 0, 1.0, sigma)
    Xs = (X - mu) / sigma
    Xt = torch.tensor(Xs, dtype=torch.double)
    eps = pick_epsilon(Xt)

    n, d = Xt.shape
    bs = min(batchsize, max(2, n // 2))

    def make_model():
        if model == "linear":
            return torch.nn.Linear(d - 1, 1).double()
        d_ = d - 1
        return torch.nn.Sequential(
            torch.nn.Linear(d_, 2 * d_), torch.nn.ReLU(),
            torch.nn.Linear(2 * d_, d_), torch.nn.ReLU(),
            torch.nn.Linear(d_, 1),
        ).double()

    models = {i: make_model() for i in range(d)}
    imputer = RRimputer(models, eps=eps, lr=lr, max_iter=max_iter, niter=niter,
                        batchsize=bs, n_pairs=n_pairs)
    Xfilled = imputer.fit_transform(Xt, verbose=False)
    return Xfilled.detach().numpy() * sigma + mu
