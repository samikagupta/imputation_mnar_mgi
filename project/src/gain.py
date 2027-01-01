"""GAIN (Generative Adversarial Imputation Nets, Yoon et al. 2018) in PyTorch.

A faithful-but-compact port of the reference algorithm, used as a SECOND baseline
in the evaluation (besides MICE-sklearn). Like MICE, GAIN assumes the data are
missing (completely) at random -- it has no notion of the self-masking mechanism --
so on the MNAR subgroups it is expected to behave like MICE: impute too low and
shrink the spread. The point of including it is to show MGI beats a modern deep
baseline too, not only classical MICE.

Algorithm (paper):
  - generator G(X~, M, Z) imputes the missing entries;
  - discriminator D tries to tell observed from imputed, given a HINT matrix H that
    reveals part of the mask;
  - losses: D maximises mask-recovery; G fools D AND reconstructs observed entries
    (alpha * MSE on observed). Min-max trained alternately.

Data are min-max normalised per column; output is denormalised, then the caller
clips/rounds to the PHQ-9 range.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def _mlp(d_in, d_hidden, d_out, out_act):
    return nn.Sequential(
        nn.Linear(d_in, d_hidden), nn.ReLU(),
        nn.Linear(d_hidden, d_hidden), nn.ReLU(),
        nn.Linear(d_hidden, d_out), out_act,
    )


def gain_impute(X: np.ndarray, M: np.ndarray, *, batch_size: int = 128,
                hint_rate: float = 0.9, alpha: float = 100.0,
                iterations: int = 4000, seed: int = 0) -> np.ndarray:
    """Impute the missing entries of X (M=1 observed, 0 missing). Returns the
    completed matrix in the ORIGINAL scale. Columns are min-max normalised inside.

    X must already have 0 where missing (the value is ignored there)."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    n, dim = X.shape
    h_dim = dim

    # per-column min-max normalisation (store params to denormalise)
    Xn = X.copy().astype(float)
    cmin = np.nanmin(np.where(M == 1, Xn, np.nan), axis=0)
    cmax = np.nanmax(np.where(M == 1, Xn, np.nan), axis=0)
    span = np.where((cmax - cmin) == 0, 1.0, cmax - cmin)
    Xn = (Xn - cmin) / span
    Xn = np.nan_to_num(Xn) * M   # zero the missing entries

    G = _mlp(dim * 2, h_dim, dim, nn.Sigmoid())
    D = _mlp(dim * 2, h_dim, dim, nn.Sigmoid())
    optG = torch.optim.Adam(G.parameters())
    optD = torch.optim.Adam(D.parameters())
    bce = nn.BCELoss()

    Xt = torch.tensor(Xn, dtype=torch.float32)
    Mt = torch.tensor(M, dtype=torch.float32)

    def sample_batch():
        idx = rng.integers(0, n, size=min(batch_size, n))
        x, m = Xt[idx], Mt[idx]
        z = torch.tensor(rng.uniform(0, 0.01, size=x.shape), dtype=torch.float32)
        # hint: reveal a fraction of the mask
        b = torch.tensor((rng.uniform(size=x.shape) < hint_rate).astype(float),
                         dtype=torch.float32)
        h = b * m + 0.5 * (1 - b)
        xbar = m * x + (1 - m) * z   # observed where present, noise where missing
        return x, m, h, xbar

    for _ in range(iterations):
        x, m, h, xbar = sample_batch()
        # --- D step ---
        Gsample = G(torch.cat([xbar, m], dim=1))
        Xhat = (m * x + (1 - m) * Gsample).detach()
        Dprob = D(torch.cat([Xhat, h], dim=1))
        lossD = bce(Dprob, m)
        optD.zero_grad(); lossD.backward(); optD.step()
        # --- G step ---
        Gsample = G(torch.cat([xbar, m], dim=1))
        Xhat = m * x + (1 - m) * Gsample
        Dprob = D(torch.cat([Xhat, h], dim=1))
        # fool D on the missing entries + reconstruct observed entries
        lossG_adv = -torch.mean((1 - m) * torch.log(Dprob + 1e-8))
        lossG_rec = torch.mean((m * x - m * Gsample) ** 2) / torch.mean(m)
        lossG = lossG_adv + alpha * lossG_rec
        optG.zero_grad(); lossG.backward(); optG.step()

    with torch.no_grad():
        z = torch.tensor(rng.uniform(0, 0.01, size=Xn.shape), dtype=torch.float32)
        xbar = Mt * Xt + (1 - Mt) * z
        Gsample = G(torch.cat([xbar, Mt], dim=1)).numpy()
    Xhat = M * Xn + (1 - M) * Gsample
    return Xhat * span + cmin   # denormalise
