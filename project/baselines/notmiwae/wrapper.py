"""Integration wrapper around the vendored not-MIWAE (Ipsen, Mattei, Frellsen,
ICLR 2021). Not part of the original repo -- written for this project.

The vendored notMIWAE.py is TF1 graph-mode code (tf.placeholder, tf.Session,
tf.get_variable) and fails immediately under a plain TensorFlow 2 install --
confirmed empirically: `tf.reset_default_graph()` does not exist there. The fix
applied here is the standard compatibility shim: alias `tensorflow` to
`tensorflow.compat.v1` (with `disable_v2_behavior()`) in sys.modules BEFORE
notMIWAE.py's `import tensorflow as tf` executes, so the 2021 code runs
unmodified rather than being edited. Verified with a real training loop, not
just graph construction. The vendored files are downloaded, unmodified, by
project/baselines/fetch_vendored.sh.

This shim is process-global (sys.modules is process-wide state). Nothing else
in this project imports tensorflow, so this is safe here, but importing this
module makes `import tensorflow` return the v1-compat module for the REST of
the process -- don't import it in a process that also needs plain TF2 elsewhere.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import tensorflow.compat.v1 as _tf_v1
_tf_v1.disable_v2_behavior()
sys.modules["tensorflow"] = _tf_v1

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np
from notMIWAE import notMIWAE  # noqa: E402  (vendored file, bare import by design)
import trainer  # noqa: E402


def notmiwae_impute(X: np.ndarray, *, n_latent: int = 10, n_hidden: int = 32,
                    max_iter: int = 5000, batch_size: int = 64,
                    val_frac: float = 0.2, missing_process: str = "selfmasking",
                    seed: int = 0) -> np.ndarray:
    """X: float array, NaN at missing entries. Returns a same-shape array with
    the NaNs filled by not-MIWAE. missing_process='selfmasking' models
    p(mask | z) as a per-dimension function of the reconstructed value itself
    -- the deep-learning analogue of MGI's alpha1 self-masking correction.

    A held-out validation split is required by the vendored training loop
    (notMIWAE.val_batch hardcodes batch_size=100 internally, so val_frac must
    keep at least ~150 rows in Xval or n_val_batches floors to zero and the
    loop divides by zero -- confirmed empirically on a 50-row toy set).

    Columns are z-scored (mean/std from the OBSERVED entries) before fitting
    and un-scaled on the way out -- the same fix applied to ot_impute, and
    for the same underlying reason. Confirmed empirically: without it, on a
    design matrix mixing a 0-27 target with near-binary covariates, the
    Gaussian decoder's training loss plateaued almost immediately (flat
    val_loss from very early iterations through iteration 5000) and
    mean_err came out ~0.80 -- an order of magnitude worse than every other
    baseline. gauss_decoder has no input normalization of its own, so an
    unscaled target dominates its per-dimension Gaussian likelihood the same
    way it dominated the Sinkhorn ground cost in ot_impute.
    """
    mu = np.nanmean(X, axis=0)
    sigma = np.nanstd(X, axis=0)
    sigma = np.where(sigma == 0, 1.0, sigma)
    Xs = (X - mu) / sigma

    rng = np.random.default_rng(seed)
    n = len(Xs)
    val_n = max(150, int(val_frac * n))
    idx = rng.permutation(n)
    val_idx, train_idx = idx[:val_n], idx[val_n:]

    Xtr = Xs[train_idx].astype(np.float32)
    Xval = Xs[val_idx].astype(np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        model = notMIWAE(Xtr, Xval, n_latent=n_latent, n_hidden=n_hidden,
                         missing_process=missing_process, testing=True)
        trainer.train(model, batch_size=batch_size, max_iter=max_iter,
                      name=str(Path(tmp) / "notmiwae"))

        # Inference on the FULL matrix (not just the training split): x_pl/s_pl
        # are plain placeholders, so feeding the whole dataset after training
        # is fine regardless of which rows were used for the train/val split.
        Xfull = Xs.astype(np.float32).copy()
        Xfull[np.isnan(Xfull)] = 0.0
        S = (~np.isnan(Xs)).astype(np.float32)
        imputed = model.sess.run(
            model.l_out_mu,
            {model.x_pl: Xfull, model.s_pl: S, model.n_pl: 1},
        )
    return imputed[:, 0, :] * sigma + mu   # squeeze n_samples axis, un-scale
