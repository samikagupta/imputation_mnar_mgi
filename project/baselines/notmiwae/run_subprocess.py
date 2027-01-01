"""Entry point for running not-MIWAE in an ISOLATED subprocess.

Why this exists: importing this project's evaluation.py (sklearn/pandas/
statsmodels) and THEN importing not-MIWAE's TF1-compat stack in the same
process deadlocks -- reproduced consistently, independent of data content or
row count, and independent of thread-count env vars. A process sample of the
hung process showed dozens of spawned worker threads with the main thread
stuck waiting before TF even reaches notMIWAE.__init__ -- a thread-pool
deadlock between Apple's Accelerate BLAS threading (initialized by sklearn/
pandas) and TensorFlow's own thread pool, entered afterward in the same
process. Running notMIWAE in a fresh process that never imports sklearn/
pandas sidesteps the interaction entirely (verified: works in under a second
at both toy and real scale when nothing else has touched BLAS threading
first).

Protocol: reads a design matrix (float64, NaN at missing entries) from an
.npy file, imputes it with not-MIWAE, writes the filled matrix to another
.npy file. Called via subprocess.run from evaluation.py's _impute_notmiwae,
never imported directly into the main pipeline's process.

Usage: python run_subprocess.py <input.npy> <output.npy> [--max_iter N]
       [--n_latent N] [--n_hidden N] [--batch_size N] [--seed N]
       [--missing_process selfmasking|selfmasking_known|linear|nonlinear]
"""
from __future__ import annotations

import argparse

import numpy as np

from wrapper import notmiwae_impute  # triggers the compat.v1 shim; must be
                                     # the first heavy import in this process


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("input_npy")
    p.add_argument("output_npy")
    p.add_argument("--max_iter", type=int, default=5000)
    p.add_argument("--n_latent", type=int, default=10)
    p.add_argument("--n_hidden", type=int, default=32)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--val_frac", type=float, default=0.2)
    p.add_argument("--missing_process", default="selfmasking")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    X = np.load(args.input_npy)
    Xhat = notmiwae_impute(
        X,
        n_latent=args.n_latent,
        n_hidden=args.n_hidden,
        max_iter=args.max_iter,
        batch_size=args.batch_size,
        val_frac=args.val_frac,
        missing_process=args.missing_process,
        seed=args.seed,
    )
    np.save(args.output_npy, Xhat)


if __name__ == "__main__":
    main()
