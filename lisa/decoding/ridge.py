"""Ridge regression on the current window (Fig. 3a, Supplementary Fig. S2c; Methods, "Neural decoding and performance
evaluation").

Input: the feature vector of the current window (all channels), standardized on the fitting windows of the fold (Tukey
fences first for the rat, :mod:`lisa.decoding.cv`). Model: ``y = [x, 1] W`` with ``W = (A'A + R)^-1 A'Y``, ``A = [X, 1]``
and ``R = lambda I`` except for the intercept, which is not penalized. The penalty is chosen per fold from
:data:`LAMBDAS` (15 values spaced logarithmically from 1e-2 to 1e5) by R2 on the validation trials (the first of equal
maxima), then the test trials are predicted. CPU, float64.
"""
from __future__ import annotations

import time

import numpy as np

from lisa.decoding import cv

LAMBDAS = np.logspace(-2, 5, 15)


def fit(z: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Weights (n_in + 1, n_out) of the ridge solution with an unpenalized intercept (last row)."""
    a = np.c_[z, np.ones(len(z))]
    pen = lam * np.eye(a.shape[1])
    pen[-1, -1] = 0.0
    return np.linalg.solve(a.T @ a + pen, a.T @ y)


def predict(z: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.c_[z, np.ones(len(z))] @ w


def decode(x: np.ndarray, y: np.ndarray, split: cv.Split, tukey_k: float = 0.0, folds=None, log=print) -> tuple:
    """Test predictions of every fold (NaN outside the test windows) and the per-fold record.

    ``x``: (n_windows, n_channels) float64 features; ``y``: (n_windows, n_out) float64 targets.
    """
    folds = list(range(split.n_folds)) if folds is None else list(folds)
    p = np.full_like(y, np.nan)
    record = []
    for k in folds:
        t0 = time.time()
        fit_rows, val_rows = split.rows(split.fit[k]), split.rows(split.val[k])
        xk = cv.tukey_clip(x, fit_rows, tukey_k)
        mu, sd = cv.standardize_static(xk, fit_rows)
        z = (xk - mu) / sd
        weights = [fit(z[fit_rows], y[fit_rows], lam) for lam in LAMBDAS]
        val_r2 = [cv.r2(y[val_rows], predict(z[val_rows], w)) for w in weights]
        j = int(np.argmax(val_r2))
        for i in split.test(k):                                          # one test sequence at a time
            w_i = split.windows[i]
            p[w_i] = predict(z[w_i], weights[j])
        record.append({"fold": k, "n_fit_sequences": int(len(split.fit[k])), "n_val_sequences": int(len(split.val[k])),
                       "n_test_sequences": int(len(split.test(k))), "n_fit_windows": int(len(fit_rows)),
                       "lambda": float(LAMBDAS[j]), "val_r2": float(val_r2[j]), "val_r2_by_lambda": [float(v) for v in val_r2],
                       "seconds": round(time.time() - t0, 3)})
        log(f"  [ridge fold {k}] lambda {LAMBDAS[j]:.3g} (val R2 {val_r2[j]:+.4f})")
    return p, record


def hyperparameters() -> dict:
    return {"lambdas": [float(v) for v in LAMBDAS], "intercept": "not penalized",
            "selection": "R2 on the validation sequences, first of equal maxima"}
