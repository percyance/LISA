"""Kernel ridge regression with a Gaussian kernel on the current window (Fig. 3a, Supplementary Fig. S2c; Methods,
"Neural decoding and performance evaluation").

Input: as :mod:`lisa.decoding.ridge` (current window, standardized on all fitting windows of the fold, Tukey fences first
for the rat). Kernel ``k(x, x') = exp(-gamma |x - x'|^2)`` with ``gamma = g / m``; ``m`` is the median squared distance
between fitting windows, estimated from :data:`N_PAIRS` random pairs (pairs of a window with itself left out; for an even
count the lower middle value, as ``torch.median``). Fit: ``(K + lambda I) alpha = y - mean(y)``, exact (Cholesky,
float64), on every :data:`TRAIN_STEP`-th window of each fitting trial (windows 5, 10, ... of the trial), because an exact
fit grows with the square of the number of windows. ``g`` (:data:`G_GRID`, 11 values from 0.03 to 10) and ``lambda``
(:data:`LAMBDAS`, 15 values spaced logarithmically from 1e-5 to 1e2) are chosen jointly by R2 on all windows of the
validation trials (``g`` outer, ``lambda`` inner, the first of equal maxima); the test trials are then predicted on all their
windows.

Random pairs. One ``torch.Generator`` on the decoding device, seeded with the split seed, draws two index vectors per fold
in fold order. The paper's values were computed on a CUDA device; a CPU generator draws different pairs, which moves ``m``
slightly and the R2 in the fourth or fifth decimal.
"""
from __future__ import annotations

import time

import numpy as np

from lisa.decoding import cv

G_GRID = (0.03, 0.056, 0.1, 0.18, 0.32, 0.56, 1.0, 1.8, 3.2, 5.6, 10.0)
LAMBDAS = np.logspace(-5, 2, 15)
TRAIN_STEP = 5
N_PAIRS = 1_000_000
ROWS = 8192                                                             # rows of a test cross-kernel computed at a time


def _sqdist(a, b):
    """Squared Euclidean distances between the rows of ``a`` and ``b`` (torch, float64)."""
    return (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * (a @ b.T)


def _cross_predict(zq, zt, gamma, alpha):
    """``K(zq, zt) alpha``, :data:`ROWS` query rows at a time."""
    import torch
    out = []
    for i in range(0, len(zq), ROWS):
        out.append(torch.exp(-gamma * _sqdist(zq[i:i + ROWS], zt).clamp_(min=0)) @ alpha)
    return torch.cat(out)


def default_device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def decode(x: np.ndarray, y: np.ndarray, split: cv.Split, tukey_k: float = 0.0, seed: int = cv.SEED, device=None,
           smoke: bool = False, log=print) -> tuple:
    """Test predictions of every fold (NaN outside the test windows) and the per-fold record.

    ``smoke``: the first fold only, with the first two ``g`` values and every third ``lambda``.
    """
    import torch
    dev = torch.device(device or default_device())
    gen = torch.Generator(device=dev).manual_seed(seed)
    g_grid, lambdas = (G_GRID[:2], LAMBDAS[::3]) if smoke else (G_GRID, LAMBDAS)
    folds = [0] if smoke else list(range(split.n_folds))
    p = np.full_like(y, np.nan)
    record = []
    for k in folds:
        t0 = time.time()
        fit_all = split.rows(split.fit[k])
        fit_rows = np.concatenate([split.windows[i][TRAIN_STEP - 1::TRAIN_STEP] for i in split.fit[k]])
        val_rows, test_rows = split.rows(split.val[k]), split.rows(split.test(k))
        xk = cv.tukey_clip(x, fit_all, tukey_k)
        mu, sd = cv.standardize_static(xk, fit_all)
        zt, zv, ze = (torch.as_tensor((xk[w] - mu) / sd, dtype=torch.float64, device=dev)
                      for w in (fit_rows, val_rows, test_rows))
        y_mean = y[fit_rows].mean(0)
        yt = torch.as_tensor(y[fit_rows] - y_mean, dtype=torch.float64, device=dev)
        n = len(fit_rows)
        d2 = _sqdist(zt, zt).clamp_(min=0)
        i, j = (torch.randint(0, n, (N_PAIRS,), device=dev, generator=gen) for _ in range(2))
        med = float(d2[i, j][i != j].median())
        best, grid = (-np.inf, None, None, None), []
        for g in g_grid:
            gamma = g / med
            kern = torch.exp(-gamma * d2)
            kern_val = torch.exp(-gamma * _sqdist(zv, zt).clamp_(min=0))
            row = []
            for lam in lambdas:
                kern.diagonal().add_(float(lam))                           # K + lambda I in place, undone below
                alpha = torch.cholesky_solve(yt, torch.linalg.cholesky(kern))
                kern.diagonal().sub_(float(lam))
                score = cv.r2(y[val_rows], (kern_val @ alpha).cpu().numpy() + y_mean)
                row.append(score)
                if score > best[0]:
                    best = (score, g, float(lam), alpha)
            grid.append(row)
            del kern, kern_val
        val_best, g, lam, alpha = best
        p[test_rows] = _cross_predict(ze, zt, g / med, alpha).cpu().numpy() + y_mean
        record.append({"fold": k, "n_fit_sequences": int(len(split.fit[k])), "n_val_sequences": int(len(split.val[k])),
                       "n_test_sequences": int(len(split.test(k))), "n_fit_windows": int(n),
                       "n_standardize_windows": int(len(fit_all)), "median_sqdist": med, "g": float(g), "lambda": lam,
                       "gamma": float(g / med), "val_r2": float(val_best), "val_r2_grid": grid,
                       "seconds": round(time.time() - t0, 3)})
        log(f"  [krr fold {k}] fit on {n} windows, g {g:g} lambda {lam:g} (val R2 {val_best:+.4f}) {time.time() - t0:.0f} s")
        del d2, zt, zv, ze, yt, alpha
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return p, record


def hyperparameters(smoke: bool = False, device=None) -> dict:
    g_grid, lambdas = (G_GRID[:2], LAMBDAS[::3]) if smoke else (G_GRID, LAMBDAS)
    return {"kernel": "exp(-gamma |x - x'|^2), gamma = g / median squared distance between fitting windows",
            "g_grid": list(g_grid), "lambdas": [float(v) for v in lambdas], "train_step": TRAIN_STEP,
            "median_pairs": N_PAIRS, "selection": "R2 on the validation sequences, g outer, lambda inner, first of equal maxima",
            "device": str(device or default_device()), "dtype": "float64"}
