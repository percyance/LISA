"""Paired statistics across sessions (Methods, "Statistics and reproducibility").

Every comparison is made on the per-session difference ``d`` of fold-mean R2 (for example LISA minus a baseline):

* :func:`wilcoxon_p`: exact two-sided Wilcoxon signed-rank test, no correction for multiple comparisons. Zero differences
  are dropped (Wilcoxon's rule), tied absolute differences get average ranks and, when ties make the signed-rank sum
  fractional, it is rounded conservatively before the exact null distribution is read (SciPy 1.15,
  ``scipy.stats.wilcoxon(d, alternative="two-sided", method="exact")``). With n sessions the smallest attainable P is
  2 / 2^n (n = 7: 0.016; n = 9: 0.0039; n = 30: 1.9e-9).
* :func:`hodges_lehmann`: median of the n (n + 1) / 2 Walsh averages ``(d_i + d_j) / 2``, ``i <= j``.
* :func:`hl_ci`: its exact confidence interval from the null distribution of the signed-rank statistic: with ``k`` the
  largest value whose null probability ``P(T+ <= k)`` does not exceed ``(1 - conf) / 2``, the interval runs from the
  ``(k + 1)``-th smallest to the ``(k + 1)``-th largest Walsh average; none exists for very small n (two sessions).
"""
from __future__ import annotations

import numpy as np
from scipy import stats as _st


def signed_rank_null_cdf(n: int) -> np.ndarray:
    """``P(T+ <= t)``, t = 0 .. n (n + 1) / 2, of the signed-rank sum of n untied non-zero differences under H0."""
    counts = np.zeros(n * (n + 1) // 2 + 1)
    counts[0] = 1.0
    for r in range(1, n + 1):
        counts[r:] = counts[r:] + counts[:-r].copy()
    return np.cumsum(counts) / 2.0 ** n


def wilcoxon_p(d) -> float:
    """Exact two-sided Wilcoxon signed-rank P of the paired differences ``d``; 1.0 when every difference is zero."""
    d = np.asarray(d, float)
    if not np.any(d != 0):
        return 1.0
    return float(_st.wilcoxon(d, alternative="two-sided", method="exact").pvalue)


def walsh_averages(d) -> np.ndarray:
    d = np.asarray(d, float)
    i, j = np.triu_indices(len(d))
    return np.sort((d[i] + d[j]) / 2.0)


def hodges_lehmann(d) -> float:
    """Hodges-Lehmann estimate of the location of ``d`` (median of the Walsh averages)."""
    return float(np.median(walsh_averages(d)))


def hl_ci(d, conf: float = 0.95) -> tuple:
    """(estimate, low, high) with the exact ``conf`` interval; (estimate, None, None) when no interval reaches it."""
    w = walsh_averages(d)
    est = float(np.median(w))
    ks = np.flatnonzero(signed_rank_null_cdf(len(np.asarray(d))) <= round((1 - conf) / 2, 12))
    if ks.size == 0:
        return est, None, None
    k = int(ks[-1])
    return est, float(w[k]), float(w[len(w) - 1 - k])


def stars(p, ns: str = "ns") -> str:
    """'***' (P < 0.001), '**' (< 0.01), '*' (< 0.05), else ``ns``; ``ns`` also for a missing P."""
    if p is None or not np.isfinite(p) or p >= 0.05:
        return ns
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*"


def paired_summary(d, min_n_test: int = 3, conf: float = 0.95) -> dict:
    """Per-session differences summarized: n, sessions above zero, median, Hodges-Lehmann estimate with its exact
    interval, and the exact Wilcoxon P (None with fewer than ``min_n_test`` sessions or when every difference is zero)."""
    d = np.asarray(d, float)
    est, lo, hi = hl_ci(d, conf) if len(d) else (None, None, None)
    p = wilcoxon_p(d) if len(d) >= min_n_test and np.any(d != 0) else None
    return {"n": int(len(d)), "n_higher": int((d > 0).sum()), "median_diff": float(np.median(d)) if len(d) else None,
            "hl": est, "ci_low": lo, "ci_high": hi, "p": p}
