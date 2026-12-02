"""Cross-validation protocol shared by every decoder (Methods, "Neural decoding and performance evaluation").

Sequences. The windows of a feature file carry a sequence id ``seq`` (-1 outside every sequence): a trial, or for the rat
and the mouse a 5 s block standing in for a trial. A window is usable when it lies in a sequence and its behavioral target
is finite; a sequence is used when it has at least :data:`MIN_WINDOWS` usable windows.

Folds. The used sequences (in increasing id) are permuted once with ``numpy.random.default_rng(seed)`` and cut into
:data:`N_FOLDS` near-equal folds (``numpy.array_split``); each fold is the test set once. For fold ``k`` the sequences of the
other folds are the training sequences, of which ``max(1, round(VAL_FRAC * n))`` are drawn without replacement with
``numpy.random.default_rng(seed + 1 + k)`` for validation (early stopping of the networks, the penalty of ridge, the scale
and penalty of kernel ridge); the rest are the fitting sequences. Every feature and decoder of a session therefore sees the
same folds.

Inputs. Ridge and kernel ridge standardize every input channel with the mean and standard deviation of the fitting windows
of the fold (a channel with zero standard deviation is left unscaled). The networks first subtract every channel's mean over
the usable windows of the session, then standardize with the fitting windows of the fold (standard deviation floored at
1e-12; a channel constant over the fitting windows but not over all used windows is held at its fitting value everywhere,
so that no window is scaled by a near-zero deviation). For the rat, every input channel is first clipped at the Tukey
fences (``TUKEY_K`` = 3 interquartile ranges beyond the quartiles) of the fitting windows of the fold; threshold-crossing
features (names starting with ``tcr``) are not clipped, because a channel with crossings in fewer than a quarter of the
windows has both fences at zero. For the mouse the networks' target is standardized with the mean and standard deviation of
the fitting windows of the fold and the predictions are mapped back before scoring.

Score. R2 is computed per output dimension and averaged over dimensions; ``r2_per_fold`` holds it for the test windows of
each fold, ``r2_fold_mean`` their mean over the folds (the value reported in the paper), and ``r2_pooled`` the R2 of the
test predictions of all folds taken together.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_FOLDS = 5
VAL_FRAC = 0.15
SEED = 0
MIN_WINDOWS = 5

# Tukey fences (in interquartile ranges) of the decoders' inputs, per dataset; 0 or absent = no clipping.
TUKEY_K = {"rat": 3.0}
# Datasets whose network target is standardized per fold (the lever velocity of the mouse is in encoder counts per second).
TARGET_ZSCORE = ("mouse",)
# Features that are never clipped (threshold-crossing rates and their RC versions).
UNCLIPPED_PREFIX = "tcr"
# Floor of the standard deviation in the networks' input scaling.
SD_FLOOR = 1e-12


@dataclass
class Split:
    """Folds of one feature file.

    Attributes
    ----------
    ids : ndarray (n_seq,)
        Ids of the used sequences, increasing.
    windows : list of ndarray
        Window indices (increasing) of every used sequence, in the order of ``ids``.
    usable : ndarray of bool (n_windows,)
        Windows that lie in a sequence and have a finite target (before the :data:`MIN_WINDOWS` rule).
    fold : ndarray (n_seq,)
        Test fold of every used sequence.
    fit : list of ndarray
        Per fold, indices into ``ids`` of the fitting sequences (increasing).
    val : list of ndarray
        Per fold, indices into ``ids`` of the validation sequences (in the order drawn).
    """

    ids: np.ndarray
    windows: list
    usable: np.ndarray
    fold: np.ndarray
    fit: list
    val: list

    @property
    def n_folds(self) -> int:
        return len(self.fit)

    def test(self, k: int) -> np.ndarray:
        """Indices into ``ids`` of the test sequences of fold ``k`` (increasing)."""
        return np.flatnonzero(self.fold == k)

    def rows(self, idx) -> np.ndarray:
        """Window indices of the sequences ``idx`` (indices into ``ids``), concatenated in that order."""
        idx = np.asarray(idx, int)
        if idx.size == 0:
            return np.zeros(0, int)
        return np.concatenate([self.windows[i] for i in idx])

    @property
    def used(self) -> np.ndarray:
        """Window indices of all used sequences."""
        return self.rows(np.arange(len(self.ids)))

    @property
    def n_windows(self) -> int:
        return int(sum(len(w) for w in self.windows))


def assign_folds(n: int, n_folds: int = N_FOLDS, seed: int = SEED) -> np.ndarray:
    """Test fold of each of ``n`` sequences: one random permutation cut into ``n_folds`` near-equal parts."""
    perm = np.random.default_rng(seed).permutation(n)
    fold = np.empty(n, int)
    for k, part in enumerate(np.array_split(perm, n_folds)):
        fold[part] = k
    return fold


def hold_out(train: np.ndarray, val_frac: float, rng: np.random.Generator) -> tuple:
    """(fitting, validation) indices: ``max(1, round(val_frac * len(train)))`` of ``train`` drawn without replacement.

    The fitting indices are sorted, the validation indices keep the order of the draw. ``round`` is Python's
    (half to even), as in the paper's runs.
    """
    n_val = max(1, int(round(val_frac * len(train))))
    val = rng.choice(train, n_val, replace=False)
    return np.setdiff1d(train, val), val


def make_split(seq: np.ndarray, y: np.ndarray, n_folds: int = N_FOLDS, val_frac: float = VAL_FRAC,
               seed: int = SEED, min_windows: int = MIN_WINDOWS) -> Split:
    """Folds and validation sequences of a feature file from its sequence ids and targets."""
    seq = np.asarray(seq)
    y = np.asarray(y, np.float64).reshape(len(seq), -1)
    usable = (seq >= 0) & np.isfinite(y).all(1)
    ids, counts = np.unique(seq[usable], return_counts=True)
    ids = ids[counts >= min_windows]
    idx = np.flatnonzero(usable & np.isin(seq, ids))
    order = idx[np.argsort(seq[idx], kind="stable")]               # windows grouped by sequence, time order within
    bounds = np.searchsorted(seq[order], ids, side="left")
    ends = np.searchsorted(seq[order], ids, side="right")
    windows = [order[a:b] for a, b in zip(bounds, ends)]
    fold = assign_folds(len(ids), n_folds, seed)
    fit, val = [], []
    for k in range(n_folds):
        f, v = hold_out(np.flatnonzero(fold != k), val_frac, np.random.default_rng(seed + 1 + k))
        fit.append(f)
        val.append(v)
    return Split(ids=ids, windows=windows, usable=usable, fold=fold, fit=fit, val=val)


def tukey_k(dataset: str, feature: str) -> float:
    """Tukey-fence factor applied to the inputs of ``feature`` in ``dataset`` (0 = no clipping)."""
    if feature.startswith(UNCLIPPED_PREFIX):
        return 0.0
    return float(TUKEY_K.get(dataset, 0.0))


def target_zscore(dataset: str) -> bool:
    """Whether the networks' target is standardized per fold in ``dataset``."""
    return dataset in TARGET_ZSCORE


def tukey_clip(x: np.ndarray, rows: np.ndarray, k: float) -> np.ndarray:
    """``x`` clipped per column to ``[Q1 - k IQR, Q3 + k IQR]`` of ``x[rows]``; ``x`` itself when ``k`` is 0."""
    if not k:
        return x
    q1, q3 = np.percentile(x[rows], [25, 75], axis=0)
    return np.clip(x, q1 - k * (q3 - q1), q3 + k * (q3 - q1))


def standardize_static(x: np.ndarray, rows: np.ndarray) -> tuple:
    """Mean and standard deviation of ``x[rows]`` per column (a zero deviation is replaced by 1): ridge and kernel ridge."""
    mu, sd = x[rows].mean(0), x[rows].std(0)
    sd[sd == 0] = 1.0
    return mu, sd


def standardize_network(x: np.ndarray, rows: np.ndarray, used: np.ndarray) -> tuple:
    """Network inputs standardized on the fitting windows ``rows``; returns (scaled copy, channels held constant).

    A channel constant over ``rows`` but not over ``used`` takes its value at the first fitting window in every window,
    so that its near-zero deviation cannot inflate the other windows; the deviation is floored at :data:`SD_FLOOR`.
    """
    const = np.ptp(x[rows], 0) == 0
    held = np.flatnonzero(const & (np.ptp(x[used], 0) > 0))
    if len(held):
        x = x.copy()
        x[:, held] = x[rows[0], held]
    return (x - x[rows].mean(0)) / np.maximum(x[rows].std(0), SD_FLOOR), held


def r2(y: np.ndarray, p: np.ndarray) -> float:
    """Coefficient of determination per output dimension, averaged over dimensions."""
    return float(np.mean([1 - ((y[:, j] - p[:, j]) ** 2).sum() / ((y[:, j] - y[:, j].mean()) ** 2).sum()
                          for j in range(y.shape[1])]))


def scores(y: np.ndarray, p: np.ndarray, split: Split, folds=None) -> dict:
    """R2 of each fold's test windows, their mean, the pooled R2 and the test window counts.

    Windows without a finite prediction are left out of every score (``folds``: the folds that were run).
    """
    folds = range(split.n_folds) if folds is None else folds
    per_fold, n_test = [], []
    for k in folds:
        w = split.rows(split.test(k))
        w = w[np.isfinite(p[w]).all(1)]
        per_fold.append(r2(y[w], p[w]))
        n_test.append(int(len(w)))
    m = np.isfinite(p).all(1)
    return {"r2_per_fold": per_fold, "r2_fold_mean": float(np.mean(per_fold)), "r2_pooled": r2(y[m], p[m]),
            "n_test_windows_per_fold": n_test}
