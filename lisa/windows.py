"""Time grid of the features: 20 ms steps, trailing windows, trials, sequences and behavioral targets.

Every gap-free segment of a recording is cut into steps of 20 ms whose edges are the nearest samples to multiples of
20 ms from the segment's first sample. A feature value belongs to the end of a step: the trailing window of ``n``
steps ending there (the baselines' 200 ms windows, ``n = 10``) or the reading of LISA's integrator at that sample.
Windows never cross a segment edge; a segment shorter than one window has no windows. The recording is processed in
blocks of 20 s with 1 s of signal before and after each block (:func:`chunks`); filters start at the beginning of the
lead-in, so that within a segment every value is computed from at least 1 s of preceding signal.

Behavior: the target of a window is the mean of the decoded variables over the last step (ten points, linearly
interpolated); its trial is the trial interval holding the window's end (``-1`` outside every trial); its sequence is
one id per trial and segment piece (a trial cut by a recording gap becomes two sequences), numbered in order of
``(trial, segment)``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

STEP_S = 0.02       # step of the feature grid (s)
CHUNK_S = 20.0      # processing block (s)
PAD_S = 1.0         # signal read before and after each block (s)


def bin_edges(n: int, fs: float, step_s: float = STEP_S) -> np.ndarray:
    """Sample index of every step edge of a segment of ``n`` samples (the last edge is at most ``n``)."""
    e = np.round(np.arange(0, n / fs + 1e-12, step_s) * fs).astype(np.int64)
    return e[e <= n]


def chunks(n: int, fs: float, chunk_s: float = CHUNK_S, pad_s: float = PAD_S):
    """Blocks of a segment: ``(a, b, pa, pb)``, the block ``a:b`` and the samples ``pa:pb`` read for it."""
    L, P = int(chunk_s * fs), int(pad_s * fs)
    for a in range(0, n, L):
        b = min(a + L, n)
        yield a, b, max(0, a - P), min(n, b + P)


@dataclass
class ChunkSteps:
    """The steps of the samples ``a:b`` of a segment with edges ``edges``."""

    idx: np.ndarray      # sample index of every row of the block
    step: np.ndarray     # step of every row (-1 before the first edge, n_steps after the last)
    inside: np.ndarray   # row lies in a step
    last: np.ndarray     # row is the last sample of its step (where a reading is taken)


def chunk_steps(edges: np.ndarray, a: int, b: int) -> ChunkSteps:
    nb = len(edges) - 1
    idx = np.arange(a, b)
    step = np.searchsorted(edges, idx, side="right") - 1
    inside = (step >= 0) & (step < nb)
    last = inside & (idx == edges[np.clip(step + 1, 0, nb)] - 1)
    return ChunkSteps(idx, step, inside, last)


def accumulate(S: np.ndarray, N: np.ndarray, steps: np.ndarray, values: np.ndarray) -> None:
    """Add ``values`` (rows in time order, float64) to the per-step sums ``S`` and their counts to ``N``: the rows of
    each step are summed with numpy's ``add.reduceat`` (first row, then the rest pairwise)."""
    if steps.size == 0:
        return
    st = np.r_[0, np.flatnonzero(np.diff(steps)) + 1]
    S[steps[st]] += np.add.reduceat(values, st, axis=0)
    N[steps[st]] += np.diff(np.r_[st, len(steps)])


def accumulate_counts(S: np.ndarray, N: np.ndarray, steps: np.ndarray, events: np.ndarray) -> None:
    """As :func:`accumulate` for 0 / 1 events (exact integer counts)."""
    if steps.size == 0:
        return
    st = np.r_[0, np.flatnonzero(np.diff(steps)) + 1]
    S[steps[st]] += np.add.reduceat(events, st, axis=0, dtype=np.int64)
    N[steps[st]] += np.diff(np.r_[st, len(steps)])


def window_means(S: np.ndarray, N: np.ndarray, n_steps: int) -> np.ndarray:
    """Mean over the trailing ``n_steps`` steps of every window (sums over steps by differences of cumulative sums)."""
    cs = np.vstack([np.zeros((1, S.shape[1])), np.cumsum(S, 0)])
    cn = np.r_[0, np.cumsum(N)]
    ws = cs[n_steps:] - cs[:-n_steps]
    return (ws / np.maximum(cn[n_steps:] - cn[:-n_steps], 1)[:, None]).astype(np.float32)


def exact_window_start(edges: np.ndarray, n_steps: int, n_samples: int) -> np.ndarray:
    """First sample of the window of exactly ``n_samples`` samples ending at every window end ``edges[n_steps:]``.

    The window must start inside its first step, ``edges[k] <= start <= edges[k + 1]`` for the window of steps
    ``k .. k + n_steps - 1`` (asserted): it then holds the last ``n_steps - 1`` steps whole and the first step from
    ``start`` on (:func:`window_means_exact`). Empty for a segment with fewer than ``n_steps`` steps."""
    nb = len(edges) - 1
    if nb < n_steps:
        return np.zeros(0, np.int64)
    start = (edges[n_steps:] - n_samples).astype(np.int64)
    assert (start >= edges[:nb - n_steps + 1]).all() and (start <= edges[1:nb - n_steps + 2]).all(), \
        f"a window of {n_samples} samples does not start inside its first step"
    return start


def window_means_exact(S: np.ndarray, N: np.ndarray, T: np.ndarray, TN: np.ndarray, n_steps: int) -> np.ndarray:
    """Mean over the exact window ending at every window end: the sums of the trailing ``n_steps`` steps with the first
    step's sum and count (``S``, ``N``) replaced by those of its samples inside the window (``T``, ``TN``: per step, the
    samples from :func:`exact_window_start` of the window that starts in that step on)."""
    cs = np.vstack([np.zeros((1, S.shape[1])), np.cumsum(S, 0)])
    cn = np.r_[0, np.cumsum(N)]
    k = len(S) - n_steps + 1
    ws = cs[n_steps:] - cs[:-n_steps]
    wn = (cn[n_steps:] - cn[:-n_steps]) - N[:k] + TN[:k]
    assert (wn > 0).all(), "an exact window without samples"
    return ((ws - S[:k] + T[:k]) / wn[:, None]).astype(np.float32)


def window_rates(S: np.ndarray, n_steps: int, window_s: float) -> np.ndarray:
    """Events per second over the trailing ``n_steps`` steps (``window_s`` seconds) of every window."""
    cs = np.vstack([np.zeros((1, S.shape[1])), np.cumsum(S, 0)])
    return ((cs[n_steps:] - cs[:-n_steps]) / window_s).astype(np.float32)


def rc_on_steps(x: np.ndarray, a: float) -> np.ndarray:
    """One-pole RC on the step values of one segment, ``y[k] = a y[k-1] + (1 - a) x[k]``, from zero (float64)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.empty_like(x)
    prev = np.zeros(x.shape[1])
    for k in range(len(x)):
        prev = a * prev + (1 - a) * x[k]
        y[k] = prev
    return y


def box_from_readings(y: np.ndarray, segment: np.ndarray, a: float, n_box: int):
    """Trailing mean over ``n_box`` steps of the rectified signal, recovered from consecutive RC readings: the mean of
    step ``k`` is ``(y[k] - a y[k-1]) / (1 - a)`` (RC-weighted inside the step), and the window takes the last
    ``n_box`` of them, within each segment. The first ``n_box`` windows of a segment have no full history and take the
    value of the first full one. Returns the float32 values and a mask of those first windows."""
    out = np.empty(y.shape, dtype=np.float64)
    filled = np.zeros(len(y), bool)
    for s in np.unique(segment):
        i = np.flatnonzero(segment == s)
        assert (np.diff(i) == 1).all(), "the windows of a segment must be contiguous"
        ys = y[i].astype(np.float64)
        assert len(ys) > n_box, "segment shorter than the boxcar"
        m = (ys[1:] - a * ys[:-1]) / (1.0 - a)
        c = np.vstack([np.zeros((1, ys.shape[1])), np.cumsum(m, 0)])
        b = (c[n_box:] - c[:-n_box]) / n_box
        out[i[n_box:]] = b
        out[i[:n_box]] = b[0]
        filled[i[:n_box]] = True
    return out.astype(np.float32), filled


@dataclass
class Grid:
    """The windows of ``n_steps`` steps of a recording, all segments in order."""

    n_steps: int
    t_end: np.ndarray                    # window end on the recording clock (s), float64
    segment: np.ndarray                  # segment index, int32
    step: np.ndarray                     # index of the window's last step within its segment
    end_sample: np.ndarray               # recording sample index (all segments counted in order) of the window's end
    pieces: list = field(default_factory=list)   # (segment, first window, last window + 1)


def make_grid(segments: list, edges: dict, fs: float, n_steps: int) -> Grid:
    """Windows of ``n_steps`` steps of every segment that has at least ``n_steps`` steps (``edges``: segment index ->
    step edges)."""
    t_end, seg, step, end = [], [], [], []
    pieces, g0, n_win = [], 0, 0
    for si, s in enumerate(segments):
        e = edges.get(si)
        if e is not None and len(e) - 1 >= n_steps:
            nb = len(e) - 1
            t_end.append(s.times(e[n_steps:] / fs))
            seg.append(np.full(nb - n_steps + 1, si, np.int32))
            step.append(np.arange(n_steps - 1, nb))
            end.append(g0 + e[n_steps:])
            pieces.append((si, n_win, n_win + nb - n_steps + 1))
            n_win += nb - n_steps + 1
        g0 += s.n
    cat = lambda v, dt: np.concatenate(v).astype(dt) if v else np.zeros(0, dt)  # noqa: E731
    return Grid(n_steps, cat(t_end, np.float64), cat(seg, np.int32), cat(step, np.int64), cat(end, np.int64), pieces)


def trial_ids(t_end: np.ndarray, trials: np.ndarray | None) -> np.ndarray:
    """Index of the trial interval ``[start, end]`` holding each window end (``-1`` outside every trial)."""
    if trials is None or len(trials) == 0:
        return np.full(len(t_end), -1, np.int32)
    tr = np.asarray(trials, dtype=np.float64)
    k = np.searchsorted(tr[:, 0], t_end, side="right") - 1
    return np.where((k >= 0) & (t_end <= tr[np.clip(k, 0, len(tr) - 1), 1]), k, -1).astype(np.int32)


def sequence_ids(trial: np.ndarray, segment: np.ndarray) -> np.ndarray:
    """One id per (trial, segment) piece, numbered in order of trial then segment; ``-1`` outside every trial."""
    if len(trial) == 0:
        return np.zeros(0, np.int32)
    key = np.where(trial >= 0, trial.astype(np.int64) * 10000 + segment, -1)
    _, seq = np.unique(key, return_inverse=True)
    return np.where(trial >= 0, seq - (key.min() < 0), -1).astype(np.int32)


def targets(t_end: np.ndarray, t: np.ndarray, y: np.ndarray, step_s: float = STEP_S, m: int = 10) -> np.ndarray:
    """Mean of each decoded variable over the last step of every window (``m`` points, linear interpolation; NaN
    outside the behavioral record)."""
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    tq = t_end[:, None] - step_s * (np.arange(m) + 0.5)[None, :] / m
    cols = [np.interp(tq, t, y[:, j], left=np.nan, right=np.nan).mean(1) for j in range(y.shape[1])]
    return (np.stack(cols, 1) if cols else np.zeros((len(t_end), 0))).astype(np.float32)
