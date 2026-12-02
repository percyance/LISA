"""Digital signal processing on the CPU (numpy and scipy): the reference backend.

Every filter and every reduction behind the features of the paper (Methods, "Feature extraction") is defined here.
:mod:`lisa.gpu` exposes the same functions on CUDA and returns the same numbers. Conventions of both backends:

* A signal is an array of shape ``(T, C)``, samples x channels, in microvolts, held in float32. Filters keep their
  state in float64 and return float32.
* :func:`sosfilt` is a cascade of second-order sections in transposed direct form II with scipy's operation order and
  without fused multiply-adds. It runs in blocks of :data:`BLOCK` samples: each block is filtered from rest, the state
  at the start of every block is carried forward by the filter's exact zero-input state map over one block (computed by
  scipy), and every block is filtered again from its true starting state. In the first block the output equals
  ``scipy.signal.sosfilt`` in float64 rounded to float32; after it the carried state differs from scipy's sequential
  recursion by float64 rounding only (relative 1e-16), which changes a float32 output in about one sample in 1e9.
  The GPU backend runs the same arithmetic in parallel over blocks.
* :func:`sosfiltfilt` and :func:`filtfilt_ba` follow scipy's defaults (odd extension of ``3 * ntaps`` samples, both
  passes started from the steady state of the first sample), with the extension and the intermediate signal in
  float32.
* The float32 reductions used by the features (the mean across channels of the common average reference, the column
  sums of the threshold-crossing RMS and the start level of ESA's low-pass) are summed in the order of the GPU's
  reduction kernel (PyTorch 2.8 on an NVIDIA A100), so that the two backends, and the values of the paper, agree bit
  for bit. The across-channel median is an exact order statistic on both.
"""
from __future__ import annotations

import functools

import numpy as np
from scipy import signal

__all__ = [
    "BLOCK", "to_array", "to_numpy", "constant", "abs", "neg_part", "sqrt_nonneg", "concat", "take_rows",
    "normalize_sos", "sos_from_ba", "state_map", "steady_state", "zero_state",
    "sosfilt", "sosfiltfilt", "filtfilt_ba",
    "median_rows", "sum_rows", "mean_rows", "sum_cols", "mean_cols",
]

#: Samples per block of the block-parallel recursion (the same on both backends: it sets where the state is carried).
BLOCK = 2048

#: Streaming multiprocessors and resident threads per multiprocessor of the reference GPU (NVIDIA A100). They set how
#: the GPU splits a long column sum across thread blocks, and with it the float32 summation order reproduced here.
GPU_SM_COUNT = 108
GPU_THREADS_PER_SM = 2048

_WARP = 32          # threads per warp
_UNROLL = 4         # accumulators per thread in the GPU's reduction kernel
_MAX_THREADS = 512  # threads per block of the GPU's reduction kernel


# ---------------------------------------------------------------------------------------------------------------------
# arrays
# ---------------------------------------------------------------------------------------------------------------------
def to_array(x) -> np.ndarray:
    """``x`` as a C-contiguous float32 array of shape ``(T, C)`` (a 1-D input becomes one column)."""
    a = np.ascontiguousarray(x, dtype=np.float32)
    return a[:, None] if a.ndim == 1 else a


def to_numpy(x) -> np.ndarray:
    """The array itself (the GPU backend copies to the host here)."""
    return np.asarray(x)


def constant(values, dtype=np.float32) -> np.ndarray:
    """A small array of constants (thresholds, channel means) in the backend's memory."""
    return np.asarray(values, dtype=dtype)


def abs(x):  # noqa: A001 - mirrors numpy / torch
    """Full-wave rectifier ``|x|``."""
    return np.abs(x)


def neg_part(x):
    """Negative half-wave rectifier ``max(-x, 0)`` (the trough side of extracellular spikes)."""
    return np.maximum(-x, np.float32(0))


def sqrt_nonneg(x):
    """``sqrt(max(x, 0))``."""
    return np.sqrt(np.maximum(x, np.float32(0)))


def concat(xs):
    """Concatenation along the first axis."""
    return np.concatenate(xs, axis=0)


def take_rows(x, rows) -> np.ndarray:
    """Rows ``rows`` of ``x`` as a numpy array."""
    return x[rows]


# ---------------------------------------------------------------------------------------------------------------------
# filter design helpers (shared with lisa.gpu)
# ---------------------------------------------------------------------------------------------------------------------
def normalize_sos(sos) -> np.ndarray:
    """Second-order sections as float64, each divided by its own ``a0`` (shape ``(n_sections, 6)``)."""
    sos = np.array(sos, dtype=np.float64, copy=True).reshape(-1, 6)
    return np.ascontiguousarray(sos / sos[:, 3:4])


def sos_from_ba(b, a) -> np.ndarray:
    """A transfer function as second-order sections (``scipy.signal.tf2sos``)."""
    return signal.tf2sos(np.atleast_1d(b), np.atleast_1d(a))


@functools.lru_cache(maxsize=256)
def _state_map(sos_bytes: bytes, n: int) -> np.ndarray:
    sos = np.frombuffer(sos_bytes, dtype=np.float64).reshape(-1, 6).copy()
    m = 2 * len(sos)
    zi = np.zeros((len(sos), 2, m))
    for j in range(m):
        zi[j // 2, j % 2, j] = 1.0
    _, zf = signal.sosfilt(sos, np.zeros((int(n), m)), axis=0, zi=zi)
    return np.ascontiguousarray(zf.reshape(m, m))


def state_map(sos, n: int) -> np.ndarray:
    """Zero-input state map of the cascade over ``n`` samples, ``(2 n_sections, 2 n_sections)``: column ``j`` is the
    state reached from the unit state ``j`` (state ``2 i + k`` is register ``k`` of section ``i``); computed by
    scipy."""
    return _state_map(normalize_sos(sos).tobytes(), int(n))


def steady_state(sos, level) -> np.ndarray:
    """Filter state ``(n_sections, 2, C)`` of a constant input equal to ``level`` (``C`` values): scipy's
    ``sosfilt_zi`` times the level, so that the filter starts as if the input had always been at that level."""
    zi = signal.sosfilt_zi(normalize_sos(sos))
    level = np.asarray(level, dtype=np.float64).reshape(-1)
    return zi[:, :, None] * level[None, None, :]


def zero_state(n_sections: int, n_channels: int) -> np.ndarray:
    """A filter at rest, ``(n_sections, 2, C)``."""
    return np.zeros((n_sections, 2, n_channels))


# ---------------------------------------------------------------------------------------------------------------------
# the block-parallel recursion
# ---------------------------------------------------------------------------------------------------------------------
def _coefficients(sos: np.ndarray) -> list:
    return [tuple(float(c) for c in sos[i, [0, 1, 2, 4, 5]]) for i in range(len(sos))]


def _run(xb: np.ndarray, n: int, coef: list, z: list, out: np.ndarray | None = None) -> None:
    """Advance the cascade over rows ``0 .. n-1`` of every block of ``xb`` ``(K, rows, C)`` from the states ``z`` (list
    of ``2 n_sections`` float64 arrays ``(K, C)``, updated in place); ``out`` ``(K, rows, C)`` receives the float32
    outputs. One transposed direct form II step per section: ``y = b0 x + z0``, ``z0 = (b1 x - a1 y) + z1``,
    ``z1 = b2 x - a2 y``, every product and sum rounded on its own (no fused multiply-add)."""
    K, _, C = xb.shape
    ys = [np.empty((K, C)) for _ in coef]
    t1, t2 = np.empty((K, C)), np.empty((K, C))
    v64 = np.empty((K, C))
    for t in range(n):
        v64[...] = xb[:, t, :]
        v = v64
        for i, (b0, b1, b2, a1, a2) in enumerate(coef):
            y = ys[i]
            np.multiply(b0, v, out=y)
            y += z[2 * i]                                # y = b0 v + z0
            np.multiply(b1, v, out=t1)
            np.multiply(a1, y, out=t2)
            t1 -= t2
            t1 += z[2 * i + 1]                           # z0' = (b1 v - a1 y) + z1
            z1 = z[2 * i + 1]
            np.multiply(b2, v, out=z1)
            np.multiply(a2, y, out=t2)
            z1 -= t2                                     # z1' = b2 v - a2 y
            z[2 * i], t1 = t1, z[2 * i]
            v = y
        if out is not None:
            out[:, t, :] = v


def _apply_map(row: np.ndarray, states: list) -> np.ndarray:
    """``sum_j row[j] * states[j]``, summed left to right (the GPU's order)."""
    acc = row[0] * states[0]
    for j in range(1, len(states)):
        acc = acc + row[j] * states[j]
    return acc


def scan(x: np.ndarray, sos: np.ndarray, z0: np.ndarray, block: int = BLOCK):
    """The recursion of :func:`sosfilt` on a float32 array ``x`` ``(T, C)``, normalized ``sos`` and the float64
    starting state ``z0`` ``(2 n_sections, C)``. Returns ``(y, zf)``: float32 output and float64 final state."""
    T, C = x.shape
    s = len(sos)
    m = 2 * s
    if T == 0:
        return np.empty((0, C), np.float32), np.array(z0, dtype=np.float64, copy=True)
    coef = _coefficients(sos)
    K = -(-T // block)
    full = K - 1                       # blocks of `block` rows; the last block holds the remaining r rows
    r = T - full * block
    head = x[:full * block].reshape(full, block, C)
    tail = x[full * block:].reshape(1, r, C)
    # pass 1: every block from rest, its final state
    if full:
        z = [np.zeros((full, C)) for _ in range(m)]
        _run(head, block, coef, z)
        local = np.stack(z, 1)
    zt = [np.zeros((1, C)) for _ in range(m)]
    _run(tail, r, coef, zt)
    local_tail = np.stack(zt, 1)[0]
    # carry: the true starting state of block k = map(starting state of block k-1) + local final state of block k-1
    phi = state_map(sos, block)
    starts = np.empty((K, m, C))
    cur = [np.array(z0[i], dtype=np.float64, copy=True) for i in range(m)]
    starts[0] = np.stack(cur)
    for k in range(1, K):
        cur = [_apply_map(phi[i], cur) + local[k - 1, i] for i in range(m)]
        starts[k] = np.stack(cur)
    # pass 3: every block from its starting state
    y = np.empty((T, C), np.float32)
    if full:
        z = [starts[:full, i].copy() for i in range(m)]
        _run(head, block, coef, z, out=y[:full * block].reshape(full, block, C))
    z = [starts[K - 1:K, i].copy() for i in range(m)]
    _run(tail, r, coef, z, out=y[full * block:].reshape(1, r, C))
    # final state after the last row
    phi_r = state_map(sos, r)
    last = [starts[K - 1, j] for j in range(m)]
    zf = np.stack([_apply_map(phi_r[i], last) + local_tail[i] for i in range(m)])
    return y, zf


def _state_in(zi, n_sections: int, n_channels: int) -> np.ndarray:
    z = np.asarray(zi, dtype=np.float64)
    return np.ascontiguousarray(np.broadcast_to(z.reshape(n_sections, 2, -1), (n_sections, 2, n_channels))
                                .reshape(2 * n_sections, n_channels))


def sosfilt(x, sos, zi=None, block: int = BLOCK):
    """Causal IIR filter (second-order sections) along axis 0 of ``x`` ``(T, C)``.

    Same contract as ``scipy.signal.sosfilt(sos, x, axis=0, zi=zi)``: without ``zi`` the filter starts at rest and the
    float32 output is returned; with ``zi`` (``(n_sections, 2, C)`` or broadcastable, float64) the pair
    ``(y, zf)`` is returned. See the module docstring for the arithmetic.
    """
    x = to_array(x)
    sos = normalize_sos(sos)
    s, C = len(sos), x.shape[1]
    z0 = np.zeros((2 * s, C)) if zi is None else _state_in(zi, s, C)
    y, zf = scan(x, sos, z0, block)
    return y if zi is None else (y, zf.reshape(s, 2, C))


def _odd_ext(x: np.ndarray, n: int) -> np.ndarray:
    left = 2 * x[:1] - x[n:0:-1]
    right = 2 * x[-1:] - x[-2:-n - 2:-1]
    return np.ascontiguousarray(np.concatenate([left, x, right], axis=0))


def _filtfilt(x: np.ndarray, sos: np.ndarray, padlen: int, block: int) -> np.ndarray:
    sos = normalize_sos(sos)
    T = x.shape[0]
    if T <= padlen:
        raise ValueError(f"the input ({T} rows) must be longer than padlen ({padlen}), as in scipy")
    ext = _odd_ext(x, padlen) if padlen > 0 else x
    zi = signal.sosfilt_zi(sos).reshape(-1, 1)
    y, _ = scan(ext, sos, zi * ext[:1].astype(np.float64), block)
    yr = np.ascontiguousarray(y[::-1])
    y2, _ = scan(yr, sos, zi * yr[:1].astype(np.float64), block)
    return np.ascontiguousarray(y2[::-1][padlen:padlen + T])


def sosfiltfilt(x, sos, block: int = BLOCK) -> np.ndarray:
    """Zero-phase filter, scipy's ``sosfiltfilt(sos, x, axis=0)`` with its defaults (odd extension by
    ``3 * ntaps`` samples, both passes from the steady state of the first sample)."""
    sos = np.asarray(sos, dtype=np.float64).reshape(-1, 6)
    ntaps = 2 * len(sos) + 1 - min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum()))
    return _filtfilt(to_array(x), sos, 3 * ntaps, block)


def filtfilt_ba(x, b, a, block: int = BLOCK) -> np.ndarray:
    """Zero-phase filter, scipy's ``filtfilt(b, a, x, axis=0)`` with its defaults (``padlen = 3 max(len(a),
    len(b))``); the transfer function runs as second-order sections from the same steady state."""
    b, a = np.atleast_1d(b), np.atleast_1d(a)
    return _filtfilt(to_array(x), sos_from_ba(b, a), 3 * max(len(a), len(b)), block)


# ---------------------------------------------------------------------------------------------------------------------
# reductions
# ---------------------------------------------------------------------------------------------------------------------
def median_rows(x) -> np.ndarray:
    """Median across channels at every sample (float32; the mean of the two middle values for an even count)."""
    x = to_array(x)
    C = x.shape[1]
    lo, hi = (C - 1) // 2, C // 2
    p = np.partition(x, sorted({lo, hi}), axis=1)
    if lo == hi:
        return np.ascontiguousarray(p[:, lo])
    return (p[:, lo] + p[:, hi]) * np.float32(0.5)


def _last_pow2(n: int) -> int:
    n = int(n)
    for s in (1, 2, 4, 8, 16):
        n |= n >> s
    return max(1, n - (n >> 1))


def _block_dims(dim0: int, dim1: int, max_threads: int) -> tuple:
    """Block width and height of the GPU's reduction kernel for ``dim0`` lanes and ``dim1`` rows."""
    d0 = _last_pow2(dim0) if dim0 < max_threads else max_threads
    d1 = _last_pow2(dim1) if dim1 < max_threads else max_threads
    width = min(d0, _WARP)
    height = min(d1, max_threads // width)
    width = min(d0, max_threads // height)
    return width, height


def _lane_tree(v: np.ndarray) -> np.ndarray:
    """Sum over the last axis (the lanes of one output) in the order of the GPU's intra-block reduction: lanes beyond
    a warp folded onto the first warp by halves, then neighboring pairs, pairs of pairs, ... within the warp."""
    width = v.shape[-1]
    off = width // 2
    while off >= _WARP:
        v = v[..., :off] + v[..., off:2 * off]
        off //= 2
    while v.shape[-1] > 1:
        v = v[..., 0::2] + v[..., 1::2]
    return v[..., 0]


def _halves_tree(v: np.ndarray) -> np.ndarray:
    """Sum over axis 0 by halves (offsets h/2, h/4, ..., 1), the GPU's reduction across the rows of a thread block."""
    while v.shape[0] > 1:
        h = v.shape[0] // 2
        v = v[:h] + v[h:2 * h]
    return v[0]


def sum_rows(x) -> np.ndarray:
    """Sum across channels at every sample (``(T,)``) in the float32 order of the GPU's reduction kernel."""
    x = to_array(x)
    T, C = x.shape
    zero = np.float32(0)
    vec = C > 128                                     # the kernel loads four channels at a time
    width, height = _block_dims(C // 4 if vec else C, T, _MAX_THREADS)
    if -(-C // width) >= min(height * 16, 256):
        raise NotImplementedError(f"{C} channels: the GPU splits a row across warps; not reproduced here")
    if not vec:
        acc = [np.zeros((T, width), np.float32) for _ in range(_UNROLL)]
        for p in range(-(-C // width)):                 # lane l takes channels l, l + width, ...; accumulator p % 4
            cols = np.arange(width) + p * width
            ok = cols < C
            acc[p % _UNROLL][:, ok] = acc[p % _UNROLL][:, ok] + x[:, cols[ok]]
        return _lane_tree(((acc[0] + acc[1]) + acc[2]) + acc[3])
    out = np.empty(T, np.float32)
    shift_of_row = (np.arange(T, dtype=np.int64) * C) % 4  # misalignment of each row's first element (16-byte loads)
    for shift in range(4):
        rows = np.flatnonzero(shift_of_row == shift)
        if rows.size == 0:
            continue
        X = x[rows]
        acc = [np.zeros((len(rows), width), np.float32) for _ in range(4)]
        if shift:                                       # lanes shift..3 take the row's first 4 - shift channels
            for lane in range(shift, 4):
                acc[0][:, lane] = zero + X[:, lane - shift]
            X = X[:, 4 - shift:]
        end = X.shape[1]
        n_vec = end // 4
        for p in range(-(-n_vec // width)):             # lane l takes vectors l, l + width, ...
            vi = np.arange(width) + p * width
            ok = vi < n_vec
            for i in range(4):
                acc[i][:, ok] = acc[i][:, ok] + X[:, vi[ok] * 4 + i]
        tail = end - end % 4
        for lane in range(end % 4):
            acc[0][:, lane] = acc[0][:, lane] + X[:, tail + lane]
        out[rows] = _lane_tree(((acc[0] + acc[1]) + acc[2]) + acc[3])
    return out


def mean_rows(x) -> np.ndarray:
    """Mean across channels at every sample (float32, the GPU kernel's order and scale factor): the common average
    reference."""
    x = to_array(x)
    T, C = x.shape
    factor = np.float32(np.float32(T) / np.float32(T * C))
    return sum_rows(x) * factor


def _column_config(T: int, C: int, itemsize: int) -> tuple:
    """Threads of the GPU's column reduction: (rows per thread block, thread blocks per column, threads split rows)."""
    vec = 4
    while C % vec:                                   # outputs per thread (the array is assumed to start aligned)
        vec //= 2
    max_threads = _MAX_THREADS // vec
    width, height = _block_dims(C // vec, T, max_threads)
    split = T >= min(height * 16, 256)
    if not split:
        return 1, 1, False
    per_thread = -(-T // height)
    grid_x = -(-(C // vec) // width)
    target = GPU_SM_COUNT * (GPU_THREADS_PER_SM // (width * height))
    ctas = 1
    if per_thread >= 256 and grid_x <= target:
        ctas = max(min(-(-target // grid_x), -(-per_thread // 16)), -(-per_thread // 256))
    return height, ctas, True


def sum_cols(x, dtype=None) -> np.ndarray:
    """Sum over samples of every channel (``(C,)``) in the order of the GPU's reduction kernel, accumulated in the
    array's own precision (float32 or float64)."""
    x = np.ascontiguousarray(x, dtype=dtype or (np.float64 if np.asarray(x).dtype == np.float64 else np.float32))
    T, C = x.shape
    dt = x.dtype.type
    height, ctas, split = _column_config(T, C, x.dtype.itemsize)
    stride = height * ctas if split else 1
    n_thr = height * ctas if split else 1
    first = np.arange(n_thr) if split else np.zeros(1, np.int64)
    # thread t of block c (t + height * c) takes rows first, first + stride, ...; accumulator p % 4
    assert (first < T).all(), "every thread of the GPU reduction must hold a row"
    acc = [np.zeros((n_thr, C), dt) for _ in range(_UNROLL)]
    for p in range(-(-T // stride)):
        rows = first + p * stride
        ok = rows < T
        k = p % _UNROLL
        acc[k][ok] = acc[k][ok] + x[rows[ok]]
    v = ((acc[0] + acc[1]) + acc[2]) + acc[3]
    if not split:
        return v[0]
    part = np.stack([_halves_tree(v[c * height:(c + 1) * height]) for c in range(ctas)])   # one partial per block
    if ctas == 1:
        return part[0]
    w = np.zeros((height, C), dt)                     # the last block: thread t sums partials t, t + height, ...
    for j in range(ctas):
        w[j % height] = w[j % height] + part[j]
    return _halves_tree(w)


def mean_cols(x) -> np.ndarray:
    """Mean over samples of every channel (the GPU kernel's order and scale factor, in the array's precision)."""
    x = np.asarray(x)
    dt = np.float64 if x.dtype == np.float64 else np.float32
    T, C = x.shape
    factor = dt(dt(C) / dt(T * C))
    return sum_cols(x, dt) * factor
