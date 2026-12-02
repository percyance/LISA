"""Spike tracking: how closely the amplitude of each narrow band follows the spike counts.

Methods, "Spike-tracking signal-to-noise ratio". The re-referenced signal x~_c(t) is split into 35 contiguous bands b
(1-4, 4-8, 8-13 and 13-32 Hz, then 31 logarithmically spaced bands of 0.27 octave up to 11.5 kHz; fourth-order
Butterworth band-pass filters run forward and backward). Each band is rectified and averaged over the 200 ms window w to
give its amplitude A_{c,b}[w] (windows stepped by 20 ms). The spike tracking of electrode c in band b is

    T_{c,b} = corr(A_{c,b}, n_c) - median_{j != c} corr(A_{c,b}, n_j),

where n_j are the threshold-crossing counts of electrode j in the same windows (:mod:`lisa.spikes`) and corr is the
Pearson correlation over windows. A time-shifted control, the correlation with the electrode's own counts circularly
shifted by at least 10 s (median over 20 shifts), is computed alongside (Fig. 1 c).

Implementation details that the numbers depend on (all as used for the paper):

* the 20 ms bins are aligned on the samples of each gap-free stretch, bin edges ``round(k * 0.02 * rate)``; a window is
  the mean of 10 consecutive bins of one stretch and never crosses a stretch edge; the counts are summed over the same
  bins; the windows of all stretches are concatenated before the correlations and the circular shifts;
* bands whose upper edge is at or below 900 Hz are filtered on the signal decimated by ten (``scipy.signal.decimate``,
  by 5 then by 2, order-8 Chebyshev, zero phase); the other bands at the full rate; each stretch is filtered only up to
  the end of its last whole 20 ms bin;
* a band is skipped when its center lies above 0.45 fs or its upper edge reaches fs / 2;
* an electrode enters the correlations of a spike set when it has at least 200 events of that set in the span;
* the 20 circular shifts are evenly spaced from 10 s (500 windows) to the record length minus 10 s.

The GPU backend (:mod:`lisa.gpu`) is the configuration of the paper; the CPU backend (:mod:`lisa.dsp`) runs the same
arithmetic on the host (filters with float32 input and output, float64 state; bin sums in float64).
"""
from __future__ import annotations

import concurrent.futures as cf
import time

import numpy as np
from scipy.signal import butter, decimate

STEP_MS = 20                  # bin step
WIN_MS = 200                  # window (10 bins)
SPLIT_HZ = 900.0              # bands with upper edge <= SPLIT_HZ are filtered on the signal decimated by ten
N_NULL = 20                   # circular shifts of the time-shifted control
MIN_SHIFT_S = 10.0            # smallest circular shift, both ways round
MIN_SPIKES = 200              # events of a set an electrode needs in the span to be scored
MIN_SEG_S = 5.0               # gap-free stretches shorter than this are not analyzed
SKIP_FRAC = 0.45              # skip a band whose center lies above SKIP_FRAC * fs
BAND_ORDER = 4                # Butterworth order of the band filters (run forward and backward)
READ_ROWS = 300_000           # rows per read when loading a span (memory bound only)
GATE_BAND_HZ = (500.0, 5000.0)
GATE_RATIO = 3.0              # sorted spikes must have a spike-triggered average this much taller than 25 ms later


# ------------------------------------------------------------------------------------------------------------------
# band grids
# ------------------------------------------------------------------------------------------------------------------
def _log_edges() -> np.ndarray:
    r = (11500 / 120) ** (1 / 24)
    return 120 * r ** np.arange(-7, 25)                       # 31.7 ... 11500 Hz, ratio r (0.274 octave)


def bands_standard() -> list:
    """The 35 bands of the paper: 1-4, 4-8, 8-13 and 13-31.7 Hz, then 31 log-spaced bands of 0.274 octave to 11.5 kHz."""
    e = _log_edges()
    return [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, float(e[0]))] + [(float(a), float(b)) for a, b in zip(e[:-1], e[1:])]


def bands_fine() -> list:
    """The 101 bands of the 30-session Monkey I analysis (Supplementary Fig. S2).

    The 35 standard bands plus bands of the same width (0.274 octave) whose lower edges step by a quarter of it,
    ``120 r^(m/4)`` for m = -3 .. 83 not divisible by 4 (lower edge >= 100 Hz, upper edge <= 7.5 kHz), sorted by center.
    """
    r = (11500 / 120) ** (1 / 24)
    out = bands_standard()
    for m in range(-3, 84):
        if m % 4:
            lo, hi = float(120 * r ** (m / 4)), float(120 * r ** (m / 4 + 1))
            assert lo >= 100 and hi <= 7500, (m, lo, hi)
            out.append((lo, hi))
    return sorted(out, key=lambda b: b[0] * b[1])


GRIDS = {"standard": bands_standard, "fine": bands_fine}


def skipped(band: tuple, fs: float) -> bool:
    """True when a band cannot be analyzed at sampling rate ``fs`` (center above 0.45 fs or upper edge at fs / 2)."""
    lo, hi = band
    return np.sqrt(lo * hi) > SKIP_FRAC * fs or hi >= fs / 2


# ------------------------------------------------------------------------------------------------------------------
# the analyzed span
# ------------------------------------------------------------------------------------------------------------------
# Span of the recording each st-SNR quantity is computed on (``span`` of the readers of lisa.io): the tracking on the
# readers' "tracking" span (from the start of the task to the end of the recording, the rats' usable spans); the PSD on
# the "decoding" span (the whole recording; the rats' usable spans), except the mouse, whose decoding span is the task
# alone (its whole recording); the unit waveforms on the whole recording ("recording").
PSD_SPAN = {"mouse": "recording"}


def open_recording(dataset: str, session: str, span: str, **kw):
    """:func:`lisa.io.load` on one of the readers' spans ("decoding", "tracking" or "recording")."""
    from lisa import io
    return io.load(dataset, session, span=span, **kw)


def span_pieces(rec) -> list:
    """The stretches analyzed: ``(segment index, first sample, number of samples)`` of every segment of ``rec``."""
    return [(k, 0, seg.n) for k, seg in enumerate(rec.segments) if seg.n > 0]


def n_bins(n_samples: int, fs: float) -> int:
    """Whole 20 ms bins in a stretch of ``n_samples``."""
    return int((n_samples / fs) // (STEP_MS * 1e-3))


def keep_pieces(pieces: list, fs: float) -> tuple:
    """Drop stretches shorter than MIN_SEG_S or without a whole bin; returns (kept, dropped)."""
    kept, dropped = [], []
    for p in pieces:
        (kept if n_bins(p[2], fs) > 0 and p[2] >= MIN_SEG_S * fs else dropped).append(p)
    return kept, dropped


def load_span(rec, pieces: list, *, car: bool = True, volts: bool = False) -> list:
    """Read the analyzed stretches as float32 arrays (samples x channels).

    The stored integer samples are converted to float32 and multiplied by the float32 scale of the segment (microvolts
    per count; ``volts``: volts per count, ``Recording.meta["volts_per_count"]``); segments without stored integers are
    read in microvolts and rounded to float32. The common average reference (mean over every channel of the recording,
    accumulated in float64) is subtracted from every sample as the data are read, then each channel's mean over the
    stretch is removed.
    """
    xs = []
    for k, i0, n in pieces:
        seg = rec.segments[k]
        counts = getattr(seg, "counts", None)
        scale = None
        if counts is not None:
            scale = np.float32(rec.meta["volts_per_count"] if volts else seg.uv_per_count)
        x = None
        for j in range(0, n, READ_ROWS):
            a, b = i0 + j, i0 + min(n, j + READ_ROWS)
            if scale is not None:
                blk = np.asarray(counts(a, b)).astype(np.float32) * scale
            else:
                blk = np.asarray(seg.read(a, b)).astype(np.float32)
            if x is None:
                x = np.empty((n, blk.shape[1]), np.float32)
            if car:
                m = blk.mean(1, dtype=np.float64).astype(np.float32)
                x[j:j + len(blk)] = blk - m[:, None]
            else:
                x[j:j + len(blk)] = blk
            del blk
        x -= x.mean(0, keepdims=True)
        xs.append(x)
    return xs


def in_stretches(t: np.ndarray, t0s: list, nbs: list) -> list:
    """Spike times (recording clock) of one channel, per stretch, relative to its start and inside its whole bins."""
    step = STEP_MS * 1e-3
    t = np.asarray(t, np.float64)
    return [t[(t >= t0) & (t < t0 + nb * step)] - t0 for t0, nb in zip(t0s, nbs)]


# ------------------------------------------------------------------------------------------------------------------
# arithmetic
# ------------------------------------------------------------------------------------------------------------------
def bin_edges(rate: float, nb: int, step_s: float) -> np.ndarray:
    """Sample index of every bin edge at ``rate`` (Hz): ``round(k * step * rate)``."""
    return np.round(np.arange(nb + 1) * step_s * rate).astype(np.int64)


def binned_mean(y: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Mean of ``y`` (samples x channels) within each bin."""
    cs = np.concatenate([np.zeros((1, y.shape[1])), np.cumsum(y, 0)])
    return (cs[edges[1:]] - cs[edges[:-1]]) / np.diff(edges)[:, None]


def window_sums(b: np.ndarray, k: int) -> np.ndarray:
    """Sum of ``k`` consecutive bins, stepped by one bin."""
    cs = np.concatenate([np.zeros((1, b.shape[1])), np.cumsum(b, 0)])
    return cs[k:] - cs[:-k]


def null_shifts(n_windows: int, min_shift: int, n: int = N_NULL) -> np.ndarray:
    """``n`` circular shifts (in windows), evenly spaced, each at least ``min_shift`` windows from zero both ways."""
    assert n_windows > 2 * min_shift, f"{n_windows} windows leave no shift of >= {min_shift} windows each way"
    return np.linspace(min_shift, n_windows - min_shift, n).astype(int)


def _zcols(a: np.ndarray) -> np.ndarray:
    s = a.std(0)
    return (a - a.mean(0)) / np.where(s > 0, s, np.inf)


def correlations(F: np.ndarray, N: np.ndarray, shifts: np.ndarray) -> tuple:
    """Pearson correlations of band amplitude F (windows x electrodes) with spike counts N (same shape).

    Returns, per electrode c: ``same`` = corr(F_c, N_c); ``off`` = median over j != c of corr(F_c, N_j); ``null`` =
    median over the circular shifts s of corr(F_c, roll(N_c, s)).
    """
    Pz, Nz = _zcols(F), _zcols(N)
    K = Pz.shape[0]
    R = Pz.T @ Nz / K
    same = np.diag(R).copy()
    off = (np.array([np.median(np.delete(R[i], i)) for i in range(len(same))]) if len(same) > 1
           else np.full(len(same), np.nan))
    null = np.median([np.sum(Pz * np.roll(Nz, s, 0), 0) / K for s in shifts], 0)
    return same, off, null


def decimate10(x: np.ndarray, threads: int = 4) -> np.ndarray:
    """The signal decimated by ten (by 5 then by 2; order-8 Chebyshev, zero phase), channel by channel, float32."""
    def one(c):
        v = x[:, c].astype(np.float64)
        return decimate(decimate(v, 5, ftype="iir", zero_phase=True), 2, ftype="iir", zero_phase=True)
    first = one(0)
    out = np.empty((len(first), x.shape[1]), np.float32)
    out[:, 0] = first
    with cf.ThreadPoolExecutor(max(1, threads)) as ex:
        for c, v in zip(range(1, x.shape[1]), ex.map(one, range(1, x.shape[1]))):
            out[:, c] = v
    return out


def gpu_block(n_rows: int, requested: int, bytes_per_value: int = 48, frac: float = 0.8) -> int:
    """Channels per GPU block so that one block of ``n_rows`` fits the device (results do not depend on it)."""
    import torch
    total = torch.cuda.get_device_properties(0).total_memory
    return max(1, min(int(requested), int(frac * total // max(1, n_rows * bytes_per_value))))


def band_amplitude(sig: np.ndarray, edges: np.ndarray, sos: np.ndarray, *, backend: str = "gpu", block: int = 16) -> np.ndarray:
    """Mean of the rectified band ``|filtfilt(sos, sig)|`` in each bin (bins x channels).

    Only the samples up to the last bin edge are filtered.
    """
    C = sig.shape[1]
    out = np.zeros((len(edges) - 1, C))
    if backend == "gpu":
        import torch
        from lisa import gpu as G
        eg = torch.as_tensor(edges, device="cuda")
        b = gpu_block(int(edges[-1]), block)
        for c0 in range(0, C, b):
            blk = G.to_gpu(np.ascontiguousarray(sig[:edges[-1], c0:c0 + b]))
            y = G.sosfiltfilt(blk, sos).double()
            del blk
            v = y.abs()
            del y
            cs = torch.cat([torch.zeros((1, v.shape[1]), dtype=torch.float64, device="cuda"), torch.cumsum(v, 0)])
            del v
            out[:, c0:c0 + b] = ((cs[eg[1:]] - cs[eg[:-1]]) / torch.diff(eg)[:, None]).cpu().numpy()
            del cs
        return out
    from lisa import dsp as D
    for c0 in range(0, C, block):
        y = D.sosfiltfilt(np.ascontiguousarray(sig[:edges[-1], c0:c0 + block]), sos).astype(np.float64)
        out[:, c0:c0 + block] = binned_mean(np.abs(y), edges)
        del y
    return out


# ------------------------------------------------------------------------------------------------------------------
# alignment check of sorted spike times
# ------------------------------------------------------------------------------------------------------------------
def alignment_gate(xs: list, fs: float, times: list, *, min_spikes: int = MIN_SPIKES, ratio_min: float = GATE_RATIO) -> dict:
    """Check that spike times and broadband share a clock.

    Per electrode with at least ``min_spikes`` spikes: the 500-5000 Hz spike-triggered average (second-order
    Butterworth, forward and backward) over +-1 ms of the spike times, its peak-to-peak against that of the same
    average 25 ms later; the set passes when the median ratio over electrodes is at least ``ratio_min``.
    ``times``: per channel, one array per stretch of spike times from the stretch start.
    """
    from lisa import dsp as D
    sos = butter(2, [GATE_BAND_HZ[0] / (fs / 2), GATE_BAND_HZ[1] / (fs / 2)], btype="band", output="sos")
    h, sh = int(round(1e-3 * fs)), int(round(25e-3 * fs))
    lag = np.arange(-h, h + 1)
    ratios, lags = [], []
    for c in range(xs[0].shape[1]):
        if sum(len(t) for t in times[c]) < min_spikes:
            continue
        seg, ctl = [], []
        for x, t in zip(xs, times[c]):
            y = D.sosfiltfilt(np.ascontiguousarray(x[:, c:c + 1]), sos)[:, 0].astype(np.float64)
            i = np.round(np.asarray(t) * fs).astype(int)
            i = i[(i - h >= 0) & (i + h + sh < len(y))]
            seg.append(y[i[:, None] + lag[None, :]])
            ctl.append(y[i[:, None] + sh + lag[None, :]])
        seg, ctl = np.concatenate(seg), np.concatenate(ctl)
        if not len(seg):
            continue
        a, b = seg.mean(0), ctl.mean(0)
        ratios.append(np.ptp(a) / max(np.ptp(b), 1e-30))
        lags.append((np.argmax(np.abs(a)) - h) / fs * 1e3)
    if not ratios:
        return {"n_channels": 0, "median_ratio": None, "median_lag_ms": None, "pass": False}
    med = float(np.median(ratios))
    return {"n_channels": len(ratios), "median_ratio": med, "median_lag_ms": float(np.median(lags)), "pass": bool(med >= ratio_min)}


# ------------------------------------------------------------------------------------------------------------------
# the analysis
# ------------------------------------------------------------------------------------------------------------------
def track(xs: list, fs: float, spike_sets: dict, *, bands: list, backend: str = "gpu", block: int = 16,
          threads: int = 4, log=print) -> dict:
    """Correlate band amplitudes with spike counts.

    Parameters
    ----------
    xs : list of float32 arrays (n_samples, n_channels)
        The analyzed stretches (:func:`load_span`).
    fs : float
        Sampling rate (Hz).
    spike_sets : dict
        ``{name: times}``, ``times[c][k]`` the spike times (s) of channel ``c`` in stretch ``k`` counted from the stretch
        start, inside its whole 20 ms bins.
    bands : list of (lo, hi)
    backend : {"gpu", "cpu"}
    block : int
        Channels filtered together (largest; capped by the GPU memory).

    Returns
    -------
    dict with ``bands`` (analyzed), ``skipped``, ``rate_hz`` (filter rate per band), ``n_bins`` per stretch,
    ``seconds``, ``null_shifts`` and ``sets``: per spike set ``channels`` (columns scored), ``n_events`` (their events in
    the bins), ``r_same``, ``r_off``, ``r_null`` (bands x channels).
    """
    t_wall = time.time()
    step = STEP_MS * 1e-3
    k = WIN_MS // STEP_MS
    C = xs[0].shape[1]
    nbs = [n_bins(len(x), fs) for x in xs]
    nw = [max(nb - k + 1, 0) for nb in nbs]
    shifts = null_shifts(sum(nw), int(MIN_SHIFT_S / step))

    counts, live = {}, {}
    for s, per in spike_sets.items():
        counts[s] = [np.stack([np.histogram(per[c][j], bins=np.arange(nb + 1) * step)[0] for c in range(C)], 1).astype(np.float64)
                     for j, nb in enumerate(nbs)]
        tot = sum(cn.sum(0) for cn in counts[s])
        live[s] = tot >= MIN_SPIKES
        log(f"  {s}: {int(live[s].sum())} channels with >= {MIN_SPIKES} events")
    Nw = {s: np.concatenate([window_sums(cn, k) for cn in counts[s]]) for s in counts}

    t0 = time.time()
    xd = [decimate10(x, threads) for x in xs]
    log(f"  decimated by ten ({time.time() - t0:.0f} s)")
    fsd = fs / 10

    res = {s: {"r_same": [], "r_off": [], "r_null": []} for s in spike_sets if live[s].any()}
    used, skip, rates = [], [], []
    for lo, hi in bands:
        if skipped((lo, hi), fs):
            skip.append([lo, hi])
            continue
        tb = time.time()
        low = hi <= SPLIT_HZ
        rate = fsd if low else fs
        sos = butter(BAND_ORDER, [lo / (rate / 2), hi / (rate / 2)], btype="band", output="sos")
        amp = []
        for j, nb in enumerate(nbs):
            sig = xd[j] if low else xs[j]
            amp.append(band_amplitude(sig, bin_edges(rate, nb, step), sos, backend=backend, block=block))
        Fw = np.concatenate([window_sums(a, k) / k for a in amp])
        for s in res:
            ok = live[s]
            same, off, null = correlations(Fw[:, ok], Nw[s][:, ok], shifts)
            res[s]["r_same"].append(same)
            res[s]["r_off"].append(off)
            res[s]["r_null"].append(null)
        used.append([lo, hi])
        rates.append(rate)
        msg = "  ".join(f"{s} local {np.median(res[s]['r_same'][-1] - res[s]['r_off'][-1]):+.3f}" for s in res)
        log(f"  {lo:8.1f}-{hi:<8.1f} Hz @{rate:6.0f}  {msg}  ({time.time() - tb:.0f} s)")
    sets = {}
    for s, r in res.items():
        ok = live[s]
        tot = sum(cn.sum(0) for cn in counts[s])
        sets[s] = {"channels": np.flatnonzero(ok), "n_events": tot[ok].astype(np.int64),
                   **{q: np.array(v, np.float64) for q, v in r.items()}}
    return {"bands": np.array(used, np.float64).reshape(-1, 2), "skipped": skip, "rate_hz": np.array(rates),
            "n_bins": nbs, "seconds": sum(nbs) * step, "null_shifts": shifts, "sets": sets, "wall_s": time.time() - t_wall}


# ------------------------------------------------------------------------------------------------------------------
# result files
# ------------------------------------------------------------------------------------------------------------------
def jsonable(x):
    """JSON-safe copy: numpy arrays and scalars to lists and Python numbers, NaN and infinities to None."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [jsonable(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.str_):
        return str(x)
    return x


def result_file(dataset: str, session: str, kind: str, ext: str):
    """``<results>/st_snr/<dataset>/<session>_<kind>.<ext>`` (parent folders created)."""
    from lisa import config
    return config.results("st_snr", dataset, f"{session}_{kind}.{ext}")


def save_result(dataset: str, session: str, kind: str, arrays: dict, meta: dict) -> tuple:
    """Write the arrays to ``<session>_<kind>.npz`` and the metadata to ``<session>_<kind>.json``."""
    import json
    p_npz, p_json = result_file(dataset, session, kind, "npz"), result_file(dataset, session, kind, "json")
    np.savez_compressed(p_npz, **arrays)
    with open(p_json, "w") as f:
        json.dump(jsonable(meta), f, indent=1)
    return p_npz, p_json


def load_result(dataset: str, session: str, kind: str) -> tuple:
    """(arrays, metadata) of ``<session>_<kind>``."""
    import json
    with np.load(result_file(dataset, session, kind, "npz"), allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    with open(result_file(dataset, session, kind, "json")) as f:
        return arrays, json.load(f)


def tracking_kind(grid: str = "standard") -> str:
    return "tracking" if grid == "standard" else f"tracking_{grid}"
