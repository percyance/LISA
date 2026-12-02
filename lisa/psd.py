"""Power spectral density of the re-referenced broadband (the background of the spike-tracking SNR, Fig. 1 b).

Methods, "Spike-tracking signal-to-noise ratio": Welch's method with 1 s Hann windows and 50 % overlap on the
re-referenced signal (common average reference), each window's mean removed, one-sided density in uV^2/Hz, for every
channel over the whole recording. Windows never cross the edge of a gap-free segment; the recording is read in chunks of
about 5 s that overlap by half a window, so that the chunks hold exactly the Welch windows of each segment, and the
per-chunk spectra are averaged with weights equal to their numbers of windows.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import welch

NPERSEG_S = 1.0
CHUNK_S = 5.0
# Display bins of Fig. 1 b: log-spaced over the frequency axis (90 Hz - 12.5 kHz, 240 bins).
DISPLAY_BINS_HZ = np.geomspace(90.0, 12500.0, 241)


def welch_psd(rec, *, car: bool = True, nperseg_s: float = NPERSEG_S, chunk_s: float = CHUNK_S, segments=None) -> dict:
    """Welch PSD of every channel of ``rec`` (a :class:`lisa.io.Recording`) over all its segments.

    Returns ``{"freq": float32 (F,), "psd": float32 (channels, F) uV^2/Hz, "n_windows": int, "seconds_read": float,
    "n_segments": int}``; frequencies up to fs / 2.
    """
    fs = rec.fs
    nps = int(round(nperseg_s * fs))
    hop = nps // 2
    step = max(1, int(chunk_s * fs) // hop) * hop          # chunk length: a whole number of hops
    segs = rec.segments if segments is None else segments
    acc, nwin, used, f = None, 0, 0, None
    for seg in segs:
        n = seg.n
        for a in range(0, n, step):
            b = min(n, a + step + nps - hop)                 # windows end inside the chunk; the next chunk starts at a + step
            if b - a < nps:
                continue
            x = np.asarray(seg.read(a, b), np.float64)
            if car:
                x = x - x.mean(1, keepdims=True)
            f, p = welch(x, fs=fs, window="hann", nperseg=nps, noverlap=nps - hop, detrend="constant",
                         scaling="density", axis=0)
            k = (b - a - nps) // hop + 1
            acc = p * k if acc is None else acc + p * k
            nwin += k
            used += min(step, n - a)
    if acc is None:
        raise ValueError("recording shorter than one Welch window")
    psd = (acc / nwin).T.astype(np.float32)
    keep = f <= fs / 2
    return {"freq": f[keep].astype(np.float32), "psd": psd[:, keep], "n_windows": int(nwin), "seconds_read": used / fs,
            "n_segments": len(segs)}


def median_over_channels(psd: np.ndarray, rows=None) -> np.ndarray:
    """Median PSD over electrodes at every Welch frequency (the background of the st-SNR)."""
    P = np.asarray(psd, float)
    return np.median(P if rows is None else P[rows], 0)


def display_bins(freq: np.ndarray, psd: np.ndarray, bins: np.ndarray = DISPLAY_BINS_HZ) -> dict:
    """Fig. 1 b: the 25th, 50th and 75th percentiles over channels at every Welch frequency, then averaged within
    log-spaced display bins (bins without a Welch frequency are left out). Center = geometric mean of the bin edges."""
    f, P = np.asarray(freq, float), np.asarray(psd, float)
    idx = np.digitize(f, bins) - 1
    ok = [b for b in range(len(bins) - 1) if np.any(idx == b)]
    Q = np.percentile(P, [25, 50, 75], axis=0)
    q25, q50, q75 = (np.array([q[idx == b].mean() for b in ok]) for q in Q)
    center = np.array([np.sqrt(bins[b] * bins[b + 1]) for b in ok])
    return {"freq": center, "q25": q25, "median": q50, "q75": q75}
