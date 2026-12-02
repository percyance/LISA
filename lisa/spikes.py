"""Multi-unit threshold crossings: the spike counts of the spike-tracking SNR (st-SNR).

Methods, "Spike-tracking signal-to-noise ratio": the spike counts are taken from multi-unit threshold crossings. The
median across channels is removed from the re-referenced signal, which is band-pass filtered (250-5000 Hz, fourth-order
Butterworth, forward and backward). An event is counted each time the filtered signal u_c(t) of electrode c rises back
above -4.5 sigma_c, where sigma_c is its root mean square over the analyzed span; n_c[w] is the number of events in
window w. Electrodes with fewer than two events per second are excluded.

The input is the re-referenced broadband of the analyzed span: one float32 array (samples x channels, microvolts) per
gap-free stretch, common average reference subtracted at read time and each channel's mean over the stretch removed
(:func:`lisa.tracking.load_span`). Both DSP backends of DESIGN 3.3 are supported: ``"gpu"`` (:mod:`lisa.gpu`, float32
in and out, the configuration used for the paper) and ``"cpu"`` (:mod:`lisa.dsp`, the same arithmetic on the host).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter

TCR_K = 4.5                      # threshold, x RMS of the filtered signal
TCR_BAND_HZ = (250.0, 5000.0)    # detection band
TCR_ORDER = 4                    # Butterworth order of the detection band-pass (run forward and backward)
RATE_MIN_HZ = 2.0                # electrodes with fewer crossings per second are left out of the st-SNR
MEDIAN_ROWS = 400_000            # rows per across-channel median call (memory bound only)


def tcr_sos(fs: float) -> np.ndarray:
    """Second-order sections of the 250-5000 Hz detection band-pass at sampling rate ``fs``."""
    return butter(TCR_ORDER, [TCR_BAND_HZ[0] / (fs / 2), TCR_BAND_HZ[1] / (fs / 2)], btype="band", output="sos")


def upward_crossings(y: np.ndarray, rms: np.ndarray, k: float = TCR_K) -> list:
    """Per column of ``y`` (samples x channels): the sample indices ``i`` with ``y[i] <= -k rms < y[i + 1]``.

    The event index is the last sample at or below the threshold, the one before the signal rises back above it.
    """
    thr = -k * np.asarray(rms, np.float64)
    above = y > thr[None, :]
    up = above[1:] & ~above[:-1]
    return [np.flatnonzero(up[:, j]) for j in range(up.shape[1])]


def _crossings_gpu(y, rms, k=TCR_K):
    import torch
    thr = -k * torch.as_tensor(np.asarray(rms, np.float64), device=y.device)
    above = y > thr[None, :]
    up = above[1:] & ~above[:-1]
    return [torch.nonzero(up[:, j]).flatten().cpu().numpy() for j in range(up.shape[1])]


def _median_rows(x: np.ndarray, backend: str) -> np.ndarray:
    """Across-channel median at every sample (numpy's convention), float32."""
    if backend == "gpu":
        from lisa import gpu
        out = np.empty(len(x), np.float32)
        for a in range(0, len(x), MEDIAN_ROWS):
            out[a:a + MEDIAN_ROWS] = gpu.median_rows(gpu.to_gpu(np.ascontiguousarray(x[a:a + MEDIAN_ROWS]))).cpu().numpy()
        return out
    from lisa import dsp
    return np.asarray(dsp.median_rows(x), np.float32)


def threshold_crossings(xs: list, fs: float, *, backend: str = "gpu", block: int = 16, k: float = TCR_K) -> tuple:
    """Threshold crossings of every channel of the analyzed span.

    Parameters
    ----------
    xs : list of float32 arrays (n_samples, n_channels)
        The re-referenced stretches of the span (common average reference and channel means removed).
    fs : float
        Sampling rate (Hz).
    backend : {"gpu", "cpu"}
    block : int
        Channels filtered together (memory only; the result does not depend on it).

    Returns
    -------
    events : list (channels) of lists (stretches) of int64 arrays
        Sample index of every event, counted from the start of its stretch.
    rms : ndarray (n_channels,)
        Root mean square of the filtered signal over the whole span (microvolts).
    """
    C = xs[0].shape[1]
    sos = tcr_sos(fs)
    gpu = backend == "gpu"
    if gpu:
        import torch
        from lisa import gpu as G
    else:
        from lisa import dsp as D

    meds = [_median_rows(x, backend) for x in xs]

    def filtered(x, med, c0):                            # float32 in and out of the filter, then float64 (both backends)
        if gpu:
            blk = G.to_gpu(np.ascontiguousarray(x[:, c0:c0 + block])) - G.to_gpu(med[:, None])
            return G.sosfiltfilt(blk.contiguous(), sos).double()
        return D.sosfiltfilt(x[:, c0:c0 + block] - med[:, None], sos).astype(np.float64)

    n_rms = sum(len(x) for x in xs)
    ss = np.zeros(C)
    cache = {}
    for kseg, x in enumerate(xs):                        # pass 1: sum of squares over the whole span
        for c0 in range(0, C, block):
            y = filtered(x, meds[kseg], c0)
            ss[c0:c0 + y.shape[1]] += G.sum_cols(y * y).cpu().numpy() if gpu else D.sum_cols(y * y)
            if len(xs) == 1:                             # one stretch: its RMS is complete, detect now
                r = np.sqrt(ss[c0:c0 + y.shape[1]] / n_rms)
                cache[c0] = _crossings_gpu(y, r, k) if gpu else upward_crossings(y, r, k)
            del y
    rms = np.sqrt(ss / n_rms)
    events = [[None] * len(xs) for _ in range(C)]
    for kseg, x in enumerate(xs):                        # pass 2: the events (re-filtered when there are several stretches)
        for c0 in range(0, C, block):
            if len(xs) == 1:
                per = cache[c0]
            else:
                y = filtered(x, meds[kseg], c0)
                per = _crossings_gpu(y, rms[c0:c0 + block], k) if gpu else upward_crossings(y, rms[c0:c0 + block], k)
                del y
            for j, idx in enumerate(per):
                events[c0 + j][kseg] = np.asarray(idx, np.int64)
    if gpu:
        torch.cuda.empty_cache()
    return events, rms


def bin_counts(times_s: np.ndarray, n_bins: int, step_s: float) -> np.ndarray:
    """Number of events in each of ``n_bins`` consecutive bins of ``step_s`` seconds (times from the stretch start)."""
    return np.histogram(times_s, bins=np.arange(n_bins + 1) * step_s)[0]


def per_channel(times: np.ndarray, channels: np.ndarray, n_channels: int) -> list:
    """Split event times by channel into ``n_channels`` sorted arrays."""
    times, channels = np.asarray(times, np.float64), np.asarray(channels, np.int64)
    o = np.lexsort((times, channels))
    times, channels = times[o], channels[o]
    cut = np.searchsorted(channels, np.arange(n_channels + 1))
    return [times[cut[c]:cut[c + 1]] for c in range(n_channels)]


def rate_mask(events_per_channel: np.ndarray, seconds: float, channels: np.ndarray,
              rate_min_hz: float = RATE_MIN_HZ) -> np.ndarray:
    """Boolean mask over ``channels``: threshold-crossing rate at or above ``rate_min_hz``.

    ``events_per_channel`` counts every event of the span (indexed by channel), ``seconds`` is the duration of the
    span's whole 20 ms bins (the denominator the paper's electrode rule used).
    """
    n = np.asarray(events_per_channel, float)
    return np.array([n[int(c)] / seconds >= rate_min_hz for c in channels], bool)
