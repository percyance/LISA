"""Amplitude spectra of sorted-unit spike waveforms and their -3 dB bands (Fig. 1 a).

Methods, "Spectra of sorted-unit spike waveforms": the waveforms of each unit are averaged into one waveform of length
L, which is mean-subtracted, multiplied by a Tukey window (alpha = 0.5) and zero-padded to N = 1000 points. With X(f_k)
its discrete Fourier transform at f_k = k fs / N, the single-sided amplitude spectrum is A(f_k) = 2 |X(f_k)| / L, halved
at f_0 = 0 (microvolts). The band of a unit runs between the frequencies at which its spectrum falls 3 dB below the
peak: on each side of the peak bin, the nearest bin whose amplitude is at or below peak / sqrt(2) (the edge rule of
Xu et al., implemented here from its published description).

Average waveforms (one session per dataset; each unit fires more than 200 times):

* Human: the authors' sorted units; spike-triggered average (STA) of the unit's own electrode after a causal
  fourth-order 250 Hz Butterworth high-pass run over the whole recording (state started at the steady state of the
  first sample); 64 samples with the trough of each unit's average at sample 20, the trough searched 8-18 samples after
  the event (an event marks the first sample of the stored snippet).
* Monkey I: the mean of the unit's stored snippets (48 samples at 24414.0625 Hz), sorted units only.
* Monkey N: Kilosort 4 clusters labeled "good" (``scripts/sort_monkey_n.py``); STA after a causal fourth-order 250 Hz
  high-pass (started from rest) on the channel where the cluster's template has the largest peak-to-peak; 64 samples,
  the Kilosort spike time at sample 20.
* Rat and mouse: the released units, duplicate spike times removed, at most 1 % of the inter-spike intervals below
  2 ms (mouse: the authors' quality "good"); the STA of every channel after the causal 250 Hz high-pass (steady-state
  start, recording read in 20 s blocks in float32), the unit's channel = the channel of the largest STA peak-to-peak; the
  trough of that STA searched within +-0.5 ms of the spike time, window from 0.65 ms (rat, 42 samples at 20 kHz) or
  0.667 ms (mouse, 64 samples at 30 kHz) before it. Seven rat units whose averages are slow waves are left out.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi
from scipy.signal.windows import tukey

PAD = 1000
TAPER_ALPHA = 0.5
HP_HZ, HP_ORDER = 250.0, 4
MIN_SPIKES = 200
ISI_REFRAC_S, ISI_MAX = 0.002, 0.01
MONKEY_I_FS = 24414.0625                       # acquisition rate of Monkey I's stored snippets
RAT_SLOW_WAVE_UNITS = (126, 175, 218, 233, 249, 312, 369)   # release unit ids whose averages are slow waves (Fig. 1 a)


# ------------------------------------------------------------------------------------------------------------------
# spectra and the -3 dB band
# ------------------------------------------------------------------------------------------------------------------
def amplitude_spectra(W: np.ndarray, fs: float, pad: int = PAD, taper_alpha: float = TAPER_ALPHA) -> tuple:
    """Single-sided amplitude spectra (microvolts) of the rows of ``W`` (units x L).

    Each row is mean-subtracted, tapered (Tukey, ``taper_alpha``) and zero-padded to ``pad`` points;
    A = 2 |X| / L on the bins k < pad / 2, the bin at 0 Hz halved. Returns (freq (pad / 2,), A (units, pad / 2)).
    """
    W = np.asarray(W, float)
    W = W - W.mean(1, keepdims=True)
    L = W.shape[1]
    X = np.zeros((len(W), pad))
    X[:, :L] = W * tukey(L, taper_alpha)[None, :]
    A = 2 * np.abs(np.fft.fft(X, axis=1))[:, :pad // 2] / L
    A[:, 0] *= 0.5
    return fs / pad * np.arange(pad // 2), A


def band_3db(A: np.ndarray, f: np.ndarray) -> tuple:
    """(lower edge, peak, upper edge) in Hz of one spectrum: the nearest bins at or below peak / sqrt(2) on either side
    of the peak bin (NaN where the spectrum does not fall that far)."""
    k = int(np.argmax(A))
    th = A[k] / 2 ** 0.5
    lo = np.flatnonzero(A[:k] <= th)
    hi = np.flatnonzero(A[k + 1:] <= th)
    return (float(f[lo[-1]]) if lo.size else np.nan, float(f[k]), float(f[k + 1 + hi[0]]) if hi.size else np.nan)


def unit_bands(W: np.ndarray, fs: float) -> dict:
    """Spectra, per-unit -3 dB bands and their medians over units for the waveforms ``W`` (units x L)."""
    f, A = amplitude_spectra(W, fs)
    E = np.array([band_3db(a, f) for a in A]).reshape(-1, 3)
    return {"freq": f, "spectra": A, "edges": E, "median": np.nanmedian(E, 0)}


def isi_violation(times: np.ndarray, refractory_s: float = ISI_REFRAC_S) -> float:
    """Fraction of inter-spike intervals shorter than ``refractory_s`` (distinct spike times)."""
    t = np.unique(np.asarray(times, float))
    return float(np.mean(np.diff(t) < refractory_s)) if len(t) > 1 else 0.0


# ------------------------------------------------------------------------------------------------------------------
# reading a recording as one sample sequence
# ------------------------------------------------------------------------------------------------------------------
def _blocks(rec, block_rows: int, columns=None):
    """Yield (first sample, float64 block) over the samples of every segment of ``rec`` in order, as one sequence."""
    base = 0
    for seg in rec.segments:
        for a in range(0, seg.n, block_rows):
            b = min(seg.n, a + block_rows)
            x = np.asarray(seg.read(a, b), np.float64)
            yield base + a, (x if columns is None else x[:, columns])
        base += seg.n


def _blocks32(rec, block_rows: int):
    """As :func:`_blocks`, float32: the stored integers times the float32 scale (microvolts per count) where the segment
    holds them, else the microvolts rounded to float32."""
    base = 0
    for seg in rec.segments:
        counts = getattr(seg, "counts", None)
        for a in range(0, seg.n, block_rows):
            b = min(seg.n, a + block_rows)
            if counts is not None:
                x = np.asarray(counts(a, b)).astype(np.float32) * np.float32(seg.uv_per_count)
            else:
                x = np.asarray(seg.read(a, b)).astype(np.float32)
            yield base + a, x
        base += seg.n


def _sample_of(rec, t: np.ndarray) -> np.ndarray:
    """Sample index (of the whole sample sequence) of recording-clock times, for a recording on a uniform clock."""
    return np.round((np.asarray(t, float) - rec.segments[0].t0) * rec.fs).astype(np.int64)


# ------------------------------------------------------------------------------------------------------------------
# human: own-electrode STA, trough recentered
# ------------------------------------------------------------------------------------------------------------------
HUMAN_PRE, HUMAN_L = 20, 64                     # window: 64 samples, trough at sample 20
HUMAN_S_LO, HUMAN_S_HI = 8, 18                  # trough search, samples after the event


def human_waveforms(rec, *, min_spikes: int = MIN_SPIKES, block_rows: int = 600_000, log=print) -> dict:
    """STAs of the authors' sorted units on their own electrode (see the module docstring)."""
    fs = rec.fs
    U = rec.units
    n = rec.n_samples
    W0 = HUMAN_S_LO - HUMAN_PRE                 # first averaged sample relative to the event
    W = HUMAN_L + HUMAN_S_HI - HUMAN_S_LO       # averaged samples per spike
    el = np.asarray(U.channel, np.int64)
    ticks = [_sample_of(rec, t) for t in U.times]
    valid = [(k + W0 >= 0) & (k + W0 + W <= n) for k in ticks]
    used = np.unique(el)
    ev_end = np.concatenate([k[v] + W0 + W for k, v in zip(ticks, valid)])
    ev_unit = np.concatenate([np.full(int(v.sum()), u) for u, v in enumerate(valid)])
    o = np.argsort(ev_end, kind="stable")
    ev_end, ev_unit = ev_end[o], ev_unit[o]
    ev_row = np.searchsorted(used, el)[ev_unit]
    cnt = np.bincount(ev_unit, minlength=len(el))
    sos = butter(HP_ORDER, HP_HZ, "high", fs=fs, output="sos")
    sums = np.zeros((len(el), W))
    tail = np.zeros((len(used), 0))
    grid = np.arange(W)[None, :]
    zi, p = None, 0
    for a, x in _blocks(rec, block_rows, used):
        b = a + len(x)
        X = np.ascontiguousarray(x.T)                                   # electrodes x rows
        if zi is None:
            zi = sosfilt_zi(sos)[:, None, :] * X[:, 0][None, :, None]
        Y, zi = sosfilt(sos, X, axis=-1, zi=zi)
        q = int(np.searchsorted(ev_end, b, side="right"))
        y = np.concatenate([tail, Y], axis=1)
        r0 = b - y.shape[1]
        if q > p:
            np.add.at(sums, ev_unit[p:q], y[ev_row[p:q, None], (ev_end[p:q] - W - r0)[:, None] + grid])
        tail = y[:, -W:].copy()
        p = q
    keep = np.flatnonzero(cnt >= min_spikes)
    avg = sums[keep] / cnt[keep][:, None]
    m = len(keep)
    trough = HUMAN_S_LO + avg[:, HUMAN_PRE:HUMAN_PRE + HUMAN_S_HI - HUMAN_S_LO + 1].argmin(1)
    pick = (trough - HUMAN_S_LO)[:, None] + np.arange(HUMAN_L)[None, :]
    wave = avg[np.arange(m)[:, None], pick]
    wave = wave - wave.mean(1)[:, None]
    log(f"  human: {m} of {len(el)} units with >= {min_spikes} spikes")
    return {"wave": wave.astype(np.float32), "fs": fs, "t_ms": (np.arange(HUMAN_L) - HUMAN_PRE) / fs * 1e3,
            "unit": np.array([str(s) for s in np.asarray(U.label)[keep]]), "channel": el[keep], "n_spikes": cnt[keep],
            "trough_sample": trough, "kept": np.ones(m, bool),
            "rule": "the authors' sorted units with at least 200 spikes; STA after a causal 250 Hz high-pass, trough at t = 0"}


# ------------------------------------------------------------------------------------------------------------------
# Monkey I: stored snippets
# ------------------------------------------------------------------------------------------------------------------
def monkey_i_waveforms(cells: list, *, min_spikes: int = MIN_SPIKES, log=print) -> dict:
    """Mean of each unit's stored snippets. ``cells``: ``(slot, channel, snippets (samples, spikes))`` of every non-empty
    cell of the release's ``wf`` (:func:`lisa.io.monkey_i.stored_waveforms`; slot 0 unsorted, slots 1-4 units)."""
    rec = {k: [] for k in ("channel", "slot", "n_spikes", "wave")}
    for u, c, x in cells:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] < min_spikes:
            continue
        mw = x.mean(1)
        rec["channel"].append(c); rec["slot"].append(u); rec["n_spikes"].append(x.shape[1])
        rec["wave"].append(mw - mw.mean())
    W = np.array(rec["wave"]).astype(np.float32)
    slot = np.array(rec["slot"])
    kept = slot >= 1
    trough = int(np.median(W[kept].argmin(1))) if kept.any() else int(W.argmin(1)[0])
    log(f"  monkey_i: {int(kept.sum())} sorted units with >= {min_spikes} snippets")
    return {"wave": W, "fs": MONKEY_I_FS, "t_ms": (np.arange(W.shape[1]) - trough) / MONKEY_I_FS * 1e3,
            "unit": np.array([f"ch{c:02d}_unit{u}" for c, u in zip(rec["channel"], slot)]), "channel": np.array(rec["channel"]),
            "n_spikes": np.array(rec["n_spikes"]), "slot": slot, "kept": kept,
            "rule": "mean of the stored snippets of every sorted unit with at least 200 snippets"}


# ------------------------------------------------------------------------------------------------------------------
# Monkey N: Kilosort 4 clusters
# ------------------------------------------------------------------------------------------------------------------
MN_PRE, MN_L = 20, 64


def kilosort_dir(session: str) -> Path:
    """Kilosort 4 output folder of a Monkey N session (``scripts/sort_monkey_n.py``): ``<results>/sorting/monkey_n/<session>``."""
    from lisa import config
    return config.results("sorting", "monkey_n", session)


def kilosort_units(ks_dir: Path) -> dict:
    """Kilosort 4 output: spike samples, clusters, each cluster's best channel (largest template peak-to-peak), labels."""
    import csv
    ks_dir = Path(ks_dir)
    st = np.load(ks_dir / "spike_times.npy").astype(np.int64).ravel()
    sc = np.load(ks_dir / "spike_clusters.npy").astype(np.int64).ravel()
    tmpl = np.load(ks_dir / "templates.npy")                          # templates x time x channels
    with open(ks_dir / "cluster_KSLabel.tsv") as f:
        lab = {int(r["cluster_id"]): r["KSLabel"] for r in csv.DictReader(f, delimiter="\t")}
    fs = None
    if (ks_dir / "params.py").exists():                              # the sampling rate the sort used
        for ln in open(ks_dir / "params.py"):
            if ln.split("=")[0].strip() == "sample_rate":
                fs = float(ln.split("=")[1])
    return {"spike_sample": st, "cluster": sc, "best_channel": np.ptp(tmpl, axis=1).argmax(1), "label": lab, "fs": fs}


def monkey_n_waveforms(rec, ks_dir: Path, *, min_spikes: int = MIN_SPIKES, log=print) -> dict:
    """STAs of the Kilosort clusters (see the module docstring); Fig. 1 a keeps the clusters labeled "good"."""
    K = kilosort_units(ks_dir)
    st, sc, best = K["spike_sample"], K["cluster"], K["best_channel"]
    fs = K["fs"] or rec.fs                                            # the sort's rate (median sample interval)
    T = rec.n_samples
    chans = sorted(set(best[np.unique(sc)].tolist()))
    X = np.empty((T, len(chans)), np.float64)
    for a, x in _blocks(rec, 2_000_000, chans):
        X[a:a + len(x)] = x
    sos = butter(HP_ORDER, HP_HZ / (fs / 2), "high", output="sos")
    grid = np.arange(MN_L)[None, :] - MN_PRE
    out = {k: [] for k in ("cluster", "channel", "n_spikes", "label", "wave")}
    for j, ch in enumerate(chans):
        xh = sosfilt(sos, X[:, j])
        for c in [c for c in np.unique(sc) if best[c] == ch]:
            i = st[sc == c]
            i = i[(i - MN_PRE >= 0) & (i - MN_PRE + MN_L <= T)]
            if len(i) < min_spikes:
                continue
            wh = xh[i[:, None] + grid].mean(0)
            out["cluster"].append(int(c)); out["channel"].append(int(ch)); out["n_spikes"].append(len(i))
            out["label"].append(K["label"].get(int(c), "")); out["wave"].append(wh - wh.mean())
        del xh
    lab = np.array(out["label"])
    log(f"  monkey_n: {len(lab)} clusters with >= {min_spikes} spikes, {int((lab == 'good').sum())} good")
    return {"wave": np.array(out["wave"], np.float32).reshape(-1, MN_L), "fs": fs, "t_ms": (np.arange(MN_L) - MN_PRE) / fs * 1e3,
            "unit": np.array([str(c) for c in out["cluster"]]), "channel": np.array(out["channel"], np.int64),
            "n_spikes": np.array(out["n_spikes"]), "ks_label": lab, "kept": lab == "good",
            "rule": "Kilosort 4 clusters labeled good with at least 200 spikes; STA after a causal 250 Hz high-pass"}


# ------------------------------------------------------------------------------------------------------------------
# rat and mouse: STA on every channel, channel of the largest average
# ------------------------------------------------------------------------------------------------------------------
STA_LAYOUT = {   # wide window (samples before, after the spike time), trough search +-, kept window (pre, length), gather
    "rat": {"w0": 30, "w1": 50, "search": 10, "pre": 13, "len": 42, "gather": None},
    "mouse": {"w0": 45, "w1": 75, "search": 15, "pre": 20, "len": 64, "gather": 3000},
}


def sta_all_channels(rec, trains: list, layout: dict, *, block_s: float = 20.0, log=print) -> dict:
    """STAs of the units ``trains`` (spike times, s) on every channel after the causal 250 Hz high-pass, and each unit's
    channel (largest STA peak-to-peak) and trough-aligned window (see the module docstring)."""
    fs = rec.fs
    n = rec.n_samples
    W0, W1 = layout["w0"], layout["w1"]
    samp = np.concatenate([_sample_of(rec, t) for t in trains]) if trains else np.zeros(0, np.int64)
    row = np.concatenate([np.full(len(t), i) for i, t in enumerate(trains)]) if trains else np.zeros(0, np.int64)
    o = np.argsort(samp, kind="stable")
    samp, row = samp[o], row[o]
    ok = (samp - W0 >= 0) & (samp + W1 <= n)
    samp, row = samp[ok], row[ok]
    sos = butter(HP_ORDER, HP_HZ, btype="highpass", fs=fs, output="sos")
    n_ch = rec.n_channels
    S = np.zeros((len(trains), n_ch, W0 + W1), np.float64)
    cnt = np.zeros(len(trains), np.int64)
    lag = np.arange(-W0, W1)
    zi, tail = None, None
    gather = layout["gather"]
    for a, x in _blocks32(rec, int(block_s * fs)):
        b = a + len(x)
        if zi is None:
            zi = sosfilt_zi(sos)[:, :, None] * x[0][None, None, :]
        y, zi = sosfilt(sos, x, axis=0, zi=zi)
        y = y.astype(np.float32)
        buf = y if tail is None else np.concatenate([tail, y])
        base = a - (0 if tail is None else len(tail))
        lo, hi = np.searchsorted(samp, [base + W0, b - W1 if b < n else b - W1 + 1])
        step = (hi - lo) if gather is None else gather
        for g0 in range(lo, hi, max(1, step)):
            g1 = min(hi, g0 + max(1, step))
            c, r = samp[g0:g1] - base, row[g0:g1]
            snip = buf[c[:, None] + lag[None, :], :]
            o2 = np.argsort(r, kind="stable")
            r2, snip = r[o2], snip[o2]
            u, start = np.unique(r2, return_index=True)
            S[u] += np.add.reduceat(snip, start, axis=0).transpose(0, 2, 1)
            cnt[u] += np.diff(np.r_[start, len(r2)])
        tail = buf[-(W0 + W1):].copy()
    used = cnt > 0
    sta = np.where(used[:, None, None], S / np.maximum(cnt, 1)[:, None, None], np.nan).astype(np.float32)
    ptp = np.nanmax(sta, 2) - np.nanmin(sta, 2)
    ch = np.nanargmax(np.where(np.isfinite(ptp), ptp, -1), 1)
    pre, L, sr = layout["pre"], layout["len"], layout["search"]
    wave, amp = [], []
    for i in range(len(trains)):
        if not used[i]:
            wave.append(np.full(L, np.nan, np.float32)); amp.append(np.nan)
            continue
        s = sta[i, ch[i]]
        k = W0 - sr + int(np.nanargmin(s[W0 - sr:W0 + sr + 1]))
        k = min(max(k, pre), W0 + W1 - (L - pre))
        wave.append(s[k - pre:k - pre + L])
        amp.append(float(ptp[i, ch[i]]))
    log(f"  STA of {len(trains)} units over {n / fs:.0f} s, {int(cnt.sum())} spikes")
    return {"wave": np.array(wave, np.float32).reshape(-1, L), "channel": ch.astype(np.int64), "n_spikes_sta": cnt,
            "ptp_uv": np.array(amp), "t_ms": (np.arange(L) - pre) / fs * 1e3, "seconds_read": n / fs}


def _unit_ids(U) -> np.ndarray:
    return np.array([str(s) for s in U.label])


def rat_waveforms(rec, *, min_spikes: int = MIN_SPIKES, log=print) -> dict:
    """Fig. 1 a rat units: release units with at least 200 distinct spikes and at most 1 % ISIs below 2 ms, minus the
    seven slow-wave averages; STA on every channel (whole recording; every unit with 200 spikes is averaged)."""
    U = rec.units
    ids = _unit_ids(U)
    trains = [np.unique(np.asarray(t, float)) for t in U.times]
    n_ev = np.array([len(t) for t in trains])
    isi = np.array([isi_violation(t) for t in trains])
    drop = np.isin(ids, [str(i) for i in RAT_SLOW_WAVE_UNITS])          # (the reader may have left them out already)
    sta = np.flatnonzero(n_ev >= min_spikes)                   # averaged together (every unit with enough spikes)
    r = sta_all_channels(rec, [trains[i] for i in sta], STA_LAYOUT["rat"], log=log)
    kept = (isi[sta] <= ISI_MAX) & ~drop[sta]
    return {**r, "fs": rec.fs, "unit": ids[sta], "n_spikes": n_ev[sta], "isi_viol_2ms": isi[sta], "kept": kept,
            "rule": "release units with >= 200 distinct spikes and ISI < 2 ms <= 1 %, minus 7 slow-wave averages"}


def mouse_waveforms(rec, quality: list, *, min_spikes: int = MIN_SPIKES, log=print) -> dict:
    """Fig. 1 a mouse units: the authors' units of quality "good" with at least 200 distinct spikes and at most 1 % ISIs
    below 2 ms; STA on every channel (whole recording). ``quality``: the release's quality label of every unit
    (good / mua / noise); the averages are accumulated over the good and mua units together."""
    U = rec.units
    ids = _unit_ids(U)
    q = np.asarray(quality).astype(str)
    trains = [np.unique(np.asarray(t, float)) for t in U.times]
    n_ev = np.array([len(t) for t in trains])
    isi = np.array([isi_violation(t) for t in trains])
    sta = np.flatnonzero((n_ev >= min_spikes) & np.isin(q, ["good", "mua"]))
    r = sta_all_channels(rec, [trains[i] for i in sta], STA_LAYOUT["mouse"], log=log)
    kept = (q[sta] == "good") & (isi[sta] <= ISI_MAX)
    return {**r, "fs": rec.fs, "unit": ids[sta], "n_spikes": n_ev[sta], "isi_viol_2ms": isi[sta], "quality": q[sta], "kept": kept,
            "rule": "the authors' units of quality good with >= 200 distinct spikes and ISI < 2 ms <= 1 %"}
