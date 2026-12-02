"""Monkey I: O'Doherty, Cardoso, Makin & Sabes (2017), Nonhuman Primate Reaching with Multichannel Sensorimotor Cortex
Electrophysiology, Zenodo doi:10.5281/zenodo.583331 (monkey Indy, 96-channel Utah array in primary motor cortex, self-paced
reaching to targets on a grid; paper Methods, Datasets).

Files of a session ``<session>`` (for example ``indy_20160622_01``), named as in the archives, anywhere below the
dataset's data folder:

``<session>.nwb``
    the session's broadband supplement record (NWB 1.0): ``acquisition/timeseries/broadband`` holds int16 samples of the
    96 channels with one timestamp per sample (about 24.414 kHz); its ``conversion`` attribute is volts per count.
``<session>.mat``
    MATLAB 7.3 file of the main record: ``t`` (250 Hz), ``cursor_pos``, ``target_pos``; ``spikes`` and ``wf``, 5 x 96
    cells of spike times (s) and 48-sample snippets per channel, slot 0 the unsorted hash and slots 1-4 the units sorted
    online by the recording system.

Clock. Time is the broadband's own timestamps. Isolated zero-valued timestamps (an export glitch in three sessions) are
replaced by linear interpolation between their neighbors; the sampling rate is the reciprocal of the median interval of
the first 200 000 timestamps; the record is split into gap-free segments wherever an interval exceeds 1.5 samples
(indy_20160622_01 drops 127.5 ms of samples 40.5 s in).

Spans (``load(span=...)``). ``decoding`` and ``recording``: every gap-free segment. ``tracking`` (st-SNR): one stretch from
the first sample at or after the start of the task (``t[0]`` of the .mat file), moved past the last clock gap after it,
to the end of the file.

Behavior. 2-D cursor velocity: ``cursor_pos`` through the 10 Hz low-pass derivative of :func:`lisa.io._common.lowpass_derivative`
at the rate of ``t``. Trials run from one change of ``target_pos`` to the next.

Units. The sorted slots 1-4 of ``spikes`` (one unit per non-empty slot and channel); :func:`hash_events` gives slot 0 and
:func:`stored_waveforms` the snippets of ``wf``.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from lisa.io._common import (check_span, find_file, lowpass_derivative, offset_counts, raw_segment,
                             repair_zero_timestamps, split_gaps)
from lisa.io.base import Behavior, Recording, Units

DATASET = "monkey_i"
FS_FROM_FIRST = 200_000          # timestamps whose median interval sets the sampling rate


def sessions(root: Path) -> list:
    """Sessions with both the broadband .nwb and the .mat file below ``root``."""
    return sorted(p.stem for p in Path(root).rglob("*.nwb") if p.with_suffix(".mat").exists())


def _files(root: Path, session: str) -> tuple:
    return (find_file(root, f"{session}.nwb", f"{DATASET} broadband of {session}"),
            find_file(root, f"{session}.mat", f"{DATASET} .mat file of {session}"))


def _cell(f: h5py.File, ref) -> np.ndarray | None:
    """One cell of a MATLAB cell array as float64 (None for an empty cell, stored as its dimensions)."""
    obj = f[ref]
    if obj.attrs.get("MATLAB_empty", 0) or obj.dtype.kind != "f":
        return None
    return np.asarray(obj, dtype=np.float64)


def _spike_cells(f: h5py.File, slots) -> tuple:
    """Finite spike times of the given slots of ``spikes`` per non-empty (slot, channel) cell."""
    sp = f["spikes"]
    times, chan, slot = [], [], []
    for c in range(sp.shape[1]):
        for u in slots:
            x = _cell(f, sp[u, c])
            if x is None:
                continue
            x = x.ravel()
            times.append(x[np.isfinite(x)])
            chan.append(c)
            slot.append(u)
    return times, np.asarray(chan, dtype=np.int64), slot


def _tracking_start(ts: np.ndarray, fs: float, t_task: float, n_total: int) -> tuple:
    """First sample and length of the st-SNR stretch: from the task start, past every clock gap after it."""
    gaps = np.flatnonzero(np.diff(ts) > 1.5 / fs) + 1
    i0 = int(np.searchsorted(ts, t_task))
    ns = n_total
    while True:
        inside = gaps[(gaps > i0) & (gaps < i0 + ns)]
        if inside.size == 0:
            break
        i0 = int(inside[-1])
    return i0, min(ns, n_total - i0)


def load(session: str, root: Path, *, span: str = "decoding", units: bool = True) -> Recording:
    """Open one Monkey I session (lazy broadband; behavior and units read at once)."""
    check_span(span)
    nwb, mat = _files(root, session)
    h = h5py.File(nwb, "r")
    try:
        bb = h["acquisition/timeseries/broadband"]
        d = bb["data"]
        volts_per_count = float(d.attrs.get("conversion", 1.0))
        uv = volts_per_count * 1e6
        ts, n_glitch = repair_zero_timestamps(bb["timestamps"][:].astype(np.float64))
        fs = 1.0 / np.median(np.diff(ts[:FS_FROM_FIRST]))
        s0, s1 = split_gaps(ts, fs)
        get = lambda i0, i1: d[i0:i1, :]                                     # noqa: E731
        with h5py.File(mat, "r") as f:
            t = f["t"][0].astype(np.float64)
            cur = f["cursor_pos"][:].T.astype(np.float64)
            tar = f["target_pos"][:].T.astype(np.float64)
            spk = _spike_cells(f, range(1, f["spikes"].shape[0])) if units else None
        if span == "tracking":
            i0, n = _tracking_start(ts, fs, float(t[0]), int(d.shape[0]))
            segments = [raw_segment(ts[i0], n, offset_counts(get, i0), uv)]
        else:
            segments = [raw_segment(ts[a], b - a, offset_counts(get, a), uv) for a, b in zip(s0, s1)]
        vel = lowpass_derivative(t, cur, 1.0 / np.median(np.diff(t)))
        chg = np.flatnonzero(np.any(np.diff(tar, axis=0) != 0, axis=1)) + 1
        trials = np.c_[t[chg[:-1]], t[chg[1:]]]
        note = {"n_gaps": int(len(s0) - 1), "gap_s": [float(ts[a] - ts[a - 1] - 1 / fs) for a in s0[1:]],
                "n_timestamp_glitches": n_glitch,
                "trial": "from one change of target_pos to the next",
                "target": "cursor velocity: cursor_pos, 4th-order 10 Hz low-pass forward-backward, time derivative"}
        unit_obj = None
        if spk is not None:
            times, chan, slot = spk
            unit_obj = Units(times=times, channel=chan, label=[f"ch{c:02d}_unit{u}" for c, u in zip(chan, slot)])
        rec = Recording(
            dataset=DATASET, session=session, fs=float(fs), channels=[f"ch{c:02d}" for c in range(d.shape[1])],
            segments=segments, behavior=Behavior(t=t, y=vel, names=["vx", "vy"], trials=trials, note=note),
            units=unit_obj,
            meta={"span": span, "files": [nwb.name, mat.name], "uv_per_count": uv, "volts_per_count": volts_per_count,
                  "n_timestamp_glitches": n_glitch, "n_gaps": int(len(s0) - 1),
                  "clock": "broadband timestamps (zero glitches repaired); fs = 1 / median of the first 200000 intervals"},
            _handles=[h])
    except Exception:
        h.close()
        raise
    return rec


def hash_events(session: str, root: Path) -> list:
    """Spike times of slot 0 of ``spikes`` (the unsorted hash) per channel; an empty array where the cell is empty."""
    _, mat = _files(root, session)
    with h5py.File(mat, "r") as f:
        times, chan, _ = _spike_cells(f, (0,))
        out = [np.empty(0) for _ in range(f["spikes"].shape[1])]
    for t, c in zip(times, chan):
        out[c] = t
    return out


def stored_waveforms(session: str, root: Path) -> list:
    """The stored spike snippets of ``wf``: a list of ``(slot, channel, snippets)`` for every non-empty cell, snippets as
    float64 of shape (samples, spikes) in the stored order (48 samples at the acquisition rate; slot 0 is the hash)."""
    _, mat = _files(root, session)
    out = []
    with h5py.File(mat, "r") as f:
        wf = f["wf"]
        for c in range(wf.shape[1]):
            for u in range(wf.shape[0]):
                x = _cell(f, wf[u, c])
                if x is None or x.ndim != 2:
                    continue
                out.append((u, c, x))
    return out
