"""Monkey N: FALCON benchmark M2 (Karpowicz et al. 2024; Nason et al. 2021), DANDI 000953: 96-channel Utah array in the hand
area of primary motor cortex, two finger groups moved to targets (paper Methods, Datasets). The seven held-in calibration runs.

Files (DANDI asset paths, anywhere below the dataset's data folder):
``sub-MonkeyN-held-in-calib/<session>_behavior+ecephys.nwb`` with ``<session>`` = ``sub-MonkeyN-held-in-calib_ses-<date>-Run<k>``.

Signals. ``acquisition/fullband``: int16 samples x 96 channels times ``conversion`` (volts per count) with one timestamp per
sample. The sampling rate is the reciprocal of the median interval of the first 20 000 timestamps (about 30.113 kHz); the
record is split into gap-free segments wherever an interval exceeds 1.5 samples (one gap of 1-2 s in six of the seven runs).

Spans (``load(span=...)``). ``decoding`` and ``recording``: every gap-free segment. ``tracking`` (st-SNR): the same segments
from the first sample at or after the later of the first timestamp and the first trial start.

Behavior. Velocity of the two finger groups (index; middle-ring-small) from ``acquisition/finger_pos`` through the 10 Hz
low-pass derivative of :func:`lisa.io._common.lowpass_derivative`; trials from the NWB trials table.

Units. The release holds only threshold crossings (:func:`threshold_crossings`). Sorted units come from a Kilosort 4 run
over the fullband (paper Methods, spike-tracking SNR; ``scripts/sort_monkey_n.py``): pass its output folder as
``load(..., sort_dir=...)`` or read it with :func:`kilosort_units`.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from lisa.io._common import (check_span, find_file, lowpass_derivative, offset_counts, per_channel, raw_segment,
                             split_gaps)
from lisa.io.base import Behavior, Recording, Units

DATASET = "monkey_n"
SUFFIX = "_behavior+ecephys.nwb"
FS_FROM_FIRST = 20_000


def sessions(root: Path) -> list:
    """Sessions (``sub-<subject>_ses-<session>``) whose NWB file is below ``root``."""
    return sorted(p.name[:-len(SUFFIX)] for p in Path(root).rglob(f"sub-MonkeyN-*_ses-*{SUFFIX}"))


def _file(root: Path, session: str) -> Path:
    return find_file(root, f"{session}{SUFFIX}", f"{DATASET} NWB file of {session}")


def _clip(ts: np.ndarray, fs: float, t_start: float) -> list:
    """(first sample, length) of every gap-free segment from the first sample at or after ``t_start``."""
    s0, s1 = split_gaps(ts, fs)
    i_start = int(np.searchsorted(ts, t_start))
    out = []
    for a, b in zip(s0, s1):
        a = max(int(a), i_start)
        if a < b:
            out.append((a, int(b - a)))
    return out


def _read_labels(path: Path) -> dict:
    rows = [ln.rstrip("\n").split("\t") for ln in open(path)][1:]
    return {int(r[0]): r[1] for r in rows if len(r) >= 2}


def _kilosort(sort_dir: Path, ts: np.ndarray, labels: tuple) -> Units:
    sort_dir = Path(sort_dir)
    st = np.load(sort_dir / "spike_times.npy").astype(np.int64).ravel()
    sc = np.load(sort_dir / "spike_clusters.npy").astype(np.int64).ravel()
    if not np.array_equal(sc, np.load(sort_dir / "spike_templates.npy").ravel()):
        raise ValueError(f"{sort_dir}: cluster ids differ from template ids (merged or split clusters)")
    if st.size and st.max() >= len(ts):
        raise ValueError(f"{sort_dir}: spike sample {st.max()} beyond the {len(ts)} samples of the recording")
    best = np.ptp(np.load(sort_dir / "templates.npy"), axis=1).argmax(1)      # channel of the largest peak-to-peak
    lab = _read_labels(sort_dir / "cluster_KSLabel.tsv")
    keep = sorted(c for c, v in lab.items() if v in labels)
    return Units(times=[ts[st[sc == c]] for c in keep], channel=np.asarray(best[keep], dtype=np.int64),
                 label=[str(c) for c in keep])


def load(session: str, root: Path, *, span: str = "decoding", units: bool = True, sort_dir: Path | None = None,
         sort_labels: tuple = ("good",)) -> Recording:
    """Open one Monkey N run. ``sort_dir``: folder of a Kilosort 4 run over this session's fullband (spike_times.npy,
    spike_clusters.npy, spike_templates.npy, templates.npy, cluster_KSLabel.tsv); its clusters labeled ``sort_labels``
    become ``Recording.units`` (each on the channel where its template has the largest peak-to-peak)."""
    check_span(span)
    path = _file(root, session)
    h = h5py.File(path, "r")
    try:
        fb = h["acquisition/fullband"]
        d = fb["data"]
        ts = fb["timestamps"][:].astype(np.float64)
        volts_per_count = float(d.attrs.get("conversion", 1.0))
        uv = volts_per_count * 1e6
        fs = 1.0 / np.median(np.diff(ts[:FS_FROM_FIRST]))
        s0, s1 = split_gaps(ts, fs)
        get = lambda i0, i1: d[i0:i1, :]                                     # noqa: E731
        if span == "tracking":
            t_start = max(float(ts[0]), float(h["intervals/trials/start_time"][0]))
            pieces = _clip(ts, fs, t_start)
        else:
            pieces = [(int(a), int(b - a)) for a, b in zip(s0, s1)]
        segments = [raw_segment(ts[a], n, offset_counts(get, a), uv) for a, n in pieces]
        fp = h["acquisition/finger_pos"]
        t = fp["index/timestamps"][:].astype(np.float64)
        pos = np.c_[fp["index/data"][:], fp["mrs/data"][:]].astype(np.float64)
        vel = lowpass_derivative(t, pos, 1.0 / np.median(np.diff(t)))
        trials = np.c_[h["intervals/trials/start_time"][:], h["intervals/trials/stop_time"][:]]
        note = {"n_gaps": int(len(s0) - 1), "trial": "NWB trials table (start_time, stop_time)",
                "target": "finger velocity (index; middle-ring-small): finger_pos, 4th-order 10 Hz low-pass "
                          "forward-backward, time derivative"}
        unit_obj = _kilosort(sort_dir, ts, tuple(sort_labels)) if (units and sort_dir is not None) else None
        rec = Recording(
            dataset=DATASET, session=session, fs=float(fs), channels=[f"ch{c:02d}" for c in range(d.shape[1])],
            segments=segments, behavior=Behavior(t=t, y=vel, names=["v_index", "v_mrs"], trials=trials, note=note),
            units=unit_obj,
            meta={"span": span, "files": [path.name], "uv_per_count": uv, "volts_per_count": volts_per_count,
                  "n_gaps": int(len(s0) - 1),
                  "clock": "fullband timestamps; fs = 1 / median of the first 20000 intervals",
                  "units": (f"Kilosort 4 clusters labeled {list(sort_labels)} ({Path(sort_dir).name})"
                            if unit_obj is not None else "none (the release holds threshold crossings only)")},
            _handles=[h])
    except Exception:
        h.close()
        raise
    return rec


def kilosort_units(session: str, root: Path, sort_dir: Path, labels: tuple = ("good",)) -> Units:
    """Units of a Kilosort 4 run over the fullband of ``session`` (spike sample indices mapped to time through the NWB
    timestamps); clusters whose KSLabel is in ``labels``, each on the channel of its template's largest peak-to-peak."""
    with h5py.File(_file(root, session), "r") as h:
        ts = h["acquisition/fullband/timestamps"][:].astype(np.float64)
    return _kilosort(sort_dir, ts, tuple(labels))


def threshold_crossings(session: str, root: Path) -> list:
    """The released threshold crossings (the NWB units table: one entry per electrode, 1 ms grid) per channel of the
    fullband, in seconds; as released, without any shift."""
    with h5py.File(_file(root, session), "r") as h:
        fb = h["acquisition/fullband"]
        n_ch = fb["data"].shape[1]
        u = h["units"]
        el = u["electrodes"][:].astype(np.int64)
        if not np.array_equal(u["electrodes_index"][:], np.arange(1, len(el) + 1)):
            raise ValueError("a released unit spans more than one electrode")
        idx = u["spike_times_index"][:]
        times = u["spike_times"][:].astype(np.float64)
        fb_el = fb["electrodes"][:]
    col = np.array([int(np.flatnonzero(fb_el == e)[0]) for e in el])
    starts = np.r_[0, idx[:-1]]
    return per_channel(times, np.repeat(col, idx - starts), n_ch)
