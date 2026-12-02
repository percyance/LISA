"""Mouse: Zempolich & Schneider, A shared cortical manifold links sensory error to motor planning, DANDI 001259, version
0.261013.2200. Secondary motor cortex (M2), one 128-site silicon probe, Open Ephys 30 kHz wideband; an auditory-guided forelimb
lever task (paper Methods, Datasets). The nine sessions with electrophysiology of eight mice.

Files (DANDI asset paths, anywhere below the dataset's data folder):
``sub-<mouse>/<session>_behavior+ecephys+image.nwb``
with ``<session>`` = ``sub-<mouse>_ses-<yymmdd>``. ``acquisition/ElectricalSeries``: int16 x 128 channels times
``conversion`` (volts per count), 30 kHz from 0 s; ``processing/behavior/behavioral_time_series/encoder``: the lever's rotary
encoder (counts, uneven steps around 2.6 kHz); ``intervals/epochs``: "Active Behavior" and "Passive Listening"; ``units``:
the authors' sort (Kilosort 2.5 and Phy).

Clocks. The released behavior runs on a clock ahead of the electrophysiology by a constant per session
(``config/io_mouse_clock.yaml``, measured from the public data): every behavioral time is reduced by it.

Spans (``load(span=...)``). ``decoding``: the task, from 60 s before the "Active Behavior" epoch (the start put on the 20 ms
grid of the recording) to 5 s after it; the epoch is first cut to the encoder's span. LISA's 60 s calibration and every causal
filter start at this segment's first sample. ``recording`` and ``tracking`` (st-SNR, spectra): the whole recording.

Behavior. Lever velocity (encoder counts per second): the encoder position linearly interpolated onto a 1 kHz grid from its
first to its last sample, then the 10 Hz low-pass derivative of :func:`lisa.io._common.lowpass_derivative`. Trials:
consecutive 5 s blocks of the (cut) "Active Behavior" epoch, each starting 0.2 s into the block; the last partial block is
dropped.

Units. The release's units (all quality classes; the authors' quality, KSLabel, contamination and channel label are in
``Recording.meta``). The released channel label is not the column of ``ElectricalSeries``, so ``Units.channel`` is -1.
"""
from __future__ import annotations

import functools
from pathlib import Path

import h5py
import numpy as np
import yaml

from lisa import config
from lisa.io._common import check_span, lowpass_derivative, offset_counts, raw_segment, text
from lisa.io.base import Behavior, Recording, Units

DATASET = "mouse"
FS = 30000.0
N_CHANNELS = 128
PRE_S, POST_S, GRID_S = 60.0, 5.0, 0.02      # decoding segment: task - 60 s to task + 5 s, start on the 20 ms grid
TRIAL_S, TRIAL_SKIP_S = 5.0, 0.2


def sessions(root: Path) -> list:
    """Sessions (``sub-<mouse>_ses-<yymmdd>``) with an electrophysiology file below ``root``."""
    out = set()
    for p in Path(root).rglob("sub-*_ses-*.nwb"):
        stem = p.name[:-4]
        parts = stem.split("_")
        if len(parts) == 2 or "ecephys" in stem:
            out.add("_".join(parts[:2]))
    return sorted(out)


def _file(root: Path, session: str) -> Path:
    hits = sorted(p for p in Path(root).rglob(f"{session}*.nwb")
                  if p.name == f"{session}.nwb" or (p.name.startswith(f"{session}_") and "ecephys" in p.name))
    if len(hits) != 1:
        raise FileNotFoundError(f"{DATASET}: expected one electrophysiology file of {session} below {root}, found {len(hits)}")
    return hits[0]


@functools.lru_cache(maxsize=None)
def _clock_table() -> dict:
    with open(config.CONFIG / "io_mouse_clock.yaml") as f:
        return yaml.safe_load(f)


def clock_offset(session: str) -> float:
    """Behavior clock minus recording clock (s) of a session, from ``config/io_mouse_clock.yaml``."""
    tab = _clock_table()
    if session not in tab:
        raise KeyError(f"{session!r} is not in config/io_mouse_clock.yaml")
    return float(tab[session]["offset_s"])


def load(session: str, root: Path, *, span: str = "decoding", units: bool = True) -> Recording:
    """Open one mouse session (lazy wideband; lever, epochs and units read at once)."""
    check_span(span)
    path = _file(root, session)
    off = clock_offset(session)
    h = h5py.File(path, "r")
    try:
        es = h["acquisition/ElectricalSeries"]
        d = es["data"]
        volts_per_count = float(d.attrs["conversion"])
        uv = volts_per_count * 1e6
        if not (abs(float(es["starting_time"].attrs["rate"]) - FS) < 1e-6 and float(es["starting_time"][()]) == 0.0
                and d.shape[1] == N_CHANNELS):
            raise ValueError(f"{path.name}: expected 128 channels at 30 kHz from 0 s")
        n_total = int(d.shape[0])
        enc = h["processing/behavior/behavioral_time_series/encoder"]
        te, x = enc["timestamps"][:].astype(np.float64), enc["data"][:].astype(np.float64)
        if not np.all(np.diff(te) > 0):
            raise ValueError(f"{path.name}: encoder timestamps not increasing")
        tl = te - off
        ep = h["intervals/epochs"]
        k = text(ep["tags"][:]).index("Active Behavior")
        a, b = float(ep["start_time"][k]) - off, float(ep["stop_time"][k]) - off
        a, b = max(a, float(te[0]) - off), min(b, float(te[-1]) - off)
        if not 0 < a < b < n_total / FS:
            raise ValueError(f"{path.name}: active epoch {a:.1f}-{b:.1f} s outside the recording")
        get = lambda i0, i1: d[i0:i1]                                           # noqa: E731
        if span == "decoding":
            i0 = int(np.floor(max(0.0, a - PRE_S) / GRID_S)) * int(round(GRID_S * FS))
            i1 = min(n_total, int(np.ceil((b + POST_S) * FS)))
        else:
            i0, i1 = 0, n_total
        segments = [raw_segment(i0 / FS, i1 - i0, offset_counts(get, i0), uv)]
        t = np.arange(tl[0], tl[-1], 1e-3)
        vel = lowpass_derivative(t, np.interp(t, tl, x)[:, None], 1000.0)
        trials = np.array([[a + j * TRIAL_S + TRIAL_SKIP_S, a + (j + 1) * TRIAL_S] for j in range(int((b - a) // TRIAL_S))])
        unit_obj, unit_meta = _units(h) if units else (None, {})
        seg_s = [i0 / FS, i1 / FS]
        note = {"uv_per_count": uv, "clock_offset_s": off, "active_span_s": [a, b], "segment_s": seg_s,
                "n_trials": int(len(trials)),
                "trial": f"consecutive {TRIAL_S:g} s blocks of the Active Behavior epoch, window ends from "
                         f"{TRIAL_SKIP_S:g} s into the block",
                "target": "lever velocity (encoder counts / s), 10 Hz low-pass zero phase"}
        rec = Recording(
            dataset=DATASET, session=session, fs=FS, channels=[f"ch{c:03d}" for c in range(d.shape[1])],
            segments=segments, behavior=Behavior(t=t, y=vel, names=["v_lever"], trials=trials, note=note),
            units=unit_obj,
            meta={"span": span, "files": [path.name], "uv_per_count": uv, "volts_per_count": volts_per_count,
                  "clock_offset_s": off, "active_span_s": [a, b], "segment_s": seg_s, "passband_hz": [0.0, 15000.0],
                  **unit_meta},
            _handles=[h])
    except Exception:
        h.close()
        raise
    return rec


def _units(h: h5py.File) -> tuple:
    if "units" not in h:
        return None, {}
    U = h["units"]
    st, idx = U["spike_times"][:], U["spike_times_index"][:]
    trains = np.split(st, idx[:-1])
    ids = U["id"][:]
    meta = {"unit_quality": text(U["quality"][:]), "unit_kslabel": text(U["KSLabel"][:]),
            "unit_contam_pct": U["ContamPct"][:].astype(float).tolist(), "unit_release_channel": U["ch"][:].tolist()}
    return Units(times=trains, channel=np.full(len(trains), -1, dtype=np.int64), label=[str(int(i)) for i in ids]), meta
