"""Human: Vanhoyland, Janssen & Theys (2025), Single-neuron correlates of visual consciousness in human lateral occipital
complex, Nat Commun 16:11008; data: Perception human LOC: Utah array recordings, figshare doi:10.6084/m9.figshare.28319411.
96-channel Utah array in the lateral occipital complex; used for the spike-tracking SNR and spike spectra only (paper Fig. 1).

Files of a session ``<session>`` (the paper uses ``A2_FLASHSUPPRESSION``), named as in the release's zip archive
(``FLASH SUPPRESSION/ARRAY2/``), anywhere below the dataset's data folder (the files of a session in one folder):

``<session>.ns6``
    raw broadband, Blackrock NSx 2.3 holding exactly one data packet: the 96 array electrodes (ids 1-96, 0.25 uV per count)
    and three analog inputs (id 130 is the photodiode of the stimulus screen) at 30 kHz.
``<session>.nex5``
    the authors' offline sort (:mod:`lisa.io.nex5`): neuron variables ``ChanNNNa``, ``ChanNNNb``, ... are the sorted units
    of electrode NNN, ``ChanNNNU`` the events left unsorted.
``<session>.m``
    task log in MATLAB syntax, one block per stimulus presentation with the time of its photodiode event.

Clock. Time is the row index of the .ns6 data packet divided by 30 kHz; the .nex5 timestamps count on the same clock.

Spans (``load(span=...)``). ``decoding`` and ``recording``: the whole recording (one segment from 0 s; the human is not
decoded, this span serves the raw power spectrum). ``tracking`` (st-SNR): from the stimulus onset of the first logged trial
to the end, the start rounded to the nearest sample.

Stimulus onsets (:func:`stimulus_events`). Rising edges of the photodiode at half amplitude (between the median and the
99.9th percentile of every 100th sample), interpolated linearly, one per pulse (edges closer than 0.1 s merged), matched in
order to the photodiode events of the log; a straight-line fit of the log times to the edges must leave residuals below
0.2 ms. This reads the photodiode column of the whole file; pass ``events_cache`` to keep the result.

Units. The sorted units (lower-case unit letters) of the array electrodes; :func:`unsorted_events` gives the rest.
"""
from __future__ import annotations

import json
import os
import re
import struct
from pathlib import Path

import numpy as np

from lisa.io import nex5
from lisa.io._common import check_span, find_file, offset_counts, raw_segment
from lisa.io.base import Behavior, Recording, Units

DATASET = "human"
FS = 30000.0
PHOTODIODE_ID = 130
TO_UV = {"uV": 1.0, "mV": 1e3, "V": 1e6}
TRIAL_PRE_S, TRIAL_POST_S = 0.5, 1.6        # trial window around each stimulus onset
READ_BLOCK = 2_000_000                       # rows per block when one column is read from the whole file


def sessions(root: Path) -> list:
    """Sessions with a .ns6 file below ``root``."""
    return sorted(p.stem for p in Path(root).rglob("*.ns6"))


def _files(root: Path, session: str) -> dict:
    ns6 = find_file(root, f"{session}.ns6", f"{DATASET} broadband of {session}")
    return {"ns6": ns6, "nex5": ns6.with_suffix(".nex5"), "log": ns6.with_suffix(".m")}


def read_ns6_header(path: Path) -> dict:
    """Header of an NSx 2.3 file with one data packet: channel table, scales, filter corners and the data layout."""
    path = Path(path)
    with open(path, "rb") as f:
        b = f.read(314)
        if b[:8] != b"NEURALCD":
            raise ValueError(f"{path}: not an NSx 2.2/2.3 file")
        header_bytes = struct.unpack_from("<I", b, 10)[0]
        period, resolution = struct.unpack_from("<II", b, 286)
        origin = struct.unpack_from("<8H", b, 294)
        n_ch = struct.unpack_from("<I", b, 310)[0]
        ext = f.read(66 * n_ch)
        f.seek(header_bytes)
        flag, t_first, n_pts = struct.unpack("<BII", f.read(9))
    if resolution / period != FS or flag != 1:
        raise ValueError(f"{path}: expected one 30 kHz data packet (resolution {resolution}, period {period}, flag {flag})")
    if header_bytes + 9 + n_pts * n_ch * 2 != os.path.getsize(path):
        raise ValueError(f"{path}: expected exactly one data packet")
    ch = []
    for k in range(n_ch):
        o = 66 * k
        if ext[o:o + 2] != b"CC":
            raise ValueError(f"{path}: extended header {k} is not a channel header")
        eid = struct.unpack_from("<H", ext, o + 2)[0]
        label = ext[o + 4:o + 20].split(b"\0")[0].decode("latin1")
        mnd, mxd, mna, mxa = struct.unpack_from("<4h", ext, o + 22)
        unit = ext[o + 30:o + 46].split(b"\0")[0].decode("latin1")
        hpc, hpo, _, lpc, lpo, _ = struct.unpack_from("<IIHIIH", ext, o + 46)
        ch.append({"col": k, "id": eid, "label": label, "per_count": (mxa - mna) / (mxd - mnd), "unit": unit,
                   "hp_hz": hpc / 1e3, "hp_order": hpo, "lp_hz": lpc / 1e3, "lp_order": lpo})
    arr = sorted((c for c in ch if c["id"] <= 128), key=lambda c: c["id"])
    if len({(c["per_count"], c["unit"], c["hp_hz"], c["lp_hz"]) for c in arr}) != 1:
        raise ValueError(f"{path}: the array channels differ in scale or filter")
    a0 = arr[0]
    return {"n": int(n_pts), "n_columns": int(n_ch), "data_offset": header_bytes + 9, "packet_timestamp": int(t_first),
            "array_cols": np.array([c["col"] for c in arr]), "array_ids": np.array([c["id"] for c in arr]),
            "uv_per_count": a0["per_count"] * TO_UV[a0["unit"]],
            "analog": {c["id"]: (c["col"], c["per_count"] * TO_UV[c["unit"]] / 1e3, c["label"]) for c in ch if c["id"] > 128},
            "passband_hz": [a0["hp_hz"], a0["lp_hz"]], "filter_orders": [a0["hp_order"], a0["lp_order"]],
            "origin": "%04d-%02d-%02d %02d:%02d:%02d" % (origin[0], origin[1], origin[3], origin[4], origin[5], origin[6])}


def _column(path: Path, head: dict, col: int) -> np.ndarray:
    """One column of the data packet as int16, read block by block (not through a memory map, which would keep the pages
    of the whole file resident)."""
    n, nc = head["n"], head["n_columns"]
    out = np.empty(n, np.int16)
    with open(path, "rb") as f:
        for a in range(0, n, READ_BLOCK):
            b = min(n, a + READ_BLOCK)
            f.seek(head["data_offset"] + a * nc * 2)
            out[a:b] = np.fromfile(f, dtype="<i2", count=(b - a) * nc).reshape(b - a, nc)[:, col]
    return out


def _rising_edges(x: np.ndarray, thr) -> np.ndarray:
    """Fractional sample positions at which ``x`` crosses ``thr`` upwards (linear interpolation)."""
    k = np.flatnonzero((x[:-1] < thr) & (x[1:] >= thr))
    return k + (thr - x[k]) / (x[k + 1] - x[k])


def parse_log(path: Path) -> list:
    """Trials of the task log in order: trial number, stimulus name and number, photodiode event (ms, log clock)."""
    pat = re.compile(r"^c\.trial\(\s*(\d+)\s*\)\.([A-Za-z_][\w.]*)\s*=\s*(.*?);\s*$")
    tr = {}
    with open(path, "r", newline="") as f:
        for line in f:
            m = pat.match(line.strip())
            if m:
                tr.setdefault(int(m.group(1)), {})[m.group(2)] = m.group(3).strip()
    keys = sorted(tr)
    if keys != list(range(1, len(keys) + 1)):
        raise ValueError(f"{path}: trial numbers are not contiguous")
    num = lambda s: [float(v) for v in s.strip("[]").replace(",", " ").split()]     # noqa: E731
    out = []
    for k in keys:
        t = tr[k]
        pe = num(t["dsp_data.PhotoEvents"])
        if len(pe) != 1:
            raise ValueError(f"{path}: trial {k} has {len(pe)} photodiode events")
        out.append({"trial": k, "stim_name": t["stimul_data.current_stimul_name"].strip("'"),
                    "stim_number": int(float(t["stimul_data.current_stimul_number"])), "photo_ms": pe[0]})
    return out


def stimulus_events(session: str, root: Path, events_cache: Path | None = None) -> dict:
    """Stimulus onsets on the recording clock (``onset_s``), the stimulus names and numbers, and the fit of the log clock to
    the photodiode edges. Read from ``events_cache`` (JSON) when it exists; computed and written there otherwise."""
    if events_cache is not None and Path(events_cache).exists():
        with open(events_cache) as f:
            return json.load(f)
    files = _files(root, session)
    head = read_ns6_header(files["ns6"])
    log = parse_log(files["log"])
    col, mv, _ = head["analog"][PHOTODIODE_ID]
    x = _column(files["ns6"], head, col).astype(np.float32) * np.float32(mv)
    lo, hi = np.percentile(x[::100], [50, 99.9])
    if hi - lo <= 1000:
        raise ValueError(f"{session}: no photodiode pulses (levels {lo:.0f} and {hi:.0f} mV)")
    edges = _rising_edges(x, 0.5 * (lo + hi))
    edges = edges[np.r_[True, np.diff(edges) > 0.1 * FS]]
    if len(edges) < len(log):
        raise ValueError(f"{session}: {len(edges)} photodiode edges for {len(log)} logged trials")
    on = edges[:len(log)] / FS
    ms = np.array([t["photo_ms"] for t in log])
    a, b = np.polyfit(ms / 1e3, on, 1)
    r = (on - (a * ms / 1e3 + b)) * 1e3
    if np.abs(r).max() >= 0.2:
        raise ValueError(f"{session}: photodiode edges do not follow the log (residual {np.abs(r).max():.2f} ms)")
    out = {"session": session, "n_trials": len(log), "n_photodiode_edges": int(len(edges)), "onset_s": on.tolist(),
           "stim_name": [t["stim_name"] for t in log], "stim_number": [t["stim_number"] for t in log],
           "photodiode_levels_mv": [float(lo), float(hi)],
           "log_fit": {"slope": float(a), "offset_s": float(b), "residual_ms_median_abs": float(np.median(np.abs(r))),
                       "residual_ms_max_abs": float(np.abs(r).max())}}
    if events_cache is not None:
        Path(events_cache).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(events_cache) + ".tmp")
        with open(tmp, "w") as f:
            json.dump(out, f, indent=1)
        os.replace(tmp, events_cache)
    return out


def _spike_sets(path: Path, ids: np.ndarray) -> tuple:
    """Sorted units of the array electrodes and the remaining events pooled per electrode (id order)."""
    pos = {int(e): k for k, e in enumerate(ids)}
    times, chan, label = [], [], []
    rest = {int(e): [] for e in ids}
    for name, t in nex5.neuron_times(path, monotonic=True).items():
        e, u = nex5.split_name(name)
        if e not in pos or name.endswith(("_wf", "_template")):
            continue
        if u is not None and u.islower():
            times.append(t)
            chan.append(pos[e])
            label.append(name)
        else:
            rest[e].append(t)
    units = Units(times=times, channel=np.asarray(chan, dtype=np.int64), label=label)
    pooled = [np.sort(np.concatenate(rest[int(e)])) if rest[int(e)] else np.empty(0) for e in ids]
    return units, pooled


def load(session: str, root: Path, *, span: str = "decoding", units: bool = True, events: bool = False,
         events_cache: Path | None = None) -> Recording:
    """Open one human session (lazy broadband). ``events=True`` (implied by ``span='tracking'``) also finds the stimulus
    onsets (a pass over the photodiode column, see :func:`stimulus_events`) and returns them as trials."""
    check_span(span)
    files = _files(root, session)
    head = read_ns6_header(files["ns6"])
    mm = np.memmap(files["ns6"], dtype="<i2", mode="r", offset=head["data_offset"], shape=(head["n"], head["n_columns"]))
    cols = head["array_cols"]
    get = lambda i0, i1: np.asarray(mm[i0:i1])[:, cols]                       # noqa: E731
    behavior = None
    if events or span == "tracking":
        ev = stimulus_events(session, root, events_cache)
        on = np.array(ev["onset_s"], float)
        if not np.diff(on).min() > TRIAL_PRE_S + TRIAL_POST_S:
            raise ValueError(f"{session}: trial windows around the onsets would overlap")
        behavior = Behavior(t=np.empty(0), y=np.empty((0, 0)), names=[], trials=np.c_[on - TRIAL_PRE_S, on + TRIAL_POST_S],
                            note={"onset_s": ev["onset_s"], "stim_name": ev["stim_name"], "stim_number": ev["stim_number"],
                                  "log_fit": ev["log_fit"], "trial": f"onset - {TRIAL_PRE_S} s to onset + {TRIAL_POST_S} s; "
                                                                     "onset = photodiode edge (input 130) of the .ns6"})
    if span == "tracking":
        a = int(round(float(behavior.note["onset_s"][0]) * FS))
        segments = [raw_segment(a / FS, head["n"] - a, offset_counts(get, a), head["uv_per_count"])]
    else:
        segments = [raw_segment(0.0, head["n"], get, head["uv_per_count"])]
    unit_obj = _spike_sets(files["nex5"], head["array_ids"])[0] if units else None
    return Recording(
        dataset=DATASET, session=session, fs=FS, channels=[f"ch{e:02d}" for e in head["array_ids"]], segments=segments,
        behavior=behavior, units=unit_obj,
        meta={"span": span, "files": [files["ns6"].name, files["nex5"].name, files["log"].name],
              "uv_per_count": head["uv_per_count"], "passband_hz": head["passband_hz"], "filter_orders": head["filter_orders"],
              "packet_timestamp": head["packet_timestamp"],
              "clock": "row index of the .ns6 data packet / 30 kHz (the packet's own start timestamp is not added)",
              "spike_time_note": "a .nex5 event marks the first sample of its stored 48-sample snippet"})


def unsorted_events(session: str, root: Path) -> list:
    """Events of the .nex5 left unsorted (upper-case or no unit letter), pooled per array electrode in id order."""
    files = _files(root, session)
    head = read_ns6_header(files["ns6"])
    return _spike_sets(files["nex5"], head["array_ids"])[1]


def stored_waveforms(session: str, root: Path, unit: str) -> tuple:
    """Stored snippets of one unit of the .nex5 (``unit`` like ``Chan002a``): timestamps (s), snippets (uV, float32,
    waves x 48), sampling rate, pre-threshold time. The acquisition system high-passed them (4th order, 750 Hz)."""
    return nex5.waveforms(_files(root, session)["nex5"], unit)
