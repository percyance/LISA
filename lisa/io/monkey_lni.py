"""Monkeys L + Ni: Brochier et al. (2018), Massively parallel recordings in macaque motor cortex during an instructed delayed
reach-to-grasp task, Sci Data 5:180055; data doi:10.12751/g-node.f83565 (G-Node GIN, INT/multielectrode_grasp). One session
of each monkey, 96-channel Utah array in motor and premotor cortex (paper Methods, Datasets; Brochier's monkey N is called
Ni here to keep it apart from FALCON's Monkey N).

Files of a session ``<session>`` (``i140703-001`` monkey Ni, ``l101210-001`` monkey L), as in the
``datasets_blackrock`` folder of the G-Node GIN repository (the files of a session in one folder, anywhere below the
dataset's data folder):
``<session>.ns6`` (Ni) or ``<session>.ns5`` (L), the 30 kHz broadband; ``<session>.ns2``, the 1 kHz analog inputs (force
sensors); ``<sorted>.nev``, the authors' offline spike sort (``config/datasets.yaml`` names it per session; the ``.nev`` without
a suffix carries the online sort and is not used); ``<session>.odml``, the metadata with the digital events of every trial.
Blackrock files are read with neo (BlackrockRawIO).

Scale. Monkey Ni (file spec 2.3): the nsX header (0.25 uV per count). Monkey L (spec 2.1) states no scale in its nsX header;
its broadband takes the snippet scale of the session's offline-sorted .nev (1.0 uV per count), the same converter.

Spans (``load(span=...)``). ``decoding`` and ``recording``: the whole 30 kHz stream (one gap-free segment). ``tracking``
(st-SNR): from the trial start (TS-ON) of the first rewarded trial to the end.

Behavior. Two-dimensional force from the 1 kHz stream: grip force (mean of the four grip sensors GFpr1, GFside1, GFpr2,
GFside2) and load force (LF), 4th-order Butterworth 10 Hz low-pass forward and backward, no derivative; the rest level (session
median) is subtracted and the result divided by the session standard deviation (the sensors are uncalibrated). Trials: the
rewarded trials of the odML metadata, from trial start (TS-ON) to reward (RW-ON).

Units. The offline sort: unit ids 1-254 of every array electrode (0 = unsorted crossings, :func:`unsorted_events`; 255 =
the sorters' noise class, left out).
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt

from lisa import config
from lisa.io._common import check_span, find_file, offset_counts, raw_segment
from lisa.io.base import Behavior, Recording, Units

DATASET = "monkey_lni"
FS = 30000.0
BEHAVIOR_IDS = {137: "GFpr1", 138: "GFside1", 139: "GFpr2", 140: "GFside2", 141: "LF", 143: "Displ"}   # electrode ids
TO_UV = {"uV": 1.0, "mV": 1e3, "V": 1e6}


def sessions(root: Path) -> list:
    """Sessions whose .odml metadata file is below ``root``."""
    return sorted(p.stem for p in Path(root).rglob("*.odml"))


def _info(session: str) -> dict:
    tab = config.datasets()[DATASET]["offline_sort"]
    if session not in tab:
        raise KeyError(f"{DATASET}: no offline-sorted .nev listed for {session!r} in config/datasets.yaml")
    return tab[session]


def _base(root: Path, session: str) -> Path:
    """Path of the session's files without extension (neo opens every nsX file that shares it)."""
    return find_file(root, f"{session}.odml", f"{DATASET} metadata of {session}").with_suffix("")


def _open(base: Path, sorted_nev: str | None = None):
    """neo reader over every nsX file of a session; with ``sorted_nev`` also the spikes of that .nev."""
    from neo.rawio import BlackrockRawIO
    kw = {"nev_override": str(base.parent / sorted_nev)} if sorted_nev else {"load_nev": False}
    r = BlackrockRawIO(filename=str(base), nsx_to_load="all", **kw)
    r.parse_header()
    if not (r.block_count() == 1 and r.segment_count(0) == 1):
        raise ValueError(f"{base}: expected one gap-free recording")
    return r


def _streams(r) -> tuple:
    """Index and channel table of the 30 kHz stream and of the 1 kHz stream."""
    sc, st = r.header["signal_channels"], r.header["signal_streams"]
    tab = {i: sc[sc["stream_id"] == st[i]["id"]] for i in range(len(st))}
    rate = {i: float(t["sampling_rate"][0]) for i, t in tab.items()}
    hi, lo = max(rate, key=rate.get), min(rate, key=rate.get)
    if not (rate[hi] == FS and rate[lo] == 1000.0):
        raise ValueError(f"unexpected stream rates {rate}")
    return hi, tab[hi], lo, tab[lo]


def _nev_uv_per_count(base: Path, sorted_nev: str) -> float:
    """The snippet scale (uV per count) the offline-sorted .nev states, one value for the array."""
    sp = _open(base, sorted_nev).header["spike_channels"]
    g = np.unique([float(x) * TO_UV[u] for x, u in zip(sp["wf_gain"], sp["wf_units"])])
    if len(g) != 1:
        raise ValueError(f"several snippet scales in {sorted_nev}.nev: {g}")
    return float(g[0])


def _broadband(r, base: Path, sorted_nev: str) -> dict:
    """The 96 array channels of the 30 kHz stream, in the order of their electrode ids."""
    hi, tab, _, _ = _streams(r)
    cols = np.array([i for i, n in enumerate(tab["name"]) if n.startswith("chan")])
    ids = np.array([int(tab["id"][i]) for i in cols])
    if not (len(cols) == 96 and sorted(ids) == list(range(1, 97))):
        raise ValueError("expected the 96 array electrodes (ids 1-96)")
    cols, ids = cols[np.argsort(ids)], np.sort(ids)
    stated = all(u in TO_UV for u in tab["units"][cols])
    if stated:
        gain = np.array([float(tab["gain"][i]) * TO_UV[tab["units"][i]] for i in cols])
        off = np.array([float(tab["offset"][i]) * TO_UV[tab["units"][i]] for i in cols])
        if np.ptp(gain) != 0 or off.any():
            raise ValueError("one scale and no offset expected for the array channels")
        gain = float(gain[0])
    else:
        gain = _nev_uv_per_count(base, sorted_nev)
    get = lambda i0, i1: r.get_analogsignal_chunk(0, 0, int(i0), int(i1), hi, channel_indexes=cols)   # noqa: E731
    return {"t0": float(r.get_signal_t_start(0, 0, hi)), "n": int(r.get_signal_size(0, 0, hi)), "ids": ids,
            "uv_per_count": gain, "get": get,
            "scale_source": "nsX header" if stated else "offline-sorted .nev (snippet scale, same converter)"}


def _behavior_signals(r) -> tuple:
    """The six force and displacement inputs at 1 kHz: time (s), values (samples, 6) in the order of BEHAVIOR_IDS
    (millivolts where the file states a scale, converter counts otherwise), names and unit."""
    _, _, lo, tab = _streams(r)
    by_id = {int(i): k for k, i in enumerate(tab["id"])}
    cols = np.array([by_id[e] for e in BEHAVIOR_IDS])
    named = [tab["name"][c] for c in cols]
    if any(n in BEHAVIOR_IDS.values() for n in named) and named != list(BEHAVIOR_IDS.values()):
        raise ValueError(f"behavior channel names {named} disagree with their electrode ids")
    x = r.get_analogsignal_chunk(0, 0, 0, int(r.get_signal_size(0, 0, lo)), lo, channel_indexes=cols).astype(np.float64)
    stated = all(u in TO_UV for u in tab["units"][cols])
    if stated:
        x = x * np.array([float(tab["gain"][c]) * TO_UV[tab["units"][c]] / 1e3 for c in cols]) \
            + np.array([float(tab["offset"][c]) * TO_UV[tab["units"][c]] / 1e3 for c in cols])
    t = float(r.get_signal_t_start(0, 0, lo)) + np.arange(len(x)) / 1000.0
    return t, x, list(BEHAVIOR_IDS.values()), ("mV" if stated else "converter counts"), named


def force(x: np.ndarray, names: list) -> tuple:
    """Grip and load force from the six inputs: 10 Hz low-pass (4th order, forward-backward) of the mean of the four grip
    sensors and of LF, minus the session median, divided by the session standard deviation. Returns (force, median, sd)."""
    b, a = butter(4, 10.0, btype="low", fs=1000.0)
    v = filtfilt(b, a, np.c_[x[:, :4].mean(1), x[:, names.index("LF")]], axis=0)
    rest, sd = np.median(v, axis=0), v.std(axis=0)
    return (v - rest) / sd, rest, sd


def trial_events(odml: Path) -> list:
    """Every trial of the odML metadata: number, type, performance code and the digital events in seconds (None where the
    event did not occur); event values are 30 kHz sample counts."""
    root = ET.parse(odml).getroot()
    ev, typ, perf = {}, {}, {}

    def walk(el, path=""):
        for s in el:
            if s.tag == "section":
                walk(s, f"{path}/{(s.findtext('name') or '').strip()}")
            elif s.tag == "property" and "/Trial_" in path:
                k = int(path.split("/Trial_")[1][:3])
                name = (s.findtext("name") or "").strip()
                vals = [(v.text or "").strip() for v in s.iter("value")]
                v = vals[0] if vals else ""
                if "/DigitalEvents" in path:
                    ev.setdefault(k, {})[name] = float(v) / 30000.0 if v.isdigit() else None
                elif name == "TrialType":
                    typ[k] = v
                elif name == "PerformanceCode":
                    perf[k] = v
    walk(root)
    return [{"trial": k, "type": typ.get(k), "performance": perf.get(k), **ev[k]} for k in sorted(ev)]


def rewarded_trials(odml: Path) -> tuple:
    """(n, 2) start and end (s) of the rewarded trials, trial start TS-ON to reward RW-ON, and their types."""
    tr = [t for t in trial_events(odml) if t.get("TS-ON") is not None and t.get("RW-ON") is not None]
    return np.array([[t["TS-ON"], t["RW-ON"]] for t in tr]), [t["type"] for t in tr]


def _spike_trains(r, ids: np.ndarray) -> tuple:
    """Sorted units (ids 1-254) and unsorted crossings (id 0) of the array electrodes in a reader with an offline .nev."""
    sp = r.header["spike_channels"]
    sorted_, unsorted = [], {}
    for u, name in enumerate(sp["name"]):
        m = re.fullmatch(r"ch(\d+)#(\d+)", name)
        e, uid = int(m.group(1)), int(m.group(2))
        if not 1 <= e <= 96 or uid == 255:
            continue
        st = r.rescale_spike_timestamp(r.get_spike_timestamps(0, 0, u), "float64")
        if uid >= 1:
            sorted_.append((e, uid, name, st))
        else:
            unsorted.setdefault(e, []).append(st)
    units = Units(times=[s[3] for s in sorted_],
                  channel=np.searchsorted(ids, np.array([s[0] for s in sorted_], dtype=np.int64)),
                  label=[s[2] for s in sorted_])
    pooled = [np.sort(np.concatenate(unsorted[e])) if e in unsorted else np.empty(0) for e in ids]
    return units, pooled


def load(session: str, root: Path, *, span: str = "decoding", units: bool = True) -> Recording:
    """Open one session of Monkeys L + Ni (lazy broadband through neo; force and trials read at once)."""
    check_span(span)
    info = _info(session)
    base = _base(root, session)
    odml = base.with_suffix(".odml")
    r_sorted = _open(base, info["sorted_nev"]) if (units or span == "tracking") else None
    r = r_sorted if span == "tracking" else _open(base)
    bb = _broadband(r, base, info["sorted_nev"])
    tr, types = rewarded_trials(odml)
    if span == "tracking":
        t_start = max(bb["t0"], float(tr[0, 0]))
        a = int(round((t_start - bb["t0"]) * FS))
        segments = [raw_segment(bb["t0"] + a / FS, bb["n"] - a, offset_counts(bb["get"], a), bb["uv_per_count"])]
    else:
        segments = [raw_segment(bb["t0"], bb["n"], bb["get"], bb["uv_per_count"])]
    t, x, names, unit, named = _behavior_signals(r)
    v, rest, sd = force(x, names)
    note = {"uv_per_count": bb["uv_per_count"], "scale_source": bb["scale_source"], "sensor_unit": unit,
            "force_unit": "session SD above the rest level (session median)", "force_rest": rest.tolist(),
            "force_sd": sd.tolist(), "behavior_channels": dict(zip(names, named)), "n_rewarded_trials": int(len(tr)),
            "trial_types": types, "trial": "TS-ON to RW-ON of the rewarded trials (odML DigitalEvents)",
            "target": "grip force (mean of GFpr1, GFside1, GFpr2, GFside2) and load force, 10 Hz low-pass, "
                      "rest level removed, in units of the session SD"}
    unit_obj = _spike_trains(r_sorted, bb["ids"])[0] if units else None
    handles = [o for o in {id(r): r, id(r_sorted): r_sorted}.values() if o is not None]
    return Recording(
        dataset=DATASET, session=session, fs=FS, channels=[f"ch{e:02d}" for e in bb["ids"]], segments=segments,
        behavior=Behavior(t=t, y=v, names=["grip_force", "load_force"], trials=tr, note=note), units=unit_obj,
        meta={"span": span, "subject": info["subject"], "sorted_nev": info["sorted_nev"] + ".nev",
              "uv_per_count": bb["uv_per_count"], "scale_source": bb["scale_source"],
              "passband_hz": [0.3, 7500.0], "passband_note": "Blackrock Cerebus front end (the nsX header's 250 Hz low-pass "
                                                               "is the LFP stream's setting)"},
        _handles=handles)


def unsorted_events(session: str, root: Path) -> list:
    """Threshold crossings left unsorted (unit id 0) in the offline .nev, per array electrode in id order."""
    info = _info(session)
    base = _base(root, session)
    r = _open(base, info["sorted_nev"])
    ids = _broadband(r, base, info["sorted_nev"])["ids"]
    return _spike_trains(r, ids)[1]
