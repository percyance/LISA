"""Rat: Petersen & Buzsaki (2020), Cooling of medial septum reveals theta phase lag coordination of hippocampal cell
assemblies, Neuron 107:731; DANDI 000059, version 0.250624.0444. Silicon probes in dorsal CA1, 20 kHz wideband, running on a
figure-eight maze while the medial septum is cooled in some periods (paper Methods, Datasets).

Files of a session ``sub-<rat>_ses-<session id>`` (DANDI asset paths, folder ``sub-<rat>/``, anywhere
below the dataset's data folder):
``<session>_desc-raw_ecephys.nwb``
    ``acquisition/ElectricalSeries``: int16 samples x channels (64-128) times ``conversion`` (volts per count), 20 kHz from 0 s.
``<session>_desc-processed_behavior+ecephys.nwb``
    ``processing/behavior/SubjectSpeed`` (running speed, cm/s), ``processing/behavior/Temperature`` (septal temperature),
    ``intervals/trials`` (with the cooling state of every trial) and ``units`` (the release's units, no channel).

Spans (``load(span=...)``). ``decoding`` and ``tracking``: the usable time of the session, the maze running outside the
septal cooling, listed in ``config/io_rat_spans.yaml`` (derived from the processed file by :func:`derive_spans`); a span
[a, b] (s) becomes samples ceil(a fs) to floor(b fs). ``recording``: the whole raw file.

Behavior. The authors' running speed (SubjectSpeed), clipped at 100 cm/s. Trials: consecutive 5 s blocks of every span from
its first sample, each starting 0.2 s into the block (a 200 ms window ending earlier would reach into the block before); the
last partial block of a span is dropped. The trials always follow the usable spans, whatever the span read.

Units. The release's units (spike times as stored, exact duplicates included), without the units listed under
``excluded_units`` for the session in ``config/datasets.yaml``. The release gives no channel, so ``Units.channel`` is -1.
"""
from __future__ import annotations

import functools
import re
from pathlib import Path

import h5py
import numpy as np
import yaml
from scipy.ndimage import median_filter

from lisa import config
from lisa.io._common import check_span, find_file, offset_counts, raw_segment, text
from lisa.io.base import Behavior, Recording, Units

DATASET = "rat"
FS = 20000.0
RAW_SUFFIX = "_desc-raw_ecephys.nwb"
PROCESSED_SUFFIX = "_desc-processed_behavior+ecephys.nwb"
SPEED_CLIP_CM_S = 100.0
TRIAL_S, TRIAL_SKIP_S = 5.0, 0.2
# rules of derive_spans
TOL_C, MIN_RUN_S, PAD_S = 1.0, 30.0, 5.0
NORMAL_C, WARM_C, READING_GAP_S = 37.0, 38.0, 1.0


def sessions(root: Path) -> list:
    """Sessions whose raw file is below ``root``."""
    return sorted(p.name[:-len(RAW_SUFFIX)] for p in Path(root).rglob(f"sub-*_ses-*{RAW_SUFFIX}"))


def subject(session: str) -> str:
    m = re.fullmatch(r"sub-([^_]+)_ses-(.+)", session)
    if m is None:
        raise ValueError(f"rat session names look like sub-<rat>_ses-<session id>, not {session!r}")
    return m.group(1)


def _files(root: Path, session: str) -> tuple:
    return (find_file(root, f"{session}{RAW_SUFFIX}", f"{DATASET} raw file of {session}"),
            find_file(root, f"{session}{PROCESSED_SUFFIX}", f"{DATASET} processed file of {session}"))


@functools.lru_cache(maxsize=None)
def _span_table() -> dict:
    with open(config.CONFIG / "io_rat_spans.yaml") as f:
        return yaml.safe_load(f)


def usable_spans(session: str) -> list:
    """Usable spans [(a, b), ...] (s) of a session, from ``config/io_rat_spans.yaml``."""
    tab = _span_table()
    if session not in tab:
        raise KeyError(f"{session!r} is not in config/io_rat_spans.yaml (derive its spans with derive_spans)")
    return [(float(a), float(b)) for a, b in tab[session]["spans"]]


def _excluded(session: str) -> list:
    return [int(u) for u in (config.datasets()[DATASET].get("excluded_units") or {}).get(session, [])]


def load(session: str, root: Path, *, span: str = "decoding", units: bool = True) -> Recording:
    """Open one rat session (lazy wideband; speed, trials and units read at once)."""
    check_span(span)
    raw, proc = _files(root, session)
    spans = usable_spans(session)
    h = h5py.File(raw, "r")
    try:
        es = h["acquisition/ElectricalSeries"]
        d = es["data"]
        volts_per_count = float(d.attrs["conversion"])
        uv = volts_per_count * 1e6
        if not (abs(float(es["starting_time"].attrs["rate"]) - FS) < 1e-6 and float(es["starting_time"][()]) == 0.0):
            raise ValueError(f"{raw.name}: expected 20 kHz samples from 0 s")
        get = lambda i0, i1: d[i0:i1]                                           # noqa: E731
        pieces = []
        for a, b in spans:
            i0 = int(np.ceil(a * FS))
            pieces.append((i0, int(np.floor(b * FS)) - i0))
        if span == "recording":
            segments = [raw_segment(0.0, d.shape[0], get, uv)]
        else:
            segments = [raw_segment(i0 / FS, n, offset_counts(get, i0), uv) for i0, n in pieces]
        with h5py.File(proc, "r") as f:
            sp = f["processing/behavior/SubjectSpeed"]
            t, v = sp["timestamps"][:].astype(np.float64), sp["data"][:].astype(np.float64)
            unit_obj = _units(f, _excluded(session)) if units else None
        trials = np.array([[i0 / FS + k * TRIAL_S + TRIAL_SKIP_S, i0 / FS + (k + 1) * TRIAL_S]
                           for i0, n in pieces for k in range(int(n / FS // TRIAL_S))])
        note = {"uv_per_count": uv, "spans_s": spans, "span_rule": _span_table()[session]["basis"],
                "speed_clip_cm_s": SPEED_CLIP_CM_S, "n_trials": int(len(trials)),
                "trial": f"consecutive {TRIAL_S:g} s blocks of each span, window ends from {TRIAL_SKIP_S:g} s into the block"}
        rec = Recording(
            dataset=DATASET, session=session, fs=FS, channels=[f"ch{c:03d}" for c in range(d.shape[1])],
            segments=segments,
            behavior=Behavior(t=t, y=np.minimum(v, SPEED_CLIP_CM_S)[:, None], names=["speed"], trials=trials, note=note),
            units=unit_obj,
            meta={"span": span, "subject": subject(session), "files": [raw.name, proc.name], "uv_per_count": uv,
                  "volts_per_count": volts_per_count, "spans_s": spans, "excluded_units": _excluded(session),
                  "passband_hz": [0.0, 10000.0]},
            _handles=[h])
    except Exception:
        h.close()
        raise
    return rec


def _units(f: h5py.File, excluded: list) -> Units | None:
    if "units" not in f:
        return None
    ids = f["units/id"][:]
    t, idx = f["units/spike_times"][:], f["units/spike_times_index"][:]
    trains = np.split(t, idx[:-1].astype(np.int64))
    missing = set(excluded) - set(ids.tolist())
    if missing:
        raise ValueError(f"excluded units {sorted(missing)} are not in the release")
    keep = [k for k, i in enumerate(ids.tolist()) if i not in set(excluded)]
    return Units(times=[trains[k] for k in keep], channel=np.full(len(keep), -1, dtype=np.int64),
                 label=[str(int(ids[k])) for k in keep])


def derive_spans(processed: Path, first_session: bool) -> tuple:
    """Usable spans [(a, b), ...] (s) and the rule applied, from a processed file (the derivation of
    ``config/io_rat_spans.yaml``).

    first_session=True (each rat's first session): the maze period, first trial start - 5 s to last trial stop + 5 s,
    where the septal temperature, as a 1 s running median, stays within 1 C of its median before the first "Cooling on"
    trial; without a temperature signal (constant) the samples before the first "Cooling on" trial and from the first
    "Post-Cooling" trial on. first_session=False: the same maze period (the tracked period of SubjectSpeed when the file has
    no trials) and tolerance, around the pre-cooling median (missing readings ignored) unless that block was warmed above
    38 C or the trials carry no cooling labels, in which case around 37 C; runs are split where the readings stop for more
    than 1 s. In both, runs shorter than 30 s are dropped; a span runs from its first to its last temperature reading.
    """
    with h5py.File(processed, "r") as f:
        bt = f["processing/behavior/Temperature/timestamps"][:].astype(np.float64)
        T = f["processing/behavior/Temperature/data"][:].astype(np.float64)
        has_trials = "intervals/trials" in f
        if has_trials:
            tr = f["intervals/trials"]
            st, sp = tr["start_time"][:], tr["stop_time"][:]
            cs = np.array(text(tr["cooling state"][:])) if "cooling state" in tr else np.array([""] * len(st))
        else:
            ts = f["processing/behavior/SubjectSpeed/timestamps"][:].astype(np.float64)
    if first_session:
        a, b = st.min() - PAD_S, sp.max() + PAD_S
        first_cool = st[cs == "Cooling on"].min()
        if np.ptp(T) == 0:
            ok = ((bt >= a) & (bt < first_cool)) | ((bt >= st[cs == "Post-Cooling"].min()) & (bt <= b))
            rule = "labels: before the first 'Cooling on' trial, from the first 'Post-Cooling' trial (no temperature signal)"
        else:
            Ts = median_filter(T, size=max(1, int(round(1 / np.median(np.diff(bt))))))
            base = float(np.median(Ts[(bt >= a) & (bt < first_cool)]))
            ok = (bt >= a) & (bt <= b) & (np.abs(Ts - base) <= TOL_C)
            rule = f"septal temperature (1 s running median) within {TOL_C} C of its pre-cooling median {base:.2f} C"
        d = np.diff(np.r_[0, ok.astype(int), 0])
        i0, i1 = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
        return [(float(bt[i]), float(bt[j])) for i, j in zip(i0, i1) if bt[j] - bt[i] >= MIN_RUN_S], rule
    Ts = median_filter(T, size=max(1, int(round(1 / np.median(np.diff(bt))))))
    if has_trials:
        a, b = st.min() - PAD_S, sp.max() + PAD_S
        where = "maze period (trials)"
    else:
        a, b = float(ts.min()), float(ts.max())
        where = "tracked period (no trials in the file)"
    base, why = NORMAL_C, "no cooling labels"
    if has_trials and (cs == "Cooling on").any():
        pre = float(np.nanmedian(Ts[(bt >= a) & (bt < st[cs == "Cooling on"].min())]))
        base, why = (pre, "pre-cooling median") if pre <= WARM_C else (NORMAL_C, f"pre-cooling block warmed to {pre:.2f} C")
    elif not has_trials:
        why = "no trials"
    ok = (bt >= a) & (bt <= b) & (np.abs(Ts - base) <= TOL_C)
    rule = (f"{where}, septal temperature (1 s running median) within {TOL_C} C of {base:.2f} C ({why}); "
            "runs split where the readings stop")
    d = np.diff(np.r_[0, ok.astype(int), 0])
    i0, i1 = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
    gap = np.flatnonzero(np.diff(bt) > READING_GAP_S)
    out = []
    for i, j in zip(i0, i1):
        cut = gap[(gap >= i) & (gap < j)]
        for p, q in zip(np.r_[i, cut + 1], np.r_[cut, j]):
            if bt[q] - bt[p] >= MIN_RUN_S:
                out.append((float(bt[p]), float(bt[q])))
    return out, rule
