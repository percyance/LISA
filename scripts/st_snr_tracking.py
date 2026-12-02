"""Spike tracking of one session: correlation of narrow-band amplitude with threshold-crossing counts.

Computes, for every electrode and each of the 35 bands (or the 101 bands of Supplementary Fig. S2 with ``--grid fine``),
the correlation of the band amplitude with the electrode's own spike counts, the median correlation with the other
electrodes' counts and the median over 20 circularly shifted controls (Methods, "Spike-tracking signal-to-noise ratio";
:mod:`lisa.spikes`, :mod:`lisa.tracking`). ``--sorted`` adds the sorted units as a second spike set (Supplementary
Fig. S1): human and Monkey I the units of the release, Monkey N the Kilosort 4 clusters labeled good
(``scripts/sort_monkey_n.py``), rat and mouse the units of Fig. 1 a (``scripts/spike_spectra.py`` must run first).

The analyzed span is the readers' "tracking" span: from the start of the task to the end of the recording (the human
session from the first stimulus onset, Monkey I from the task start and after the last gap of its sample clock, Monkey N
from the first trial, Monkeys L and Ni from the first rewarded trial), the rats' usable spans (maze running without septal
cooling) and the mouse's whole recording. Gap-free stretches shorter than 5 s are left out.

Output: ``<results>/st_snr/<dataset>/<session>_tracking[_fine].npz`` and ``.json``.
Example: ``python -m scripts.st_snr_tracking monkey_i indy_20160622_01 --sorted``. Needs a GPU unless ``--backend cpu``.
"""
from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

import numpy as np

import lisa
from lisa import spikes, tracking
from lisa.corners import PASSBAND_HZ
from lisa.io import DATASETS

# Monkey I: the signal is scaled to volts, the unit of its file, before the float32 arithmetic (as for the paper's
# corners; the correlations do not depend on the scale, only the float32 rounding does).
IN_VOLTS = ("monkey_i",)


def sorted_set(rec, dataset: str, session: str) -> tuple:
    """Per channel, the spike times (recording clock) of the sorted set of Supplementary Fig. S1, and a note."""
    C = rec.n_channels
    if dataset in ("human", "monkey_i", "monkey_n"):
        U = rec.units
        if U is None:
            raise SystemExit(f"{dataset} {session}: the recording has no sorted units"
                             + (" (pass --ks-dir, the Kilosort 4 output)" if dataset == "monkey_n" else ""))
        t = np.concatenate([np.asarray(x, float) for x in U.times])
        c = np.concatenate([np.full(len(x), ch) for x, ch in zip(U.times, U.channel)])
        ok = np.isfinite(t)
        what = {"human": "the authors' sorted units", "monkey_i": "the sorted units of the release",
                "monkey_n": "the Kilosort 4 clusters labeled good, each on the channel of its template's largest peak-to-peak"}
        return spikes.per_channel(t[ok], c[ok], C), f"{len(U.times)} units: {what[dataset]}"
    if dataset in ("rat", "mouse"):
        units, _ = tracking.load_result(dataset, session, "units")
        lab = [str(s) for s in rec.units.label]
        kept = units["kept"].astype(bool)
        t, c = [], []
        for u, ch in zip(units["unit"][kept], units["channel"][kept]):
            x = np.unique(np.asarray(rec.units.times[lab.index(str(u))], float))
            t.append(x)
            c.append(np.full(len(x), int(ch)))
        return (spikes.per_channel(np.concatenate(t), np.concatenate(c), C),
                f"{int(kept.sum())} units of Fig. 1 a, distinct spike times, each on the channel of its largest spike-triggered average")
    raise SystemExit(f"no sorted set for {dataset}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset", choices=DATASETS)
    ap.add_argument("session")
    ap.add_argument("--grid", choices=sorted(tracking.GRIDS), default="standard", help="band grid (default: the 35 bands)")
    ap.add_argument("--sorted", action="store_true", help="also score the sorted units (Supplementary Fig. S1)")
    ap.add_argument("--ks-dir", default=None, help="Monkey N: Kilosort 4 output folder (default under the results folder)")
    ap.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    ap.add_argument("--block", type=int, default=16, help="channels filtered together (capped by GPU memory)")
    ap.add_argument("--threads", type=int, default=4, help="threads of the CPU decimation")
    ap.add_argument("--max-seconds", type=float, default=0.0, help="keep only the first seconds of the span (tests)")
    a = ap.parse_args(argv)
    t_wall = time.time()
    log = lambda s: print(s, flush=True)  # noqa: E731

    kw = {}
    if a.dataset == "monkey_n" and a.sorted:
        from lisa.spectra import kilosort_dir
        kw["sort_dir"] = Path(a.ks_dir) if a.ks_dir else kilosort_dir(a.session)
    rec = tracking.open_recording(a.dataset, a.session, "tracking", **kw)
    fs = rec.fs
    pieces = tracking.span_pieces(rec)
    if a.max_seconds > 0:
        left, cut = int(a.max_seconds * fs), []
        for k, i0, n in pieces:
            if left > 0:
                cut.append((k, i0, min(n, left)))
                left -= cut[-1][2]
        pieces = cut
    pieces, dropped = tracking.keep_pieces(pieces, fs)
    assert pieces, "no gap-free stretch of at least 5 s in the span"
    t0s = [float(rec.segments[k].t0 + i0 / fs) for k, i0, _ in pieces]
    nbs = [tracking.n_bins(n, fs) for _, _, n in pieces]
    step = tracking.STEP_MS * 1e-3
    bands = tracking.GRIDS[a.grid]()
    log(f"{a.dataset} {a.session}: fs {fs:.6f} Hz, {rec.n_channels} channels, {sum(nbs) * step:.2f} s in {len(pieces)} "
        f"stretch(es) from t = {t0s[0]:.4f} s, {len(bands)} bands, backend {a.backend}")

    volts = a.dataset in IN_VOLTS
    xs = tracking.load_span(rec, pieces, volts=volts)
    to_uv = 1e6 if volts else 1.0
    log(f"  loaded {sum(x.nbytes for x in xs) / 1e9:.2f} GB ({time.time() - t_wall:.0f} s)")
    block = tracking.gpu_block(max(len(x) for x in xs), a.block) if a.backend == "gpu" else a.block
    events, rms = spikes.threshold_crossings(xs, fs, backend=a.backend, block=block)
    n_events = np.array([sum(len(e) for e in per) for per in events], np.int64)
    sets = {"tcr": [[(e / fs)[(e / fs) < nb * step] for e, nb in zip(per, nbs)] for per in events]}
    log(f"  threshold crossings: {np.median(n_events):.0f} per channel (median), RMS {np.median(rms) * to_uv:.2f} uV "
        f"({time.time() - t_wall:.0f} s)")
    gate, sorted_note = None, None
    if a.sorted:
        per, sorted_note = sorted_set(rec, a.dataset, a.session)
        sets["sorted"] = [tracking.in_stretches(t, t0s, nbs) for t in per]
        gate = tracking.alignment_gate(xs, fs, sets["sorted"])
        log(f"  sorted set: {sorted_note}; alignment check {gate}")
        if not gate["pass"]:
            log("  the sorted set fails the alignment check: not scored")
            del sets["sorted"]

    res = tracking.track(xs, fs, sets, bands=bands, backend=a.backend, block=a.block, threads=a.threads, log=log)
    arrays = {"bands": res["bands"], "center": np.sqrt(res["bands"][:, 0] * res["bands"][:, 1]), "rate_hz": res["rate_hz"],
              "null_shifts": res["null_shifts"], "events_per_channel": n_events, "tcr_rms_uv": rms * to_uv}
    for s, r in res["sets"].items():
        for q in ("channels", "n_events", "r_same", "r_off", "r_null"):
            arrays[f"{s}_{q}"] = r[q]
    meta = {
        "dataset": a.dataset, "session": a.session, "grid": a.grid, "fs": fs, "channels": list(rec.channels),
        "span": {"rule": "the reader's tracking span", "stretches": [[t0, nb * step] for t0, nb in zip(t0s, nbs)],
                 "stretches_dropped": [[float(rec.segments[k].t0 + i0 / fs), n / fs] for k, i0, n in dropped],
                 "max_seconds": a.max_seconds or None},
        "seconds": res["seconds"], "n_bins": res["n_bins"], "passband_hz": PASSBAND_HZ.get(a.dataset),
        "bands_skipped": res["skipped"],
        "settings": {"step_ms": tracking.STEP_MS, "window_ms": tracking.WIN_MS, "split_hz": tracking.SPLIT_HZ,
                     "band_filter": f"Butterworth order {tracking.BAND_ORDER} band-pass, forward and backward",
                     "feature": "mean |x_b| over each 200 ms window", "null_shifts": tracking.N_NULL,
                     "min_shift_s": tracking.MIN_SHIFT_S, "min_events": tracking.MIN_SPIKES, "min_stretch_s": tracking.MIN_SEG_S,
                     "reference": "common average reference at read time, then each stretch's channel means removed",
                     "arithmetic_unit": "volts" if volts else "microvolts"},
        "threshold_crossings": {"rule": f"median across channels removed, Butterworth order {spikes.TCR_ORDER} "
                                        f"{spikes.TCR_BAND_HZ[0]:g}-{spikes.TCR_BAND_HZ[1]:g} Hz forward and backward, event where "
                                        f"the signal rises back above -{spikes.TCR_K:g} x RMS (RMS over the span)",
                                "events_per_channel_median": float(np.median(n_events)),
                                "rms_uv_median": float(np.median(rms) * to_uv)},
        "sets": {s: {"n_channels": int(len(r["channels"]))} for s, r in res["sets"].items()},
        "sorted": {"note": sorted_note, "alignment_check": gate} if a.sorted else None,
        "backend": a.backend, "software": {"lisa": lisa.__version__, "numpy": np.__version__, "python": platform.python_version()},
        "wall_s": time.time() - t_wall,
    }
    if a.backend == "gpu":
        import torch
        meta["software"].update(torch=torch.__version__, gpu=torch.cuda.get_device_name(0))
    p, _ = tracking.save_result(a.dataset, a.session, tracking.tracking_kind(a.grid), arrays, meta)
    rec.close()
    log(f"wrote {p} ({time.time() - t_wall:.0f} s)")


if __name__ == "__main__":
    sys.exit(main())
