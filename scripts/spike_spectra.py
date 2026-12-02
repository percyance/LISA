"""Average spike waveforms of the sorted units of one session and their amplitude spectra (Fig. 1 a).

One session per dataset (the session of Fig. 1): the units and their average waveforms as described in
:mod:`lisa.spectra` (human: spike-triggered averages of the authors' units; Monkey I: the stored snippets; Monkey N: the
Kilosort 4 clusters of ``scripts/sort_monkey_n.py``; rat and mouse: spike-triggered averages of the released units on
the channel of their largest average). Each average is mean-subtracted, Tukey-tapered (alpha 0.5) and zero-padded to
1000 points; the amplitude spectrum and the -3 dB band of every unit, and the medians over the units of Fig. 1 a.

The averages are taken over the whole recording (the readers' "recording" span, every stored sample); the mouse units
are selected by the release's quality label (``Recording.meta["unit_quality"]``).

Output: ``<results>/st_snr/<dataset>/<session>_units.npz`` and ``.json``; the rat and mouse
unit channels are read by ``scripts/st_snr_tracking.py --sorted``.
Example: ``python -m scripts.spike_spectra rat sub-MS10_ses-Peter-MS10-170307-154746-concat``.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

import lisa
from lisa import config, spectra, tracking
from lisa.io import DATASETS


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset", choices=DATASETS)
    ap.add_argument("session")
    ap.add_argument("--ks-dir", default=None, help="Kilosort 4 output folder (Monkey N; default under the results folder)")
    a = ap.parse_args(argv)
    t0 = time.time()
    log = lambda s: print(s, flush=True)  # noqa: E731
    if a.dataset == "monkey_i":
        from lisa.io import monkey_i
        r = spectra.monkey_i_waveforms(monkey_i.stored_waveforms(a.session, config.data_root("monkey_i")), log=log)
        seconds = None
    else:
        rec = tracking.open_recording(a.dataset, a.session, "recording")
        seconds = rec.duration_s
        if a.dataset == "human":
            r = spectra.human_waveforms(rec, log=log)
        elif a.dataset == "monkey_n":
            r = spectra.monkey_n_waveforms(rec, Path(a.ks_dir) if a.ks_dir else spectra.kilosort_dir(a.session), log=log)
        elif a.dataset == "rat":
            r = spectra.rat_waveforms(rec, log=log)
        elif a.dataset == "mouse":
            q = rec.meta.get("unit_quality")
            if q is None:
                raise SystemExit("the mouse reader must give Recording.meta['unit_quality'] (good / mua / noise per unit)")
            r = spectra.mouse_waveforms(rec, q, log=log)
        else:
            raise SystemExit(f"no unit waveforms for {a.dataset}")
        rec.close()
    kept = np.asarray(r["kept"], bool)
    b = spectra.unit_bands(r["wave"][kept], r["fs"])
    edges = np.full((len(kept), 3), np.nan)
    spec = np.full((len(kept), len(b["freq"])), np.nan, np.float32)
    edges[kept], spec[kept] = b["edges"], b["spectra"]
    arrays = {k: np.asarray(v) for k, v in r.items() if k not in ("rule", "fs", "seconds_read")}
    arrays.update(freq=b["freq"], spectrum=spec, edges_hz=edges)
    meta = {"dataset": a.dataset, "session": a.session, "fs": r["fs"], "n_units": int(len(kept)), "n_units_fig1": int(kept.sum()),
            "units_fig1": r["rule"], "median_edges_hz": b["median"], "pad": spectra.PAD, "taper": {"window": "tukey", "alpha": spectra.TAPER_ALPHA},
            "spectrum": "A(f_k) = 2 |X(f_k)| / L, halved at 0 Hz (microvolts)",
            "band_rule": "nearest bins at or below peak / sqrt(2) on either side of the peak",
            "seconds_read": r.get("seconds_read", seconds), "software": {"lisa": lisa.__version__, "numpy": np.__version__},
            "wall_s": time.time() - t0}
    p, _ = tracking.save_result(a.dataset, a.session, "units", arrays, meta)
    m = b["median"]
    log(f"{a.dataset} {a.session}: {int(kept.sum())} units, median band {m[0]:.1f} - {m[2]:.1f} Hz (peak {m[1]:.1f} Hz) -> {p}")


if __name__ == "__main__":
    sys.exit(main())
