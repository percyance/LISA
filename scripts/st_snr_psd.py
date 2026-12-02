"""Power spectral density of the re-referenced broadband of one session (the st-SNR background, Fig. 1 b).

Welch's method (1 s Hann windows, 50 % overlap, each window's mean removed, one-sided density) on every channel after
the common average reference, over every gap-free segment of the whole recording (the rats: their usable spans, as
the tracking; the readers' "decoding" span, the mouse's "recording" span) (:func:`lisa.psd.welch_psd`). CPU only.

Output: ``<results>/st_snr/<dataset>/<session>_psd.npz`` (``freq`` Hz, ``psd`` channels x frequencies in uV^2/Hz,
``n_windows``) and ``.json``. Example: ``python -m scripts.st_snr_psd mouse sub-m74_ses-240815``.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

import lisa
from lisa import psd, tracking
from lisa.io import DATASETS


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset", choices=DATASETS)
    ap.add_argument("session")
    ap.add_argument("--no-car", action="store_true", help="no common average reference")
    a = ap.parse_args(argv)
    t0 = time.time()
    span = tracking.PSD_SPAN.get(a.dataset, "decoding")
    rec = tracking.open_recording(a.dataset, a.session, span, units=False)
    r = psd.welch_psd(rec, car=not a.no_car)
    rec.close()
    meta = {"dataset": a.dataset, "session": a.session, "span": span, "fs": rec.fs, "channels": list(rec.channels),
            "n_channels": int(r["psd"].shape[0]), "seconds_read": r["seconds_read"], "n_segments": r["n_segments"],
            "n_windows": r["n_windows"],
            "welch": {"window": "hann", "nperseg_s": psd.NPERSEG_S, "overlap": 0.5, "detrend": "constant",
                      "scaling": "density, uV^2/Hz", "chunk_s": psd.CHUNK_S},
            "reference": "none" if a.no_car else "mean over the channels subtracted from every sample (common average reference)",
            "software": {"lisa": lisa.__version__, "numpy": np.__version__}, "wall_s": time.time() - t0}
    p, _ = tracking.save_result(a.dataset, a.session, "psd",
                                {"freq": r["freq"], "psd": r["psd"], "n_windows": np.array(r["n_windows"])}, meta)
    med = np.median(r["psd"], 0)
    for fq in (100, 1000, 5000):
        if fq < rec.fs / 2:
            print(f"  median PSD at {fq} Hz: {med[np.argmin(np.abs(r['freq'] - fq))]:.4g} uV^2/Hz")
    print(f"wrote {p}: {r['psd'].shape[0]} channels, {r['n_windows']} windows, {r['seconds_read']:.0f} s ({time.time() - t0:.0f} s)",
          flush=True)


if __name__ == "__main__":
    sys.exit(main())
