"""Supplementary Fig. S1: the st-SNR from threshold crossings against the st-SNR from sorted units.

For the session of Fig. 1 of each dataset, the st-SNR by the rule of the paper (:func:`lisa.corners.session_snr`) with
two spike sets of the same tracking run (``scripts/st_snr_tracking.py --sorted``):

* threshold crossings at -4.5 x RMS, electrodes with at least two crossings per second (the corners of the paper);
* sorted units on their electrodes, every electrode with at least 200 spikes of the set (human and Monkey I: the units
  of the release; Monkey N: the Kilosort 4 clusters labeled good; rat and mouse: the units of Fig. 1 a).

Both share the background (the session's PSD). Writes ``<results>/st_snr/supp_sorted.json``: per dataset and set the
band centers, the normalized st-SNR (beyond the read limit too), the 50 % and 30 % corners, the read limit and the
number of electrodes. Reads result files only.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from lisa import config, corners as K, spikes, tracking

KEYS = ("center_hz", "snr", "corner50_hz", "corner30_hz", "read_limit_hz", "n_electrodes")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--datasets", nargs="+", default=list(K.FIG1_DATASETS), choices=list(K.FIG1_DATASETS))
    a = ap.parse_args(argv)
    out = {}
    for ds in a.datasets:
        s = K.fig1_session(ds)
        T, Tm = tracking.load_result(ds, s, "tracking")
        P, _ = tracking.load_result(ds, s, "psd")
        assert "sorted_channels" in T, f"{ds} {s}: the tracking run has no sorted set (run st_snr_tracking.py --sorted)"
        res = {"session": s}
        for kind in ("tcr", "sorted"):
            ch = T[f"{kind}_channels"]
            keep = (spikes.rate_mask(T["events_per_channel"], Tm["seconds"], ch) if kind == "tcr" else np.ones(len(ch), bool))
            r = K.session_snr(T["bands"], K.local_by_electrode(T[f"{kind}_r_same"], T[f"{kind}_r_off"]), keep,
                              P["freq"], P["psd"], K.PASSBAND_HZ[ds])
            res[kind] = {k: r[k] for k in KEYS}
        t, so = res["tcr"], res["sorted"]
        print(f"{ds:9s} TCR {t['corner50_hz']:7.1f} Hz ({t['n_electrodes']} el.)  sorted {so['corner50_hz']:7.1f} Hz "
              f"({so['n_electrodes']} el.)  {np.log2(t['corner50_hz'] / so['corner50_hz']):+.2f} octave  limits "
              f"{t['read_limit_hz']:.0f} / {so['read_limit_hz']:.0f} Hz")
        out[ds] = res
    with open(config.results("st_snr", "supp_sorted.json"), "w") as f:
        json.dump(tracking.jsonable(out), f, indent=1)
    print(f"wrote {config.results('st_snr', 'supp_sorted.json')}")


if __name__ == "__main__":
    sys.exit(main())
