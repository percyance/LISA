"""Supplementary Fig. S2 a, b: the st-SNR corner of Monkey I over seven months.

For each of the 30 Monkey I sessions (in date order): the st-SNR by the rule of the paper on the 101-band grid
(``python -m scripts.st_snr_tracking monkey_i <session> --grid fine`` and ``python -m scripts.st_snr_psd``), normalized to its maximum
up to the read limit, its 50 % corner, and a 95 % interval of the corner from ``--nboot`` (1000) bootstrap resamples of
the session's electrodes (those with at least two threshold crossings per second), drawn with one random generator
(seed ``--seed``, 0) carried across the sessions in date order. Writes ``<results>/st_snr/supp_chronic.json``.
Reads result files only.
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys

import numpy as np

from lisa import config, corners as K, spikes, tracking


def day_of(session: str) -> datetime.date:
    """Recording date of a Monkey I session ``indy_YYYYMMDD_NN``."""
    d = session.split("_")[1]
    return datetime.date(int(d[:4]), int(d[4:6]), int(d[6:8]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sessions", nargs="+", default=None,
                    help="Monkey I sessions (default: supp_fig_s2_sessions of config/datasets.yaml)")
    ap.add_argument("--nboot", type=int, default=K.NBOOT_ELECTRODES)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    ses = sorted(a.sessions or config.datasets()["monkey_i"]["supp_fig_s2_sessions"], key=lambda s: (day_of(s), s))
    rng = np.random.default_rng(a.seed)
    day0 = day_of(ses[0])
    pb_of = K.PASSBAND_HZ["monkey_i"]
    rec = []
    for s in ses:
        T, Tm = tracking.load_result("monkey_i", s, tracking.tracking_kind("fine"))
        P, _ = tracking.load_result("monkey_i", s, "psd")
        M = K.local_by_electrode(T["tcr_r_same"], T["tcr_r_off"])
        keep = spikes.rate_mask(T["events_per_channel"], Tm["seconds"], T["tcr_channels"])
        el = np.flatnonzero(keep)
        r = K.session_snr(T["bands"], M, keep, P["freq"], P["psd"], pb_of)
        boot = K.bootstrap_corner(T["bands"], M, el, r["background"], pb_of, a.nboot, rng)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rec.append({"session": s, "day": (day_of(s) - day0).days, "n_electrodes": int(len(el)), "center_hz": r["center_hz"],
                    "snr": r["snr"], "read_limit_hz": r["read_limit_hz"], "corner50_hz": r["corner50_hz"],
                    "ci_hz": [float(lo), float(hi)], "n_boot": int(len(boot))})
        print(f"{s} day {rec[-1]['day']:3d} el {len(el):3d} corner {r['corner50_hz']:6.1f} Hz [{lo:6.1f}, {hi:6.1f}] limit "
              f"{r['read_limit_hz']:5.0f} Hz", flush=True)
    k = np.array([r["corner50_hz"] for r in rec])
    o = np.log2(k / k[0])
    w = np.array([np.log2(r["ci_hz"][1] / r["ci_hz"][0]) for r in rec])
    inside = sum(r["ci_hz"][0] <= k[0] <= r["ci_hz"][1] for r in rec)
    print(f"corners {k.min():.0f}-{k.max():.0f} Hz; relative to the first session median {np.median(o):+.2f} octave; "
          f"interval width median {np.median(w):.2f} octave ({w.min():.2f}-{w.max():.2f}); first-session corner inside {inside}/{len(rec)}")
    out = {"dataset": "monkey_i", "grid": "fine (101 bands)", "nboot": a.nboot, "seed": a.seed,
           "corner_used_hz": config.corners().get("monkey_i", {}).get(ses[0]), "sessions": rec}
    with open(config.results("st_snr", "supp_chronic.json"), "w") as f:
        json.dump(tracking.jsonable(out), f, indent=1)
    print(f"wrote {config.results('st_snr', 'supp_chronic.json')}")


if __name__ == "__main__":
    sys.exit(main())
