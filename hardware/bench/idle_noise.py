"""Noise of the board readings at rest (Results, Fig. 5: the noise of the board's readings with the generator
connected and its output at 0 V).

For each capture (capture.py) the readings after the first are summarized in mV at J6: number, index gaps, mean, s.d.,
the white part (root mean square of successive differences divided by sqrt 2) and the lag-1 autocorrelation.
  python hardware/bench/idle_noise.py --captures runs/idle_1.csv --out bench_results/idle.json
"""
from __future__ import annotations

import argparse
import os

import numpy as np

import benchlib as bl


def summarize(path: str, reading_hz: float) -> dict:
    cap = bl.read_capture(path, check_gaps=False)
    v = cap.volts * 1e3
    d = np.diff(v)
    return {"n": int(len(v)), "seconds": len(v) / reading_hz, "index_gaps": int(np.sum(np.diff(cap.index) != 1)),
            "mean_mv": float(v.mean()), "sd_mv": float(v.std()), "white_mv": float(d.std() / np.sqrt(2)),
            "lag1_r": float(np.corrcoef(v[:-1], v[1:])[0, 1])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--captures", nargs="+", required=True)
    ap.add_argument("--reading-hz", type=float, default=50.0)
    ap.add_argument("--out", required=True, help="output JSON")
    a = ap.parse_args()
    res = {}
    for p in a.captures:
        res[os.path.splitext(os.path.basename(p))[0]] = s = summarize(p, a.reading_hz)
        print(f"{os.path.basename(p)}: n {s['n']}, gaps {s['index_gaps']}, mean {s['mean_mv']:.3f} mV, "
              f"s.d. {s['sd_mv']:.3f} mV, white {s['white_mv']:.3f} mV, lag-1 r {s['lag1_r']:+.3f}", flush=True)
    bl.save_json(a.out, {"reading_hz": a.reading_hz, "captures": res})
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
