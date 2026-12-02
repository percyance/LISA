"""Board readings of a replayed stretch against software LISA of the same samples (Fig. 5c, e and f).

For each capture of one playback file (make_stimulus.py, played with play.py):
  1. reference: software LISA of the file's electrode signal at the board's high-pass corner (the circuit corner of
     R4 and R5 unless --corner is given), times the board's nominal gain (AD8429 gain x R7 / R6), every 1 ms of the
     file; no gain or offset is fitted;
  2. alignment: the start of the file in the capture and the phase of the reading grid, from the best Pearson
     correlation of the readings with the reference over the whole file at 1 ms resolution (the marker bursts at both
     ends of the file dominate it);
  3. window: the readings whose file time lies in [data start + --from, data start + --from + --seconds), thinned to
     --rate-hz (every second reading of a capture read at 100 Hz): Pearson r, least-squares slope and intercept of the board on
     the software, and the residual board minus software (mean, s.d., root mean square, largest magnitude), in mV at J6;
  4. steady span: r over every reading from 0.6 s after the data start (the integrator charging from zero) to 0.3 s
     before the data end;
  5. idle: mean and s.d. of the readings before the file starts (generator connected, output at 0 V).
Writes one JSON with the window's readings of every capture.

Fig. 5 of the paper: three runs of the 12 s Monkey I stretch, the 5 s from 4 s into the data at 50 Hz:
  python hardware/bench/compare.py --stimulus stimuli/<name> --captures runs/<name>_run1.csv \
      runs/<name>_run2.csv runs/<name>_run3.csv --from 4 --seconds 5 --out bench_results/compare.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

import benchlib as bl

STEADY_LEAD_S = 0.6
STEADY_TAIL_S = 0.3


def compare_capture(path: str, ref: np.ndarray, data_span: tuple, reading_hz: int, rate_hz: float, t_from: float,
                    seconds: float) -> dict:
    """Alignment, window statistics, steady-span r and idle level of one capture against the 1 ms reference (V)."""
    cap = bl.read_capture(path)
    v = cap.volts
    step = 1000 // reading_hz
    score, p, j0 = bl.align(v, ref, step)
    t, j, ok = bl.aligned_times(len(ref), len(v), p, j0, step)
    soft = ref[p::step]
    d0, d1 = data_span
    tw = t - (d0 + t_from)
    kk = np.flatnonzero(ok & (tw >= 0) & (tw < seconds))
    if len(kk) < 3:
        raise SystemExit(f"{path}: fewer than 3 readings in the window")
    thin = int(round(reading_hz / rate_hz))
    kk = kk[(kk - kk[0]) % thin == 0]
    y, s = v[j[kk]] * 1e3, soft[kk] * 1e3
    slope, intercept = np.polyfit(s, y, 1)
    d = y - s
    st = np.flatnonzero(ok & (t >= d0 + STEADY_LEAD_S) & (t <= d1 - STEADY_TAIL_S))
    idle = v[:max(j0, 0)] * 1e3
    return {"capture": os.path.basename(path), "n_readings": int(len(v)),
            "alignment": {"r": score, "phase_ms": int(p), "start_index": int(j0)},
            "window": {"t_s": tw[kk].tolist(), "board_mv": y.tolist(), "software_mv": s.tolist(), "n": int(len(kk)),
                       "r": float(np.corrcoef(s, y)[0, 1]), "slope": float(slope), "intercept_mv": float(intercept),
                       "residual_mean_mv": float(d.mean()), "residual_sd_mv": float(d.std()),
                       "residual_rms_mv": float(np.sqrt(np.mean(d * d))), "residual_max_abs_mv": float(np.abs(d).max())},
            "steady": {"n": int(len(st)), "r": float(np.corrcoef(soft[st], v[j[st]])[0, 1])},
            "idle": {"n": int(len(idle)), "mean_mv": float(idle.mean()) if len(idle) else None,
                     "sd_mv": float(idle.std()) if len(idle) else None}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stimulus", required=True, help="path of the playback file without extension (.npz and .json)")
    ap.add_argument("--captures", nargs="+", required=True, help="capture CSVs of that file (play.py)")
    ap.add_argument("--reading-hz", type=int, default=50, choices=(50, 100), help="reading rate of the firmware")
    ap.add_argument("--rate-hz", type=float, default=50.0, help="rate of the readings kept in the window")
    ap.add_argument("--from", dest="t_from", type=float, default=0.0, help="window start, seconds into the data")
    ap.add_argument("--seconds", type=float, default=5.0, help="window length (s)")
    ap.add_argument("--out", required=True, help="output JSON")
    bl.add_board_arguments(ap)
    a = ap.parse_args()
    board = bl.board_from_args(a)
    z = np.load(a.stimulus + ".npz")
    with open(a.stimulus + ".json") as f:
        info = json.load(f)
    pb = bl.Playback(v=z["v_electrode"], fs=float(z["fs"]), data_start_s=info["data_span_s"][0],
                     data_stop_s=info["data_span_s"][1])
    ref = bl.reference_ms(pb, board)
    out = {"stimulus": info.get("name", os.path.basename(a.stimulus)),
           "source": {k: info.get(k) for k in ("dataset", "session", "channel", "start_index", "start_s", "seconds")},
           "board": board.describe(), "reading_hz": a.reading_hz,
           "window": {"from_s": a.t_from, "seconds": a.seconds, "rate_hz": a.rate_hz},
           "steady_span": {"lead_s": STEADY_LEAD_S, "tail_s": STEADY_TAIL_S}, "captures": {}}
    for path in a.captures:
        res = compare_capture(path, ref, info["data_span_s"], a.reading_hz, a.rate_hz, a.t_from, a.seconds)
        out["captures"][os.path.splitext(os.path.basename(path))[0]] = res
        w = res["window"]
        print(f"{os.path.basename(path)}: aligned r {res['alignment']['r']:.4f} (phase {res['alignment']['phase_ms']} ms)"
              f" | window n {w['n']}: r {w['r']:.4f}, slope {w['slope']:.4f}, residual mean {w['residual_mean_mv']:+.2f}"
              f" mV, s.d. {w['residual_sd_mv']:.2f} mV, rms {w['residual_rms_mv']:.2f} mV | steady r {res['steady']['r']:.4f}"
              f" | idle s.d. {res['idle']['sd_mv'] if res['idle']['sd_mv'] is None else round(res['idle']['sd_mv'], 3)} mV",
              flush=True)
    bl.save_json(a.out, out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
