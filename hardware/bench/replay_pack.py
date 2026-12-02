"""Whole-session replay, step 1: the session's channels and the generator files they are cut into.

Methods, "Analog implementation and bench validation": a whole Monkey I session was replayed through the board, all
electrodes one at a time, each in consecutive generator files. For every sample the mean over all channels is
subtracted (common average reference); every channel is then cleared of DC and drift with a zero-phase 2nd-order 1 Hz
high-pass and stored in microvolts at the recording rate, one float32 file per channel. The session is cut into
stretches that fit the generator's memory with the file layout of benchlib.playback_signal (benchlib.plan_files):
every file but the first starts --lead seconds before its own stretch, so that the integrator has settled when the
stretch begins, and every file but the last runs --tail seconds past it; the stitcher keeps the readings of each
file's own stretch only. With the standard memory (1 M points) a Monkey I session at 24.4 kHz is cut into stretches of
about 16 s (28 files for 441 s).

Writes into --out: ch<NN>.npy, meta.json and plan.json. The session must be one gap-free
segment. Holds the referenced session in memory as float32 (about 5 GB at the peak for 441 s and 96 channels).
  python hardware/bench/replay_pack.py --dataset monkey_i --session indy_20160927_06 --out pack/indy_20160927_06
"""
from __future__ import annotations

import argparse
import os

import numpy as np

import benchlib as bl


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="dataset key of lisa.io (e.g. monkey_i)")
    ap.add_argument("--session", required=True)
    ap.add_argument("--out", required=True, help="pack folder")
    ap.add_argument("--points", type=int, default=bl.STANDARD_MEMORY_POINTS,
                    help="generator memory (points); 16000000 with the 16 MSa option")
    ap.add_argument("--lead", type=float, default=1.0, help="seconds played before each file's own stretch")
    ap.add_argument("--tail", type=float, default=0.1, help="seconds played after each file's own stretch")
    ap.add_argument("--chunk-s", type=float, default=20.0, help="seconds read at a time")
    a = ap.parse_args()

    import lisa.io

    os.makedirs(a.out, exist_ok=True)
    with lisa.io.load(a.dataset, a.session) as rec:
        if len(rec.segments) != 1:
            raise SystemExit(f"{a.session}: {len(rec.segments)} segments; the replay needs one gap-free recording")
        seg, fs = rec.segments[0], float(rec.fs)
        n, n_ch = seg.n, rec.n_channels
        channels = [str(c) for c in rec.channels]
        x_car = np.empty((n, n_ch), np.float32)
        step = int(a.chunk_s * fs)
        for i0 in range(0, n, step):
            i1 = min(n, i0 + step)
            x = seg.read(i0, i1)
            x_car[i0:i1] = x - x.mean(axis=1, keepdims=True)
        t0 = float(seg.t0)
    peak, rms = [], []
    for c in range(n_ch):
        y = bl.remove_drift(x_car[:, c], fs).astype(np.float32)
        np.save(os.path.join(a.out, f"ch{c:02d}.npy"), y)
        peak.append(float(np.abs(y).max()))
        rms.append(float(y.std()))
    files = bl.plan_files(n, fs, a.points, bl.UPSAMPLE, a.lead, a.tail)
    bl.save_json(os.path.join(a.out, "meta.json"), {
        "dataset": a.dataset, "session": a.session, "fs": fs, "t0": t0, "n": int(n), "n_channels": int(n_ch),
        "channels": channels, "seconds": n / fs, "peak_uv": peak, "rms_uv": rms,
        "reference": "mean over all channels (CAR)", "drift_highpass": "zero-phase 2nd-order Butterworth, 1 Hz"})
    bl.save_json(os.path.join(a.out, "plan.json"), {
        "session": a.session, "fs": fs, "points": a.points, "upsample": bl.UPSAMPLE, "lead_s": a.lead,
        "tail_s": a.tail, "files": [list(map(int, f)) for f in files]})
    print(f"{a.session}: {n / fs:.1f} s, {n_ch} channels, fs {fs:.4f} Hz; {len(files)} files per channel; "
          f"peak median {np.median(peak):.0f} uV, max {max(peak):.0f} uV; wrote {a.out}")


if __name__ == "__main__":
    main()
