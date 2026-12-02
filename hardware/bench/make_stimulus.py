"""Playback file of one electrode of a public recording for a Keysight 33500B-series waveform generator.

Methods, "Analog implementation and bench validation": the raw signal after the common average reference is replayed
at twice the recording rate and at 1006 times its recorded amplitude, so that after the board's 1:1006 attenuator it
reaches the amplifier at its original microvolt level. Steps:
  1. read the stretch with 1 s of margin on both sides from the recording (lisa.io.load);
  2. subtract the mean over all channels of the recording at every sample (common average reference) and keep the
     chosen channel;
  3. remove DC and drift with a zero-phase 2nd-order 1 Hz high-pass, then drop the margins;
  4. taper both ends (5 ms), upsample x2 and frame the data with marker bursts (benchlib.playback_signal);
  5. scale to the generator: volts at the electrode x 1006, largest magnitude at code 32767.
Writes into --out:
  <name>.arb    Keysight text arbitrary waveform (sample rate and output levels in the header; Output Load High Z)
  <name>.npz    ``v_electrode`` (volts at the electrode at the playback rate, markers included) and ``fs``
  <name>.json   source, selection, levels, marker times and data span
The recording itself is not distributed with this repository; the files are made locally from the public data.

The 12 s stretch of the paper is electrode 71 (0-based column) of Monkey I session indy_20160622_01 from sample
55551516 of the session:
  python hardware/bench/make_stimulus.py --dataset monkey_i --session indy_20160622_01 --channel 71 \
      --start-index 55551516 --seconds 12 --out stimuli
"""
from __future__ import annotations

import argparse
import os

import numpy as np

import benchlib as bl
from lisa import circuit


def locate(rec, start_s: float | None, start_index: int | None, n: int, margin: int) -> tuple:
    """Segment and sample offset of the stretch, with room for the margins on both sides."""
    fs = rec.fs
    g0 = 0
    for si, seg in enumerate(rec.segments):
        if start_index is not None:
            i0 = start_index - g0
        else:
            i0 = int(round((start_s - seg.t0) * fs))
        if 0 <= i0 < seg.n:
            if i0 - margin < 0 or i0 + n + margin > seg.n:
                raise SystemExit(f"segment {si} has no room for the stretch and its {margin / fs:g} s margins: "
                                 "choose a start at least 1 s from a gap")
            return si, seg, i0
        g0 += seg.n
    raise SystemExit("the start lies outside every segment of the recording")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="dataset key of lisa.io (e.g. monkey_i)")
    ap.add_argument("--session", required=True)
    ap.add_argument("--channel", type=int, required=True, help="0-based index into the recording's channels")
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--start", type=float, help="first sample of the stretch, seconds on the recording clock")
    where.add_argument("--start-index", type=int,
                       help="first sample of the stretch, counted from the session's first sample over all segments")
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--upsample", type=int, default=bl.UPSAMPLE)
    ap.add_argument("--max-points", type=int, default=bl.STANDARD_MEMORY_POINTS,
                    help="generator memory (points); 16000000 with the 16 MSa option")
    ap.add_argument("--name", help="file name stem (default <dataset>_<session>_ch<channel>_<start>s_<seconds>s)")
    ap.add_argument("--out", required=True, help="output folder")
    a = ap.parse_args()

    import lisa.io

    pad = circuit.attenuation()
    with lisa.io.load(a.dataset, a.session) as rec:
        fs = float(rec.fs)
        n, margin = int(a.seconds * fs), int(fs)
        si, seg, i0 = locate(rec, a.start, a.start_index, n, margin)
        x = seg.read(i0 - margin, i0 + n + margin)
        x = x - x.mean(axis=1, keepdims=True)
        x = bl.remove_drift(x[:, a.channel], fs)[margin:margin + n]
        t_first = float(seg.times(np.array([i0 / fs]))[0])
        g_first = int(sum(s.n for s in rec.segments[:si]) + i0)
        channel_name = str(rec.channels[a.channel])
        n_avg = rec.n_channels
    pb = bl.playback_signal(x, fs, a.upsample)
    if len(pb.v) > a.max_points:
        raise SystemExit(f"{len(pb.v)} points > --max-points {a.max_points}: shorten --seconds")
    codes, high, low = bl.generator_codes(pb.v, pad)
    name = a.name or f"{a.dataset}_{a.session}_ch{a.channel}_{t_first:.0f}s_{a.seconds:g}s"
    os.makedirs(a.out, exist_ok=True)
    stem = os.path.join(a.out, name)
    bl.write_arb(stem + ".arb", codes, pb.fs, high, low)
    np.savez(stem + ".npz", v_electrode=pb.v, fs=pb.fs)
    v_data = x * 1e-6
    info = {"name": name, "dataset": a.dataset, "session": a.session, "channel": a.channel,
            "channel_name": channel_name, "segment": si, "start_index": g_first, "start_s": t_first,
            "seconds": a.seconds, "fs_recording_hz": fs, "reference": "mean over all channels (CAR)",
            "n_channels_averaged": n_avg, "drift_highpass": "zero-phase 2nd-order Butterworth, 1 Hz",
            "upsample": a.upsample, "fs_playback_hz": pb.fs, "points": int(len(codes)),
            "duration_s": len(codes) / pb.fs, "attenuation": pad, "generator_high_v": high, "generator_low_v": low,
            "generator_vpp": high - low, "output_load": "High Z (open-circuit levels)",
            "marker_hz": bl.MARKER_HZ, "marker_uv_peak": bl.MARKER_UV, "marker_starts_s": pb.marker_starts_s,
            "data_span_s": [pb.data_start_s, pb.data_stop_s],
            "electrode_rms_uv": float(v_data.std() * 1e6), "electrode_peak_uv": float(np.abs(v_data).max() * 1e6)}
    bl.save_json(stem + ".json", info)
    print(f"wrote {stem}.arb/.npz/.json: {len(codes)} points at {pb.fs:.3f} Sa/s ({len(codes) / pb.fs:.2f} s), "
          f"generator {low:+.4f} to {high:+.4f} V (High Z), electrode rms {info['electrode_rms_uv']:.1f} uV, "
          f"peak {info['electrode_peak_uv']:.1f} uV")


if __name__ == "__main__":
    main()
