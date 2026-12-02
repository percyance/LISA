"""Whole-session replay, step 2: play every file of every channel on the generator and record the board readings.

For each channel of the pack (replay_pack.py) and each file of its plan, the playback file is built from the packed
channel (benchlib.playback_signal: tapers, 2x upsampling, marker bursts), uploaded to the generator, played once on a
bus trigger and recorded (play.Generator.play_and_capture), giving runs/ch<NN>_seg<SSS>.csv. Finished files are
skipped, so a stopped run resumes where it stopped; progress.json logs every file. The plan is copied to the run
folder.

  python hardware/bench/replay_run.py --pack pack/indy_20160927_06 --out runs/indy_20160927_06 \
      --resource "TCPIP0::<ip>::inst0::INSTR" --port COM8 --channels 0-95
Needs pyserial and pyvisa (see hardware/README.md). 96 channels x 28 files take several days of bench time.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

import benchlib as bl
from lisa import circuit
from play import Generator


def parse_channels(s: str, n_ch: int) -> list:
    """``""`` (all), ``"71"``, ``"0-95"`` or ``"3,5,8"``."""
    if not s:
        return list(range(n_ch))
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(c) for c in s.split(",")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True, help="run folder for the captures")
    ap.add_argument("--resource", required=True, help="VISA resource of the generator")
    ap.add_argument("--port", required=True, help="serial port of the NUCLEO-H753ZI")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--channel", type=int, default=1, help="generator channel")
    ap.add_argument("--channels", default="", help='electrodes to play: "71", "0-95" or "3,5,8" (default all)')
    ap.add_argument("--pre", type=float, default=1.5, help="seconds recorded before each trigger")
    ap.add_argument("--post", type=float, default=1.0, help="seconds recorded after each file")
    a = ap.parse_args()
    with open(os.path.join(a.pack, "meta.json")) as f:
        meta = json.load(f)
    with open(os.path.join(a.pack, "plan.json")) as f:
        plan = json.load(f)
    fs, files = meta["fs"], plan["files"]
    os.makedirs(a.out, exist_ok=True)
    bl.save_json(os.path.join(a.out, "plan.json"), plan)
    chans = parse_channels(a.channels, meta["n_channels"])
    print(f"{meta['session']}: {meta['seconds']:.1f} s, {len(files)} files per channel, {len(chans)} channels",
          flush=True)
    gen = Generator(a.resource, a.channel)
    pad = circuit.attenuation()
    prog_path = os.path.join(a.out, "progress.json")
    prog = {}
    if os.path.exists(prog_path):
        with open(prog_path) as f:
            prog = json.load(f)
    for c in chans:
        x = np.load(os.path.join(a.pack, f"ch{c:02d}.npy"), mmap_mode="r")
        for s, (_, _, a0, b0) in enumerate(files):
            out = os.path.join(a.out, f"ch{c:02d}_seg{s:03d}.csv")
            if os.path.exists(out):
                continue
            t0 = time.time()
            pb = bl.playback_signal(x[a0:b0], fs, plan["upsample"])
            codes, high, low = bl.generator_codes(pb.v, pad)
            up_s = gen.load(codes, pb.fs, high, low)
            gen.play_and_capture(len(codes) / pb.fs, a.port, out, a.baud, a.pre, a.post)
            prog[f"ch{c:02d}_seg{s:03d}"] = {"upload_s": up_s, "total_s": time.time() - t0, "vpp": high - low,
                                             "data_start_s": pb.data_start_s}
            bl.save_json(prog_path, prog)
            print(f"ch{c:02d} file {s + 1}/{len(files)}: {high - low:.3f} Vpp, upload {up_s:.1f} s, "
                  f"total {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
