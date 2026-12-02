"""Record the board readings that the NUCLEO-H753ZI firmware sends over its ST-LINK virtual serial port.

The firmware (hardware/firmware) sends one line ``index,code,sync`` per reading: a running reading counter, the 16-bit
code of J6 (volts = code x 3.3 / 65535) and 1 when its optional SYNC_IN pin rose during that reading period. This script
writes them as CSV rows ``host_t,idx,code,sync`` (host_t: PC time in seconds) and reports index gaps. Use it for idle
captures (board on, generator connected at 0 V) and for any recording without the generator under PC control; to play
a file and record in one step use play.py.

  python hardware/bench/capture.py --port COM5 --seconds 60 --out runs/idle_1.csv          (Windows)
  python hardware/bench/capture.py --port /dev/ttyACM0 --seconds 60 --out runs/idle_1.csv  (Linux)
Needs pyserial.
"""
from __future__ import annotations

import argparse

import benchlib as bl


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True, help="serial port of the NUCLEO's ST-LINK (e.g. COM5, /dev/ttyACM0)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--seconds", type=float, required=True)
    ap.add_argument("--out", required=True, help="output CSV")
    a = ap.parse_args()
    n = bl.capture_serial(a.port, a.out, a.baud, seconds=a.seconds, progress_every=250)
    print(f"wrote {a.out}: {n} readings")


if __name__ == "__main__":
    main()
