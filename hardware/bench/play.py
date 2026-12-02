"""Play an arbitrary-waveform file on a Keysight 33500B-series generator from the PC, alone or while recording.

The .arb file of make_stimulus.py is read on the PC and uploaded over VISA (USB or LAN) as a volatile waveform. The
channel is set from the file: sample rate, filter Normal, Output Load High Z (open-circuit levels), and the output
range from the file's low to high level (the generator maps the file's lowest and highest points to these levels).
Two modes:
  --continuous           the file plays over and over (for an oscilloscope); Ctrl-C switches the output off.
  --port and --out       one triggered play while the board readings are recorded (benchlib.capture_serial): the
                         capture starts, --pre seconds later the generator is triggered over the bus, the capture
                         runs --post seconds past the end of the file, then the output is switched off. The capture
                         CSV starts with the PC time of the trigger (``# trigger_host_t=``).
Needs pyvisa and a VISA library: the Keysight IO Libraries Suite (USB or LAN), or pyvisa-py (LAN without drivers).

  python hardware/bench/play.py --list
  python hardware/bench/play.py --resource "TCPIP0::<ip>::inst0::INSTR" --arb stimuli/<name>.arb --continuous
  python hardware/bench/play.py --resource "TCPIP0::<ip>::inst0::INSTR" --arb stimuli/<name>.arb \
      --port COM5 --out runs/<name>_run1.csv
"""
from __future__ import annotations

import argparse
import os
import threading
import time

import benchlib as bl

GENERATOR_MAX_VPP = 20.0      # into High Z


class Generator:
    """One channel of a 33500B-series generator over VISA."""

    def __init__(self, resource: str, channel: int = 1, timeout_ms: int = 600000):
        import pyvisa

        self.inst = pyvisa.ResourceManager().open_resource(resource)
        self.inst.timeout = timeout_ms
        self.c = channel
        print(self.inst.query("*IDN?").strip(), "| options:", self.inst.query("*OPT?").strip(), flush=True)

    def _cmd(self, cmd: str) -> None:
        self.inst.write(cmd)
        self.check(cmd)

    def check(self, what: str) -> None:
        err = self.inst.query("SYST:ERR?").strip()
        if not (err.startswith("+0") or err.startswith("0")):
            raise SystemExit(f"generator error after {what}: {err}")

    def load(self, codes, fs: float, high: float, low: float) -> float:
        """Upload the points and set up the channel; returns the upload time (s)."""
        if high - low > GENERATOR_MAX_VPP:
            raise SystemExit(f"{high - low:.3f} Vpp exceeds the generator's {GENERATOR_MAX_VPP:g} Vpp into High Z")
        i, c = self.inst, self.c
        i.write("*CLS")
        i.write(f"OUTP{c} OFF")
        i.write(f"SOUR{c}:DATA:VOL:CLE")
        i.write("FORM:BORD SWAP")                                     # little-endian binary block
        t0 = time.time()
        i.write_binary_values(f"SOUR{c}:DATA:ARB:DAC lisa,", codes, datatype="h", is_big_endian=False)
        i.query("*OPC?")
        self.check("the upload")
        up_s = time.time() - t0
        for cmd in (f"SOUR{c}:FUNC:ARB lisa", f"SOUR{c}:FUNC ARB", f"SOUR{c}:FUNC:ARB:SRAT {fs:.6f}",
                    f"SOUR{c}:FUNC:ARB:FILT NORM", f"OUTP{c}:LOAD INF", f"SOUR{c}:VOLT {high - low:.6f}",
                    f"SOUR{c}:VOLT:OFFS {(high + low) / 2:.6f}", "OUTP:SYNC ON"):
            self._cmd(cmd)
        return up_s

    def play_continuous(self) -> None:
        c = self.c
        self._cmd(f"SOUR{c}:BURS:STAT OFF")
        self._cmd(f"OUTP{c} ON")
        print("playing continuously; Ctrl-C to stop", flush=True)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        self.inst.write(f"OUTP{c} OFF")

    def play_and_capture(self, duration_s: float, port: str, out: str, baud: int = 115200, pre: float = 1.5,
                         post: float = 1.0) -> None:
        """One triggered play of the loaded file while the serial readings are written to ``out``."""
        c = self.c
        for cmd in (f"SOUR{c}:BURS:MODE TRIG", f"SOUR{c}:BURS:NCYC 1", f"TRIG{c}:SOUR BUS", f"SOUR{c}:BURS:STAT ON",
                    f"OUTP{c} ON"):
            self._cmd(cmd)
        stop, trig = threading.Event(), {}
        th = threading.Thread(target=bl.capture_serial, args=(port, out, baud),
                              kwargs={"stop": stop, "trigger": trig})
        th.start()
        try:
            time.sleep(pre)
            trig["t"] = time.time()
            self.inst.write("*TRG")
            time.sleep(duration_s + post)
        finally:
            self.inst.write(f"OUTP{c} OFF")
            stop.set()
            th.join()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="list the instruments VISA sees and exit")
    ap.add_argument("--resource", help="VISA resource of the generator")
    ap.add_argument("--channel", type=int, default=1)
    ap.add_argument("--arb", help="arbitrary-waveform file of make_stimulus.py")
    ap.add_argument("--continuous", action="store_true")
    ap.add_argument("--port", help="serial port of the NUCLEO-H753ZI")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--out", help="capture CSV of a triggered play")
    ap.add_argument("--pre", type=float, default=1.5, help="seconds recorded before the trigger")
    ap.add_argument("--post", type=float, default=1.0, help="seconds recorded after the end of the file")
    a = ap.parse_args()
    if a.list:
        import pyvisa

        print("\n".join(pyvisa.ResourceManager().list_resources()) or "no instrument found")
        return
    if not (a.resource and a.arb):
        ap.error("--resource and --arb are needed (or --list)")
    if not a.continuous and not (a.port and a.out):
        ap.error("--continuous, or --port and --out for a recorded play")
    fs, high, low, codes = bl.read_arb(a.arb)
    gen = Generator(a.resource, a.channel)
    up_s = gen.load(codes, fs, high, low)
    dur = len(codes) / fs
    print(f"{os.path.basename(a.arb)}: {len(codes)} points uploaded in {up_s:.1f} s; {fs:.3f} Sa/s, {dur:.2f} s, "
          f"{low:+.4f} to {high:+.4f} V (High Z)", flush=True)
    if a.continuous:
        gen.play_continuous()
        return
    gen.play_and_capture(dur, a.port, a.out, a.baud, a.pre, a.post)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
