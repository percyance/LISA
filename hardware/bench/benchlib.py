"""Shared helpers of the bench PC scripts (Methods, "Analog implementation and bench validation").

One electrode of a public recording, common-average referenced in software, is replayed by a Keysight 33500B-series
waveform generator at 1006 times its recorded amplitude into the board's 1:1006 attenuator, so that the board receives
it at its original microvolt level. The board's integrator output (jack J6) is read by the converter of a
NUCLEO-H753ZI, which sends one line per reading over a serial port.

This module builds the playback signal (raised-cosine tapers, 2x upsampling, three 2 kHz marker bursts before and
after the data), writes and reads Keysight text arbitrary-waveform files, reads the serial captures, computes the
software reference (LISA of the same samples at the board's high-pass corner, times the board's nominal gain, with no
fitted gain or offset), aligns a capture to that reference, and applies the 12-bit converter of LISA (fixed full scale,
running Tukey fences). Generator and converter quantities are in volts, electrode quantities in microvolts unless a
name says otherwise.
"""
from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt, sosfiltfilt

from lisa import circuit

# Playback file layout.
UPSAMPLE = 2                  # playback rate = 2 x recording rate (the generator's reconstruction filter far above)
DRIFT_HIGHPASS_HZ = 1.0       # zero-phase 2nd-order high-pass applied before playback (DC and drift only)
TAPER_S = 0.005               # raised-cosine taper at both ends of the data
MARKER_HZ = 2000.0
MARKER_UV = 300.0             # marker burst amplitude (peak) at the electrode
MARKER_BURST_S = 0.010
MARKER_GAP_S = 0.090          # silence between two bursts of a set
MARKER_PERIOD_S = 0.100       # bursts of a set start 100 ms apart
N_MARKERS = 3
QUIET_OUTER_S = 1.0           # zeros at the start and at the end of the file
QUIET_INNER_S = 0.5           # zeros between a marker set and the data
ARB_MAX_CODE = 32767
STANDARD_MEMORY_POINTS = 1_000_000   # arbitrary-waveform memory of a 33500B without the 16 MSa option

# Converter of the NUCLEO-H753ZI.
ADC_FULL_CODE = 65535
VDDA = circuit.ADC_RANGE_V

# Default board: the high-pass pair in the KiCad files (497 Hz; give the fitted pair with --r4 and --r5) and the gain stage of
# Supplementary Table 3 (R7 = 200.9 kOhm, x(-200)).
BOARD_R4 = 45.3e3
BOARD_R5 = 22.6e3
RC_TAU_S = circuit.rc_time_constant()


@dataclass
class Board:
    """Component values that set the software reference: high-pass pair, capacitors, gain resistors, RC."""

    r4: float = BOARD_R4
    r5: float = BOARD_R5
    c: float = circuit.HIGHPASS_C
    r3: float = circuit.AD8429_RG
    r6: float = circuit.GAIN_R_IN
    r7: float = circuit.GAIN_R_FEEDBACK
    tau_s: float = RC_TAU_S
    corner_override_hz: float | None = None

    @property
    def corner_hz(self) -> float:
        """High-pass corner of the software reference: the circuit corner of R4, R5 and C, unless overridden."""
        if self.corner_override_hz is not None:
            return float(self.corner_override_hz)
        return circuit.sallen_key_highpass(self.r4, self.r5, self.c)[0]

    @property
    def q(self) -> float:
        return circuit.sallen_key_highpass(self.r4, self.r5, self.c)[1]

    @property
    def gain(self) -> float:
        """Nominal gain from the electrode to J6 (amplifier x inverting stage; rectifier, RC and buffer have unity gain)."""
        return circuit.chain_gain(self.r3, self.r6, self.r7)

    def describe(self) -> dict:
        return {"r4_ohm": self.r4, "r5_ohm": self.r5, "c_farad": self.c, "r3_ohm": self.r3, "r6_ohm": self.r6,
                "r7_ohm": self.r7, "tau_s": self.tau_s, "corner_hz": self.corner_hz, "q": self.q, "gain": self.gain,
                "corner_overridden": self.corner_override_hz is not None}


def add_board_arguments(ap) -> None:
    """Command-line options of :class:`Board` (defaults: BOARD_R4, BOARD_R5 and the values of lisa.circuit)."""
    g = ap.add_argument_group("board")
    g.add_argument("--r4", type=float, default=BOARD_R4, help="high-pass R4, + input to ground (ohm)")
    g.add_argument("--r5", type=float, default=BOARD_R5, help="high-pass R5, capacitor junction to output (ohm)")
    g.add_argument("--c-highpass", type=float, default=circuit.HIGHPASS_C, help="C6 = C7 (farad)")
    g.add_argument("--r3", type=float, default=circuit.AD8429_RG, help="AD8429 gain resistor (ohm)")
    g.add_argument("--r6", type=float, default=circuit.GAIN_R_IN, help="inverting stage input resistor (ohm)")
    g.add_argument("--r7", type=float, default=circuit.GAIN_R_FEEDBACK, help="inverting stage feedback resistor (ohm)")
    g.add_argument("--tau", type=float, default=RC_TAU_S, help="RC integrator time constant (s)")
    g.add_argument("--corner", type=float, default=None,
                   help="high-pass corner of the software reference (Hz); default: the circuit corner of R4, R5")


def board_from_args(a) -> Board:
    return Board(r4=a.r4, r5=a.r5, c=a.c_highpass, r3=a.r3, r6=a.r6, r7=a.r7, tau_s=a.tau, corner_override_hz=a.corner)


# ---------------------------------------------------------------------------------------------------------------------
# Playback signal and arbitrary-waveform files
# ---------------------------------------------------------------------------------------------------------------------

def remove_drift(x_uv: np.ndarray, fs: float) -> np.ndarray:
    """Zero-phase 2nd-order Butterworth high-pass at 1 Hz (removes DC and slow drift; the microvolt level is kept)."""
    sos = butter(2, DRIFT_HIGHPASS_HZ, btype="highpass", fs=fs, output="sos")
    return sosfiltfilt(sos, np.asarray(x_uv, np.float64))


def marker_set(fp: float) -> np.ndarray:
    """Three 10 ms bursts of a 2 kHz sine, MARKER_UV peak at the electrode, starting 100 ms apart (volts)."""
    t = np.arange(int(MARKER_BURST_S * fp)) / fp
    burst = MARKER_UV * 1e-6 * np.sin(2 * np.pi * MARKER_HZ * t)
    gap = np.zeros(int(MARKER_GAP_S * fp))
    parts = [burst]
    for _ in range(N_MARKERS - 1):
        parts += [gap, burst]
    return np.concatenate(parts)


@dataclass
class Playback:
    """Electrode voltage of one playback file at the playback rate, with the positions of its parts."""

    v: np.ndarray                     # volts at the electrode, markers included
    fs: float                         # playback rate (Hz)
    data_start_s: float               # first data sample, seconds from the file start
    data_stop_s: float                # end of the data, seconds from the file start
    marker_starts_s: list = field(default_factory=list)


def playback_signal(x_uv: np.ndarray, fs: float, up: int = UPSAMPLE) -> Playback:
    """Playback file of one stretch of electrode signal ``x_uv`` (uV at rate ``fs``).

    The stretch gets 5 ms raised-cosine tapers at both ends and is upsampled ``up`` times (polyphase); the file is
    1 s of zeros, a marker set, 0.5 s of zeros, the data, 0.5 s of zeros, a marker set and 1 s of zeros.
    """
    fp = fs * up
    k = int(TAPER_S * fs)
    x = np.asarray(x_uv, np.float64).copy()
    if k > 0:
        taper = 0.5 - 0.5 * np.cos(np.pi * np.arange(k) / k)
        x[:k] *= taper
        x[-k:] *= taper[::-1]
    v = resample_poly(x, up, 1) * 1e-6
    mark = marker_set(fp)

    def zeros(s):
        return np.zeros(int(round(s * fp)))

    parts = [zeros(QUIET_OUTER_S), mark, zeros(QUIET_INNER_S), v, zeros(QUIET_INNER_S), mark, zeros(QUIET_OUTER_S)]
    edges = np.cumsum([0] + [len(p) for p in parts])
    period = int(MARKER_BURST_S * fp) + int(MARKER_GAP_S * fp)
    starts = [(edges[i] + j * period) / fp for i in (1, 5) for j in range(N_MARKERS)]
    return Playback(v=np.concatenate(parts), fs=fp, data_start_s=edges[3] / fp, data_stop_s=edges[4] / fp,
                    marker_starts_s=[float(s) for s in starts])


def file_overhead_s() -> float:
    """Seconds of a playback file outside its data: the zeros and the two marker sets."""
    return 2 * (QUIET_OUTER_S + QUIET_INNER_S) + 2 * ((N_MARKERS - 1) * MARKER_PERIOD_S + MARKER_BURST_S)


def plan_files(n: int, fs: float, points: int = STANDARD_MEMORY_POINTS, up: int = UPSAMPLE, lead_s: float = 1.0,
               tail_s: float = 0.1) -> list:
    """Cut ``n`` samples at rate ``fs`` into consecutive playback files that fit ``points`` of generator memory.

    Returns ``(a, b, a0, b0)`` per file, in samples: samples a..b are the file's own stretch (kept by the stitcher),
    a0..b0 are played. Every file but the first starts ``lead_s`` before its stretch (the integrator has settled when
    the stretch begins) and every file but the last runs ``tail_s`` past it.
    """
    fp = fs * up
    cap = int((points / fp - file_overhead_s() - 0.01) * fs)      # data samples one file can hold, with 10 ms spare
    lead, tail = int(lead_s * fs), int(tail_s * fs)
    if cap <= lead + tail:
        raise ValueError("the generator memory is too small for one file")
    out, a = [], 0
    while a < n:
        a0 = max(0, a - lead)
        b = min(n, a0 + cap - tail)
        out.append((a, b, a0, min(n, b + tail)))
        a = b
    return out


def generator_codes(v_electrode: np.ndarray, attenuation: float) -> tuple:
    """16-bit generator codes of an electrode signal and the output levels (V, open circuit) of the extreme codes.

    The generator voltage is the electrode voltage times ``attenuation``; the largest magnitude is mapped to code
    32767. The generator maps the file's lowest and highest codes to the low and high output levels, so the levels
    returned are those that these two codes represent (code 0 stays at 0 V).
    """
    vg = np.asarray(v_electrode, np.float64) * attenuation
    vmax = float(np.abs(vg).max())
    if vmax <= 0:
        raise ValueError("the playback signal is all zeros")
    codes = np.round(vg / vmax * ARB_MAX_CODE).astype(np.int16)
    high = float(codes.max()) / ARB_MAX_CODE * vmax
    low = float(codes.min()) / ARB_MAX_CODE * vmax
    return codes, high, low


def write_arb(path: str, codes: np.ndarray, fs: float, high: float, low: float) -> None:
    """Keysight text arbitrary-waveform file (format 1.10, 16-bit points, one per line, CR LF line ends)."""
    with open(path, "w", newline="\r\n") as f:
        f.write("File Format:1.10\nChecksum:0\nChannel Count:1\n"
                f"Sample Rate:{fs:.6f}\nHigh Level:{high:.6f}\nLow Level:{low:.6f}\n"
                'Data Type:"short"\nFilter:"normal"\n'
                f"Data Points:{len(codes)}\nData:\n")
        f.write("\n".join(map(str, np.asarray(codes, np.int16).tolist())) + "\n")


def read_arb(path: str) -> tuple:
    """Sample rate (Hz), high and low levels (V) and the 16-bit points of a Keysight text arbitrary-waveform file."""
    head, data, in_data = {}, [], False
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if in_data:
                data.append(int(line))
            elif line == "Data:":
                in_data = True
            else:
                k, _, v = line.partition(":")
                head[k.strip()] = v.strip().strip('"')
    pts = np.array(data, np.int16)
    if len(pts) != int(head["Data Points"]):
        raise ValueError(f"{path}: {len(pts)} points, header says {head['Data Points']}")
    return float(head["Sample Rate"]), float(head["High Level"]), float(head["Low Level"]), pts


def save_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


# ---------------------------------------------------------------------------------------------------------------------
# Serial captures
# ---------------------------------------------------------------------------------------------------------------------

CAPTURE_HEADER = "host_t,idx,code,sync"


def parse_reading(line: str):
    """``(index, code, sync)`` of one firmware line ``index,code,sync``, or None for comments and broken lines."""
    parts = line.strip().split(",")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        return None
    return int(parts[0]), int(parts[1]), int(parts[2])


def capture_serial(port: str, out: str, baud: int = 115200, seconds: float | None = None, stop=None,
                   trigger: dict | None = None, progress_every: int = 0) -> int:
    """Record the firmware's lines to ``out`` until ``seconds`` have passed or ``stop`` (a threading.Event) is set.

    Writes ``host_t,idx,code,sync`` rows (host_t: PC time in seconds when the line arrived), preceded by a comment line
    ``# trigger_host_t=<s>`` when ``trigger`` (a dict filled with the key ``t`` by the caller) is given. Index gaps are
    reported on the console. Returns the number of readings written.
    """
    import time

    import serial  # pyserial

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    n, last = 0, None
    t_end = None if seconds is None else time.time() + seconds
    with serial.Serial(port, baud, timeout=1) as s, open(out + ".part", "w") as f:
        s.reset_input_buffer()
        f.write(CAPTURE_HEADER + "\n")
        while (stop is None or not stop.is_set()) and (t_end is None or time.time() < t_end):
            r = parse_reading(s.readline().decode("ascii", "ignore"))
            if r is None:
                continue
            if last is not None and r[0] != last + 1:
                print(f"gap: reading {last} -> {r[0]}", flush=True)
            last = r[0]
            f.write(f"{time.time():.3f},{r[0]},{r[1]},{r[2]}\n")
            n += 1
            if progress_every and n % progress_every == 0:
                print(f"{n} readings, last code {r[1]} ({r[1] * VDDA / ADC_FULL_CODE:.4f} V)", flush=True)
    with open(out + ".part") as f, open(out + ".tmp", "w") as g:
        if trigger is not None:
            g.write(f"# trigger_host_t={trigger.get('t', float('nan')):.3f}\n")
        g.write(f.read())
    os.replace(out + ".tmp", out)
    os.remove(out + ".part")
    return n


@dataclass
class Capture:
    """Readings of one capture after its first row (which can be cut when the serial port opens)."""

    index: np.ndarray
    code: np.ndarray
    sync: np.ndarray
    volts: np.ndarray
    trigger_host_t: float | None = None


def read_capture(path: str, vref: float = VDDA, check_gaps: bool = True) -> Capture:
    """Read a capture CSV; the first reading is dropped and the remaining indices must be consecutive."""
    trig, rows = None, []
    with open(path) as f:
        for line in f:
            if line.startswith("# trigger_host_t="):
                trig = float(line.split("=", 1)[1])
            elif line.strip() and not line.startswith("#"):
                rows.append(line)
    rd = list(csv.DictReader(rows))[1:]
    idx = np.array([int(r["idx"]) for r in rd], np.int64)
    code = np.array([int(r["code"]) for r in rd], np.int64)
    sync = np.array([int(r["sync"]) for r in rd], np.int64)
    if check_gaps and len(idx) > 1 and not np.all(np.diff(idx) == 1):
        bad = np.flatnonzero(np.diff(idx) != 1)
        raise ValueError(f"{path}: readings dropped after row {int(bad[0]) + 1}")
    return Capture(index=idx, code=code, sync=sync, volts=code * vref / ADC_FULL_CODE, trigger_host_t=trig)


# ---------------------------------------------------------------------------------------------------------------------
# Software reference and alignment
# ---------------------------------------------------------------------------------------------------------------------

def software_lisa(v: np.ndarray, fs: float, corner_hz: float, tau_s: float = RC_TAU_S) -> np.ndarray:
    """LISA of one channel at every sample (same unit as ``v``): causal 2nd-order Butterworth high-pass at
    ``corner_hz``, full-wave rectification, one-pole RC recursion with alpha = exp(-1 / (tau fs)) starting from zero
    (Methods, Eqs. lisa_hp to lisa_rc)."""
    sos = butter(2, corner_hz, btype="highpass", fs=fs, output="sos")
    r = np.abs(sosfilt(sos, np.asarray(v, np.float64)))
    a = np.exp(-1.0 / (tau_s * fs))
    return sosfilt(np.array([[1 - a, 0.0, 0.0, 1.0, -a, 0.0]]), r)


def read_every(x: np.ndarray, fs: float, step_s: float) -> np.ndarray:
    """Values of ``x`` at exact multiples of ``step_s`` from the first sample (the nearest sample, never the first)."""
    n = int(len(x) / (step_s * fs) + 1e-9)
    idx = np.round(np.arange(1, n + 1) * step_s * fs).astype(np.int64) - 1
    return np.asarray(x)[idx]


def reference_ms(playback: Playback, board: Board) -> np.ndarray:
    """Expected J6 voltage every 1 ms of a playback file: software LISA of the electrode signal x the nominal gain.

    Element i is the value at (i + 1) ms from the file start.
    """
    soft = software_lisa(playback.v, playback.fs, board.corner_hz, board.tau_s) * board.gain
    return read_every(soft, playback.fs, 0.001)


def align(readings: np.ndarray, ref_ms: np.ndarray, step_ms: int) -> tuple:
    """Start and phase of a capture against a reference sampled every 1 ms.

    Every phase p of the reading grid (0 to ``step_ms`` - 1 ms) and every start j are tried; the reference samples
    ``ref_ms[p::step_ms]`` are correlated with ``readings[j:j + n]`` (Pearson r). Returns ``(r, p, j)`` of the best:
    reading ``j + k`` is the board's value at (k * step_ms + p + 1) ms of the file.
    """
    v = np.asarray(readings, np.float64)
    cs, cs2 = np.cumsum(np.r_[0.0, v]), np.cumsum(np.r_[0.0, v * v])
    best = (-2.0, 0, 0)
    for p in range(step_ms):
        e = ref_ms[p::step_ms]
        n = len(e)
        if n < 10 or n > len(v):
            continue
        ez = (e - e.mean()) / e.std()
        mu = (cs[n:] - cs[:-n]) / n
        sd = np.sqrt(np.maximum((cs2[n:] - cs2[:-n]) / n - mu * mu, 1e-30))
        r = np.correlate(v, ez, "valid") / n / sd
        j = int(np.argmax(r))
        if r[j] > best[0]:
            best = (float(r[j]), p, j)
    return best


def aligned_times(n_ref: int, n_readings: int, phase_ms: int, start: int, step_ms: int) -> tuple:
    """File time (s) of every reference reading of an alignment, its reading index and whether that reading exists."""
    k = np.arange(len(range(phase_ms, n_ref, step_ms)))
    t = (k * step_ms + phase_ms + 1) / 1000.0
    j = start + k
    return t, j, (j >= 0) & (j < n_readings)


def nearest(times: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Index into the ascending ``times`` of the value nearest to each target (the later one on a tie)."""
    j = np.clip(np.searchsorted(times, targets), 1, len(times) - 1)
    return np.where(np.abs(times[j - 1] - targets) < np.abs(times[j] - targets), j - 1, j)


def pooled_sd(sds, counts) -> float:
    """sqrt(sum n_i sd_i^2 / sum n_i): standard deviation pooled over files around each file's own mean."""
    sds, counts = np.asarray(sds, np.float64), np.asarray(counts, np.float64)
    return float(np.sqrt(np.sum(counts * sds ** 2) / np.sum(counts)))


# ---------------------------------------------------------------------------------------------------------------------
# Converter of LISA
# ---------------------------------------------------------------------------------------------------------------------

def convert(values_uv: np.ndarray, bits: int = circuit.LISA_BITS, full_scale_uv: float = circuit.LISA_FULL_SCALE_UV,
            k: float = 3.0) -> tuple:
    """12-bit conversion and running Tukey clip of LISA readings (Methods, Eqs. lisa_adc to lisa_fences).

    ``values_uv`` (n_readings, n_channels) are referred to the electrode. Codes D = round(min(max(S, 0), F) / q) with
    q = F / (2^B - 1); each code is clipped at round(Q1 - k IQR) and round(Q3 + k IQR) of the channel's codes so far
    (quartiles with linear interpolation, updated at every reading, no future data). Returns the clipped codes times q
    (float32, uV) and a boolean array marking the clipped readings.
    """
    import pandas as pd

    q = full_scale_uv / (2 ** bits - 1)
    d = np.round(np.clip(np.asarray(values_uv, np.float64), 0.0, full_scale_uv) / q)
    df = pd.DataFrame(d)
    q1 = df.expanding().quantile(0.25).values
    q3 = df.expanding().quantile(0.75).values
    lo = np.round(q1 - k * (q3 - q1))
    hi = np.round(q3 + k * (q3 - q1))
    out = np.clip(d, lo, hi)
    return (out * q).astype(np.float32), out != d
