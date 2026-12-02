"""LISA and the baseline features (Methods: "LISA feature extraction", "Comparison of integrators" and the baseline
features of "Neural decoding and performance evaluation"; Supplementary Table 2).

LISA (``lisa_hp<C>``), per electrode:

1. common average reference: the mean of all channels is subtracted at every sample;
2. causal 2nd-order Butterworth high-pass at the recording's corner ``C`` (Hz), no low-pass;
3. full-wave rectifier ``|x|``;
4. one-pole RC integrator, time constant 100 ms (``y[n] = a y[n-1] + (1 - a) |x[n]|``, ``a = exp(-1 / (tau fs))``);
5. read at the last sample of every 20 ms step (50 Hz);
6. converter with a fixed full scale of 164.4 uV and 12 bits (step 164.4 / 4095 uV), whose codes are clipped at
   running Tukey fences: at every reading, ``Q1 - 3 IQR`` and ``Q3 + 3 IQR`` of all the channel's codes so far
   (rounded to the code grid, within the codes' running minimum and maximum). The reading is first digitized at
   24 bits over 0 - 328.9 uV (step 2e-5 uV, held in float32), then converted.

Everything is causal. The recording is processed in 20 s blocks read with 1 s of signal before and after
(:mod:`lisa.windows`): the high-pass and the integrator start at rest at the beginning of each block's lead-in, so the
integrator carries ``exp(-1 s / tau)`` of its level (``exp(-10)`` at 100 ms) as a start transient at the first reading
of a block, and starts discharged at every segment start. Values are microvolts; the stored feature is the code times
the step (float32).

Variants (``lisa_hp<C>_<v>``; Supplementary Table 2 and Supplementary Data 1), each one change to the chain:
``nocar`` no reference; ``carpost`` the channel mean subtracted after the integrator instead, plus a mid-scale offset of
82.2 uV; ``lp2000`` / ``lp3000`` a 2nd-order Butterworth low-pass after the high-pass; ``half`` the half-wave rectifier
``max(-x, 0)``; ``square`` the square law ``x^2`` with a square root after the integrator; ``tau25`` / ``tau50`` /
``tau200`` another time constant.
Read-outs derived from the 50 Hz readings of the reported chain (no new pass over the signal):
``box`` the 200 ms trailing boxcar of the rectified signal recovered from the 12-bit readings
(:func:`lisa.windows.box_from_readings`). The first windows of a segment have no full boxcar history; where such
windows lie inside a trial they are taken out of it (trial and sequence -1), and the integrator readings on exactly
those windows are written beside it as the paired reference ``boxref``; without such windows no reference file is
written and the reference is the reported feature itself. ``tmis10`` / ``tmis20``: every channel's integrator with its own time constant ``100 ms x (1 + u)``,
``u`` uniform in +-10 % / +-20 % (one draw per session, ``numpy.random.default_rng(0)``, in channel order; capacitor
tolerance), re-integrated from the step means recovered from the 24-bit readings and converted at 12 bits.
Baselines (200 ms trailing windows every 20 ms; reference of TCR, SBP and MAND: each channel's mean over the recording
subtracted, then the median across channels at every sample; every filter causal, started from the steady state of the
block's first sample):

``tcr`` / ``tcr25``  threshold crossings: 4th-order Butterworth 250-5000 Hz; an event where the signal returns above
                     ``-4.5`` (``-2.5``) x its RMS over the whole recording; events per second.
``sbp``              2nd-order Butterworth 300-1000 Hz, ``|x|``, every ``round(fs / 2000)``-th sample, window mean.
``mand``             ``|x[t] - x[t - n]|``, ``n = round(11 fs / 30000)``, every sample, window mean.
``esa``              Ahmadi et al. 2021: common average reference (mean), 1st-order 300 Hz high-pass, ``|x|``, 1st-order
                     12 Hz low-pass (started at the mean rectified level over its first time constant), every
                     ``round(fs / 1000)``-th sample, mean over exactly the last 256 ms (``round(0.256 fs)`` samples)
                     before each window end; the window ends are those of 13 steps (the first after 260 ms).
``<baseline>_rc``    (Fig. 4) the baseline's 20 ms step values through LISA's integrator (one-pole RC of 100 ms on the
                     20 ms grid, from zero at each segment start) instead of the window mean.

Filters of the baselines are the transfer functions of ``scipy.signal.butter`` run as second-order sections.
"""
from __future__ import annotations

import dataclasses
import json
import re
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import signal

from lisa import windows as W

STEP_S = W.STEP_S
WINDOW_STEPS = 10                 # 200 ms trailing windows
WINDOW_S = 0.2
ESA_WINDOW_STEPS = 13             # ESA's window ends: after 13 steps; the window itself is ESA["window_s"] long
HP_ORDER = 2
TAU_S = 0.1
CONVERTER = {"full_scale_uv": 164.4, "bits": 12, "tukey_k": 3.0}
READING = {"full_scale_uv": 328.9, "bits": 24}
CARPOST_OFFSET_UV = 82.2
CALIBRATION_S = 60.0              # span over which the converter's clipped fraction is not reported
TCR = {"band_hz": (250, 5000), "order": 4, "k": {"tcr": 4.5, "tcr25": 2.5}}
SBP = {"band_hz": (300, 1000), "order": 2, "rate_hz": 2000}
ESA = {"hp_hz": 300, "lp_hz": 12, "rate_hz": 1000, "window_s": 0.256}   # window: exactly round(0.256 fs) samples
MAND_SPAN_30K = 11

#: Datasets whose MAND of the paper was computed in float64 throughout; elsewhere MAND follows the float32 signal path
#: of every other feature. The two differ by float32 rounding only.
MAND_FLOAT64 = ("monkey_i", "monkey_n")

LISA_VARIANTS = {
    "nocar": "no common average reference",
    "carpost": "channel mean subtracted after the integrator, plus 82.2 uV",
    "lp2000": "2nd-order Butterworth 2 kHz low-pass after the high-pass",
    "lp3000": "2nd-order Butterworth 3 kHz low-pass after the high-pass",
    "half": "half-wave rectifier max(-x, 0)",
    "square": "square-law rectifier x^2, square root after the integrator",
    "tau25": "integrator time constant 25 ms",
    "tau50": "integrator time constant 50 ms",
    "tau200": "integrator time constant 200 ms",
    "box": "200 ms boxcar of the rectified signal recovered from the 12-bit readings",
    "boxref": "LISA on the windows of the 200 ms boxcar (its paired reference)",
    "tmis10": "per-channel integrator time constant 100 ms x (1 + u), u uniform in +-10 %",
    "tmis20": "per-channel integrator time constant 100 ms x (1 + u), u uniform in +-20 %",
}
#: boxcar read-outs: (steps of the boxcar, variant whose readings form the paired reference)
BOXES = {"box": (10, "")}
MISMATCH_SEED = 0
#: Supplementary Table 2 (the paired references of the boxcar are written with it)
ABLATIONS = ("nocar", "carpost", "lp2000", "lp3000", "half", "square", "tau25", "tau50", "tau200", "box")
#: Supplementary Data 1: per-channel integrator time constants (capacitor tolerance)
SUPPLEMENTARY = ("tmis10", "tmis20")
BASELINES = ("sbp", "esa", "mand", "tcr", "tcr25")
RC_BASELINES = tuple(f"{b}_rc" for b in BASELINES)


# ---------------------------------------------------------------------------------------------------------------------
# names
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Feature:
    """A parsed feature name."""

    name: str
    family: str                  # "lisa" or "baseline"
    corner: int | None = None
    variant: str = ""
    baseline: str | None = None  # sbp, esa, mand, tcr, tcr25
    rc: bool = False


def parse(name: str) -> Feature:
    """Parse ``lisa_hp<C>[_<variant>]``, ``<baseline>`` or ``<baseline>_rc``."""
    m = re.fullmatch(r"lisa_hp(\d+)(?:_([a-z0-9]+))?", name)
    if m:
        v = m.group(2) or ""
        if v and v not in LISA_VARIANTS:
            raise ValueError(f"unknown LISA variant {v!r} in {name!r}; expected one of {sorted(LISA_VARIANTS)}")
        return Feature(name, "lisa", corner=int(m.group(1)), variant=v)
    m = re.fullmatch(r"(sbp|esa|mand|tcr25|tcr)(_rc)?", name)
    if m:
        return Feature(name, "baseline", baseline=m.group(1), rc=bool(m.group(2)))
    raise ValueError(f"unknown feature {name!r}")


def expand(tokens, corners) -> list:
    """Feature names from command-line tokens: full names, ``lisa`` / ``lisa_<variant>`` at each corner of
    ``corners``, and the groups ``ablations`` (Supplementary Table 2), ``supplementary`` (Supplementary Data 1),
    ``baselines``, ``rc`` and ``all`` (all of these and LISA)."""
    corners = [int(round(float(c))) for c in (corners if isinstance(corners, (list, tuple)) else [corners])]
    out = []
    for t in tokens:
        if t in ("all", "ablations", "supplementary", "baselines", "rc"):
            group = {"all": ["lisa", *(f"lisa_{v}" for v in ABLATIONS + SUPPLEMENTARY), *BASELINES, *RC_BASELINES],
                     "ablations": [f"lisa_{v}" for v in ABLATIONS],
                     "supplementary": [f"lisa_{v}" for v in SUPPLEMENTARY],
                     "baselines": list(BASELINES), "rc": list(RC_BASELINES)}[t]
            out += expand(group, corners)
        elif t == "lisa" or t.startswith("lisa_") and not t.startswith("lisa_hp"):
            v = t[5:]
            for c in corners:
                out.append(f"lisa_hp{c}" + (f"_{v}" if v else ""))
        else:
            out.append(t)
    names = list(dict.fromkeys(out))
    for n in names:
        parse(n)
    return names


# ---------------------------------------------------------------------------------------------------------------------
# backends
# ---------------------------------------------------------------------------------------------------------------------
def backend(name: str = "auto"):
    """The DSP backend: ``cpu`` (:mod:`lisa.dsp`), ``gpu`` (:mod:`lisa.gpu`) or ``auto`` (the GPU if usable)."""
    if name not in ("auto", "cpu", "gpu"):
        raise ValueError(name)
    if name == "cpu":
        from lisa import dsp
        return dsp
    try:
        from lisa import gpu
        ok = gpu.available()
    except ImportError:
        ok = False
    if ok:
        return gpu
    if name == "gpu":
        raise RuntimeError("backend gpu requested but no CUDA device is usable")
    from lisa import dsp
    return dsp


def backend_name(B) -> str:
    return "gpu" if B.__name__.endswith(".gpu") else "cpu"


# ---------------------------------------------------------------------------------------------------------------------
# filters
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Chain:
    """One LISA chain up to the integrator's readings."""

    corner: float
    lowpass_hz: float | None = None
    reference: str = "before"    # "before" (CAR before the high-pass), "none", "after" (after the integrator)
    rectifier: str = "full"      # "full", "half", "square"
    tau_s: float = TAU_S


def chain_of(corner: float, variant: str) -> Chain:
    """The chain whose readings a variant is computed from (the reported chain for the derived read-outs)."""
    c = Chain(float(corner))
    chains = {"nocar": dataclasses.replace(c, reference="none"),
              "carpost": dataclasses.replace(c, reference="after"),
              "lp2000": dataclasses.replace(c, lowpass_hz=2000.0),
              "lp3000": dataclasses.replace(c, lowpass_hz=3000.0),
              "half": dataclasses.replace(c, rectifier="half"),
              "square": dataclasses.replace(c, rectifier="square"),
              "tau25": dataclasses.replace(c, tau_s=25 / 1000),
              "tau50": dataclasses.replace(c, tau_s=50 / 1000),
              "tau200": dataclasses.replace(c, tau_s=200 / 1000)}
    return chains.get(variant, c)


def chain_keys(f: Feature) -> list:
    """The ``(corner, chain variant)`` pairs a LISA feature needs."""
    v = f.variant
    if v.startswith("tmis") or v in ("", "box", "boxref"):
        return [(f.corner, "")]
    token = v[:-3] if v.endswith("ref") and v[:-3] in BOXES else v
    if token in BOXES:
        return list(dict.fromkeys([(f.corner, ""), (f.corner, BOXES[token][1])]))
    return [(f.corner, v)]


def lisa_sos(fs: float, chain: Chain) -> np.ndarray:
    """LISA's causal filter: 2nd-order Butterworth high-pass at the corner (+ the low-pass of a variant)."""
    sos = signal.butter(HP_ORDER, chain.corner, btype="highpass", fs=fs, output="sos")
    if chain.lowpass_hz:
        sos = np.vstack([sos, signal.butter(2, chain.lowpass_hz, btype="lowpass", fs=fs, output="sos")])
    return sos


def rc_sos(fs: float, tau_s: float) -> tuple:
    """The one-pole RC integrator as one second-order section, and its pole ``a = exp(-1 / (tau fs))``."""
    a = float(np.exp(-1.0 / (tau_s * fs)))
    return np.array([[1 - a, 0.0, 0.0, 1.0, -a, 0.0]]), a


@dataclass(frozen=True)
class BaselineFilters:
    tcr: np.ndarray
    sbp: np.ndarray
    esa_hp: np.ndarray
    esa_lp: np.ndarray
    q_sbp: int
    q_esa: int
    n_lp: int
    n_mand: int


def baseline_filters(fs: float) -> BaselineFilters:
    tf = lambda *a, **k: signal.tf2sos(*signal.butter(*a, fs=fs, **k))  # noqa: E731
    return BaselineFilters(
        tcr=tf(TCR["order"], list(TCR["band_hz"]), btype="bandpass"),
        sbp=tf(SBP["order"], list(SBP["band_hz"]), btype="bandpass"),
        esa_hp=tf(1, ESA["hp_hz"], btype="highpass"),
        esa_lp=tf(1, ESA["lp_hz"], btype="lowpass"),
        q_sbp=max(1, int(round(fs / SBP["rate_hz"]))),
        q_esa=max(1, int(round(fs / ESA["rate_hz"]))),
        n_lp=max(1, int(round(fs / (2 * np.pi * ESA["lp_hz"])))),
        n_mand=max(1, int(round(MAND_SPAN_30K * fs / 30000))))


# ---------------------------------------------------------------------------------------------------------------------
# whole-recording constants of the baselines
# ---------------------------------------------------------------------------------------------------------------------
def channel_means(rec) -> np.ndarray:
    """Each channel's mean over the whole recording (float64; summed block by block)."""
    s1, cnt = np.zeros(rec.n_channels), 0
    for seg in rec.segments:
        for a, b, _, _ in W.chunks(seg.n, rec.fs):
            x = seg.read(a, b)
            s1 += x.sum(0)
            cnt += len(x)
    return s1 / max(cnt, 1)


def _median_reference(B, x32, means32):
    xm = x32 - means32[None, :]
    return xm - B.median_rows(xm)[:, None]


def tcr_rms(rec, B, means: np.ndarray, filters: BaselineFilters, log=None) -> np.ndarray:
    """RMS over the whole recording of every channel's causally filtered 250-5000 Hz signal (the TCR threshold's
    scale): per block, the float32 sum of squares of the block's samples, accumulated in float64."""
    means32 = B.constant(means, np.float32)
    s2, cnt = np.zeros(rec.n_channels), 0
    for si, seg in enumerate(rec.segments):
        for a, b, pa, pb in W.chunks(seg.n, rec.fs):
            xm = _median_reference(B, B.to_array(seg.read(pa, pb)), means32)
            y = B.sosfilt(xm, filters.tcr, zi=B.steady_state(filters.tcr, xm[:1]))[0][a - pa:b - pa]
            s2 += B.to_numpy(B.sum_cols(y * y))
            cnt += len(y)
        if log:
            log(f"  threshold RMS: segment {si + 1}/{len(rec.segments)}")
    return np.sqrt(s2 / max(cnt, 1))


# ---------------------------------------------------------------------------------------------------------------------
# converters
# ---------------------------------------------------------------------------------------------------------------------
def reading_24bit(E: np.ndarray) -> np.ndarray:
    """The readings digitized at 24 bits over 0 - 328.9 uV (step 2e-5 uV), as float32 microvolts."""
    q24 = READING["full_scale_uv"] / (2 ** READING["bits"] - 1)
    return (np.round(np.clip(np.asarray(E, np.float64), 0.0, READING["full_scale_uv"]) / q24) * q24).astype(np.float32)


def converter_codes(E: np.ndarray, n_cal: int = 0) -> tuple:
    """LISA's 12-bit converter on readings ``E`` (windows x channels, all segments in order; for LISA the 24-bit
    readings of :func:`reading_24bit`): codes of the fixed 164.4 uV / 12-bit scale clipped at the running Tukey fences
    (``k = 3``) of all the channel's codes so far, within their running minimum and maximum. Returns (codes x step as
    float32 uV, step uV, info) with the fraction of clipped codes after the first ``n_cal`` windows and the fraction of
    readings above the full scale."""
    E = np.asarray(E, dtype=np.float64)
    fs_uv, k = CONVERTER["full_scale_uv"], CONVERTER["tukey_k"]
    q = fs_uv / (2 ** CONVERTER["bits"] - 1)
    C = np.round(np.clip(E, 0.0, fs_uv) / q)
    q1 = pd.DataFrame(C).expanding().quantile(0.25).values
    q3 = pd.DataFrame(C).expanding().quantile(0.75).values
    lo = np.maximum(np.minimum.accumulate(C, 0), np.round(q1 - k * (q3 - q1)))
    hi = np.minimum(np.maximum.accumulate(C, 0), np.round(q3 + k * (q3 - q1)))
    out = np.clip(C, lo, hi)
    info = {"step_uv": q, "full_scale_uv": fs_uv, "bits": CONVERTER["bits"], "tukey_k": k,
            "reading_bits": READING["bits"], "reading_full_scale_uv": READING["full_scale_uv"],
            "calibration_windows": int(n_cal),
            "clipped_fraction_after_calibration": float((out[n_cal:] != C[n_cal:]).mean()) if len(C) > n_cal else 0.0,
            "above_full_scale_fraction": float((E > fs_uv).mean()) if E.size else 0.0}
    return (out * q).astype(np.float32), q, info


def tau_mismatch(E24: np.ndarray, segment: np.ndarray, pct: float, seed: int = MISMATCH_SEED) -> tuple:
    """Integrator readings with a per-channel time constant ``0.1 s x (1 + u)``, ``u`` uniform in ``+-pct %`` (one
    ``numpy.random.default_rng(seed)`` draw in channel order): the step means are recovered from the tau 100 ms
    readings ``E24`` within each segment, ``m[n] = (y[n] - a y[n-1]) / (1 - a)``, and integrated again with each
    channel's own pole from the segment's first reading. Returns (float32 readings, time constants in s)."""
    y = np.asarray(E24, dtype=np.float64)
    a0 = float(np.exp(-20 / 1e3 / TAU_S))
    u = np.random.default_rng(seed).uniform(-pct / 100, pct / 100, y.shape[1])
    tau = 0.1 * (1 + u)
    a = np.exp(-20 / 1e3 / tau)
    out = np.empty_like(y)
    for g in np.unique(segment):
        i = np.flatnonzero(segment == g)
        assert (np.diff(i) == 1).all(), "the windows of a segment must be contiguous"
        ys = y[i]
        m = (ys[1:] - a0 * ys[:-1]) / (1.0 - a0)
        o = np.empty_like(ys)
        o[0] = ys[0]
        for k in range(1, len(ys)):
            o[k] = a * o[k - 1] + (1.0 - a) * m[k - 1]
        out[i] = o
    return out.astype(np.float32), tau


def calibration_windows(rec, grid: W.Grid) -> int:
    """Number of windows ending within the first 60 s of samples (20 ms blocks), for reporting the clipped fraction."""
    b = max(1, int(round(STEP_S * rec.fs)))
    total = rec.n_samples
    n_blk = min(int(round(CALIBRATION_S * rec.fs / b)), -(-total // b))
    return int((grid.end_sample <= n_blk * b).sum())


# ---------------------------------------------------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class Result:
    """One feature of one session (the arrays of the feature file and its metadata)."""

    name: str
    x: np.ndarray
    t_end: np.ndarray
    segment: np.ndarray
    trial: np.ndarray
    seq: np.ndarray
    y: np.ndarray
    y_names: list
    meta: dict = field(default_factory=dict)
    readings: np.ndarray | None = None     # LISA: the readings before the 12-bit converter (not written to the file)

    def arrays(self) -> dict:
        return {"x": self.x, "t_end": self.t_end, "segment": self.segment, "trial": self.trial, "seq": self.seq,
                "y": self.y, "y_names": np.array(self.y_names, dtype=str)}


def save(res: Result, dataset: str, session: str, root=None):
    """Write ``<results>/features/<dataset>/<session>/<name>.npz`` and ``.json``; returns the npz path."""
    from lisa import config
    if root is None:
        path = config.results("features", dataset, session, res.name + ".npz")
    else:
        from pathlib import Path
        path = Path(root) / "features" / dataset / session / (res.name + ".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **res.arrays())
    with open(path.with_suffix(".json"), "w") as f:
        json.dump(res.meta, f, indent=1)
    return path


def load(dataset: str, session: str, name: str, root=None) -> Result:
    """Read a feature file written by :func:`save`."""
    from pathlib import Path

    from lisa import config
    base = (config.results_root() if root is None else Path(root)) / "features" / dataset / session / name
    z = np.load(str(base) + ".npz")
    with open(str(base) + ".json") as f:
        meta = json.load(f)
    return Result(name, z["x"], z["t_end"], z["segment"], z["trial"], z["seq"], z["y"], list(z["y_names"]), meta)


# ---------------------------------------------------------------------------------------------------------------------
# the computation
# ---------------------------------------------------------------------------------------------------------------------
class _Chunk:
    """The block ``a:b`` of a segment, read as ``pa:pb``, with the intermediate signals shared by the features."""

    def __init__(self, B, raw: np.ndarray, a: int, b: int, pa: int, pb: int, steps: W.ChunkSteps):
        self.B, self.raw, self.a, self.b, self.pa, self.pb, self.steps = B, raw, a, b, pa, pb, steps
        self.core = slice(a - pa, b - pa)
        self.cache = {}

    def get(self, key, fn):
        if key not in self.cache:
            self.cache[key] = fn()
        return self.cache[key]

    @property
    def x32(self):
        return self.get("x32", lambda: self.B.to_array(self.raw))

    @property
    def car(self):
        return self.get("car", lambda: self.x32 - self.B.mean_rows(self.x32)[:, None])


def _rectify(B, y, kind: str):
    return {"full": B.abs, "half": B.neg_part, "square": lambda v: v * v}[kind](y)


class _Session:
    """Per-step accumulators of one recording for a set of features."""

    def __init__(self, rec, feats: list, B, mand_precision: str):
        self.rec, self.feats, self.B = rec, feats, B
        self.fs, self.C = rec.fs, rec.n_channels
        self.chains = {}
        for f in feats:
            if f.family == "lisa":
                for key in chain_keys(f):
                    self.chains[key] = chain_of(*key)
        self.signals = set()
        for f in feats:
            if f.family == "baseline":
                b = f.baseline
                if b == "mand":
                    self.signals.add("mand32" if f.rc or mand_precision == "float32" else "mand64")
                else:
                    self.signals.add(b)
        self.mand_precision = mand_precision
        self.filters = baseline_filters(self.fs)
        self.lisa_filters = {k: (lisa_sos(self.fs, c), *rc_sos(self.fs, c.tau_s)) for k, c in self.chains.items()}
        self.readings, self.sums, self.counts = {}, {}, {}
        self.edges = {}
        self.tails = {}                                   # ESA: per segment, the sums of each step inside its exact window
        self.esa_samples = int(round(ESA["window_s"] * self.fs))

    @property
    def needs_means(self) -> bool:
        return bool(self.signals & {"tcr", "tcr25", "sbp", "mand32", "mand64"})

    @property
    def needs_rms(self) -> bool:
        return bool(self.signals & {"tcr", "tcr25"})

    def run(self, log=None):
        B, rec, flt = self.B, self.rec, self.filters
        t0 = time.time()
        self.means = channel_means(rec) if self.needs_means else None
        if log and self.needs_means:
            log(f"  channel means ({time.time() - t0:.0f} s)")
        self.rms = tcr_rms(rec, B, self.means, flt, log) if self.needs_rms else None
        if self.needs_rms:
            self.thr = {k: -TCR["k"][k] * self.rms for k in ("tcr", "tcr25") if k in self.signals}
            self.thr32 = {k: B.constant(v, np.float32) for k, v in self.thr.items()}
            if log:
                log(f"  threshold RMS ({time.time() - t0:.0f} s)")
        means32 = B.constant(self.means, np.float32) if self.means is not None else None
        for si, seg in enumerate(rec.segments):
            edges = W.bin_edges(seg.n, self.fs)
            nb = len(edges) - 1
            if nb < 1:
                continue
            self.edges[si] = edges
            R = {k: np.zeros((nb, self.C), np.float32) for k in self.chains}
            Rn = {k: np.zeros(nb, np.int64) for k in self.chains}
            S = {k: np.zeros((nb, self.C)) for k in self.signals}
            N = {k: np.zeros(nb) for k in self.signals}
            tail = None
            if "esa" in self.signals:                     # "lo": first sample of step k inside the window starting in it
                lo = np.full(nb, np.iinfo(np.int64).max, np.int64)
                start = W.exact_window_start(edges, ESA_WINDOW_STEPS, self.esa_samples)
                lo[:len(start)] = start
                tail = {"lo": lo, "S": np.zeros((nb, self.C)), "N": np.zeros(nb)}
            prev = {}
            for a, b, pa, pb in W.chunks(seg.n, self.fs):
                ctx = _Chunk(B, seg.read(pa, pb), a, b, pa, pb, W.chunk_steps(edges, a, b))
                self._lisa(ctx, R, Rn)
                self._baselines(ctx, S, N, prev, means32, tail)
                del ctx
            for k in self.chains:
                assert (Rn[k] == 1).all(), "a step without exactly one reading"
            self.readings[si], self.sums[si], self.counts[si], self.tails[si] = R, S, N, tail
            if log:
                log(f"  segment {si + 1}/{len(rec.segments)}: {nb} steps ({time.time() - t0:.0f} s)")

    # -- LISA ---------------------------------------------------------------------------------------------------------
    def _lisa(self, ctx: _Chunk, R: dict, Rn: dict) -> None:
        if not self.chains:
            return
        B = ctx.B
        rows = np.flatnonzero(ctx.steps.last)
        steps = ctx.steps.step[rows]
        for key, ch in self.chains.items():
            sos, rc, a = self.lisa_filters[key]
            src = "car" if ch.reference == "before" else "x32"
            y = ctx.get(("hp", src, ch.corner, ch.lowpass_hz),
                        lambda: B.sosfilt(getattr(ctx, src), sos))
            r = ctx.get(("rect", src, ch.corner, ch.lowpass_hz, ch.rectifier), lambda: _rectify(B, y, ch.rectifier))
            out = B.sosfilt(r, rc)
            if ch.rectifier == "square":
                out = B.sqrt_nonneg(out)
            if ch.reference == "after":
                out = out - B.mean_rows(out)[:, None] + CARPOST_OFFSET_UV
            R[key][steps] = B.take_rows(out[ctx.core], rows)
            Rn[key][steps] += 1

    # -- baselines ----------------------------------------------------------------------------------------------------
    def _baselines(self, ctx: _Chunk, S: dict, N: dict, prev: dict, means32, tail: dict | None = None) -> None:
        if not self.signals:
            return
        B, flt, st = ctx.B, self.filters, ctx.steps
        inside = np.flatnonzero(st.inside)
        if {"tcr", "tcr25", "sbp", "mand32"} & self.signals:
            xm = ctx.get("ref", lambda: _median_reference(B, ctx.x32, means32))
        for key in ("tcr", "tcr25"):
            if key not in self.signals:
                continue
            y = ctx.get("tcr_y", lambda: B.sosfilt(xm, flt.tcr, zi=B.steady_state(flt.tcr, xm[:1]))[0][ctx.core])
            above = y > self.thr32[key][None, :]
            first = prev.get(key)
            first = above[:1] if first is None else first
            ev = B.concat([~first & above[:1], ~above[:-1] & above[1:]])
            prev[key] = above[-1:]
            W.accumulate_counts(S[key], N[key], st.step[inside], B.take_rows(ev, inside))
        if "sbp" in self.signals:
            y = B.abs(B.sosfilt(xm, flt.sbp, zi=B.steady_state(flt.sbp, xm[:1]))[0])[ctx.core]
            rows = np.flatnonzero(st.inside & (st.idx % flt.q_sbp == 0))
            W.accumulate(S["sbp"], N["sbp"], st.step[rows], B.take_rows(y, rows).astype(np.float64))
        if "esa" in self.signals:
            xc = ctx.car
            r = B.abs(B.sosfilt(xc, flt.esa_hp, zi=B.steady_state(flt.esa_hp, xc[:1]))[0])
            y = B.sosfilt(r, flt.esa_lp, zi=B.steady_state(flt.esa_lp, B.mean_cols(r[:flt.n_lp])))[0][ctx.core]
            rows = np.flatnonzero(st.inside & (st.idx % flt.q_esa == 0))
            v = B.take_rows(y, rows).astype(np.float64)
            W.accumulate(S["esa"], N["esa"], st.step[rows], v)
            if tail is not None:                          # the samples of each step inside the exact window starting in it
                k = np.flatnonzero(st.idx[rows] >= tail["lo"][st.step[rows]])
                W.accumulate(tail["S"], tail["N"], st.step[rows][k], v[k])
        n, a, b, pa = flt.n_mand, ctx.a, ctx.b, ctx.pa
        lo = max(a, n)
        if lo < b and "mand32" in self.signals:
            m = B.abs(xm[lo - pa:b - pa] - xm[lo - pa - n:b - pa - n])
            rows = np.flatnonzero(st.inside[lo - a:])
            W.accumulate(S["mand32"], N["mand32"], st.step[lo - a:][rows], B.take_rows(m, rows).astype(np.float64))
        if lo < b and "mand64" in self.signals:
            x = ctx.raw - self.means
            x = x - np.median(x, axis=1, keepdims=True)
            m = np.abs(x[lo - pa:b - pa] - x[lo - pa - n:b - pa - n])
            rows = np.flatnonzero(st.inside[lo - a:])
            W.accumulate(S["mand64"], N["mand64"], st.step[lo - a:][rows], m[rows].astype(np.float64))


def _behavior(rec, grid: W.Grid) -> tuple:
    beh = rec.behavior
    if beh is None:
        trial = np.full(len(grid.t_end), -1, np.int32)
        return trial, trial.copy(), np.zeros((len(grid.t_end), 0), np.float32), []
    trial = W.trial_ids(grid.t_end, beh.trials)
    seq = W.sequence_ids(trial, grid.segment)
    y = W.targets(grid.t_end, beh.t, beh.y) if beh.y is not None else np.zeros((len(grid.t_end), 0), np.float32)
    return trial, seq, y, list(beh.names or [])


def compute(rec, names, backend_name_or_module="auto", *, mand_precision: str | None = None, log=None) -> dict:
    """Compute the features ``names`` of one recording (:class:`lisa.io.Recording`). Returns ``{name: Result}``.

    ``mand_precision``: ``float64`` or ``float32`` for MAND (default: float64 for the datasets in
    :data:`MAND_FLOAT64`). ``log``: a callable receiving progress lines.
    """
    B = backend(backend_name_or_module) if isinstance(backend_name_or_module, str) else backend_name_or_module
    feats = [parse(n) for n in dict.fromkeys(names)]
    if mand_precision is None:
        mand_precision = "float64" if rec.dataset in MAND_FLOAT64 else "float32"
    t0 = time.time()
    ses = _Session(rec, feats, B, mand_precision)
    ses.run(log)
    fs, segs = rec.fs, rec.segments
    grids = {}

    def grid(n_steps):
        if n_steps not in grids:
            g = W.make_grid(segs, ses.edges, fs, n_steps)
            grids[n_steps] = (g, *_behavior(rec, g))
        return grids[n_steps]

    common = {"dataset": rec.dataset, "session": rec.session, "fs": fs, "channels": list(rec.channels),
              "n_channels": rec.n_channels, "n_segments": len(segs), "seconds": rec.duration_s,
              "step_s": STEP_S, "backend": backend_name(B)}
    out = {}

    def result(f: Feature, x, n_steps, extra, trial=None, seq=None, readings=None):
        g, tr, sq, y, yn = grid(n_steps)
        tr = tr if trial is None else trial
        sq = sq if seq is None else seq
        extra = dict(extra)
        window_s = extra.pop("window_s", round(n_steps * STEP_S, 6))
        meta = dict(common, name=f.name, definition=definition(f.name), window_steps=n_steps,
                    window_s=window_s, n_windows=int(len(g.t_end)),
                    n_trials_with_windows=int(len(np.unique(tr[tr >= 0]))), y_names=yn,
                    target_nan_fraction=float(np.isnan(y).any(1).mean()) if y.size else None, **extra)
        out[f.name] = Result(f.name, x, g.t_end, g.segment, tr.astype(np.int32), sq.astype(np.int32), y, yn, meta,
                             readings)

    # LISA
    lisa = {}

    def lisa_of(key):
        """Converted readings of one chain over the windows of all segments."""
        if key not in lisa:
            g = grid(WINDOW_STEPS)[0]
            E = np.concatenate([ses.readings[si][key][WINDOW_STEPS - 1:] for si, _, _ in g.pieces]) if g.pieces \
                else np.zeros((0, rec.n_channels), np.float32)
            E24 = reading_24bit(E)
            x, q, info = converter_codes(E24, calibration_windows(rec, g))
            lisa[key] = {"E24": E24, "x": x, "q": q, "info": info}
        return lisa[key]

    def lisa_meta(f, key):
        sos, _, a = ses.lisa_filters[key]
        return {"corner_hz": f.corner, "variant": f.variant, "chain": dataclasses.asdict(ses.chains[key]),
                "rc_pole": a, "filter_sos": np.asarray(sos).tolist()}

    boxes = []
    for f in feats:
        if f.family != "lisa":
            continue
        v = f.variant
        token = v[:-3] if v.endswith("ref") and v[:-3] in BOXES else v
        if token in BOXES:
            if (f.corner, token) not in boxes:
                boxes.append((f.corner, token))
            continue
        if v.startswith("tmis"):
            g = grid(WINDOW_STEPS)[0]
            y, tau = tau_mismatch(lisa_of((f.corner, ""))["E24"], g.segment, float(v[4:]))
            x, q, info = converter_codes(y, calibration_windows(rec, g))
            result(f, x, WINDOW_STEPS, dict(lisa_meta(f, (f.corner, "")), converter=info, mismatch_pct=float(v[4:]),
                                            mismatch_seed=MISMATCH_SEED, tau_ms=(tau * 1e3).tolist()), readings=y)
            continue
        key = (f.corner, v)
        L = lisa_of(key)
        result(f, L["x"], WINDOW_STEPS, dict(lisa_meta(f, key), converter=L["info"]), readings=L["E24"])
    for corner, token in boxes:
        _box(corner, token, lisa_of, grid, result)
    # baselines
    for f in feats:
        if f.family != "baseline":
            continue
        b = f.baseline
        sig = ("mand32" if f.rc or mand_precision == "float32" else "mand64") if b == "mand" else b
        n_steps = ESA_WINDOW_STEPS if b == "esa" else WINDOW_STEPS
        g = grid(n_steps)[0]
        extra = {"baseline": b, "signal_precision": ("float64" if sig == "mand64" else "float32")}
        if ses.means is not None:
            extra["channel_mean_uv"] = ses.means.tolist()
        if b in ("tcr", "tcr25"):
            extra.update(rms_uv=ses.rms.tolist(), threshold_k=TCR["k"][b], threshold_uv=ses.thr[b].tolist())
        vals = []
        for si, _, _ in g.pieces:
            S, N = ses.sums[si][sig], ses.counts[si][sig]
            if not f.rc and b == "esa":                       # exactly ESA["window_s"] before each window end
                tl = ses.tails[si]
                vals.append(W.window_means_exact(S, N, tl["S"], tl["N"], n_steps))
            elif not f.rc:
                vals.append(W.window_rates(S, n_steps, WINDOW_S) if b.startswith("tcr")
                            else W.window_means(S, N, n_steps))
            else:
                step = W.window_rates(S, 1, STEP_S) if b.startswith("tcr") else W.window_means(S, N, 1)
                vals.append(W.rc_on_steps(step, float(np.exp(-STEP_S / TAU_S)))[n_steps - 1:].astype(np.float32))
        x = np.concatenate(vals) if vals else np.zeros((0, rec.n_channels), np.float32)
        if f.rc:
            extra.update(rc_tau_s=TAU_S, rc_pole=float(np.exp(-STEP_S / TAU_S)))
        elif b == "esa":
            extra.update(window_s=ESA["window_s"], window_samples=ses.esa_samples)
        result(f, x, n_steps, extra)
    for r in out.values():
        r.meta["wall_s"] = time.time() - t0
    return out


def _box(corner: int, token: str, lisa_of, grid, result) -> None:
    """A boxcar read-out recovered from the reported LISA's 12-bit readings, and its paired reference."""
    n_box, ref_variant = BOXES[token]
    g, trial, seq, y, yn = grid(WINDOW_STEPS)
    a = float(np.exp(-20 / 1e3 / TAU_S))
    box, filled = W.box_from_readings(lisa_of((corner, ""))["x"], g.segment, a, n_box)
    moved = filled & (trial >= 0)
    tr = np.where(moved, -1, trial)
    sq = np.where(moved, -1, seq)
    name = f"lisa_hp{corner}_{token}"
    ref = f"{name}ref"
    plain = f"lisa_hp{corner}" + (f"_{ref_variant}" if ref_variant else "")
    result(parse(name), box, WINDOW_STEPS,
           {"corner_hz": corner, "variant": token, "box_steps": n_box, "box_s": round(n_box * STEP_S, 6), "rc_pole": a,
            "windows_without_full_history": int(filled.sum()), "windows_taken_out_of_trials": int(moved.sum()),
            "trials_shortened": int(len(np.unique(trial[moved]))),
            "paired_reference": ref if moved.any() else plain}, tr, sq)
    if moved.any():
        R = lisa_of((corner, ref_variant))
        result(parse(ref), R["x"], WINDOW_STEPS,
               {"corner_hz": corner, "variant": token + "ref", "readings_of": plain, "converter": R["info"]}, tr, sq)


def definition(name: str) -> str:
    """One-line description of a feature (methods level)."""
    f = parse(name)
    if f.family == "lisa":
        base = (f"LISA: common average reference, causal 2nd-order Butterworth high-pass at {f.corner} Hz, full-wave "
                "rectifier, one-pole RC integrator tau 100 ms read every 20 ms, 164.4 uV / 12-bit converter with "
                "running Tukey fences (k = 3)")
        return base if not f.variant else f"{base}; variant {f.variant}: {LISA_VARIANTS[f.variant]}"
    d = {"tcr": "threshold crossings at -4.5 RMS (4th-order 250-5000 Hz, causal), events/s over 200 ms",
         "tcr25": "threshold crossings at -2.5 RMS (4th-order 250-5000 Hz, causal), events/s over 200 ms",
         "sbp": "spiking-band power: 2nd-order 300-1000 Hz (causal), |x| at ~2 kHz, mean over 200 ms",
         "mand": "MAND: |x[t] - x[t - n]|, n = round(11 fs / 30000), mean over 200 ms",
         "esa": "ESA (Ahmadi et al. 2021): mean CAR, 1st-order 300 Hz high-pass, |x|, 1st-order 12 Hz low-pass "
                "(causal), ~1 kHz samples, mean over exactly the last 256 ms"}[f.baseline]
    return d + ("; 20 ms step values through a one-pole RC of 100 ms instead of the window mean" if f.rc else "")


# ---------------------------------------------------------------------------------------------------------------------
# Fig. 2: the chain over one stretch of one channel
# ---------------------------------------------------------------------------------------------------------------------
def chain_stages(rec, channel: int, t_start: float, t_stop: float, corner: float, *, channel_means_uv=None,
                 tcr_rms_uv=None, tcr_k: float = TCR["k"]["tcr"], lisa: Result | None = None,
                 lead_s: float = 2.0, tail_s: float = 1.0) -> dict:
    """Every stage of LISA and of the baselines on one channel over one stretch (Fig. 2), at the full sampling rate.

    The stretch ``t_start .. t_stop`` (recording clock, s) lies in one segment; ``lead_s`` of signal before it and
    ``tail_s`` after it are read, and every causal filter starts at rest at the beginning of the lead-in (float64,
    scipy). Returned arrays cover the stretch's samples: ``x_raw`` (the channel minus its mean over the read),
    ``x_car`` (minus the mean of all channels), ``hp`` (LISA's high-pass), ``rect``, ``rc`` (the integrator),
    ``xm`` (the baselines' reference: channel means of the recording, then the median across channels), ``mua``
    (causal 250-5000 Hz of ``xm``), ``fs_sbp``, ``fs_mand`` and ``fs_esa`` (the baselines before their window; ESA of
    Ahmadi et al. on ``x_car``), ``crossings`` (s from the stretch start, upward returns through ``-tcr_k`` x RMS),
    ``read_sample`` / ``readings`` (the integrator at the last sample of every 20 ms step ending in the stretch) and
    ``t_rel`` (those step ends from the stretch start). With ``lisa`` (the session's LISA :class:`Result`) also
    ``codes``: the 12-bit converter's codes at those steps.
    """
    fs = rec.fs
    g = next(i for i, s in enumerate(rec.segments) if s.t0 <= t_start and t_stop <= s.times(np.array([s.n / fs]))[0])
    seg = rec.segments[g]
    sa, sb = int(round((t_start - seg.t0) * fs)), int(round((t_stop - seg.t0) * fs))
    ra, rb = max(0, sa - int(lead_s * fs)), min(seg.n, sb + int(tail_s * fs))
    xr = seg.read(ra, rb)
    ch = int(channel)
    x_raw = xr[:, ch] - xr[:, ch].mean()
    x_car = xr[:, ch] - xr.mean(axis=1)
    hp = signal.sosfilt(signal.butter(HP_ORDER, corner, btype="highpass", fs=fs, output="sos"), x_car)
    a = float(np.exp(-1.0 / (TAU_S * fs)))
    rect = np.abs(hp)
    rc = signal.lfilter([1 - a], [1.0, -a], rect)
    out = {"segment": g, "sample_start": sa, "sample_stop": sb, "fs": fs, "channel": ch, "corner_hz": corner}
    cut = slice(sa - ra, sb - ra)
    edges = W.bin_edges(seg.n, fs)
    t_end = seg.times(edges[1:] / fs)
    k = np.flatnonzero((t_end >= t_start + STEP_S - 1e-9) & (t_end <= t_stop + 1e-9)) + 1
    e_k = edges[k]
    out.update(x_raw=x_raw[cut], x_car=x_car[cut], hp=hp[cut], rect=rect[cut], rc=rc[cut],
               read_sample=(e_k - 1 - sa).astype(np.int64), readings=rc[e_k - 1 - ra],
               t_rel=t_end[k - 1] - t_start)
    flt = baseline_filters(fs)
    if channel_means_uv is not None:
        xm = xr - np.asarray(channel_means_uv, dtype=np.float64)
        xm = xm[:, ch] - np.median(xm, axis=1)
        b_mua, a_mua = signal.butter(TCR["order"], list(TCR["band_hz"]), btype="bandpass", fs=fs)
        mua = signal.lfilter(b_mua, a_mua, xm)
        n = flt.n_mand
        out.update(xm=xm[cut], mua=mua[cut],
                   fs_mand=np.r_[np.zeros(n), np.abs(xm[n:] - xm[:-n])][cut],
                   fs_sbp=np.abs(signal.lfilter(*signal.butter(SBP["order"], list(SBP["band_hz"]), btype="bandpass",
                                                               fs=fs), xm))[cut])
        if tcr_rms_uv is not None:
            thr = -tcr_k * float(np.asarray(tcr_rms_uv)[ch])
            above = mua > thr
            ev = np.flatnonzero(~above[:-1] & above[1:]) + 1 + ra
            out.update(threshold_uv=thr, crossings=((ev[(ev >= sa) & (ev < sb)] - sa) / fs).astype(np.float64))
    hp1 = signal.lfilter(*signal.butter(1, ESA["hp_hz"], btype="highpass", fs=fs), x_car)
    out["fs_esa"] = signal.lfilter(*signal.butter(1, ESA["lp_hz"], btype="lowpass", fs=fs), np.abs(hp1))[cut]
    if lisa is not None:
        tq = t_end[k - 1]
        j = np.searchsorted(lisa.t_end, tq - 1e-6)
        ok = (j < len(lisa.t_end)) & (np.abs(lisa.t_end[np.clip(j, 0, len(lisa.t_end) - 1)] - tq) < 1e-6)
        q = CONVERTER["full_scale_uv"] / (2 ** CONVERTER["bits"] - 1)
        vals = np.full(len(tq), np.nan)
        vals[ok] = lisa.x[j[ok], ch]
        out.update(code_values=vals, codes=np.where(ok, np.round(np.nan_to_num(vals) / q), -1).astype(np.int64),
                   code_step_uv=q)
    return out


def truncate(rec, seconds: float):
    """A view of ``rec`` holding only its first ``seconds`` of samples (segments in order), for quick tests."""
    left = int(seconds * rec.fs)
    segs = []
    for s in rec.segments:
        n = min(s.n, left)
        if n <= 0:
            break
        segs.append(dataclasses.replace(s, n=n))
        left -= n
    return dataclasses.replace(rec, segments=segs)
