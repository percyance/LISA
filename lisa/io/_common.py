"""Helpers shared by the dataset readers.

Raw-sample segments, gap splitting of explicit sample clocks, the repair of zero-valued timestamps, the low-pass
derivative used for every movement variable, and small file utilities. Nothing here reads a whole recording.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np
from scipy.signal import butter, filtfilt

from lisa.io.base import Segment

#: Names of the recording spans every reader accepts:
#: ``decoding``  the stretches the decoding features are computed on (default of every ``load``);
#: ``recording`` every stored sample, split only at gaps of the sample clock;
#: ``tracking``  the stretch analyzed by the spike-tracking signal-to-noise ratio (st-SNR, paper Methods).
SPANS = ("decoding", "recording", "tracking")


@dataclass
class RawSegment(Segment):
    """A :class:`~lisa.io.base.Segment` backed by stored integer samples.

    Attributes
    ----------
    counts : callable
        ``counts(i0, i1)`` returns samples ``i0:i1`` of the segment exactly as stored (int16, shape
        ``(i1 - i0, n_channels)``, the channel order of ``Recording.channels``).
    uv_per_count : float
        Scale of the stored integers in microvolts; ``read(i0, i1)`` is ``counts(i0, i1).astype(float64) * uv_per_count``.
    """

    counts: Optional[Callable[[int, int], np.ndarray]] = None
    uv_per_count: float = 1.0


def raw_segment(t0: float, n: int, counts: Callable[[int, int], np.ndarray], uv_per_count: float,
                clock: Optional[Callable[[np.ndarray], np.ndarray]] = None) -> RawSegment:
    """Segment of ``n`` samples starting at ``t0`` (s) whose samples come from ``counts`` (offsets relative to the segment).

    Reads are bounds-checked: ``0 <= i0 <= i1 <= n``.
    """
    n = int(n)
    scale = float(uv_per_count)

    def checked(i0: int, i1: int) -> np.ndarray:
        i0, i1 = int(i0), int(i1)
        if not 0 <= i0 <= i1 <= n:
            raise IndexError(f"samples {i0}:{i1} outside the segment of {n} samples")
        return np.asarray(counts(i0, i1))

    def read(i0: int, i1: int) -> np.ndarray:
        return checked(i0, i1).astype(np.float64) * scale

    return RawSegment(t0=float(t0), n=n, read=read, clock=clock, counts=checked, uv_per_count=scale)


def offset_counts(get: Callable[[int, int], np.ndarray], first: int) -> Callable[[int, int], np.ndarray]:
    """``counts`` callable for a segment that starts at sample ``first`` of a source read with ``get(i0, i1)``."""
    first = int(first)
    return lambda i0, i1: get(first + int(i0), first + int(i1))


def check_span(span: str) -> str:
    if span not in SPANS:
        raise ValueError(f"span must be one of {SPANS}, not {span!r}")
    return span


def split_gaps(ts: np.ndarray, fs: float) -> tuple:
    """First and one-past-last sample index of every gap-free stretch of a sample clock.

    A gap is an interval between consecutive timestamps longer than 1.5 sample periods.
    """
    cut = np.flatnonzero(np.diff(ts) > 1.5 / fs) + 1
    return np.r_[0, cut], np.r_[cut, len(ts)]


def repair_zero_timestamps(ts: np.ndarray) -> tuple:
    """Replace isolated zero-valued timestamps inside a running clock by linear interpolation between their neighbors.

    Some Monkey I broadband files carry single timestamps of 0.0 in the middle of the record (an export glitch); the first
    timestamp is never changed. Returns the repaired copy and the number of entries replaced; raises if the clock is not
    strictly increasing afterwards.
    """
    bad = np.zeros(len(ts), bool)
    bad[1:] = ts[1:] <= 0.0
    if bad.any():
        i = np.arange(len(ts))
        ts = ts.copy()
        ts[bad] = np.interp(i[bad], i[~bad], ts[~bad])
    if not np.all(np.diff(ts) > 0):
        raise ValueError("timestamps are not strictly increasing after the zero-timestamp repair")
    return ts, int(bad.sum())


def lowpass_derivative(t: np.ndarray, pos: np.ndarray, fs: float) -> np.ndarray:
    """Velocity of a sampled position: 4th-order Butterworth 10 Hz low-pass applied forward and backward, then the
    time derivative (``numpy.gradient`` against the sample times). Recipe of Xu et al. 2026 (MAND) for kinematics."""
    b, a = butter(4, 10.0, btype="low", fs=fs)
    p = filtfilt(b, a, pos, axis=0)
    return np.gradient(p, t, axis=0)


def per_channel(times: np.ndarray, chans: np.ndarray, n: int) -> list:
    """Split event times by channel index into ``n`` arrays, each sorted in time."""
    o = np.lexsort((times, chans))
    times, chans = times[o], chans[o]
    cut = np.searchsorted(chans, np.arange(n + 1))
    return [times[cut[c]:cut[c + 1]] for c in range(n)]


def text(values: Iterable) -> list:
    """Decode an array of byte strings (HDF5 string columns) into Python strings."""
    return [v.decode() if isinstance(v, bytes) else str(v) for v in values]


def find_file(root: Path, pattern: str, what: str) -> Path:
    """The single file below ``root`` (searched recursively) whose name matches ``pattern``."""
    root = Path(root)
    hits = sorted(p for p in root.rglob(pattern) if p.is_file())
    if len(hits) != 1:
        raise FileNotFoundError(f"{what}: expected one file matching {pattern!r} below {root}, found {len(hits)}"
                                + ("" if not hits else f": {[str(h) for h in hits[:5]]}"))
    return hits[0]
