"""Common in-memory description of one recording session.

Every dataset reader in :mod:`lisa.io` returns a :class:`Recording`. The broadband signal is never loaded as a whole:
each :class:`Segment` (a gap-free stretch of samples) exposes ``read(i0, i1)``, which returns samples ``i0:i1`` of that
segment in microvolts. Filters, bins and windows never cross a segment edge.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np


@dataclass
class Segment:
    """A gap-free stretch of the broadband recording.

    Attributes
    ----------
    t0 : float
        Time of the segment's first sample on the recording clock (s).
    n : int
        Number of samples.
    read : callable
        ``read(i0, i1)`` returns a float64 array of shape ``(i1 - i0, n_channels)`` in microvolts, samples ``i0:i1``
        counted from the segment's first sample.
    clock : callable, optional
        Maps sample offsets within the segment (as seconds, ``i / fs``) to the recording clock, for recordings whose
        sample clock is not exactly uniform. ``None`` means ``t0 + i / fs``.
    """

    t0: float
    n: int
    read: Callable[[int, int], np.ndarray]
    clock: Optional[Callable[[np.ndarray], np.ndarray]] = None

    def times(self, offsets_s: np.ndarray) -> np.ndarray:
        """Recording-clock times of sample offsets given in seconds from the segment start."""
        offsets_s = np.asarray(offsets_s, dtype=np.float64)
        return self.clock(offsets_s) if self.clock is not None else self.t0 + offsets_s


@dataclass
class Behavior:
    """Behavioral variables to decode.

    Attributes
    ----------
    t : ndarray (n,)
        Sample times on the recording clock (s).
    y : ndarray (n, d)
        Decoded variables at ``t`` (for example 2-D cursor velocity).
    names : list of str
        Names of the ``d`` variables.
    trials : ndarray (n_trials, 2)
        Start and end time (s) of every trial; decoding windows whose end falls outside every trial are not used.
    note : dict
        Reader-specific details recorded in the metadata of derived files.
    """

    t: np.ndarray
    y: np.ndarray
    names: list
    trials: np.ndarray
    note: dict = field(default_factory=dict)


@dataclass
class Units:
    """Spike times of sorted units released with the data (or produced by a documented sorting step).

    Attributes
    ----------
    times : list of ndarray
        Spike times (s, recording clock) of every unit.
    channel : ndarray (n_units,)
        Index into ``Recording.channels`` of the electrode each unit was recorded on (its peak channel).
    label : list of str
        Unit identifiers as given by the source.
    """

    times: list
    channel: np.ndarray
    label: list


@dataclass
class Recording:
    """One recording session of one dataset."""

    dataset: str
    session: str
    fs: float
    channels: list
    segments: list
    behavior: Optional[Behavior] = None
    units: Optional[Units] = None
    meta: dict = field(default_factory=dict)
    _handles: list = field(default_factory=list, repr=False)

    @property
    def n_channels(self) -> int:
        return len(self.channels)

    @property
    def n_samples(self) -> int:
        return int(sum(s.n for s in self.segments))

    @property
    def duration_s(self) -> float:
        return self.n_samples / self.fs

    def close(self) -> None:
        """Close every file handle the reader keeps open."""
        for h in self._handles:
            try:
                h.close()
            except Exception:  # noqa: BLE001 - closing is best effort
                pass
        self._handles.clear()

    def __enter__(self) -> "Recording":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
