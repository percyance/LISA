"""Reader for NeuroExplorer ``.nex5`` files (the spike sorts released with the human dataset).

Layout as published by NeuroExplorer (file format notes for ``.nex5``), little-endian and byte-packed:

file header, 356 bytes
    magic int32 ("NEX5"), version int32, comment char[256], timestamp frequency float64 (Hz), first tick int64,
    number of variables int32, offset of the trailing JSON metadata uint64 (0 = none), last tick int64, padding char[56]
variable header, 244 bytes each, after the file header
    type int32 (0 neuron, 1 event, 2 interval, 3 waveform, 4 population vector, 5 continuous, 6 marker), version int32,
    name char[64], data offset uint64, count uint64, timestamp type int32 (0 int32, 1 int64 ticks), value type int32
    (0 int16, 1 float32), sampling frequency float64, units char[32], A/D to units float64, units offset float64,
    points per waveform or in total uint64, pre-threshold time float64 (s), marker type int32, marker fields int32,
    marker length int32, fragment index type int32, padding char[60]
data blocks
    neuron and event variables hold ``count`` timestamps (ticks); waveform variables hold ``count`` timestamps followed by
    ``count x points`` values (one row per wave).

Only neuron and waveform variables are read. A variable whose data block does not lie between the end of the headers and
the metadata (or the end of the file) is not read.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

MAGIC = 0x3558454E
FILE_HEADER = np.dtype([("magic", "<i4"), ("version", "<i4"), ("comment", "S256"), ("frequency", "<f8"),
                        ("first_tick", "<i8"), ("n_variables", "<i4"), ("metadata_offset", "<u8"), ("last_tick", "<i8"),
                        ("pad", "S56")])
VARIABLE_HEADER = np.dtype([("type", "<i4"), ("version", "<i4"), ("name", "S64"), ("data_offset", "<u8"),
                            ("count", "<u8"), ("timestamp_type", "<i4"), ("value_type", "<i4"), ("rate", "<f8"),
                            ("units", "S32"), ("ad_to_units", "<f8"), ("units_offset", "<f8"), ("n_points", "<u8"),
                            ("pre_threshold_s", "<f8"), ("marker_type", "<i4"), ("n_marker_fields", "<i4"),
                            ("marker_length", "<i4"), ("fragment_index_type", "<i4"), ("pad", "S60")])
assert FILE_HEADER.itemsize == 356 and VARIABLE_HEADER.itemsize == 244
NEURON, WAVEFORM = 0, 3
# microvolts per stored unit; an empty units field means millivolts (NeuroExplorer convention)
TO_UV = {"": 1e3, "mv": 1e3, "millivolts": 1e3, "uv": 1.0, "µv": 1.0, "microvolts": 1.0, "v": 1e6, "volts": 1e6}
_NAME = re.compile(r"^[Cc]han(?P<electrode>\d+)(?P<unit>[A-Za-z]?)(?:_wf|_template)?$")


def _str(raw: bytes) -> str:
    return raw.split(b"\0", 1)[0].decode("utf-8", errors="replace").strip()


def read_header(path: Path) -> tuple:
    """(file header dict, list of variable header dicts). Each variable dict carries ``name``, ``type``, ``data_offset``,
    ``count``, ``timestamp_type``, ``value_type``, ``rate``, ``units``, ``ad_to_units``, ``units_offset``, ``n_points``,
    ``pre_threshold_s`` and ``data_ok`` (its timestamps, and for waveforms its values, lie inside the data area)."""
    path = Path(path)
    size = path.stat().st_size
    with open(path, "rb") as f:
        fh = np.frombuffer(f.read(FILE_HEADER.itemsize), FILE_HEADER)
        if fh.size != 1 or int(fh["magic"][0]) != MAGIC:
            raise ValueError(f"{path}: not a NEX5 file")
        fh = fh[0]
        n_var = int(fh["n_variables"])
        raw = f.read(n_var * VARIABLE_HEADER.itemsize)
    if len(raw) != n_var * VARIABLE_HEADER.itemsize or float(fh["frequency"]) <= 0:
        raise ValueError(f"{path}: truncated or implausible NEX5 header")
    head = {"version": int(fh["version"]), "frequency": float(fh["frequency"]), "n_variables": n_var,
            "metadata_offset": int(fh["metadata_offset"]), "file_bytes": size,
            "headers_end": FILE_HEADER.itemsize + n_var * VARIABLE_HEADER.itemsize}
    data_end = head["metadata_offset"] if FILE_HEADER.itemsize < head["metadata_offset"] <= size else size
    variables = []
    for k, v in enumerate(np.frombuffer(raw, VARIABLE_HEADER)):
        d = {"index": k, "type": int(v["type"]), "name": _str(v["name"]), "data_offset": int(v["data_offset"]),
             "count": int(v["count"]), "timestamp_type": int(v["timestamp_type"]), "value_type": int(v["value_type"]),
             "rate": float(v["rate"]), "units": _str(v["units"]), "ad_to_units": float(v["ad_to_units"]),
             "units_offset": float(v["units_offset"]), "n_points": int(v["n_points"]),
             "pre_threshold_s": float(v["pre_threshold_s"])}
        ts_bytes = d["count"] * (8 if d["timestamp_type"] == 1 else 4)
        nbytes = {NEURON: ts_bytes, 1: ts_bytes,
                  WAVEFORM: ts_bytes + d["count"] * d["n_points"] * (4 if d["value_type"] == 1 else 2)}.get(d["type"])
        d["data_ok"] = nbytes is not None and head["headers_end"] <= d["data_offset"] and d["data_offset"] + nbytes <= data_end
        variables.append(d)
    return head, variables


def split_name(name: str) -> tuple:
    """(electrode, unit letter) of a variable name: ``Chan012a`` -> (12, "a"); ``Chan012U`` and ``Chan012`` -> (12, None)
    (events left unsorted); any other name -> (None, None)."""
    m = _NAME.match(name)
    if m is None:
        return None, None
    unit = m.group("unit")
    return int(m.group("electrode")), (None if unit in ("U", "") else unit)


def _first_backward(ticks: np.ndarray) -> int:
    """Number of leading timestamps before the first backward step of the clock."""
    back = np.flatnonzero(np.diff(ticks) < 0)
    return int(back[0]) + 1 if back.size else ticks.size


def _ticks(f, var: dict) -> np.ndarray:
    f.seek(var["data_offset"])
    t = np.fromfile(f, dtype="<i8" if var["timestamp_type"] == 1 else "<i4", count=var["count"])
    if t.size != var["count"]:
        raise ValueError(f"{var['name']}: file ends inside the timestamps")
    return t


def neuron_times(path: Path, monotonic: bool = True) -> dict:
    """``{name: spike times (s, float64)}`` of every neuron variable with a valid data block, in file order.

    ``monotonic``: cut every variable at its first backward time step. The human recordings end with a short replay of the
    start of the recording on a restarted clock, which the export copied into every variable; it is dropped."""
    head, variables = read_header(path)
    out = {}
    with open(path, "rb") as f:
        for v in variables:
            if v["type"] != NEURON or not v["data_ok"]:
                continue
            t = _ticks(f, v)
            out[v["name"]] = (t[:_first_backward(t)] if monotonic else t) / head["frequency"]
    return out


def waveforms(path: Path, name: str, monotonic: bool = True) -> tuple:
    """(timestamps s, snippets in uV float32 (waves, points), sampling rate Hz, pre-threshold s) of one waveform variable
    (``name`` may be the neuron variable; ``_wf`` is then appended). Rows follow :func:`neuron_times`."""
    head, variables = read_header(path)
    hits = [v for v in variables if v["type"] == WAVEFORM and v["name"] in (name, name + "_wf")]
    if len(hits) != 1 or not hits[0]["data_ok"]:
        raise KeyError(f"no readable waveform variable {name!r} in {path}")
    v = hits[0]
    unit = v["units"].lower()
    if unit not in TO_UV:
        raise ValueError(f"{v['name']}: unknown units {v['units']!r}")
    with open(path, "rb") as f:
        t = _ticks(f, v)
    n = _first_backward(t) if monotonic else len(t)
    is_float = v["value_type"] == 1
    values = np.memmap(path, dtype="<f4" if is_float else "<i2", mode="r", shape=(v["count"], v["n_points"]),
                       offset=v["data_offset"] + v["count"] * (8 if v["timestamp_type"] == 1 else 4))
    x = np.asarray(values[:n], dtype=np.float32)
    del values
    k = TO_UV[unit]
    x = x * np.float32(k) if is_float else x * np.float32(v["ad_to_units"] * k) + np.float32(v["units_offset"] * k)
    return t[:n] / head["frequency"], x, v["rate"], v["pre_threshold_s"]
