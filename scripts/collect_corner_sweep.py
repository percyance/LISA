#!/usr/bin/env python
"""Collect LISA's decoding accuracy against its high-pass corner (Fig. 3a, Supplementary Fig. S2c, Results text).

For every decoded session and both closed-form decoders (ridge, kernel ridge) the fold-mean R2 of LISA at each corner of the
common grid (150, 200, 300, 400, 500, 600, 800, 1000, 1400, 1700, 2000, 3000 and 4000 Hz; features ``lisa_hp<corner>``) and
at the session's own corner (``config/corners.yaml``) is read from ``<results>/decoding/``. Per dataset and decoder:

* ``delta``: each session's R2 minus its best over the grid; ``delta_median``, ``delta_q25``, ``delta_q75`` over the sessions
  (Fig. 3a; quartiles only with two or more sessions);
* ``corner_minus_best``: R2 at the session's own corner minus the session's best over the grid and its own corner
  (Supplementary Fig. S2c for Monkey I), the sessions within 0.01 of their best and the median shortfall;
* ``top_corner_hz`` and ``plateau_hz``: the corner of the highest median delta, and the stretch of the median curve within
  0.01 of its top (curve interpolated linearly in log2 frequency on 4001 points);
* ``fixed_within_0p01``: per grid corner, the sessions whose R2 there is within 0.01 of their best.

Only sessions with every corner and decoder are used (the others are listed under ``incomplete``). Output:
``<results>/collected/corner_sweep.json``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

try:
    import lisa  # noqa: F401
except ImportError:                                                     # run from a checkout without installing
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from lisa import config  # noqa: E402
from lisa.decoding import DATASET_NAMES, DECODED_DATASETS, run  # noqa: E402

GRID_HZ = (150, 200, 300, 400, 500, 600, 800, 1000, 1400, 1700, 2000, 3000, 4000)
DECODERS = ("ridge", "krr")
WITHIN = 0.01
PRIMATES = ("monkey_lni", "monkey_i", "monkey_n")


def plateau(curve: np.ndarray, grid_hz, thr: float) -> list:
    """Lowest and highest frequency (Hz) where ``curve`` (linear in log2 frequency between grid corners) is >= ``thr``."""
    lx = np.log2(np.asarray(grid_hz, float))
    xs = np.linspace(lx[0], lx[-1], 4001)
    idx = np.flatnonzero(np.interp(xs, lx, curve) >= thr)
    return [float(2 ** xs[idx[0]]), float(2 ** xs[idx[-1]])]


def dataset_record(dataset: str, corners: dict | None, root, grid) -> dict:
    ses = run.sessions_and_corners(dataset, corners)
    complete, incomplete = [], []
    vals = {dec: [] for dec in DECODERS}
    own = {dec: [] for dec in DECODERS}
    for s, c in ses:
        row = {dec: [run.fold_mean(dec, dataset, s, f"lisa_hp{g}", root) for g in grid] for dec in DECODERS}
        at = {dec: run.fold_mean(dec, dataset, s, f"lisa_hp{c}", root) for dec in DECODERS}
        missing = [f"{dec} {g} Hz" for dec in DECODERS for g, v in zip(grid, row[dec]) if v is None] \
            + [f"{dec} {c} Hz (own)" for dec in DECODERS if at[dec] is None]
        if missing:
            incomplete.append({"session": s, "missing": missing})
            continue
        complete.append((s, c))
        for dec in DECODERS:
            vals[dec].append(row[dec])
            own[dec].append(at[dec])
    rec = {"name": DATASET_NAMES.get(dataset, dataset), "sessions": [s for s, _ in complete],
           "corner_hz": {s: c for s, c in complete}, "n_sessions": len(complete), "incomplete": incomplete, "decoders": {}}
    if not complete:
        return rec
    for dec in DECODERS:
        a = np.array(vals[dec], float)                                   # sessions x grid
        a_own = np.array(own[dec], float)
        delta = a - a.max(1, keepdims=True)
        med = np.median(delta, 0)
        best = np.maximum(a.max(1), a_own)                               # best over the grid and the own corner
        cmb = a_own - best
        many = len(a) > 1
        rec["decoders"][dec] = {
            "r2": a.tolist(), "r2_at_corner": a_own.tolist(), "median": np.median(a, 0).tolist(), "mean": a.mean(0).tolist(),
            "delta": delta.tolist(), "delta_median": med.tolist(),
            "delta_q25": np.percentile(delta, 25, axis=0).tolist() if many else None,
            "delta_q75": np.percentile(delta, 75, axis=0).tolist() if many else None,
            "best_grid_corner_hz": [int(grid[i]) for i in a.argmax(1)],
            "corner_minus_best": cmb.tolist(), "n_within_0p01": int(np.sum(cmb >= -WITHIN)),
            "corner_shortfall_median": float(-np.median(cmb)),
            "top_corner_hz": int(grid[int(np.argmax(med))]), "plateau_hz": plateau(med, grid, med.max() - WITHIN),
            "fixed_within_0p01": {str(g): int(np.sum(a[:, j] >= best - WITHIN)) for j, g in enumerate(grid)}}
    return rec


def collect(corners: dict | None = None, root=None, grid=GRID_HZ, datasets=DECODED_DATASETS) -> dict:
    grid = tuple(int(g) for g in grid)
    out = {"what": "fold-mean R2 of LISA against its high-pass corner (ridge, kernel ridge)", "grid_hz": list(grid),
           "decoders": list(DECODERS), "within": WITHIN, "datasets": {}}
    for ds in datasets:
        out["datasets"][ds] = dataset_record(ds, corners, root, grid)
    prim = [ds for ds in PRIMATES if ds in out["datasets"] and out["datasets"][ds]["decoders"]]
    if prim:
        out["primates"] = {}
        for dec in DECODERS:
            fixed = {str(g): sum(out["datasets"][ds]["decoders"][dec]["fixed_within_0p01"][str(g)] for ds in prim) for g in grid}
            best_fixed = max(fixed, key=fixed.get)                       # first of equal counts, in grid order
            out["primates"][dec] = {"datasets": prim, "n_sessions": sum(out["datasets"][ds]["n_sessions"] for ds in prim),
                                    "own_corner_within_0p01": sum(out["datasets"][ds]["decoders"][dec]["n_within_0p01"]
                                                                  for ds in prim),
                                    "fixed_within_0p01": fixed, "best_fixed_corner_hz": int(best_fixed)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--corners", type=Path, help="corner table (YAML, {dataset: {session: Hz}}); default config/corners.yaml")
    ap.add_argument("--datasets", nargs="+", default=list(DECODED_DATASETS), choices=DECODED_DATASETS)
    ap.add_argument("--grid", nargs="+", type=int, default=list(GRID_HZ), help="corners of the sweep (Hz)")
    ap.add_argument("--out", type=Path, help="output JSON; default <results>/collected/corner_sweep.json")
    a = ap.parse_args(argv)
    corners = yaml.safe_load(a.corners.read_text()) if a.corners else None
    out = collect(corners, grid=a.grid, datasets=a.datasets)
    path = run.write_json(out, a.out or config.results("collected", "corner_sweep.json"))
    for ds, r in out["datasets"].items():
        line = " | ".join(f"{dec} at own corner within 0.01 of best {d['n_within_0p01']}/{r['n_sessions']}, top "
                          f"{d['top_corner_hz']} Hz" for dec, d in r["decoders"].items())
        print(f"{r['name']:15s} n {r['n_sessions']:2d} (incomplete {len(r['incomplete'])}) | {line}")
    print("wrote", path)


if __name__ == "__main__":
    main()
