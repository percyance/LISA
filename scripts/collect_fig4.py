#!/usr/bin/env python
"""Collect Fig. 4c,d: every feature with its window mean and with an RC integrator (tau = 100 ms), LSTM and 1 s transformer.

Per decoded session and decoder, the fold-mean R2 of LISA with the 200 ms window recovered from its RC readings
(``lisa_hp<C>_box``) and with its RC (``lisa_hp<C>``, as reported), and of each baseline with its window mean (``sbp``,
``mand``, ``esa``, ``tcr``, ``tcr25``) and with an RC of 100 ms on its 20 ms values (``<baseline>_rc``). Per dataset and
decoder: the per-session values (sessions sorted by name) and their means (the points of Fig. 4c,d), and for every
baseline the paired statistics of RC minus window and of LISA minus the baseline with the RC (Hodges-Lehmann estimate with
its exact 95 % interval, exact two-sided Wilcoxon signed-rank P, uncorrected, none with fewer than three sessions; Supplementary
Data 1). LISA's own window comparison on identical windows is part of the ablation (``scripts/collect_ablation.py``).
Output: ``<results>/collected/fig4.json``.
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

from lisa import config, stats  # noqa: E402
from lisa.decoding import DATASET_NAMES, DECODED_DATASETS, FEATURE_LABELS, FEATURES, run  # noqa: E402

DECODERS = ("lstm", "transformer")
BASELINES = tuple(f for f in FEATURES if f != "lisa")


def names(feature: str, corner: int) -> tuple:
    """(window feature, RC feature) of a feature of Fig. 4."""
    if feature == "lisa":
        return f"lisa_hp{corner}_box", f"lisa_hp{corner}"
    return feature, f"{feature}_rc"


def paired(a: list, b: list) -> dict:
    """Statistics of a - b over the sessions with both values."""
    x = np.array([np.nan if v is None else v for v in a], float)
    y = np.array([np.nan if v is None else v for v in b], float)
    return stats.paired_summary((x - y)[np.isfinite(x) & np.isfinite(y)])


def mean(v: list):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def collect(corners: dict | None = None, root=None, datasets=DECODED_DATASETS) -> dict:
    out = {"what": "fold-mean R2 with the window mean and with an RC of 100 ms (Fig. 4c,d)", "decoders": list(DECODERS),
           "features": list(FEATURES), "labels": FEATURE_LABELS, "datasets": {}}
    for ds in datasets:
        ses = run.sessions_and_corners(ds, corners)
        rec = {"name": DATASET_NAMES.get(ds, ds), "sessions": [s for s, _ in ses], "corner_hz": {s: c for s, c in ses},
               "n_sessions": len(ses), "decoders": {}}
        for dec in DECODERS:
            win = {f: [run.fold_mean(dec, ds, s, names(f, c)[0], root) for s, c in ses] for f in FEATURES}
            rc = {f: [run.fold_mean(dec, ds, s, names(f, c)[1], root) for s, c in ses] for f in FEATURES}
            rec["decoders"][dec] = {
                "window": win, "rc": rc, "mean_window": {f: mean(v) for f, v in win.items()},
                "mean_rc": {f: mean(v) for f, v in rc.items()},
                "rc_minus_window": {b: paired(rc[b], win[b]) for b in BASELINES},
                "lisa_minus_baseline_rc": {b: paired(rc["lisa"], rc[b]) for b in BASELINES}}
        out["datasets"][ds] = rec
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--corners", type=Path, help="corner table (YAML, {dataset: {session: Hz}}); default config/corners.yaml")
    ap.add_argument("--datasets", nargs="+", default=list(DECODED_DATASETS), choices=DECODED_DATASETS)
    ap.add_argument("--out", type=Path, help="output JSON; default <results>/collected/fig4.json")
    a = ap.parse_args(argv)
    corners = yaml.safe_load(a.corners.read_text()) if a.corners else None
    out = collect(corners, datasets=a.datasets)
    path = run.write_json(out, a.out or config.results("collected", "fig4.json"))
    for ds, r in out["datasets"].items():
        for dec, d in r["decoders"].items():
            cells = " ".join(f"{f} {d['mean_window'][f]:.3f}->{d['mean_rc'][f]:.3f}" if d["mean_window"][f] is not None
                             and d["mean_rc"][f] is not None else f"{f} -" for f in FEATURES)
            print(f"{r['name']:15s} {dec:11s} n {r['n_sessions']:2d} | window -> RC: {cells}")
    print("wrote", path)


if __name__ == "__main__":
    main()
