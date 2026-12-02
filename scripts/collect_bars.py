#!/usr/bin/env python
"""Collect Fig. 3b: fold-mean R2 of LISA and the baselines with the LSTM and the 1 s transformer, and the paired tests.

For every decoded session the fold-mean R2 of LISA at the session's corner (``lisa_hp<C>``, ``config/corners.yaml``) and of
SBP, MAND, ESA, TCR at -4.5 and at -2.5 RMS (``sbp``, ``mand``, ``esa``, ``tcr``, ``tcr25``) is read from
``<results>/decoding/{lstm,transformer}/``. Per dataset and decoder: the per-session values (sessions sorted by name), their
mean (the bar) and median, and for datasets with at least :data:`MIN_SESSIONS_TEST` sessions the exact two-sided Wilcoxon
signed-rank test of LISA against each baseline over the sessions with both values, uncorrected (``p`` = 1 when every
difference is zero), with the number of sessions where LISA is higher, the median difference, and the Hodges-Lehmann
estimate with its exact 95 % interval (the margins quoted in the Results). Output: ``<results>/collected/bars.json``.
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
# Brackets of Fig. 3b only for datasets with at least this many sessions (the paper's runs; Monkeys L + Ni has two).
MIN_SESSIONS_TEST = 5


def feature_name(feature: str, corner: int) -> str:
    return f"lisa_hp{corner}" if feature == "lisa" else feature


def compare(ours: list, base: list) -> dict:
    """LISA minus a baseline over the sessions with both values."""
    x = np.array([np.nan if v is None else v for v in ours], float)
    y = np.array([np.nan if v is None else v for v in base], float)
    d = (x - y)[np.isfinite(x) & np.isfinite(y)]
    if d.size == 0:
        return {"test": "none (no session with both values)", "n": 0, "n_higher": 0, "median_diff": None, "p": None,
                "mark": "ns", "hl": None, "ci_low": None, "ci_high": None}
    p = stats.wilcoxon_p(d)
    est, lo, hi = stats.hl_ci(d)
    return {"test": "Wilcoxon signed-rank, exact, two-sided, uncorrected", "n": int(d.size), "n_higher": int((d > 0).sum()),
            "median_diff": float(np.median(d)), "p": p, "mark": stats.stars(p), "hl": est, "ci_low": lo, "ci_high": hi}


def collect(corners: dict | None = None, root=None, datasets=DECODED_DATASETS) -> dict:
    out = {"what": "fold-mean R2 of LISA and the baselines (Fig. 3b)", "decoders": list(DECODERS), "features": list(FEATURES),
           "labels": FEATURE_LABELS, "min_sessions_test": MIN_SESSIONS_TEST, "datasets": {}}
    for ds in datasets:
        ses = run.sessions_and_corners(ds, corners)
        rec = {"name": DATASET_NAMES.get(ds, ds), "sessions": [s for s, _ in ses], "corner_hz": {s: c for s, c in ses},
               "n_sessions": len(ses), "decoders": {}}
        for dec in DECODERS:
            r2 = {f: [run.fold_mean(dec, ds, s, feature_name(f, c), root) for s, c in ses] for f in FEATURES}
            have = {f: [v for v in r2[f] if v is not None] for f in FEATURES}
            r = {"r2": r2, "mean": {f: float(np.mean(v)) if v else None for f, v in have.items()},
                 "median": {f: float(np.median(v)) if v else None for f, v in have.items()},
                 "n": {f: len(v) for f, v in have.items()}, "tests": {}}
            if len(ses) >= MIN_SESSIONS_TEST:
                r["tests"] = {b: compare(r2["lisa"], r2[b]) for b in BASELINES}
            rec["decoders"][dec] = r
        out["datasets"][ds] = rec
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--corners", type=Path, help="corner table (YAML, {dataset: {session: Hz}}); default config/corners.yaml")
    ap.add_argument("--datasets", nargs="+", default=list(DECODED_DATASETS), choices=DECODED_DATASETS)
    ap.add_argument("--out", type=Path, help="output JSON; default <results>/collected/bars.json")
    a = ap.parse_args(argv)
    corners = yaml.safe_load(a.corners.read_text()) if a.corners else None
    out = collect(corners, datasets=a.datasets)
    path = run.write_json(out, a.out or config.results("collected", "bars.json"))
    for ds, r in out["datasets"].items():
        for dec, d in r["decoders"].items():
            means = " ".join(f"{f} {v:.3f}" if v is not None else f"{f} -" for f, v in d["mean"].items())
            marks = " ".join(f"{b} {t['mark']}" for b, t in d["tests"].items())
            print(f"{r['name']:15s} {dec:11s} n {r['n_sessions']:2d} | mean {means} | {marks or 'no test'}")
    print("wrote", path)


if __name__ == "__main__":
    main()
