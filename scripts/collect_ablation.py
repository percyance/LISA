#!/usr/bin/env python
"""Collect the ablation of LISA (Supplementary Table 2) and the time-constant and tolerance comparisons (Supplementary
Data 1).

Ablation. For every decoded session, decoder (LSTM, 1 s transformer) and variant of the chain, the difference in fold-mean
R2 between the variant (``lisa_hp<C>_<variant>``) and LISA at the same corner (``lisa_hp<C>``): no CAR, CAR after the
rectifier, + 2 kHz and + 3 kHz low-pass, half-wave and square-law rectifier, tau = 25, 50 and 200 ms, and the 200 ms window
recovered from the RC readings (``box``; compared with ``lisa_hp<C>_boxref``, the RC on the same windows, where the window
needed windows taken out of their trials, otherwise with LISA). Per dataset: the Hodges-Lehmann estimate with its exact 95 %
interval, the exact two-sided Wilcoxon signed-rank P (uncorrected; none with fewer than three sessions or when every
difference is zero) and the table mark (``*``, ``**``, ``***`` for P below 0.05, 0.01, 0.001). Sessions without the variant
are left out (``n`` < ``n_sessions``).

Time constant. Per dataset and decoder (ridge, kernel ridge, LSTM, transformer), over the sessions that have tau = 25, 50,
100 (LISA) and 200 ms: the mean R2 per tau, the tau with the highest mean, how many sessions are best at each tau, and each
tau minus 100 ms as above.

Tolerance. Per dataset and decoder, a different time constant on every channel (``lisa_hp<C>_tmis10``, ``_tmis20``: 100 ms
times 1 + U(-p, p)) minus LISA, as above.

Output: ``<results>/collected/ablation.json``.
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
from lisa.decoding import DATASET_NAMES, DECODED_DATASETS, run  # noqa: E402

NETS = ("lstm", "transformer")
ALL_DECODERS = ("ridge", "krr", "lstm", "transformer")
VARIANTS = (("Reference", "nocar", "No CAR"), ("Reference", "carpost", "CAR after the rectifier"),
            ("Low-pass", "lp2000", "+ 2 kHz low-pass"), ("Low-pass", "lp3000", "+ 3 kHz low-pass"),
            ("Rectifier", "half", "Half-wave"), ("Rectifier", "square", "Square law"),
            ("Integrator", "tau25", "tau = 25 ms"), ("Integrator", "tau50", "tau = 50 ms"),
            ("Integrator", "tau200", "tau = 200 ms"), ("Integrator", "box", "200 ms window"))
TAUS = (25, 50, 100, 200)
TOLERANCE = ("tmis10", "tmis20")


def mark(p) -> str:
    return "" if p is None or p >= 0.05 else "***" if p < 1e-3 else "**" if p < 1e-2 else "*"


def summary(d: list, sessions: list, n_sessions: int) -> dict:
    s = stats.paired_summary(d)
    return {**s, "mark": mark(s["p"]), "d": [float(v) for v in d], "sessions": sessions, "n_sessions": n_sessions}


def reference(ds: str, s: str, c: int, dec: str, variant: str, root) -> tuple:
    """(fold-mean R2 of the reference, its feature name); the reference is None when it is required but missing."""
    if variant == "box":
        ref = f"lisa_hp{c}_boxref"
        if run.feature_path(ds, s, ref, root).exists() or run.load_result(dec, ds, s, ref, root=root) is not None:
            return run.fold_mean(dec, ds, s, ref, root), ref
    return run.fold_mean(dec, ds, s, f"lisa_hp{c}", root), f"lisa_hp{c}"


def variant_minus_lisa(ds: str, ses: list, dec: str, variant: str, root) -> dict:
    d, used, refs = [], [], {}
    for s, c in ses:
        v = run.fold_mean(dec, ds, s, f"lisa_hp{c}_{variant}", root)
        if v is None:
            continue
        r, name = reference(ds, s, c, dec, variant, root)
        if r is None:
            continue
        d.append(v - r)
        used.append(s)
        kind = "boxref" if name.endswith("_boxref") else "lisa"
        refs[kind] = refs.get(kind, 0) + 1
    return {**summary(d, used, len(ses)), "references": refs}


def tau_record(ds: str, ses: list, dec: str, root) -> dict | None:
    rows, used, missing = [], [], 0
    for s, c in ses:
        v = [run.fold_mean(dec, ds, s, f"lisa_hp{c}" if t == 100 else f"lisa_hp{c}_tau{t}", root) for t in TAUS]
        if any(x is None for x in v):
            missing += 1
            continue
        rows.append(v)
        used.append(s)
    if not rows:
        return None
    m = np.array(rows, float)
    mean = m.mean(0)
    best = np.bincount(m.argmax(1), minlength=len(TAUS))
    i100 = TAUS.index(100)
    return {"n": len(m), "missing": missing, "sessions": used, "r2": m.tolist(),
            "mean": {str(t): float(v) for t, v in zip(TAUS, mean)}, "best_tau_mean": int(TAUS[int(mean.argmax())]),
            "n_best": {str(t): int(b) for t, b in zip(TAUS, best)},
            "vs100": {str(t): summary(list(m[:, k] - m[:, i100]), used, len(ses)) for k, t in enumerate(TAUS) if t != 100}}


def collect(corners: dict | None = None, root=None, datasets=DECODED_DATASETS) -> dict:
    out = {"what": "ablation of LISA, time constant and tolerance (fold-mean R2 differences, variant minus LISA)",
           "decoders": list(NETS), "rows": [{"group": g, "variant": v, "label": lab} for g, v, lab in VARIANTS],
           "table": {}, "tau": {}, "tolerance": {}}
    for ds in datasets:
        ses = run.sessions_and_corners(ds, corners)
        out["table"][ds] = {"name": DATASET_NAMES.get(ds, ds), "n_sessions": len(ses),
                            "decoders": {dec: {v: variant_minus_lisa(ds, ses, dec, v, root) for _, v, _ in VARIANTS}
                                         for dec in NETS}}
        out["tau"][ds] = {"name": DATASET_NAMES.get(ds, ds), "n_sessions": len(ses),
                          "decoders": {dec: tau_record(ds, ses, dec, root) for dec in ALL_DECODERS}}
        out["tolerance"][ds] = {"name": DATASET_NAMES.get(ds, ds), "n_sessions": len(ses),
                                "decoders": {dec: {v: variant_minus_lisa(ds, ses, dec, v, root) for v in TOLERANCE}
                                             for dec in ALL_DECODERS}}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--corners", type=Path, help="corner table (YAML, {dataset: {session: Hz}}); default config/corners.yaml")
    ap.add_argument("--datasets", nargs="+", default=list(DECODED_DATASETS), choices=DECODED_DATASETS)
    ap.add_argument("--out", type=Path, help="output JSON; default <results>/collected/ablation.json")
    a = ap.parse_args(argv)
    corners = yaml.safe_load(a.corners.read_text()) if a.corners else None
    out = collect(corners, datasets=a.datasets)
    path = run.write_json(out, a.out or config.results("collected", "ablation.json"))
    for dec in NETS:
        print(f"--- {dec}")
        for g, v, lab in VARIANTS:
            cells = []
            for ds, r in out["table"].items():
                c = r["decoders"][dec][v]
                cells.append("--" if not c["n"] else f"{c['hl']:+.3f}{c['mark']:3s}" + ("" if c["n"] == c["n_sessions"] else
                                                                                         f"(n {c['n']}/{c['n_sessions']})"))
            print(f"  {lab:24s} " + "  ".join(f"{x:>12s}" for x in cells))
    print("wrote", path)


if __name__ == "__main__":
    main()
