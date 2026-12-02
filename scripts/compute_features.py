"""Compute LISA, its ablation variants and the baseline features of one recording session.

Writes ``<results>/features/<dataset>/<session>/<name>.npz`` and ``.json`` for every requested feature.
Feature names: ``lisa_hp<C>``, ``lisa_hp<C>_<variant>``, ``sbp``, ``esa``, ``mand``,
``tcr``, ``tcr25`` and ``<baseline>_rc``; on the command line ``lisa`` and ``lisa_<variant>`` stand for those names at
every corner given with ``--corner`` (default: the session's corner in config/corners.yaml), and ``ablations``,
``baselines``, ``rc`` and ``all`` for groups of them.

Examples::

    python scripts/compute_features.py --dataset monkey_i --session indy_20160622_01 --features all
    python scripts/compute_features.py --dataset rat --session sub-MS10_ses-Peter-MS10-170311-180956-concat --features lisa --corner 150 300 500 1000
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lisa import config, features, io  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dataset", required=True, choices=io.DATASETS)
    p.add_argument("--session", required=True)
    p.add_argument("--features", nargs="+", default=["all"], help="feature names or groups (default: all)")
    p.add_argument("--corner", nargs="+", type=float, default=None,
                   help="high-pass corner(s) of LISA in Hz (default: config/corners.yaml)")
    p.add_argument("--backend", choices=("auto", "cpu", "gpu"), default="auto")
    p.add_argument("--max-seconds", type=float, default=0.0,
                   help="use only the first seconds of the recording (quick tests; 0 = all)")
    p.add_argument("--overwrite", action="store_true", help="recompute features whose file exists")
    a = p.parse_args(argv)

    corners = a.corner
    if corners is None:
        try:
            corners = [config.corners()[a.dataset][a.session]]
        except (KeyError, FileNotFoundError, TypeError):
            if any(t.startswith("lisa") or t in ("all", "ablations") for t in a.features):
                p.error(f"no corner for {a.dataset}/{a.session} in config/corners.yaml: pass --corner")
            corners = []
    names = features.expand(a.features, corners)
    out_dir = config.results_root() / "features" / a.dataset / a.session
    if not a.overwrite:
        todo = [n for n in names if not (out_dir / f"{n}.npz").exists()]
        for n in sorted(set(names) - set(todo)):
            print(f"exists, kept: {out_dir / n}.npz", flush=True)
        names = todo
    if not names:
        return 0
    B = features.backend(a.backend)
    t0 = time.time()
    print(f"{a.dataset}/{a.session}: {len(names)} feature(s) on {features.backend_name(B)}: {' '.join(names)}",
          flush=True)
    rec = io.load(a.dataset, a.session)
    try:
        if a.max_seconds > 0:
            rec = features.truncate(rec, a.max_seconds)
        res = features.compute(rec, names, B, log=lambda s: print(s, flush=True))
        for name, r in res.items():
            if a.max_seconds > 0:
                r.meta["max_seconds"] = a.max_seconds
            path = features.save(r, a.dataset, a.session)
            print(f"wrote {path}: {r.x.shape[0]} windows x {r.x.shape[1]} channels", flush=True)
    finally:
        rec.close()
    print(f"done in {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
