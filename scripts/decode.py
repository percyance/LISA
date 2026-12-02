#!/usr/bin/env python
"""Decode feature files of one dataset with the paper's protocol (five folds by trial, seed 0) and write the results.

Examples
--------
LISA at each session's own corner with the four decoders::

    python scripts/decode.py --dataset monkey_i --session all --feature lisa --decoder ridge krr lstm transformer

The corner sweep of Fig. 3a for one session::

    python scripts/decode.py --dataset monkey_n --session sub-MonkeyN-held-in-calib_ses-2020-10-19-Run1 --decoder ridge krr \\
        --feature lisa_hp150 lisa_hp200 lisa_hp300 lisa_hp400 lisa_hp500 lisa_hp600 lisa_hp800 lisa_hp1000 \\
                  lisa_hp1400 lisa_hp1700 lisa_hp2000 lisa_hp3000 lisa_hp4000

Feature names ``lisa`` and ``lisa_<variant>`` (for example ``lisa_tau50``) take the session's corner from
``config/corners.yaml``. Results: ``<results>/decoding/<decoder>/<dataset>/<session>/<feature>.json``; an existing result is
kept unless ``--overwrite``. ``--init-seed`` (networks) draws other initial weights on the same folds (results in an
``init<i>/`` subfolder); ``--smoke`` runs the first fold only with short grids or 5 epochs (results in ``smoke/``).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    import lisa  # noqa: F401
except ImportError:                                                     # run from a checkout without installing
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lisa import config  # noqa: E402
from lisa.decoding import DECODERS, run  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("--dataset", required=True, help="dataset key (monkey_i, monkey_n, monkey_lni, rat, mouse)")
    ap.add_argument("--session", nargs="+", required=True, help="session name(s), or 'all' (the sessions of config/corners.yaml)")
    ap.add_argument("--feature", nargs="+", required=True, help="feature name(s): lisa, lisa_<variant>, lisa_hp<C>[_<variant>], "
                                                                "sbp, mand, esa, tcr, tcr25, <baseline>_rc, ...")
    ap.add_argument("--decoder", nargs="+", required=True, choices=DECODERS)
    ap.add_argument("--seed", type=int, default=0, help="seed of the folds and validation draws (default 0)")
    ap.add_argument("--init-seed", type=int, default=None, help="networks: seed of the initial weights, batch order, crops and "
                                                                 "dropout (default: --seed)")
    ap.add_argument("--workers", type=int, default=1, help="networks: folds trained at the same time (separate processes)")
    ap.add_argument("--device", default=None, help="torch device for kernel ridge and the networks (default: cuda if available)")
    ap.add_argument("--smoke", action="store_true", help="first fold only, short kernel grid / 5 epochs (results in smoke/)")
    ap.add_argument("--overwrite", action="store_true", help="recompute results that exist")
    a = ap.parse_args(argv)
    sessions = [s for s, _ in run.sessions_and_corners(a.dataset)] if a.session == ["all"] else a.session
    failed = []
    for s in sessions:
        for f in a.feature:
            for dec in a.decoder:
                try:
                    run.decode_session(a.dataset, s, f, dec, seed=a.seed, init_seed=a.init_seed, workers=a.workers,
                                       device=a.device, smoke=a.smoke, overwrite=a.overwrite)
                except FileNotFoundError as e:
                    print(f"{a.dataset} {s} {f} {dec}: {e}", flush=True)
                    failed.append((s, f, dec))
    if failed:
        print(f"{len(failed)} decoding(s) without a feature file under {config.results_root() / 'features'}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
