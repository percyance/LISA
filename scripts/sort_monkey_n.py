"""Kilosort 4 spike sorting of a Monkey N session (FALCON M2 releases no sorted units).

Monkey N's sorted units in Fig. 1 a and Supplementary Fig. S1 are the clusters Kilosort 4 labels "good". The array is a
Utah array (electrodes 400 um apart), so one neuron appears on one electrode: Kilosort is given a single column of
channels 1000 um apart (wider than every spatial radius it uses), drift correction is off (``nblocks = 0``), spike
detection looks at one channel at a time (``nearest_chans = 1``) and template centers are placed one per channel
(``dmin = 1000``). Every other setting is Kilosort 4's default. The input is the raw int16 broadband of the NWB file as
stored (every sample, in file order) at the sampling rate of its timestamps (median interval of the first 2000).

Environment (separate from the main one; Kilosort pins its own dependencies): Python 3.10, kilosort 4.1.7, torch 2.8.0
(CUDA 12.8), numpy 1.26.4, scipy 1.15.3, h5py 3.16.0, pandas 2.3.3, scikit-learn 1.7.2, numba 0.65.1, tqdm 4.70.0,
psutil 7.2.2; one NVIDIA A100 40 GB. Install with ``pip install kilosort==4.1.7 h5py``. Kilosort on a GPU is not
guaranteed to give bit-identical clusters on other hardware or versions.

Output: Kilosort's files in ``--out`` (default ``<results>/sorting/monkey_n/<session>``: ``spike_times.npy``,
``spike_clusters.npy``, ``spike_templates.npy``, ``templates.npy``, ``channel_map.npy``, ``cluster_KSLabel.tsv``,
``params.py``, ...), read by :func:`lisa.io.monkey_n.load` (``sort_dir``), ``scripts/spike_spectra.py`` and
``scripts/st_snr_tracking.py --sorted``.
Example: ``python -m scripts.sort_monkey_n sub-MonkeyN-held-in-calib_ses-2020-10-19-Run1``.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import h5py
import numpy as np

PITCH_UM = 1000.0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("session", help="session name, e.g. sub-MonkeyN-held-in-calib_ses-2020-10-19-Run1")
    ap.add_argument("--nwb", default=None, help="the session's NWB file (default: found under the monkey_n data folder)")
    ap.add_argument("--out", default=None, help="Kilosort results folder")
    ap.add_argument("--keep-binary", action="store_true", help="keep the int16 binary Kilosort reads")
    a = ap.parse_args(argv)
    if a.nwb is None or a.out is None:
        from lisa import config
        from lisa.spectra import kilosort_dir
        if a.nwb is None:
            hits = sorted(glob.glob(str(config.data_root("monkey_n") / "**" / f"{a.session}_*.nwb"), recursive=True))
            assert len(hits) == 1, f"expected one NWB file for {a.session}, found {hits}"
            a.nwb = hits[0]
        if a.out is None:
            a.out = str(kilosort_dir(a.session))
    os.makedirs(a.out, exist_ok=True)
    with h5py.File(a.nwb, "r") as h:
        fb = h["acquisition/fullband"]
        X = fb["data"][:]                                              # int16, samples x channels
        ts = fb["timestamps"][:2000].astype(np.float64)
    assert X.dtype == np.int16, X.dtype
    fs = 1.0 / float(np.median(np.diff(ts)))
    T, C = X.shape
    binf = os.path.join(a.out, "broadband_int16.bin")
    if not (os.path.exists(binf) and os.path.getsize(binf) == X.nbytes):
        np.ascontiguousarray(X).tofile(binf)
    print(f"{a.session}: {T} samples x {C} channels at {fs:.6f} Hz ({T / fs:.0f} s) -> {a.out}", flush=True)
    del X

    from kilosort import run_kilosort
    probe = {"chanMap": np.arange(C), "xc": np.zeros(C), "yc": np.arange(C) * PITCH_UM, "kcoords": np.zeros(C), "n_chan": C}
    settings = {"n_chan_bin": C, "fs": fs, "nblocks": 0, "nearest_chans": 1, "dmin": PITCH_UM}
    run_kilosort(settings=settings, probe=probe, filename=binf, results_dir=a.out, data_dtype="int16")
    if not a.keep_binary:
        os.remove(binf)
    print("done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
