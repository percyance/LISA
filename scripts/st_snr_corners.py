"""The st-SNR corner of every decoded session, and the numbers of Fig. 1.

For each session whose st-SNR sets a corner (``corner_session`` in ``config/datasets.yaml``; Methods: one per dataset for
Monkey I and Monkey N, from the session of Fig. 1; one per session for Monkeys L and Ni and for the mouse; one per rat)
the spike tracking (``scripts/st_snr_tracking.py``) and the PSD (``scripts/st_snr_psd.py``) are combined by the rule of
the paper (:func:`lisa.corners.session_snr`): local tracking median over the electrodes with at least two threshold
crossings per second, background = band power of the median PSD over every electrode at each Welch frequency, st-SNR
normalized to its maximum up to the -3 dB read limit, corners at 50 % and 30 %; LISA's corner is the 50 % corner rounded
to the nearest hertz.

Writes ``<results>/st_snr/<dataset>/<session>.json`` per measured session, ``<results>/st_snr/corners.json`` (every decoded
session's corner and the session it was measured on) and, unless ``--no-config``, the shipped table
``config/corners.yaml`` (dataset -> session -> corner in Hz). ``--fig1`` also measures the session of Fig. 1 of every
dataset (the human is not decoded) and writes ``<results>/st_snr/fig1.json``, the numbers drawn in Fig. 1 a-d (a needs
``scripts/spike_spectra.py``). Reads result files only.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import yaml

from lisa import config, corners as K, psd, spikes, tracking

DECODED = ("monkey_i", "monkey_n", "monkey_lni", "rat", "mouse")
TITLES = {"human": "Human", "monkey_i": "Monkey I", "monkey_n": "Monkey N", "monkey_lni": "Monkeys L + Ni", "rat": "Rat",
          "mouse": "Mouse"}
YAML_HEAD = ("# High-pass corner (Hz) of LISA for every decoded session: the 50 % spike-tracking SNR corner (Methods), rounded\n"
             "# to the nearest hertz; written by scripts/st_snr_corners.py. Granularity (corner_session in datasets.yaml):\n"
             "# Monkey I and Monkey N one corner per dataset (the session of Fig. 1), Monkeys L + Ni and the mouse one per\n"
             "# session, the rats one per animal.\n")


def tcr_session(dataset: str, session: str, grid: str = "standard") -> dict:
    """Tracking (threshold-crossing set), electrode mask and PSD of one session."""
    T, Tm = tracking.load_result(dataset, session, tracking.tracking_kind(grid))
    P, Pm = tracking.load_result(dataset, session, "psd")
    keep = spikes.rate_mask(T["events_per_channel"], Tm["seconds"], T["tcr_channels"])
    return {"T": T, "Tm": Tm, "P": P, "Pm": Pm, "keep": keep, "local": K.local_by_electrode(T["tcr_r_same"], T["tcr_r_off"])}


def snr_of(dataset: str, session: str) -> dict:
    d = tcr_session(dataset, session)
    r = K.session_snr(d["T"]["bands"], d["local"], d["keep"], d["P"]["freq"], d["P"]["psd"], K.PASSBAND_HZ[dataset])
    r.update(bands_hz=d["T"]["bands"], seconds=d["Tm"]["seconds"], electrodes=d["T"]["tcr_channels"][d["keep"]],
             passband_hz=K.PASSBAND_HZ[dataset], corner_hz=K.corner_hz(r["corner50_hz"]))
    return r


def fig1_column(dataset: str, session: str) -> dict:
    """The numbers of Fig. 1 a-d for one dataset, rounded and computed as in the published figure
    (:func:`lisa.corners.fig1_curves`, :func:`lisa.psd.display_bins`)."""
    d = tcr_session(dataset, session)
    T, P, Pm = d["T"], d["P"], d["Pm"]
    pb = K.band_power(P["freq"], np.median(np.asarray(P["psd"], float), 0), T["bands"])
    fc = K.fig1_curves(T["bands"], T["tcr_r_same"], T["tcr_r_off"], T["tcr_r_null"], d["keep"], pb, K.PASSBAND_HZ[dataset])
    disp = psd.display_bins(P["freq"], P["psd"])
    four = lambda v: [float(f"{x:.4g}") for x in v]  # noqa: E731
    blank = lambda v: np.where(fc["shown"], v, np.nan)  # noqa: E731
    col = {"title": TITLES[dataset], "session": session,
           "psd": {"freq_hz": np.round(disp["freq"], 2), "median": four(disp["median"]), "q25": four(disp["q25"]),
                   "q75": four(disp["q75"]), "n_channels": int(np.asarray(P["psd"]).shape[0]),
                   "seconds": round(float(Pm["seconds_read"]), 1)},
           "tracking": {"bands_hz": fc["bands_hz"], "center_hz": fc["center_hz"], "shown": fc["shown"],
                        "curves": {w: {q: blank(v) for q, v in c.items() if not (w == "null" and q != "median")}
                                   for w, c in fc["curves"].items()},
                        "local_peak": fc["local_peak"], "n_electrodes": fc["n_electrodes"],
                        "ci": f"electrode bootstrap (2000 resamples) over the {fc['n_electrodes']} electrodes with at least "
                              f"{spikes.RATE_MIN_HZ:g} threshold crossings per second",
                        "passband_hz": K.PASSBAND_HZ[dataset]},
           "snr": {"center_hz": fc["center_hz"], "snr": fc["snr"], "read_limit_hz": fc["read_limit_hz"],
                   "corner50_hz": fc["corner50_hz"], "corner30_hz": fc["corner30_hz"]}}
    try:
        U, Um = tracking.load_result(dataset, session, "units")
    except FileNotFoundError:
        print(f"  {dataset} {session}: no unit spectra (scripts/spike_spectra.py); Fig. 1 a left out")
        return col
    kept = U["kept"].astype(bool)
    E = np.asarray(U["edges_hz"], float)[kept]
    f = np.round(np.asarray(U["freq"], float), 3)
    col.update(fs=float(Um["fs"]), n_units=int(kept.sum()), freq_step_hz=float(f[1] - f[0]),
               unit_edges_hz=np.round(E, 2), ap_median_hz=np.round(np.nanmedian(E, 0), 1))
    return col


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--datasets", nargs="+", default=list(DECODED), choices=DECODED)
    ap.add_argument("--no-config", action="store_true", help="do not rewrite config/corners.yaml")
    ap.add_argument("--fig1", action="store_true", help="also the sessions and numbers of Fig. 1 (st_snr/fig1.json)")
    a = ap.parse_args(argv)
    rule = K.RULE
    done = {}

    def measure(ds, src):
        if (ds, src) not in done:
            r = snr_of(ds, src)
            done[ds, src] = r
            with open(config.results("st_snr", ds, f"{src}.json"), "w") as f:
                json.dump(tracking.jsonable({"dataset": ds, "session": src, "rule": rule, **r}), f, indent=1)
            print(f"{ds:10s} {src:48s} 50 % {r['corner50_hz']:8.2f} Hz  30 % {r['corner30_hz']:7.2f} Hz  limit "
                  f"{r['read_limit_hz']:6.0f} Hz  {r['n_electrodes']:3d} electrodes  {r['seconds']:.1f} s", flush=True)
        return done[ds, src]

    table, prov = {}, {}
    for ds in a.datasets:
        table[ds], prov[ds] = {}, {}
        for s in K.decoded_sessions(ds):
            src = K.source_session(ds, s)
            r = measure(ds, src)
            table[ds][s] = r["corner_hz"]
            prov[ds][s] = {"corner_hz": r["corner_hz"], "measured_on": src, "corner50_hz": r["corner50_hz"],
                           "corner30_hz": r["corner30_hz"], "read_limit_hz": r["read_limit_hz"]}
    fig1 = {}
    if a.fig1:
        for ds in K.FIG1_DATASETS:
            s = K.fig1_session(ds)
            r = measure(ds, s)
            fig1[ds] = {"session": s, "corner_hz": r["corner_hz"], "corner50_hz": r["corner50_hz"],
                        "corner30_hz": r["corner30_hz"], "read_limit_hz": r["read_limit_hz"]}
    with open(config.results("st_snr", "corners.json"), "w") as f:
        json.dump(tracking.jsonable({"rule": rule, "corners": prov, "fig1_sessions": fig1 or None}), f, indent=1)
    if not a.no_config:
        p = config.CONFIG / "corners.yaml"
        old = config.corners() if p.exists() else {}
        with open(p, "w") as f:
            f.write(YAML_HEAD)
            yaml.safe_dump({**old, **table}, f, sort_keys=False, default_flow_style=False)
        print(f"wrote {p}")
    if a.fig1:
        cols = {ds: fig1_column(ds, K.fig1_session(ds)) for ds in K.FIG1_DATASETS}
        with open(config.results("st_snr", "fig1.json"), "w") as f:
            json.dump(tracking.jsonable({"flim_hz": K.FLIM_HZ, "columns": cols}), f)
        for ds, c in cols.items():
            print(f"Fig. 1 {ds:9s} corner {c['snr']['corner50_hz']:.2f} Hz (30 %: {c['snr']['corner30_hz']:.2f}), limit "
                  f"{c['snr']['read_limit_hz']:.0f} Hz" + (f", {c['n_units']} units, median band {list(c['ap_median_hz'])}"
                                                           if "n_units" in c else ""))


if __name__ == "__main__":
    sys.exit(main())
