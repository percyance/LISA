"""Whole-session replay, step 3: stitch the board readings of every file into one series per channel, compare them with
software LISA, and write both as feature files for the decoders (Fig. 5d, g and h).

Per channel and file (replay_run.py captures, replay_pack.py plan): the capture is aligned to the file's software
reference (benchlib.align at 1 ms resolution, as compare.py), its readings inside the file's own stretch are placed on
the session's sample clock, and at the end of every decoding window of the session (the window grid of a LISA feature
file of the session, --like) the nearest reading is taken and referred to the electrode (volts / nominal gain, uV).
Beside it the software arm: LISA of the packed channel at the board's corner (causal high-pass, rectifier, RC from zero
at the session start) read at the same window ends.

Per channel the report gives the Pearson r between board and software over the windows that end after the first
--skip-s seconds of the session (whole 20 ms blocks), the least-squares slope of board on software, the mean offset,
the s.d. of the software reference at J6 over the readings used (s, pooled over the files), the s.d. of the readings
taken before each file started (generator connected, output at 0 V; sigma, pooled), and the correlation this noise
alone allows, s / sqrt(s^2 + sigma^2) (Fig. 5d).

Both arms then pass through the 12-bit converter of LISA (benchlib.convert: fixed 164.4 uV full scale, running Tukey
fences, k = 3) and are written next to the --like file, with its window grid, trials and behavior (the format of
the feature files of scripts/compute_features.py):
  bench_board_hp<C>.npz/.json   the board readings
  bench_soft_hp<C>.npz/.json    software LISA of the same samples
where C is the corner in Hz rounded to an integer. Feature files are written only when every channel was stitched.

  python hardware/bench/replay_stitch.py --pack pack/indy_20160927_06 --runs runs/indy_20160927_06 \
      --dataset monkey_i --like lisa_hp511 --report runs/indy_20160927_06/stitch_report.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np

import benchlib as bl

BLOCK_S = 0.020               # converter step of LISA (one reading per 20 ms)


def window_end_samples(t_end: np.ndarray, t0: float, fs: float, n: int) -> np.ndarray:
    """0-based index of the last sample of every window, from window end times on the recording clock."""
    return np.clip(np.round((np.asarray(t_end, np.float64) - t0) * fs).astype(np.int64) - 1, 0, n - 1)


def after_span(idx: np.ndarray, fs: float, n: int, skip_s: float) -> np.ndarray:
    """Windows ending after the first ``skip_s`` seconds of the session, counted in whole 20 ms blocks."""
    if skip_s <= 0:
        return np.ones(len(idx), bool)
    b = max(1, int(round(BLOCK_S * fs)))
    span = min(int(round(skip_s * fs / b)), -(-n // b)) * b
    return idx + 1 > span


def stitch_channel(x_uv: np.ndarray, fs: float, files: list, capture_paths: list, idx: np.ndarray, board: bl.Board,
                   reading_hz: int, up: int = bl.UPSAMPLE) -> dict:
    """Board and software arms of one channel at the window ends ``idx``, with per-file statistics.

    ``x_uv``: the packed channel; ``files``: ``(a, b, a0, b0)`` per file; ``capture_paths``: one capture per file.
    """
    step = 1000 // reading_hz
    soft = bl.software_lisa(x_uv, fs, board.corner_hz, board.tau_s)[idx]
    times, volts, stats = [], [], []
    for (a, b, a0, b0), path in zip(files, capture_paths):
        pb = bl.playback_signal(x_uv[a0:b0], fs, up)
        ref = bl.reference_ms(pb, board)
        v = bl.read_capture(path).volts
        score, p, j0 = bl.align(v, ref, step)
        t, j, ok = bl.aligned_times(len(ref), len(v), p, j0, step)
        sess = (t - pb.data_start_s) * fs + a0                    # session sample clock (samples since the start)
        keep = ok & (sess >= a) & (sess < b)
        times.append(sess[keep])
        volts.append(v[j[keep]])
        ref_mv, got_mv = ref[p::step][keep] * 1e3, v[j[keep]] * 1e3
        idle = v[:max(j0, 0)] * 1e3
        stats.append({"capture": os.path.basename(path), "alignment_r": score, "phase_ms": int(p),
                      "start_index": int(j0), "n": int(keep.sum()),
                      "r": float(np.corrcoef(ref_mv, got_mv)[0, 1]) if keep.sum() > 2 else None,
                      "lisa_sd_mv": float(ref_mv.std()), "idle_n": int(len(idle)),
                      "idle_mean_mv": float(idle.mean()) if len(idle) else None,
                      "idle_sd_mv": float(idle.std()) if len(idle) else None})
    tt, vv = np.concatenate(times), np.concatenate(volts)
    o = np.argsort(tt, kind="stable")
    tt, vv = tt[o], vv[o]
    jn = bl.nearest(tt, idx + 1)
    return {"board_uv": vv[jn] / board.gain * 1e6, "software_uv": soft, "files": stats,
            "max_time_offset_ms": float(np.max(np.abs(tt[jn] - idx - 1)) / fs * 1e3)}


def channel_summary(res: dict, use: np.ndarray) -> dict:
    """Board against software over the windows ``use``, and the noise-limited correlation."""
    bd, sw = res["board_uv"][use], res["software_uv"][use]
    st = res["files"]
    s = bl.pooled_sd([f["lisa_sd_mv"] for f in st], [f["n"] for f in st])
    with_idle = [f for f in st if f["idle_n"] > 1]
    sigma = bl.pooled_sd([f["idle_sd_mv"] for f in with_idle], [f["idle_n"] for f in with_idle]) if with_idle else None
    return {"r": float(np.corrcoef(bd, sw)[0, 1]), "slope": float(np.polyfit(sw, bd, 1)[0]),
            "mean_offset_uv": float((bd - sw).mean()), "worst_alignment_r": float(min(f["alignment_r"] for f in st)),
            "max_time_offset_ms": res["max_time_offset_ms"], "lisa_sd_mv": s, "idle_sd_mv": sigma,
            "r_noise_limit": float(s / np.hypot(s, sigma)) if sigma is not None else None,
            "n_files": len(st), "n_readings": int(sum(f["n"] for f in st))}


def write_feature(path: str, values_uv: np.ndarray, like: dict, like_meta: dict, extra: dict, use: np.ndarray) -> None:
    """Converted arm as a feature file with the window grid, trials and behavior of the --like file."""
    x, clipped = bl.convert(values_uv)
    np.savez_compressed(path + ".npz", x=x, **{k: v for k, v in like.items() if k != "x"})
    meta = dict(like_meta)
    meta.update(extra, converter={"bits": bl.circuit.LISA_BITS, "full_scale_uv": bl.circuit.LISA_FULL_SCALE_UV,
                                  "tukey_k": 3.0, "running_fences": True},
                clipped_fraction=float(clipped[use].mean()), n_windows=int(len(x)), n_channels=int(x.shape[1]))
    bl.save_json(path + ".json", meta)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--runs", required=True, help="run folder of replay_run.py")
    ap.add_argument("--dataset", required=True, help="dataset key (folder of the feature files)")
    ap.add_argument("--like", required=True, help="feature file of the session whose windows are used (e.g. lisa_hp511)")
    ap.add_argument("--features-dir", help="folder of the --like file and of the output (default "
                                           "<results>/features/<dataset>/<session>)")
    ap.add_argument("--reading-hz", type=int, default=50, choices=(50, 100), help="reading rate of the firmware")
    ap.add_argument("--channels", default="", help='channels to stitch, e.g. "0,71" (default every one captured)')
    ap.add_argument("--skip-s", type=float, default=60.0, help="session start left out of the per-channel r (s)")
    ap.add_argument("--report", help="report JSON (default <runs>/stitch_report.json)")
    bl.add_board_arguments(ap)
    a = ap.parse_args()
    board = bl.board_from_args(a)
    with open(os.path.join(a.pack, "meta.json")) as f:
        meta = json.load(f)
    with open(os.path.join(a.runs, "plan.json")) as f:
        plan = json.load(f)
    files = [tuple(f) for f in plan.get("files", plan.get("segments", []))]
    session, fs, n = meta["session"], float(meta["fs"]), int(meta["n"])
    if a.features_dir:
        fdir = a.features_dir
    else:
        from lisa import config
        fdir = str(config.results_root() / "features" / a.dataset / session)
    with np.load(os.path.join(fdir, a.like + ".npz"), allow_pickle=False) as z:
        like = {k: z[k] for k in z.files}
    like_json = os.path.join(fdir, a.like + ".json")
    like_meta = {}
    if os.path.exists(like_json):
        with open(like_json) as f:
            like_meta = json.load(f)
    idx = window_end_samples(like["t_end"], meta["t0"], fs, n)
    use = after_span(idx, fs, n, a.skip_s)
    if a.channels:
        chans = [int(c) for c in a.channels.split(",")]
    else:
        chans = sorted(int(m.group(1)) for p in glob.glob(os.path.join(a.runs, "ch*_seg000.csv"))
                       if (m := re.search(r"ch(\d+)_seg000\.csv$", p)))
    n_ch = int(meta["n_channels"])
    bd = np.full((len(idx), n_ch), np.nan)
    sw = np.full((len(idx), n_ch), np.nan)
    report = {"session": session, "dataset": a.dataset, "like": a.like, "board": board.describe(),
              "reading_hz": a.reading_hz, "skip_s": a.skip_s, "n_windows": int(len(idx)),
              "n_windows_used": int(use.sum()), "channels": {}, "files": {}}
    for c in chans:
        x = np.load(os.path.join(a.pack, f"ch{c:02d}.npy"), mmap_mode="r")
        paths = [os.path.join(a.runs, f"ch{c:02d}_seg{s:03d}.csv") for s in range(len(files))]
        res = stitch_channel(np.asarray(x), fs, files, paths, idx, board, a.reading_hz, plan.get("upsample", bl.UPSAMPLE))
        bd[:, c], sw[:, c] = res["board_uv"], res["software_uv"]
        report["channels"][str(c)] = cs = channel_summary(res, use)
        report["files"][str(c)] = res["files"]
        print(f"ch{c:02d}: r {cs['r']:.4f} (noise limit {cs['r_noise_limit']:.4f}), slope {cs['slope']:.3f}, "
              f"alignment >= {cs['worst_alignment_r']:.4f}, nearest reading within {cs['max_time_offset_ms']:.1f} ms",
              flush=True)
    ch = report["channels"].values()
    r = np.array([v["r"] for v in ch])
    lim = np.array([v["r_noise_limit"] for v in ch if v["r_noise_limit"] is not None])
    sd = np.array([v["lisa_sd_mv"] for v in ch])
    idle = np.array([v["idle_sd_mv"] for v in ch if v["idle_sd_mv"] is not None])
    report["summary"] = {"n_channels": int(len(r)), "r_median": float(np.median(r)), "r_min": float(r.min()),
                         "r_max": float(r.max()), "idle_sd_mv_median": float(np.median(idle)) if len(idle) else None,
                         "lisa_sd_mv": {"min": float(sd.min()), "median": float(np.median(sd)), "max": float(sd.max())},
                         "r_minus_noise_limit_median": float(np.median(r[:len(lim)] - lim)) if len(lim) == len(r) else None}
    corner = int(round(board.corner_hz))
    if len(chans) == n_ch and not np.isnan(bd).any():
        extra = {"dataset": a.dataset, "session": session, "corner_hz": board.corner_hz, "board": board.describe(),
                 "reading_hz": a.reading_hz, "window_grid_from": a.like}
        names = {"board": f"bench_board_hp{corner}", "software": f"bench_soft_hp{corner}"}
        write_feature(os.path.join(fdir, names["board"]), bd, like, like_meta,
                      dict(extra, name=names["board"], arm="board readings, nearest reading to each window end"), use)
        write_feature(os.path.join(fdir, names["software"]), sw, like, like_meta,
                      dict(extra, name=names["software"], arm="software LISA of the replayed samples"), use)
        report["features"] = names
        print(f"wrote {names['board']} and {names['software']} in {fdir}")
    else:
        print(f"{len(chans)} of {n_ch} channels stitched: no feature files written")
    out = a.report or os.path.join(a.runs, "stitch_report.json")
    bl.save_json(out, report)
    print(f"{len(r)} channels: r median {np.median(r):.4f}, min {r.min():.4f}; wrote {out}")


if __name__ == "__main__":
    main()
