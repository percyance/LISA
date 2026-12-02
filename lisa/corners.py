"""The spike-tracking SNR (st-SNR), its read limit and the high-pass corner of LISA.

Methods, "Spike-tracking signal-to-noise ratio". With T_b the local spike tracking of band b (the median over the
electrodes with at least two threshold crossings per second of T_{c,b}, :mod:`lisa.tracking`) and G_b the background
power of band b (the geometric mean, over the Welch frequencies inside the band, of the median power spectral density
across electrodes at every frequency, :mod:`lisa.psd`; a band without a Welch frequency takes the log-log interpolation at
its center),

    st-SNR_b = (T_b / sqrt(G_b)) / max_{b': f_b' <= f_lim} (T_b' / sqrt(G_b')),

where f_b is the center of band b (geometric mean of its edges). Bands with T_b <= 0, or outside the recording's passband
or 100 Hz - 12 kHz, are left out. The read limit f_lim: starting from the band with the largest T_b and moving up,
the last band of the contiguous run in which G_b stays at or above half its value at that band (-3 dB); bands without a
value neither end the run nor count as its last band. The corner is the lowest frequency at which the st-SNR reaches
half its maximum,

    f_c = min{ f <= f_lim : st-SNR(f) >= 0.5 },

with st-SNR(f) interpolated log-log between band centers (and the 30 % level likewise). LISA uses ``round(f_c)`` Hz.

Corner granularity (Methods): one corner per dataset for Monkey I and Monkey N (the session of Fig. 1), one per session
for Monkeys L and Ni and for the mouse, and one per rat, used for all of the rat's sessions (:func:`source_session`).
"""
from __future__ import annotations

import numpy as np

FLIM_HZ = (100.0, 12000.0)        # bands outside this range are left out of the st-SNR
CORNER_FRAC = 0.5                 # the corner: first crossing of half the maximum
LOWER_FRAC = 0.3                  # the lower level drawn in Fig. 1 d (and Fig. 3 a)
READ_LIMIT_FRAC = 0.5             # background power -3 dB below its value at the band of maximum tracking
NBOOT_ELECTRODES = 1000           # bootstrap resamples of a session's electrodes (Supplementary Fig. S2)
NBOOT_CURVES = 2000               # electrode bootstrap of the tracking curves of Fig. 1 c (95 % interval)
RULE = ("st-SNR_b = T_b / sqrt(G_b), normalized to its maximum at or below the read limit; T_b = median, over the electrodes "
        "with >= 2 threshold crossings per second, of the local tracking r_same - r_off (mean |x_b| in 200 ms windows); "
        "G_b = geometric mean over the band of the median PSD across electrodes at every Welch frequency; bands with "
        "T_b <= 0 or outside the passband and 100 Hz - 12 kHz left out; read limit = last band of the contiguous run "
        "upwards from the band of largest T_b with G_b >= G / 2 there; corners = first crossing of 0.5 (0.3) from the low "
        "side up to the read limit, log-log interpolation; LISA's corner = the 50 % corner rounded to the nearest hertz")

# The recording's analogue passband (Hz), the band limits the st-SNR may use besides 100 Hz - 12 kHz:
# Blackrock Cerebus front end 0.3 Hz - 7.5 kHz (human, Monkey N, Monkeys L and Ni); the 7.5 kHz anti-alias low-pass of the
# TDT amplifier (Monkey I; no analogue high-pass documented); Intan wideband at 20 kHz (rat, to Nyquist); Open Ephys
# acquisition board at 30 kHz (mouse, to Nyquist).
PASSBAND_HZ = {
    "human": (0.3, 7500.0),
    "monkey_i": (0.0, 7500.0),
    "monkey_n": (0.3, 7500.0),
    "monkey_lni": (0.3, 7500.0),
    "rat": (0.0, 10000.0),
    "mouse": (0.0, 15000.0),
}

# Datasets of Fig. 1 (and Supplementary Fig. S1), in the order of the figure.
FIG1_DATASETS = ("human", "monkey_i", "monkey_n", "rat", "mouse")


def fig1_session(dataset: str) -> str:
    """The session of Fig. 1 of a dataset (``fig1_session`` in ``config/datasets.yaml``)."""
    from lisa import config
    return config.datasets()[dataset]["fig1_session"]


def decoded_sessions(dataset: str) -> list:
    """The decoded sessions of a dataset (``sessions`` in ``config/datasets.yaml``)."""
    from lisa import config
    return list(config.datasets()[dataset].get("sessions") or [])


def source_session(dataset: str, session: str) -> str:
    """The session whose st-SNR sets the corner of ``session`` (``corner_session`` in ``config/datasets.yaml``): the
    session of Fig. 1 for Monkey I and Monkey N, the session itself for Monkeys L + Ni and the mouse, and per rat its
    first session with a valid st-SNR (rat MS21's first session has a threshold-crossing set dominated by events shared
    across the array, peak local tracking 0.10, so its corner comes from its second session)."""
    from lisa import config
    return config.datasets()[dataset]["corner_session"][session]


# ------------------------------------------------------------------------------------------------------------------
# arithmetic of the st-SNR
# ------------------------------------------------------------------------------------------------------------------
def centers(bands) -> np.ndarray:
    """Band centers, the geometric mean of the edges."""
    b = np.asarray(bands, float)
    return np.sqrt(b[:, 0] * b[:, 1])


def band_power(freq, psd, bands) -> np.ndarray:
    """Geometric mean of a spectrum over the frequencies inside each band; an empty band takes the log-log
    interpolation of the spectrum at its center."""
    f, P, bands = np.asarray(freq, float), np.asarray(psd, float), np.asarray(bands, float)
    ok = f > 0
    out = []
    for lo, hi in bands:
        m = (f >= lo) & (f <= hi)
        out.append(np.exp(np.mean(np.log(P[m]))) if m.any()
                   else np.exp(np.interp(np.log(np.sqrt(lo * hi)), np.log(f[ok]), np.log(P[ok]))))
    return np.array(out)


def snr_ratio(bands, tracking, background, passband, flim=FLIM_HZ) -> tuple:
    """T_b / sqrt(G_b), scaled to its maximum over all bands; NaN for bands outside the passband and ``flim`` and for
    bands with T_b <= 0. Returns (ratio, inside)."""
    bands, tracking = np.asarray(bands, float), np.asarray(tracking, float)
    inside = (bands[:, 0] >= max(passband[0], flim[0])) & (bands[:, 1] <= min(passband[1], flim[1]))
    use = inside & (tracking > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(use, tracking / np.sqrt(np.asarray(background, float)), np.nan)
    return r / np.nanmax(r), inside


def read_limit(center, tracking, background, frac: float = READ_LIMIT_FRAC) -> float:
    """f_lim: from the band of largest tracking upwards, the last band of the contiguous run whose background is at
    or above ``frac`` times the background there; bands without a value (NaN) neither end the run nor count."""
    cx, loc, pb = (np.asarray(v, float) for v in (center, tracking, background))
    ok = np.isfinite(loc) & np.isfinite(pb)
    i = int(np.nanargmax(np.where(ok, loc, np.nan)))
    last = i
    for j in range(i + 1, len(cx)):
        if ok[j]:
            if pb[j] < frac * pb[i]:
                break
            last = j
    return float(cx[last])


def corner(bands, y, frac: float) -> float:
    """Coming from the low side, the frequency where ``y`` first reaches ``frac`` (log-log interpolation between band
    centers); NaN-valued bands are left out; NaN when the level is never reached before the maximum."""
    cx = centers(bands)
    y = np.array([np.nan if v is None else v for v in y], float)
    ok = np.isfinite(y)
    cx, y = cx[ok], y[ok]
    for i in range(int(np.argmax(y)) + 1):
        if y[i] >= frac:
            if i == 0:
                return float(cx[0])
            t = (np.log(frac) - np.log(y[i - 1])) / (np.log(y[i]) - np.log(y[i - 1]))
            return float(np.exp(np.log(cx[i - 1]) + t * (np.log(cx[i]) - np.log(cx[i - 1]))))
    return float("nan")


def limited(center, tracking, ratio, background) -> tuple:
    """Scale ``ratio`` to its maximum at or below the read limit; read the 50 % and 30 % corners below the limit.

    Returns (scaled ratio over all bands, f_lim, corner 50 %, corner 30 %)."""
    c, ratio = np.asarray(center, float), np.asarray(ratio, float)
    top = read_limit(c, tracking, background)
    y = ratio / np.nanmax(np.where(c <= top, ratio, np.nan))
    capped = np.where(c <= top, y, np.nan)
    cc = np.column_stack([c, c])
    return y, top, corner(cc, capped, CORNER_FRAC), corner(cc, capped, LOWER_FRAC)


def st_snr(bands, local, background, passband, flim=FLIM_HZ) -> dict:
    """The st-SNR of one session from its median local tracking ``local`` and band background power ``background``."""
    b = np.asarray(bands, float)
    loc = np.asarray(local, float)
    pb = np.asarray(background, float)
    snr, inside = snr_ratio(b, loc, pb, passband, flim)
    cx = centers(b)
    v = np.isfinite(snr)
    y, top, k50, k30 = limited(cx, np.where(v, loc, np.nan), snr, np.where(v, pb, np.nan))
    return {"center_hz": cx, "local": loc, "background": pb, "inside": inside, "snr": np.asarray(y, float),
            "read_limit_hz": top, "corner50_hz": k50, "corner30_hz": k30}


def local_by_electrode(r_same, r_off) -> np.ndarray:
    """Local tracking T_{c,b} = r_same - r_off, electrodes x bands."""
    return (np.asarray(r_same, float) - np.asarray(r_off, float)).T


def session_snr(bands, local_el, keep, freq, psd, passband, flim=FLIM_HZ) -> dict:
    """The paper's rule on one session: T_b = median over the kept electrodes (``keep``, boolean over the rows of
    ``local_el``), G_b = band power of the median PSD over every channel at each Welch frequency."""
    b = np.asarray(bands, float)
    M = np.asarray(local_el, float)
    pb = band_power(freq, np.median(np.asarray(psd, float), 0), b)
    out = st_snr(b, np.median(M[np.asarray(keep, bool)], 0), pb, passband, flim)
    out["n_electrodes"] = int(np.asarray(keep, bool).sum())
    return out


def corner_hz(value: float) -> int:
    """The corner LISA uses: the st-SNR corner rounded to the nearest hertz (Python's round)."""
    return int(round(float(value)))


def bootstrap_corner(bands, local_el, rows, background, passband, nboot: int, rng: np.random.Generator,
                     flim=FLIM_HZ) -> np.ndarray:
    """50 % corners of ``nboot`` resamples (with replacement) of the electrodes ``rows`` (indices into ``local_el``);
    resamples without a corner are dropped. ``rng`` is advanced in place (one generator across sessions)."""
    b = np.asarray(bands, float)
    M = np.asarray(local_el, float)
    rows = np.asarray(rows)
    out = []
    for _ in range(nboot):
        pick = rng.choice(rows, size=len(rows), replace=True)
        k = st_snr(b, np.median(M[pick], 0), background, passband, flim)["corner50_hz"]
        if k is not None and np.isfinite(k):
            out.append(k)
    return np.array(out)


# ------------------------------------------------------------------------------------------------------------------
# Fig. 1 c, d as published
# ------------------------------------------------------------------------------------------------------------------
def boot_median_ci(m: np.ndarray, rng: np.random.Generator, nboot: int = NBOOT_CURVES) -> tuple:
    """Median over rows of ``m`` (electrodes x bands) and its bootstrap 95 % interval (rows resampled)."""
    idx = rng.integers(0, len(m), (nboot, len(m)))
    if np.isnan(m).any():
        b = np.nanmedian(m[idx], axis=1)
        return np.nanmedian(m, 0), np.nanpercentile(b, 2.5, 0), np.nanpercentile(b, 97.5, 0)
    b = np.median(m[idx], axis=1)
    return np.median(m, 0), np.percentile(b, 2.5, 0), np.percentile(b, 97.5, 0)


def fig1_curves(bands, r_same, r_off, r_null, keep, background, passband, flim=FLIM_HZ) -> dict:
    """The tracking curves and st-SNR of Fig. 1 c, d as the published figure computed them.

    Curves: median over the kept electrodes with an electrode-bootstrap 95 % interval (2000 resamples, one generator
    seeded 0, in the order own, other, shifted, local), rounded to 4 decimals. The displayed st-SNR and its corners are
    computed from these rounded medians, with band edges and centers rounded to 0.01 Hz (the background from the exact
    bands); they differ from :func:`session_snr` by less than 0.1 Hz (the integer corners are the same).
    """
    b = np.asarray(bands, float)
    keep = np.asarray(keep, bool)
    per = {"same": np.asarray(r_same, float).T, "off": np.asarray(r_off, float).T, "null": np.asarray(r_null, float).T}
    per["local"] = per["same"] - per["off"]
    rng = np.random.default_rng(0)
    curves = {}
    for w in ("same", "off", "null", "local"):
        med, lo, hi = boot_median_ci(per[w][keep], rng)
        curves[w] = {"median": np.round(med, 4), "ci_lo": np.round(lo, 4), "ci_hi": np.round(hi, 4)}
    b_r = b.round(2)
    cx_r = centers(b).round(2)
    loc_r = curves["local"]["median"]
    pb = np.asarray(background, float)
    snr, _ = snr_ratio(b_r, loc_r, pb, passband, flim)
    v = np.isfinite(snr)
    top = read_limit(cx_r, np.where(v, loc_r, np.nan), np.where(v, pb, np.nan))
    snr = snr / np.nanmax(np.where(cx_r <= top, snr, np.nan))
    cap = np.where(cx_r <= top, snr, np.nan)
    vis = np.flatnonzero((cx_r >= flim[0]) & (cx_r <= flim[1]))
    shown = np.isin(np.arange(len(cx_r)), np.arange(max(vis[0] - 1, 0), min(vis[-1] + 2, len(cx_r))))
    m_loc = np.where(shown, loc_r, np.nan)
    k_loc = int(np.nanargmax(m_loc))
    return {"bands_hz": b_r, "center_hz": cx_r, "shown": shown, "curves": curves, "n_electrodes": int(keep.sum()),
            "local_peak": {"center_hz": float(cx_r[k_loc]), "r": float(m_loc[k_loc])},
            "snr": snr, "read_limit_hz": top, "corner50_hz": corner(b_r, cap, CORNER_FRAC),
            "corner30_hz": corner(b_r, cap, LOWER_FRAC)}
