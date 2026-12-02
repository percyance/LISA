"""Decode one feature file with one decoder and write the result; read results back for the collectors.

Input: ``<results>/features/<dataset>/<session>/<feature>.npz`` (keys ``x``, ``t_end``, ``segment``, ``trial``, ``seq``,
``y``, ``y_names``). Output: ``<results>/decoding/<decoder>/<dataset>/<session>/<feature>.json``
with the per-fold record, ``r2_per_fold``, ``r2_fold_mean`` (the value reported in the paper), ``r2_pooled``, the
hyperparameters, the seeds and the wall time. Runs with a split seed other than 0 are written to
a ``seed<s>/`` subfolder of the session, networks with an initial-weight seed other than the split seed to ``init<i>/``, and
smoke runs (first fold only, short grids or 5 epochs) to ``smoke/``.

Feature names: ``lisa`` stands for ``lisa_hp<C>`` and ``lisa_<variant>`` for ``lisa_hp<C>_<variant>``, with ``C`` the corner
of the session in ``config/corners.yaml``; every other name is used as given.
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np

from lisa import __version__, config
from lisa.decoding import DECODERS, cv


# ------------------------------------------------------------------------------------------------ names and paths
def session_corner(dataset: str, session: str, corners: dict | None = None) -> int:
    """LISA's high-pass corner (Hz) of a session from ``config/corners.yaml`` (or the table given)."""
    table = config.corners() if corners is None else corners
    try:
        return int(round(float(table[dataset][session])))
    except KeyError as e:
        raise KeyError(f"no corner for {dataset}/{session} in the corner table") from e


def resolve_feature(dataset: str, session: str, feature: str, corners: dict | None = None) -> str:
    """``lisa`` -> ``lisa_hp<C>``, ``lisa_<variant>`` -> ``lisa_hp<C>_<variant>``; other names unchanged."""
    if feature == "lisa" or (feature.startswith("lisa_") and not feature.startswith("lisa_hp")):
        c = session_corner(dataset, session, corners)
        return f"lisa_hp{c}" + feature[len("lisa"):]
    return feature


def feature_path(dataset: str, session: str, feature: str, root: Path | None = None) -> Path:
    root = config.results_root() if root is None else Path(root)
    return root / "features" / dataset / session / f"{feature}.npz"


def variant_dir(seed: int = cv.SEED, init_seed: int | None = None, smoke: bool = False) -> str:
    """Subfolder of a session for non-default runs ('' for the paper's settings)."""
    parts = (["smoke"] if smoke else []) + ([f"seed{seed}"] if seed != cv.SEED else []) \
        + ([f"init{init_seed}"] if init_seed is not None and init_seed != seed else [])
    return "/".join(parts)


def result_path(decoder: str, dataset: str, session: str, feature: str, seed: int = cv.SEED, init_seed: int | None = None,
                smoke: bool = False, root: Path | None = None) -> Path:
    root = config.results_root() if root is None else Path(root)
    d = root / "decoding" / decoder / dataset / session
    sub = variant_dir(seed, init_seed, smoke)
    return (d / sub if sub else d) / f"{feature}.json"


def load_features(path: Path) -> dict:
    """Arrays of a feature file: ``x`` float64 (n, channels), ``y`` float64 (n, d), ``seq`` (n,), ``y_names``."""
    with np.load(path, allow_pickle=False) as z:
        x = np.asarray(z["x"], np.float64)
        y = np.asarray(z["y"], np.float64)
        seq = np.asarray(z["seq"])
        names = [str(v) for v in np.atleast_1d(z["y_names"])] if "y_names" in z.files else []
    y = y.reshape(len(y), -1)
    if len(x) != len(y) or len(x) != len(seq):
        raise ValueError(f"{path}: x, y and seq differ in length ({len(x)}, {len(y)}, {len(seq)})")
    return {"x": x, "y": y, "seq": seq, "y_names": names}


# ------------------------------------------------------------------------------------------------ decoding
def decode_arrays(x: np.ndarray, y: np.ndarray, seq: np.ndarray, dataset: str, feature: str, decoder: str,
                  seed: int = cv.SEED, init_seed: int | None = None, workers: int = 1, device=None, smoke: bool = False,
                  max_epochs: int | None = None, patience: int | None = None, log=print) -> dict:
    """Decode one feature matrix with one decoder on the paper's folds; returns the result record (without file names).

    ``dataset`` selects the dataset rules of :mod:`lisa.decoding.cv` (Tukey fences for the rat, the networks' target scaling
    for the mouse); ``feature`` decides whether the fences apply (not to ``tcr*``). ``max_epochs`` and ``patience`` override
    the networks' training limits (tests only; the paper used 2000 and 20).
    """
    if decoder not in DECODERS:
        raise ValueError(f"unknown decoder {decoder!r}; expected one of {DECODERS}")
    if init_seed is not None and decoder in ("ridge", "krr") and init_seed != seed:
        raise ValueError("an initial-weight seed applies to the networks only")
    t0 = time.time()
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64).reshape(len(x), -1)
    split = cv.make_split(seq, y, seed=seed)
    k_tukey = cv.tukey_k(dataset, feature)
    yz = decoder in ("lstm", "transformer") and cv.target_zscore(dataset)
    folds = [0] if smoke else list(range(split.n_folds))
    log(f"{dataset} {feature} {decoder}: {len(split.ids)} sequences, {split.n_windows} windows, {x.shape[1]} channels, "
        f"{y.shape[1]} target dimension(s), Tukey k {k_tukey:g}" + (", target standardized" if yz else ""))
    if decoder == "ridge":
        from lisa.decoding import ridge
        p, record = ridge.decode(x, y, split, tukey_k=k_tukey, folds=folds, log=log)
        hyper = ridge.hyperparameters()
    elif decoder == "krr":
        from lisa.decoding import krr
        dev = device or krr.default_device()
        p, record = krr.decode(x, y, split, tukey_k=k_tukey, seed=seed, device=dev, smoke=smoke, log=log)
        hyper = krr.hyperparameters(smoke, dev)
    else:
        from lisa.decoding import nets
        dev = device or nets.default_device()
        init = seed if init_seed is None else init_seed
        kw = {k: v for k, v in (("max_epochs", max_epochs), ("patience", patience)) if v is not None}
        p, record = nets.decode(x, y, split, decoder, tukey_k=k_tukey, target_zscore=yz, init_seed=init, workers=workers,
                                device=dev, smoke=smoke, label=feature, log=log, **kw)
        hyper = nets.hyperparameters(decoder, init, smoke, dev)
        hyper.update({k: int(v) for k, v in kw.items() if not (smoke and k == "max_epochs")})
    sc = cv.scores(y, p, split, folds)
    for rec, r in zip(record, sc["r2_per_fold"]):
        rec["r2"] = r
    res = {"dataset": dataset, "feature": feature, "decoder": decoder, "seed": int(seed),
           **({"init_seed": int(seed if init_seed is None else init_seed)} if decoder in ("lstm", "transformer") else {}),
           "smoke": bool(smoke), "n_channels": int(x.shape[1]), "n_sequences": int(len(split.ids)),
           "n_windows": int(split.n_windows), "n_targets": int(y.shape[1]),
           "protocol": {"n_folds": cv.N_FOLDS, "val_frac": cv.VAL_FRAC, "split_seed": int(seed),
                        "min_windows_per_sequence": cv.MIN_WINDOWS, "folds_run": folds},
           "preprocessing": {"tukey_k": k_tukey, "target_zscore": bool(yz),
                             "inputs": ("session mean removed, then " if decoder in ("lstm", "transformer") else "")
                             + "standardized per fold on the fitting windows"},
           "hyperparameters": hyper, **sc, "folds": record, "wall_s": round(time.time() - t0, 2)}
    log(f"{dataset} {feature} {decoder}: R2 fold mean {res['r2_fold_mean']:+.4f}, pooled {res['r2_pooled']:+.4f} "
        f"({res['wall_s']:.0f} s)")
    return res


def decode_session(dataset: str, session: str, feature: str, decoder: str, seed: int = cv.SEED,
                   init_seed: int | None = None, workers: int = 1, device=None, smoke: bool = False,
                   overwrite: bool = False, corners: dict | None = None, log=print) -> dict | None:
    """Decode ``<results>/features/<dataset>/<session>/<feature>.npz`` and write the result JSON.

    Returns the result, or None when the result exists and ``overwrite`` is False.
    """
    feature = resolve_feature(dataset, session, feature, corners)
    init = None if decoder in ("ridge", "krr") else init_seed
    out = result_path(decoder, dataset, session, feature, seed, init, smoke)
    if out.exists() and not overwrite:
        log(f"{out} exists, skipped")
        return None
    src = feature_path(dataset, session, feature)
    d = load_features(src)
    res = decode_arrays(d["x"], d["y"], d["seq"], dataset, feature, decoder, seed=seed, init_seed=init, workers=workers,
                        device=device, smoke=smoke, log=log)
    res = {"session": session, **res, "target_names": d["y_names"],
           "feature_file": str(src.relative_to(config.results_root())), "versions": _versions()}
    write_json(res, out)
    log(f"wrote {out}")
    return res


def _versions() -> dict:
    from importlib import metadata
    out = {"lisa": __version__, "python": platform.python_version()}
    for pkg in ("numpy", "scipy", "torch"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


# ------------------------------------------------------------------------------------------------ reading results back
def load_result(decoder: str, dataset: str, session: str, feature: str, seed: int = cv.SEED,
                init_seed: int | None = None, root: Path | None = None) -> dict | None:
    """A result file as a dict, or None when it does not exist."""
    p = result_path(decoder, dataset, session, feature, seed, init_seed, root=root)
    if not p.exists():
        return None
    with open(p) as f:
        return json.load(f)


def fold_mean(decoder: str, dataset: str, session: str, feature: str, root: Path | None = None) -> float | None:
    """``r2_fold_mean`` of a result (paper's settings), or None when it does not exist."""
    r = load_result(decoder, dataset, session, feature, root=root)
    if r is None:
        return None
    if r.get("smoke"):
        raise ValueError(f"{decoder}/{dataset}/{session}/{feature}: a smoke result is not a decoding result")
    return float(r["r2_fold_mean"])


def sessions_and_corners(dataset: str, corners: dict | None = None) -> list:
    """[(session, corner_hz)] of a decoded dataset from the corner table, sorted by session name."""
    table = config.corners() if corners is None else corners
    if dataset not in table:
        raise KeyError(f"dataset {dataset!r} not in the corner table")
    return sorted((str(s), int(round(float(c)))) for s, c in table[dataset].items())


def write_json(obj: dict, path: Path) -> Path:
    """Write ``obj`` as JSON (parent folders created; written to a temporary file, then renamed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    tmp.replace(path)
    return path
