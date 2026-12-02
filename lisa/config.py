"""Paths and shipped configuration tables.

Paths are read from ``config/paths.yaml`` at the repository root (as shipped: ``data/<dataset>`` and ``results`` inside
the repository), or from the YAML file named by the environment variable ``LISA_PATHS``. Relative paths are taken from
the repository folder. The shipped tables ``config/datasets.yaml``
(sessions and decoded variables of every dataset) and ``config/corners.yaml`` (the high-pass corner used for every
decoded session) are read with :func:`datasets` and :func:`corners`.
"""
from __future__ import annotations

import functools
import os
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
CONFIG = REPO / "config"


@functools.lru_cache(maxsize=None)
def _paths() -> dict:
    p = Path(os.environ.get("LISA_PATHS") or CONFIG / "paths.yaml")
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found: it names the data folder of each dataset and the results folder (see README.md)")
    with open(p) as f:
        return yaml.safe_load(f) or {}


def _folder(value) -> Path:
    """A folder of the paths file: ``~`` expanded, a relative path taken from the repository folder."""
    p = Path(value).expanduser()
    return p if p.is_absolute() else REPO / p


def data_root(dataset: str) -> Path:
    """Folder holding the downloaded files of ``dataset``."""
    try:
        return _folder(_paths()["data"][dataset])
    except KeyError as e:
        raise KeyError(f"no data folder for {dataset!r} in paths.yaml") from e


def results_root() -> Path:
    """Folder below which every computed output is written."""
    return _folder(_paths()["results"])


def results(*parts: str) -> Path:
    """``results_root() / parts...``, with the parent folders created."""
    p = results_root().joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


@functools.lru_cache(maxsize=None)
def _table(name: str) -> dict:
    with open(CONFIG / name) as f:
        return yaml.safe_load(f) or {}


def datasets() -> dict:
    """Parsed ``config/datasets.yaml``."""
    return _table("datasets.yaml")


def corners() -> dict:
    """Parsed ``config/corners.yaml``: ``{dataset: {session: corner_hz}}``."""
    return _table("corners.yaml")
