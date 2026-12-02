"""Dataset readers.

``load(dataset, session)`` returns a :class:`lisa.io.base.Recording`. One module per dataset key, each defining
``load(session: str, root: pathlib.Path) -> Recording`` and ``sessions(root: pathlib.Path) -> list[str]``.

| key        | paper           | source                                                        |
|------------|-----------------|---------------------------------------------------------------|
| human      | Human           | Vanhoyland et al. 2025, figshare doi:10.6084/m9.figshare.28319411 |
| monkey_i   | Monkey I        | O'Doherty et al., Zenodo doi:10.5281/zenodo.583331            |
| monkey_n   | Monkey N        | FALCON M2, DANDI 000953                                       |
| monkey_lni | Monkeys L + Ni  | Brochier et al. 2018                                          |
| rat        | Rat             | Petersen & Buzsaki 2020, DANDI 000059                         |
| mouse      | Mouse           | Zempolich & Schneider, DANDI 001259                           |
"""
from __future__ import annotations

import importlib

from lisa import config
from lisa.io.base import Behavior, Recording, Segment, Units

DATASETS = ("human", "monkey_i", "monkey_n", "monkey_lni", "rat", "mouse")

__all__ = ["DATASETS", "Behavior", "Recording", "Segment", "Units", "load", "sessions"]


def _module(dataset: str):
    if dataset not in DATASETS:
        raise KeyError(f"unknown dataset {dataset!r}; expected one of {DATASETS}")
    return importlib.import_module(f"lisa.io.{dataset}")


def load(dataset: str, session: str, **options) -> Recording:
    """Open one session of one dataset (lazy: the broadband signal is read segment by segment).

    Keyword options are passed to the dataset's reader; every reader accepts ``span`` (``"decoding"``, the default:
    the stretch used for decoding; ``"tracking"``: the stretch used for the spike-tracking SNR; ``"recording"``: the
    whole file) and ``units`` (load the sorted units, default True).
    """
    return _module(dataset).load(session, config.data_root(dataset), **options)


def sessions(dataset: str) -> list:
    """Session names of a dataset present under its data root."""
    return list(_module(dataset).sessions(config.data_root(dataset)))
