#!/usr/bin/env python3
"""TintX main tracking utility.

TintX offers a simple :class:``RunDirectory`` class that uses the ``xarray``
library to read datasets such as model output data or observational datasets.

The cell tracking as well as visualisation of cell tracks is realised through
instances of this :class:`RunDirectory` class.
"""

from tintx import config

from . import accessor  # noqa: F401  (registers ds.tint and da.tint)
from .core import HealpixTracker, RegularTracker
from .output import open_dataset, open_tracks, read_metadata, write_tracks
from .reader import RunDirectory

__all__ = [
    "HealpixTracker",
    "RegularTracker",
    "RunDirectory",
    "config",
    "open_dataset",
    "open_tracks",
    "read_metadata",
    "write_tracks",
]

from importlib.metadata import version as _version

__version__ = _version("tintx")
