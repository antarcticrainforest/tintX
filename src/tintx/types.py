"""Collection of all type definitions used for type hinting."""

from __future__ import annotations

from typing import NamedTuple

import cftime
import numpy as np
import xarray as xr
from typing_extensions import TypedDict


class SearchPredictType(TypedDict):
    x1: int
    x2: int
    y1: int
    y2: int
    center_pred: np.ndarray
    valid: bool


"""Type to store predictions for the objects in the next time step."""


class ObjectPropType(TypedDict):
    id1: list[int]
    center: list[float]
    grid_x: list[float]
    grid_y: list[float]
    area: list[float]
    field_max: list[float]
    field_mean: list[float]
    lon: list[float]
    lat: list[float]
    isolated: np.ndarray
    ok_items: list[bool]
    geometry: list[dict]


class CurrentObjectType(TypedDict):
    id1: np.ndarray
    uid: np.ndarray
    id2: np.ndarray
    obs_num: np.ndarray
    origin: np.ndarray


"""Parameter type describing properties of a tracked object."""


class ConfigType(TypedDict):
    FIELD_THRESH: float
    ISO_THRESH: float
    ISO_SMOOTH: float
    MIN_SIZE: float
    FLOW_MARGIN: float
    MAX_DISPARITY: float
    MAX_FLOW_MAG: float
    MAX_SHIFT_DISP: float
    SEARCH_MARGIN: float
    GS_ALT: float


"""The Parameter type defines the default values and types of the tint
tracking tuning parameters."""


class GridType(NamedTuple):
    x: xr.DataArray
    y: xr.DataArray
    lon: xr.DataArray
    lat: xr.DataArray
    time: np.datetime64 | cftime.datetime
    data: np.ma.core.MaskedArray


"""Type that describes the grid/time/data information for a time step."""
