"""Collection of all type definitions used for type hinting."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import NamedTuple, NotRequired, TypeAlias

import cftime
import numpy as np
import numpy.typing as npt
import xarray as xr
from shapely.geometry.base import BaseGeometry
from typing_extensions import TypedDict

# Aliases as strings: numpy < 2.6 cannot subscript its scalar types at run time.
Datetime64: TypeAlias = "np.datetime64[date | int | None]"
"""A numpy datetime64 of any unit."""
Timedelta64: TypeAlias = "np.timedelta64[timedelta | int | None]"
"""A numpy timedelta64 of any unit."""
ObjectArray: TypeAlias = "npt.NDArray[np.object_[object]]"
"""Array of Python objects (e.g. cftime dates)."""
ObjId = int | float | np.int32 | np.int64
"""Label of an object in a frame."""
FloatArray = npt.NDArray[np.float64]
"""Array of float64 values (coordinates, shifts, cell sizes)."""
FieldArray = npt.NDArray[np.float32 | np.float64]
"""Array of the tracked field (float32 or float64)."""
MaskedField: TypeAlias = (
    "np.ma.MaskedArray[tuple[int, ...], np.dtype[np.float32 | np.float64]]"
)
"""Masked array of the tracked field."""
MaskedFloat: TypeAlias = "np.ma.MaskedArray[tuple[int, ...], np.dtype[np.float64]]"
"""Masked array of float64 values."""
LabelArray = npt.NDArray[np.int32]
"""Labelled objects of a frame (0: no object), as of :func:`scipy.ndimage.label`."""
IntArray = npt.NDArray[np.int64]
"""Array of int64 values."""
IndexArray = npt.NDArray[np.intp]
"""Array of indices."""
BoolArray = npt.NDArray[np.bool_]
"""Array of booleans."""
StrArray = npt.NDArray[np.str_]
"""Array of strings (uids)."""
PairArray = npt.NDArray[np.float64] | npt.NDArray[np.intp]
"""Ids of the matched objects of the next frame (0 or -1: none)."""
TimeLike: TypeAlias = (
    "cftime.datetime"
    " | datetime"
    " | Datetime64"
    " | np.int64"
    " | float"
    " | str"
    " | npt.NDArray[Datetime64]"
    " | ObjectArray"
    " | npt.NDArray[np.int64]"
    " | npt.NDArray[np.float64]"
)
"""Time of a frame: cftime, datetime (also pandas), numpy, a number or a
0-d array of one."""


class SearchPredictType(TypedDict):
    x1: int
    x2: int
    y1: int
    y2: int
    center_pred: FloatArray
    valid: bool


"""Type to store predictions for the objects in the next time step."""


class ObjExtentType(TypedDict):
    obj_center: FloatArray
    obj_radius: float
    obj_area: int
    obj_index: IndexArray


"""Centre, radius, area and cells of an object."""


class ObjectPropType(TypedDict):
    id1: list[np.int64]
    center: list[FloatArray]
    grid_x: list[float]
    grid_y: list[float]
    area: list[float]
    field_max: list[float]
    field_mean: list[float]
    lon: list[float]
    lat: list[float]
    isolated: BoolArray
    ok_items: list[np.int64]
    geometry: list[BaseGeometry]


class CurrentObjectType(TypedDict):
    id1: IntArray
    uid: StrArray
    id2: PairArray
    obs_num: npt.NDArray[np.int32]
    origin: StrArray
    last_heads: NotRequired[MaskedFloat]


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
    time: Datetime64 | cftime.datetime
    data: MaskedField


"""Type that describes the grid/time/data information for a time step."""


class TrackingParams(TypedDict, total=False):
    field_thresh: float | str
    iso_thresh: float | str
    iso_smooth: float | str
    min_size: float | str
    search_margin: float | str
    flow_margin: float | str
    max_disparity: float | str
    max_flow_mag: float | str
    max_shift_disp: float | str
    gs_alt: float | str


"""Tuning parameters as given: numbers or strings with a unit (see
:mod:`tintx.units`)."""


class HealpixParams(TypedDict, total=False):
    field_thresh: float
    iso_thresh: float
    iso_smooth: float
    min_size: float
    search_margin: float
    flow_margin: float
    max_disparity: float
    max_flow_mag: float


"""Tuning parameters of :class:`tintx.core.HealpixTracker` in native units."""


class RegularParams(HealpixParams, total=False):
    max_shift_disp: float
    gs_alt: float


"""Tuning parameters of :class:`tintx.core.RegularTracker` in native units."""


Outline = tuple[npt.NDArray[np.uint32], list[npt.NDArray[np.uint32]]]
"""Outline of an object part: exterior ring and holes, (n, 2) arrays of corners."""

RegularTable = TypedDict(
    "RegularTable",
    {
        "scan": npt.NDArray[np.uint64],
        "uid": npt.NDArray[np.uint64],
        "time": npt.NDArray[np.float64],
        "obs_num": npt.NDArray[np.uint32],
        "grid_x": npt.NDArray[np.float64],
        "grid_y": npt.NDArray[np.float64],
        "row": npt.NDArray[np.uint32],
        "col": npt.NDArray[np.uint32],
        "area": npt.NDArray[np.uint64],
        "area_km2": npt.NDArray[np.float64],
        "max": npt.NDArray[np.float64],
        "mean": npt.NDArray[np.float64],
        "isolated": npt.NDArray[np.bool_],
        "corrected": npt.NDArray[np.float64],
        "global": npt.NDArray[np.float64],
        "phase": npt.NDArray[np.float64],
        "last_heads": npt.NDArray[np.float64],
        "case": npt.NDArray[np.int8],
        "no_local_flow": npt.NDArray[np.bool_],
        "outlines": list[list[Outline]],
        "split_from": NotRequired[npt.NDArray[np.int64]],
        "merged_into": NotRequired[npt.NDArray[np.int64]],
    },
)
"""Rows of :meth:`tintx._core.RegularTracker.take_table` (``global`` is a
keyword, hence the functional form)."""


class HealpixTable(TypedDict):
    scan: npt.NDArray[np.uint64]
    uid: npt.NDArray[np.uint64]
    time: npt.NDArray[np.float64]
    obs_num: npt.NDArray[np.uint32]
    lon: npt.NDArray[np.float64]
    lat: npt.NDArray[np.float64]
    area: npt.NDArray[np.uint64]
    area_km2: npt.NDArray[np.float64]
    max: npt.NDArray[np.float64]
    mean: npt.NDArray[np.float64]
    velocity: npt.NDArray[np.float64]
    source: npt.NDArray[np.int8]
    isolated: npt.NDArray[np.bool_]
    split_from: NotRequired[npt.NDArray[np.int64]]
    merged_into: NotRequired[npt.NDArray[np.int64]]
    cells: NotRequired[list[npt.NDArray[np.uint64]]]


"""Rows of :meth:`tintx._core.HealpixTracker.take_table`."""
