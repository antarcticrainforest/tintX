"""Tracking with the Rust core of tintX.

The tracking itself runs in Rust (``tintx._core``); this module converts
xarray data to frames, cell sizes and the track table.

Two trackers are available:

* :class:`RegularTracker` for regular grids (latitude-longitude or
  projected coordinates), the TINT algorithm with phase correlation.
* :class:`HealpixTracker` for nested HEALPix grids (global or regional),
  with the motion taken from the track history.

Both take frames one by one, so data of any length can be tracked with the
memory of two frames.

Examples
--------
Track a field that moves by one column per step on a 1 km grid:

>>> import numpy as np
>>> from tintx.core import RegularTracker
>>> tracker = RegularTracker(40, 40, dy=1000.0, dx=1000.0, field_thresh=0.5, min_size=4)
>>> for step in range(3):
...     frame = np.zeros((40, 40), dtype="float32")
...     frame[10:17, 5 + step:12 + step] = 2.0
...     tracker.push(frame, 600.0 * step)
>>> table = tracker.finish()
>>> table[["scan", "uid", "grid_x", "area"]].to_numpy().tolist()
[[0.0, 0.0, 8.0, 49.0], [1.0, 0.0, 9.0, 49.0], [2.0, 0.0, 10.0, 49.0]]

The same in the legacy mode, which reproduces the Python tintX (lengths are
divided by the number of rows and columns there):

>>> legacy = RegularTracker(40, 40, legacy=True, field_thresh=0.5, min_size=4)
>>> legacy.legacy
True

"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from typing import Literal, TypeVar, cast

import cftime
import numpy as np
import numpy.typing as npt
import pandas as pd
import xarray as xr

from . import _core
from .types import (
    FloatArray,
    HealpixParams,
    HealpixTable,
    RegularParams,
    RegularTable,
    TimeLike,
)
from .units import resolve

__all__ = [
    "EARTH_RADIUS",
    "HealpixTracker",
    "RegularTracker",
    "block_steps",
    "cell_sizes",
    "periodic_axes",
    "prefetch",
    "time_blocks",
]

EARTH_RADIUS = 6_371_008.8
"""Mean radius of the Earth in metres (IUGG)."""

ArrayLike = npt.ArrayLike
"""Frames and coordinates: numpy (also masked) arrays or anything numpy reads."""

_T = TypeVar("_T")


def _haversine(
    lon1: FloatArray, lat1: FloatArray, lon2: FloatArray, lat2: FloatArray
) -> FloatArray:
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    dist: FloatArray = 2 * EARTH_RADIUS * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    return dist


def cell_sizes(
    x: ArrayLike, y: ArrayLike, *, geographic: bool = True
) -> tuple[FloatArray, FloatArray]:
    """Cell size of every row in metres: ``(dy, dx)``.

    Parameters
    ----------
    x, y:
        Coordinates of the cell centres, 1-D (``x`` along the columns,
        ``y`` along the rows) or 2-D of shape ``(rows, cols)``.
    geographic:
        ``True`` if the coordinates are longitudes and latitudes in degrees,
        ``False`` for projected coordinates in metres.

    Returns
    -------
    dy, dx: numpy.ndarray
        One value per row, the mean over the columns.

    Examples
    --------
    A 0.25 degree grid: cells are about 27.8 km high everywhere and half as
    wide at 60 degrees.

    >>> import numpy as np
    >>> lon = np.arange(0, 10, 0.25)
    >>> lat = np.array([0.0, 0.25, 59.75, 60.0])
    >>> dy, dx = cell_sizes(lon, lat)
    >>> np.round(dy[0] / 1000, 1), np.round(dx[0] / 1000, 1), np.round(dx[3] / 1000, 1)
    (np.float64(27.8), np.float64(27.8), np.float64(13.9))

    Projected coordinates in metres:

    >>> x = np.arange(0, 10_000, 2500.0)
    >>> cell_sizes(x, x, geographic=False)[1].tolist()
    [2500.0, 2500.0, 2500.0, 2500.0]

    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim == 1 and y.ndim == 1:
        x, y = np.meshgrid(x, y)
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError("x and y must be 1-D or 2-D of the same shape")
    rows, cols = x.shape
    if rows < 2 or cols < 2:
        raise ValueError("cell sizes need at least two rows and two columns")
    if geographic:
        along_rows = _haversine(x[1:], y[1:], x[:-1], y[:-1])
        along_cols = _haversine(x[:, 1:], y[:, 1:], x[:, :-1], y[:, :-1])
    else:
        along_rows = np.hypot(x[1:] - x[:-1], y[1:] - y[:-1])
        along_cols = np.hypot(x[:, 1:] - x[:, :-1], y[:, 1:] - y[:, :-1])
    # one value per row: mean over the columns, neighbouring rows averaged
    dy_mid = along_rows.mean(axis=1)
    dy = np.empty(rows)
    dy[0], dy[-1] = dy_mid[0], dy_mid[-1]
    dy[1:-1] = 0.5 * (dy_mid[1:] + dy_mid[:-1])
    dx = along_cols.mean(axis=1)
    return dy, np.maximum(dx, 1e-3)


_LINKS: tuple[Literal["split_from"], Literal["merged_into"]] = (
    "split_from",
    "merged_into",
)


def _add_links(df: pd.DataFrame, table: RegularTable | HealpixTable) -> None:
    """Add the merge/split columns as nullable integers (missing: no link)."""
    for key in _LINKS:
        if key in table:
            ids = np.asarray(table[key], dtype="int64")
            df[key] = pd.arrays.IntegerArray(ids, ids < 0)


def _overlap(merge_split: bool | float) -> float | None:
    """Minimum overlap fraction of the merge/split option, ``None`` for off."""
    if merge_split is True:
        return 0.25
    if merge_split is False or merge_split is None:
        return None
    return float(merge_split)


def _seconds(time: TimeLike) -> float:
    """Seconds since 1970 of a numpy, pandas or cftime time."""
    value: object = time
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    if isinstance(value, cftime.datetime):
        return float(
            cftime.date2num(value, "seconds since 1970-01-01", calendar=value.calendar)
        )
    if value is None:
        return float(pd.Timestamp(value).value) / 1e9  # NaT
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, (int, float, str, date, np.integer, np.datetime64)):
        return float(pd.Timestamp(value).value) / 1e9
    # as pandas.Timestamp
    raise TypeError(
        f"Cannot convert input {value!r} of type {type(value)} to Timestamp"
    )


class _End:
    """Marks the end of the frames in :func:`prefetch`."""


def prefetch(frames: Iterable[_T], depth: int = 1) -> Iterator[_T]:
    """Iterate over ``frames`` while the next ones are loaded in a thread.

    The trackers release the GIL while they work, so reading (e.g. from
    dask, Zarr or netCDF) overlaps with the tracking.

    Examples
    --------
    >>> list(prefetch(iter(range(4))))
    [0, 1, 2, 3]

    """
    iterator = iter(frames)
    sentinel = _End()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = [pool.submit(next, iterator, sentinel) for _ in range(depth)]
        while pending:
            item = pending.pop(0).result()
            if isinstance(item, _End):
                break
            pending.append(pool.submit(next, iterator, sentinel))
            yield item


def periodic_axes(lon: ArrayLike, geographic: bool = True) -> str:
    """Return ``"x"`` if the longitudes go once around the globe, else ``""``.

    ``lon`` are the longitudes of the columns (1-D) or of every cell (2-D,
    rows by columns). The grid is periodic if the columns cover 360 degrees:
    the first and the last column are then neighbours.

    Examples
    --------
    >>> import numpy as np
    >>> periodic_axes(np.arange(0.5, 360, 1.0))       # global, 1 degree
    'x'
    >>> periodic_axes(np.arange(-180, 180, 0.25))     # global, -180..180
    'x'
    >>> periodic_axes(np.arange(100.0, 160.0, 0.5))   # a region
    ''
    >>> periodic_axes(np.arange(0.5, 360, 1.0), geographic=False)
    ''

    """
    if not geographic:
        return ""
    lon = np.asarray(lon, dtype=float)
    row = lon if lon.ndim == 1 else lon[lon.shape[0] // 2]
    if row.size < 3:
        return ""
    step = abs(float(np.median(np.diff(row))))
    span = abs(float(row[-1] - row[0])) + step
    return "x" if step > 0 and abs(span - 360.0) < 0.5 * step else ""


def _periodic(periodic: bool | str | None) -> str:
    """Axes of the ``periodic`` option as ``""``, ``"x"``, ``"y"`` or ``"xy"``."""
    if periodic is None or periodic is False:
        return ""
    if periodic is True:
        return "x"
    value = str(periodic).lower()
    if value in ("none", "no", "false"):
        return ""
    return value


#: Largest block of time steps read at once by :func:`time_blocks` (bytes).
BLOCK_BYTES = 256 * 2**20


def block_steps(
    da: xr.DataArray, time: Hashable = "time", max_bytes: int = BLOCK_BYTES
) -> int:
    """Return the number of time steps to read at once from ``da``.

    Reading one step at a time from a store whose chunks hold several steps
    decodes every chunk again for each step. This returns the time chunk
    length of the store (or of the dask array), or its largest divisor whose
    block stays below ``max_bytes``; 1 without chunks along time.

    Examples
    --------
    >>> import numpy as np, xarray as xr
    >>> da = xr.DataArray(np.zeros((48, 1000), "f4"), dims=("time", "cell"))
    >>> block_steps(da)
    1
    >>> block_steps(da.chunk(time=16))
    16
    >>> block_steps(da.chunk(time=16), max_bytes=40_000)  # 4000 bytes a step
    8

    """
    axis = da.get_axis_num(time)
    if da.chunks is not None:
        chunk = int(da.chunks[axis][0])
    else:
        chunk = int(da.encoding.get("preferred_chunks", {}).get(time, 1))
    frame = max(da.dtype.itemsize * da.size // max(da.sizes[time], 1), 1)
    limit = max(1, max_bytes // frame)
    return max(d for d in range(1, chunk + 1) if chunk % d == 0 and d <= limit)


def time_blocks(
    da: xr.DataArray, time: str = "time", steps: int | None = None
) -> Iterator[npt.NDArray[np.generic[object]]]:
    """Yield the values of ``da`` in blocks of ``steps`` time steps.

    ``steps`` defaults to :func:`block_steps`. The time dimension must come
    first; ``block[i]`` is then the contiguous frame of step ``i``.

    Examples
    --------
    >>> import numpy as np, xarray as xr
    >>> da = xr.DataArray(np.arange(10.0).reshape(5, 2), dims=("time", "cell"))
    >>> [b.shape for b in time_blocks(da, steps=2)]
    [(2, 2), (2, 2), (1, 2)]

    """
    if da.dims[0] != time:
        raise ValueError(f"{time!r} must be the first dimension, not {da.dims}")
    n = da.sizes[time]
    steps = steps or block_steps(da, time)
    for start in range(0, n, steps):
        yield np.ascontiguousarray(da.isel({time: slice(start, start + steps)}).values)


class RegularTracker:
    """Track objects on a regular grid, frame by frame.

    Parameters
    ----------
    rows, cols:
        Shape of the frames.
    dy, dx:
        Cell size in metres along the rows and the columns: a number or one
        value per row (see :func:`cell_sizes`). Not used with
        ``legacy=True``.
    legacy:
        Reproduce the Python tintX exactly, including its errors: lengths
        divided by the grid shape instead of the cell size, ``min_size`` in
        cells, a phase correlation shift one cell too large, missing values
        as 1e20 in the isolation test.
    levels:
        Number of fields per frame (e.g. vertical levels); objects are
        detected where any level exceeds ``field_thresh``.
    dtype:
        ``"float32"`` or ``"float64"``: frames are converted to it.
    outlines:
        Compute the outline of every object (``geometry`` column).
    merge_split:
        Find merges and splits (TITAN style, see :doc:`the algorithm
        <algorithm>`): ``True`` or the minimum overlap fraction (``True``
        means 0.25). Adds the columns ``split_from`` and ``merged_into``
        (uid of the other track, missing for none).
    periodic:
        Periodic axes: ``"x"`` (e.g. global longitudes: the last column
        touches the first), ``"y"``, ``"xy"`` (doubly periodic domains of
        idealised simulations), or ``False``. ``True`` means ``"x"``.
        Objects, search boxes and shifts then continue across the edge.
        Not with ``legacy=True``.
    **params:
        Tuning parameters (``field_thresh``, ``iso_thresh``, ``iso_smooth``,
        ``min_size``, ``search_margin``, ``flow_margin``, ``max_disparity``,
        ``max_flow_mag``, ``max_shift_disp``), see :mod:`tintx.config`.
        Defaults: those of the original TINT in true units, or of tintX
        with ``legacy=True``. Lengths, areas and speeds may carry a unit
        (``"50 km"``, ``"20 cells"``, ``"0.5 deg"``, ``"54 km/h"``, see
        :mod:`tintx.units`); ``cells`` means the mean cell size
        ``sqrt(mean(dy) * mean(dx))``. TINT's search and flow margins (4 km, 10 km)
        are 4 and 10 cells of its 1 km radar grids; on coarser grids the
        defaults are 4 and 10 cells (mean cell size), so that the search
        box is never below the 5 cells the matching needs.

    Examples
    --------
    Two objects, one moving right and one moving down:

    >>> import numpy as np
    >>> t = RegularTracker(30, 30, dy=2000.0, dx=2000.0, field_thresh=1, min_size=16,
    ...                    search_margin=8000)
    >>> for k in range(3):
    ...     f = np.zeros((30, 30), dtype="float32")
    ...     f[3:7, 3 + k:7 + k] = 5      # moves right
    ...     f[15 + k:20 + k, 20:25] = 5  # moves down
    ...     t.push(f, 300.0 * k)
    >>> tracks = t.finish()
    >>> tracks.groupby("uid").size().tolist()
    [3, 3]
    >>> t.cells_tracked
    2

    """

    def __init__(
        self,
        rows: int,
        cols: int,
        *,
        dy: float | FloatArray | None = None,
        dx: float | FloatArray | None = None,
        legacy: bool = False,
        levels: int = 1,
        dtype: str = "float32",
        outlines: bool = False,
        merge_split: bool | float = False,
        periodic: bool | str = False,
        **params: float | str,
    ) -> None:
        self.shape = (int(rows), int(cols))
        self.periodic = _periodic(periodic)
        params = {k.lower(): v for k, v in params.items()}
        self.levels = int(levels)
        self.dtype = np.dtype(dtype)
        dy_rows: FloatArray | None = None
        dx_rows: FloatArray | None = None
        if not legacy:
            if dy is None or dx is None:
                raise ValueError(
                    "dy and dx (cell sizes in metres) are needed, "
                    "or legacy=True for the old tintX results"
                )
            dy_rows = np.broadcast_to(np.asarray(dy, float), (rows,)).copy()
            dx_rows = np.broadcast_to(np.asarray(dx, float), (rows,)).copy()
            cell = float(np.sqrt(np.mean(dy_rows) * np.mean(dx_rows)))
            native = resolve(params, cell)
            given = set(native)
            if "search_margin" not in given:
                native["search_margin"] = max(4000.0, 4 * cell)
            if "flow_margin" not in given:
                native["flow_margin"] = max(10_000.0, 10 * cell)
        else:
            native = resolve(params, None)
        # unknown names are refused by the core
        tuning = cast(RegularParams, {k: float(v) for k, v in native.items()})
        self._tracker = _core.RegularTracker(
            int(rows),
            int(cols),
            dy=dy_rows,
            dx=dx_rows,
            legacy=legacy,
            levels=self.levels,
            dtype=self.dtype.name,
            outlines=outlines,
            merge_split=_overlap(merge_split),
            periodic=self.periodic,
            **tuning,
        )
        self._times: dict[float, TimeLike] = {}
        self._parts: list[pd.DataFrame] = []
        self.params: dict[str, float] = dict(self._tracker.params)

    @property
    def legacy(self) -> bool:
        """``True`` in the legacy mode."""
        return bool(self._tracker.legacy)

    @property
    def cells_tracked(self) -> int:
        """Number of tracks started so far."""
        return int(self._tracker.cells_tracked)

    @property
    def timings(self) -> dict[str, float]:
        """Seconds spent in the stages of the tracking."""
        return dict(self._tracker.timings)

    def push(self, frame: ArrayLike, time: TimeLike) -> None:
        """Add the next frame.

        Parameters
        ----------
        frame:
            Array of shape ``(rows, cols)`` or ``(levels, rows, cols)``;
            NaN or masked values are missing.
        time:
            Time of the frame (numpy, pandas or cftime), increasing.

        """
        data = np.ma.filled(np.ma.asarray(frame, dtype=self.dtype), np.nan)
        seconds = _seconds(time)
        self._times[seconds] = time
        self._tracker.push(np.ascontiguousarray(data), seconds)
        self._collect()

    def _collect(self) -> None:
        table = self._tracker.take_table()
        if len(table["uid"]):
            self._parts.append(self._frame(table))

    def _frame(self, t: RegularTable) -> pd.DataFrame:
        df = pd.DataFrame(
            {
                "scan": t["scan"],
                "uid": t["uid"],
                "time": t["time"],
                "obs_num": t["obs_num"],
                "grid_x": t["grid_x"],
                "grid_y": t["grid_y"],
                "row": t["row"],
                "col": t["col"],
                "area": t["area"],
                "area_km2": t["area_km2"],
                "max": t["max"],
                "mean": t["mean"],
                "isolated": t["isolated"],
            }
        )
        df["time"] = pd.Series(
            [self._times.get(s, s) for s in t["time"]], index=df.index
        )
        if "outlines" in t and len(t["outlines"]) and t["outlines"][0] is not None:
            df["outlines"] = pd.Series(t["outlines"], index=df.index)
        _add_links(df, t)
        return df

    def finish(self) -> pd.DataFrame:
        """Write the last frame and return all rows as a DataFrame.

        Columns: ``scan``, ``uid``, ``time``, ``obs_num``, ``grid_x`` and
        ``grid_y`` (centroid in cells), ``row`` and ``col`` (nearest cell),
        ``area`` (cells), ``max``, ``mean``, ``isolated`` and, with
        ``outlines=True``, ``outlines`` (corner coordinates in cells).
        """
        self._tracker.finish()
        self._collect()
        if not self._parts:
            return self._frame(self._tracker.take_table())
        return pd.concat(self._parts, ignore_index=True)


class HealpixTracker:
    """Track objects on a nested HEALPix grid, frame by frame.

    The motion of an object comes from its track: its velocity in the last
    step, else the mean velocity of the tracked objects within
    ``flow_margin`` (m), else none. Objects of the next frame within
    ``search_margin`` (m) of the predicted centre are candidates.

    Parameters
    ----------
    depth:
        HEALPix refinement level (``level_10`` is depth 10).
    cells:
        Nested indices of the cells of a regional grid, increasing; ``None``
        for the whole sphere.
    levels:
        Number of fields per frame.
    dtype:
        ``"float32"`` or ``"float64"``.
    keep_cells:
        List the cells of every object (``cells`` column).
    merge_split:
        Find merges and splits: ``True`` or the minimum overlap fraction
        (``True`` means 0.25). The cells of an object are moved by its
        predicted velocity before the overlap with the next frame is
        counted. Adds the columns ``split_from`` and ``merged_into``.
    **params:
        ``field_thresh``, ``iso_thresh``, ``iso_smooth`` (cells),
        ``min_size`` (km²), ``search_margin`` (m), ``flow_margin`` (m),
        ``max_disparity``, ``max_flow_mag`` (m/s).

    Examples
    --------
    A blob moving east along the equator at level 8 (cells of about 25 km):

    >>> import numpy as np
    >>> depth = 8
    >>> t = HealpixTracker(depth, field_thresh=1.0, min_size=1000.0,
    ...                    search_margin=60_000.0)
    >>> npix = 12 * 4**depth
    >>> lon, lat = _healpix_lonlat(depth, npix)
    >>> for k in range(3):
    ...     d = np.hypot(lon - (10 + 0.27 * k), lat)
    ...     t.push(np.where(d < 0.7, 5.0, 0.0).astype("float32"), 3600.0 * k)
    >>> tracks = t.finish()
    >>> tracks.uid.unique().tolist()
    [0]

    """

    def __init__(
        self,
        depth: int,
        *,
        cells: npt.NDArray[np.uint64] | None = None,
        levels: int = 1,
        dtype: str = "float32",
        keep_cells: bool = False,
        merge_split: bool | float = False,
        **params: float | str,
    ) -> None:
        self.depth = int(depth)
        cell = float(np.sqrt(4 * np.pi * EARTH_RADIUS**2 / (12 * 4**self.depth)))
        native = resolve({k.lower(): v for k, v in params.items()}, cell)
        self.levels = int(levels)
        self.dtype = np.dtype(dtype)
        # unknown names are refused by the core
        tuning = cast(HealpixParams, {k: float(v) for k, v in native.items()})
        self._tracker = _core.HealpixTracker(
            self.depth,
            cells=None if cells is None else np.asarray(cells, dtype="uint64"),
            levels=self.levels,
            dtype=self.dtype.name,
            keep_cells=keep_cells,
            merge_split=_overlap(merge_split),
            **tuning,
        )
        self._times: dict[float, TimeLike] = {}
        self._parts: list[pd.DataFrame] = []
        self.params: dict[str, float] = dict(self._tracker.params)

    @property
    def cells_tracked(self) -> int:
        """Number of tracks started so far."""
        return int(self._tracker.cells_tracked)

    @property
    def timings(self) -> dict[str, float]:
        """Seconds spent in the stages of the tracking."""
        return dict(self._tracker.timings)

    def push(self, frame: ArrayLike, time: TimeLike) -> None:
        """Add the next frame: shape ``(cells,)`` or ``(levels, cells)``."""
        data = np.ma.filled(np.ma.asarray(frame, dtype=self.dtype), np.nan)
        seconds = _seconds(time)
        self._times[seconds] = time
        self._tracker.push(np.ascontiguousarray(data), seconds)
        self._collect()

    def _collect(self) -> None:
        t = self._tracker.take_table()
        if not len(t["uid"]):
            return
        df = pd.DataFrame(
            {
                "scan": t["scan"],
                "uid": t["uid"],
                "time": t["time"],
                "obs_num": t["obs_num"],
                "lon": t["lon"],
                "lat": t["lat"],
                "area": t["area"],
                "area_km2": t["area_km2"],
                "max": t["max"],
                "mean": t["mean"],
                "isolated": t["isolated"],
            }
        )
        df["time"] = pd.Series(
            [self._times.get(s, s) for s in t["time"]], index=df.index
        )
        df["u"] = t["velocity"][:, 0]
        df["v"] = t["velocity"][:, 1]
        df["motion"] = pd.Categorical.from_codes(
            t["source"] + 1, pd.Index(["last", "none", "own", "ambient"])
        )
        _add_links(df, t)
        if "cells" in t:
            df["cells"] = pd.Series(t["cells"], index=df.index)
        self._parts.append(df)

    def finish(self) -> pd.DataFrame:
        """Write the last frame and return all rows as a DataFrame.

        Columns: ``scan``, ``uid``, ``time``, ``obs_num``, ``lon``, ``lat``
        (centre, degrees), ``area`` (cells), ``area_km2``, ``max``,
        ``mean``, ``isolated``, ``u`` and ``v`` (predicted velocity east and
        north, m/s),
        ``motion`` (where the prediction came from) and, with
        ``keep_cells=True``, ``cells``.
        """
        self._tracker.finish()
        self._collect()
        if not self._parts:
            return pd.DataFrame()
        return pd.concat(self._parts, ignore_index=True)


def _healpix_lonlat(depth: int, npix: int) -> tuple[FloatArray, FloatArray]:
    """Cell centres (degrees, longitude -180..180) of a nested HEALPix level."""
    import healpix_geo.nested as hpn

    lon, lat = hpn.healpix_to_lonlat(
        np.arange(npix, dtype="uint64"), depth, ellipsoid="sphere"
    )
    lon = np.asarray(lon)
    return np.where(lon > 180, lon - 360, lon), np.asarray(lat)
