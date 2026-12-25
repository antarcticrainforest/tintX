"""The ``tint`` accessor of xarray datasets and data arrays.

Importing :mod:`tintx` registers ``ds.tint`` and ``da.tint``:

* :meth:`TintAccessor.track` tracks a field and returns the tracks as a
  :class:`pandas.DataFrame`. Regular grids (latitude-longitude or projected)
  and nested HEALPix grids (global or regional) are found from the data.
* :meth:`TintAccessor.run` returns a :class:`tintx.RunDirectory` for the
  plotting and saving methods (regular grids only).

Examples
--------
A blob moving east on a 0.1 degree grid:

>>> import numpy as np, pandas as pd, xarray as xr
>>> import tintx
>>> lon, lat = np.arange(0, 6, 0.1), np.arange(-3, 3, 0.1)
>>> time = pd.date_range("2020-01-01", periods=4, freq="30min")
>>> data = np.zeros((4, lat.size, lon.size), dtype="float32")
>>> for k in range(4):
...     data[k, 25:35, 10 + 2 * k:20 + 2 * k] = 5.0
>>> ds = xr.Dataset({"pr": (("time", "lat", "lon"), data)},
...                 coords={"time": time, "lat": lat, "lon": lon})
>>> tracks = ds.tint.track("pr", field_thresh=1.0, min_size=100.0)
>>> tracks.reset_index()[["scan", "uid", "lon"]].values.tolist()
[[0, '0', 1.4], [1, '0', 1.6], [2, '0', 1.8], [3, '0', 2.0]]

The same through a data array:

>>> len(ds.pr.tint.track(field_thresh=1.0, min_size=100.0))
4

"""

from __future__ import annotations

from collections.abc import Callable, Hashable
from typing import TYPE_CHECKING, SupportsInt, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import xarray as xr

from .types import TrackingParams

if TYPE_CHECKING:
    from .reader import CRSLike, RunDirectory

__all__ = ["TintAccessor", "healpix_grid"]

_X_NAMES = ("lon", "longitude", "x", "rlon", "nav_lon")
_Y_NAMES = ("lat", "latitude", "y", "rlat", "nav_lat")


def healpix_grid(
    obj: xr.Dataset | xr.DataArray, var: str | None = None
) -> tuple[int, npt.NDArray[np.uint64] | None, str] | None:
    """HEALPix grid of a variable: ``(depth, cells or None, cell dim)``.

    The grid is taken from the grid mapping variable (``grid_mapping`` attr
    or ``crs``) with ``grid_mapping_name: healpix`` and ``refinement_level``
    (or ``healpix_nside``); the cells from the coordinate of the cell
    dimension. ``None`` if the data are not on a HEALPix grid. ``cells`` is
    ``None`` for the whole sphere.

    Examples
    --------
    >>> import numpy as np, xarray as xr
    >>> ds = xr.Dataset({"pr": ("cell", np.zeros(48)),
    ...                  "crs": ((), 0, {"grid_mapping_name": "healpix",
    ...                                  "refinement_level": 1})},
    ...                 coords={"cell": np.arange(48)})
    >>> healpix_grid(ds, "pr")
    (1, None, 'cell')
    >>> healpix_grid(ds.isel(cell=slice(0, 8)), "pr")[1].tolist()
    [0, 1, 2, 3, 4, 5, 6, 7]

    """
    ds = (
        obj.to_dataset(name=var or obj.name or "data")
        if isinstance(obj, xr.DataArray)
        else obj
    )
    da = ds[var] if var is not None else next(iter(ds.data_vars.values()))
    names = [da.attrs.get("grid_mapping"), "crs"]
    attrs: dict[Hashable, object] = {}
    for name in names:
        if name and name in ds.variables:
            attrs = dict(ds[name].attrs)
            break
    if not attrs and isinstance(obj, xr.DataArray) and "crs" in obj.coords:
        attrs = dict(obj.coords["crs"].attrs)
    if attrs.get("grid_mapping_name") != "healpix":
        return None
    if "refinement_level" in attrs:
        depth = _as_int(attrs["refinement_level"])
    elif "healpix_nside" in attrs:
        depth = int(np.log2(_as_int(attrs["healpix_nside"])))
    else:
        raise ValueError("HEALPix grid mapping without refinement_level")
    if str(attrs.get("indexing_scheme", "nested")).lower() != "nested":
        raise ValueError("only nested HEALPix indexing is supported")
    dim = "cell" if "cell" in da.dims else da.dims[-1]
    n = 12 * 4**depth
    if dim in da.coords:
        cells = np.asarray(da[dim].values, dtype="uint64")
    else:
        cells = np.arange(da.sizes[dim], dtype="uint64")
    if cells.size == n and np.array_equal(cells, np.arange(n, dtype="uint64")):
        return depth, None, str(dim)
    return depth, cells, str(dim)


def _as_int(value: object) -> int:
    """``int(value)`` of an attribute (a number or a string)."""
    if isinstance(value, (str, bytes, SupportsInt)):
        return int(value)
    raise TypeError(
        f"int() argument must be a string or a number, not {type(value).__name__!r}"
    )


def _coord(ds: xr.Dataset, da: xr.DataArray, names: tuple[str, ...], dim: str) -> str:
    for name in names:
        if name in ds.variables and set(ds[name].dims) <= set(da.dims):
            return name
    return dim


class TintAccessor:
    """Cell tracking with tintX: ``ds.tint`` and ``da.tint``."""

    def __init__(self, obj: xr.Dataset | xr.DataArray) -> None:
        self._obj = obj

    def _dataset(self, var: str | None) -> tuple[xr.Dataset, str]:
        if isinstance(self._obj, xr.DataArray):
            name = var or str(self._obj.name or "data")
            return self._obj.to_dataset(name=name), name
        if var is None:
            # scalars such as the grid mapping (crs) do not count
            fields = [str(k) for k, v in self._obj.data_vars.items() if v.ndim > 0]
            if len(fields) != 1:
                raise ValueError("name the variable to track")
            var = fields[0]
        return self._obj, var

    def run(
        self,
        var: str | None = None,
        *,
        time: str = "time",
        x: str | None = None,
        y: str | None = None,
        crs: CRSLike = "epsg:4326",
    ) -> RunDirectory:
        """Return a :class:`tintx.RunDirectory` of a variable on a regular grid.

        ``x`` and ``y`` name the longitude and latitude (or projected)
        coordinates; by default the first of ``lon``, ``longitude``, ``x``
        and ``lat``, ``latitude``, ``y`` in the dataset.

        Examples
        --------
        >>> import numpy as np, xarray as xr, tintx
        >>> ds = xr.Dataset({"pr": (("time", "lat", "lon"), np.zeros((2, 4, 5)))},
        ...                 coords={"time": [0, 1], "lat": np.arange(4.0),
        ...                         "lon": np.arange(5.0)})
        >>> ds.tint.run("pr").var_name
        'pr'

        """
        from .reader import RunDirectory

        ds, var = self._dataset(var)
        da = ds[var]
        if healpix_grid(ds, var) is not None:
            raise ValueError("RunDirectory needs a regular grid; use track()")
        x = x or _coord(ds, da, _X_NAMES, str(da.dims[-1]))
        y = y or _coord(ds, da, _Y_NAMES, str(da.dims[-2]))
        return RunDirectory(ds, var, time_coord=time, x_coord=x, y_coord=y, crs=crs)

    def track(
        self,
        var: str | None = None,
        *,
        time: str = "time",
        x: str | None = None,
        y: str | None = None,
        crs: CRSLike = "epsg:4326",
        legacy: bool = False,
        leave_bar: bool = False,
        merge_split: bool | float = False,
        periodic: bool | str | None = None,
        read_steps: int | None = None,
        **params: float | str,
    ) -> pd.DataFrame:
        """Track a variable and return the tracks.

        Parameters
        ----------
        var:
            Name of the variable (not needed for a data array or a dataset
            with one variable).
        time, x, y, crs:
            Coordinates and their reference system (regular grids).
        legacy:
            Reproduce the Python tintX (regular grids only).
        leave_bar:
            Keep the progress bar (regular grids).
        merge_split:
            Find merges and splits of tracks: ``True`` or the minimum overlap
            fraction (``True`` means 0.25). Adds the columns ``split_from``
            and ``merged_into``.
        periodic:
            Periodic axes of a regular grid: ``"x"``, ``"y"``, ``"xy"`` or
            ``False``; ``None`` (default) makes ``x`` periodic for global
            longitudes. HEALPix grids need no option: the sphere has no
            edges.
        read_steps:
            Time steps read at once on HEALPix (default: the time chunks of
            the store, at most 256 MiB, see :func:`tintx.core.block_steps`).
            The next block is read while the current one is tracked.
        **params:
            Tuning parameters, see :mod:`tintx.config` (lengths in metres,
            ``min_size`` in km²). On HEALPix: ``field_thresh``,
            ``iso_thresh``, ``iso_smooth``, ``min_size``, ``search_margin``,
            ``flow_margin``, ``max_disparity``, ``max_flow_mag``.

        Returns
        -------
        pandas.DataFrame
            Regular grids: the same table as :attr:`tintx.RunDirectory.tracks`
            (index ``scan``, ``uid``). HEALPix: see
            :meth:`tintx.core.HealpixTracker.finish`. The parameters used are
            in ``tracks.attrs["tintx_parameters"]``; save the tracks with
            :func:`tintx.write_tracks`.

        Examples
        --------
        Two blobs on a global HEALPix grid at level 6 (cells of ~100 km),
        one moving east and one standing still:

        >>> import numpy as np, pandas as pd, xarray as xr, tintx
        >>> import healpix_geo.nested as hpn
        >>> depth = 6
        >>> cell = np.arange(12 * 4**depth, dtype="uint64")
        >>> lon, lat = hpn.healpix_to_lonlat(cell, depth, ellipsoid="sphere")
        >>> lon, lat = np.asarray(lon), np.asarray(lat)
        >>> frames = []
        >>> for k in range(3):
        ...     a = np.hypot(lon - (20 + 2 * k), lat - 10) < 4
        ...     b = np.hypot(lon - 120, lat + 30) < 4
        ...     frames.append(np.where(a | b, 5.0, 0.0).astype("float32"))
        >>> ds = xr.Dataset(
        ...     {"pr": (("time", "cell"), np.stack(frames)),
        ...      "crs": ((), 0, {"grid_mapping_name": "healpix",
        ...                      "refinement_level": depth})},
        ...     coords={"cell": cell,
        ...             "time": pd.date_range("2020", periods=3, freq="h")})
        >>> tracks = ds.tint.track("pr", field_thresh=1, min_size=5000,
        ...                        search_margin=400_000, max_flow_mag=100)
        >>> tracks.groupby("uid").size().tolist()
        [3, 3]

        ``u`` and ``v`` are the velocity used to predict the next position
        (m/s). 2 degrees per hour at 10°N are 60.8 m/s; the centres are
        those of the ~100 km cells:

        >>> tracks[tracks.scan == 1].u.round().tolist()
        [60.0, 0.0]
        >>> tracks.motion.tolist()
        ['none', 'none', 'own', 'own', 'last', 'last']

        With the default ``max_flow_mag`` (50 m/s) the prediction is clipped:

        >>> ds.tint.track("pr", field_thresh=1, min_size=5000,
        ...               search_margin=400_000).u.max().round()
        np.float64(50.0)

        """
        ds, var = self._dataset(var)
        grid = healpix_grid(ds, var)
        # the keyword arguments left are the tuning parameters
        tuning = cast(TrackingParams, params)
        if grid is None:
            run = self.run(var, time=time, x=x, y=y, crs=crs)
            run.get_tracks(
                leave_bar=leave_bar,
                legacy=legacy,
                merge_split=merge_split,
                periodic=periodic,
                **tuning,
            )
            tracks = run.tracks
            tracks.attrs["tintx_parameters"] = dict(run.get_parameters())
            return tracks
        if legacy:
            raise ValueError("legacy=True is only for regular grids")
        if periodic:
            raise ValueError("periodic is only for regular grids: HEALPix has no edges")
        from .core import HealpixTracker, prefetch, time_blocks

        depth, cells, dim = grid
        da = ds[var]
        other = [d for d in da.dims if d not in (time, dim)]
        if len(other) > 1:
            raise ValueError(f"at most one level dimension, got {other}")
        da = da.transpose(time, *other, dim)
        dtype = "float64" if da.dtype == np.float64 else "float32"
        tracker = HealpixTracker(
            depth,
            cells=cells,
            levels=da.sizes[other[0]] if other else 1,
            dtype=dtype,
            merge_split=merge_split,
            **tuning,
        )
        times = iter(da[time].values)
        for block in prefetch(time_blocks(da, time, read_steps)):
            for frame in block:
                tracker.push(frame, next(times))
        tracks = tracker.finish()
        tracks.attrs["tintx_parameters"] = dict(tracker.params)
        return tracks


# the registration functions of xarray have no annotations
_Register = Callable[[str], Callable[[type[TintAccessor]], type[TintAccessor]]]
cast(_Register, xr.register_dataset_accessor)("tint")(TintAccessor)
cast(_Register, xr.register_dataarray_accessor)("tint")(TintAccessor)
