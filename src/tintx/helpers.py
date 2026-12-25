"""tint.helpers
============

"""

from __future__ import annotations

from collections.abc import Hashable, Iterator
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Protocol, TypedDict, cast

import cftime
import numpy as np
import pandas as pd
import xarray as xr
from dask import array as dask_array

from .grid_utils import get_grid_size, parse_grid_datetime
from .types import (
    CurrentObjectType,
    Datetime64,
    FloatArray,
    GridType,
    IntArray,
    StrArray,
    Timedelta64,
)

if TYPE_CHECKING:
    from .output import DatasetMeta, GridArrays, JsonValue, PartMeta


class OpenArgs(TypedDict, total=False):
    """Keyword arguments of :class:`tintx.RunDirectory` kept with the tracks."""

    x_coord: str
    y_coord: str
    time_coord: str
    crs: str


class TrackMeta(OpenArgs, total=False):
    """Metadata of the tracks saved with :meth:`tintx.RunDirectory.save_tracks`."""

    var_name: str
    start: str
    end: str
    files: str | list[str]


class StorerAttrs(Protocol):
    """Attributes that tintX keeps on the nodes of an HDF5 store."""

    attrs: dict[Hashable, object]
    dim_attrs: dict[str, dict[Hashable, object]]
    var_attrs: dict[Hashable, object]
    dims: tuple[str, ...]
    track_meta: TrackMeta
    tracking_parameters: dict[str, float | str]


class Storer(Protocol):
    """A node of an HDF5 store (:meth:`pandas.HDFStore.get_storer`)."""

    attrs: StorerAttrs


class _StorerSource(Protocol):
    def get_storer(self, key: str) -> Storer: ...


def get_storer(store: pd.HDFStore, key: str) -> Storer:
    """Return ``store.get_storer(key)``."""
    # pandas-stubs has no HDFStore.get_storer (pandas has it)
    return cast(_StorerSource, store).get_storer(key)


class MetaData:
    """The grid, times and attributes of a tracked variable."""

    time_units: str = "seconds since 1970-01-01T00:00:00"

    def __init__(
        self,
        dataset: xr.Dataset,
        variable: str,
        coords: dict[str, str],
    ) -> None:
        self._time = coords["time_coord"]
        self._x_coord = coords["x_coord"]
        self._y_coord = coords["y_coord"]

        self.dataset = dataset
        self.x_coord = dataset[coords["x_coord"]].values
        self.y_coord = dataset[coords["y_coord"]].values
        self.variable = variable

    @property
    def dims(self) -> tuple[str, ...]:
        """Get the dimensions of the DataArray."""
        return tuple(map(str, self.dataset[self.variable].dims))

    @property
    def coords(self) -> pd.DataFrame:
        """Get the coordinates of the DataArray in a pandas DataFrame."""
        coords: dict[str, pd.Series[float]] = {
            str(v): pd.Series(self.dataset[v].values)
            for v in self.dataset[self.variable].dims
            if v != self._time
        }
        coords[self._time] = pd.Series(self.time)
        return pd.DataFrame(coords)

    @property
    def time(self) -> IntArray | FloatArray:
        """Get a number representation of the time vector in."""
        return np.array([self._to_num(t) for t in self.dataset[self._time].values])

    def _to_num(self, time: cftime.datetime | Datetime64) -> int | float:
        cf_time = convert_to_cftime(time)
        num = cftime.date2num(cf_time, units=self.time_units, calendar=cf_time.calendar)
        # an integer for whole seconds, else a float
        return int(num) if isinstance(num, np.integer) else float(num)

    @property
    def calendar(self) -> str:
        cf_time = convert_to_cftime(self.dataset[self._time].values[0])
        return cf_time.calendar

    def to_dataframe(self, var_name: str) -> pd.DataFrame | pd.Series[float]:
        """Convert the values of a dataset variable to a dataframe."""
        if len(self.dataset[var_name].shape) == 1:
            return pd.Series(self.dataset[var_name].values)
        return pd.DataFrame(self.dataset[var_name].values)

    def json_attrs(self) -> dict[str, dict[str, JsonValue]]:
        """Attributes of the variable and its coordinates, as JSON values."""
        from .output import attrs_to_json

        names = [self.variable, *self.dims, self._x_coord, self._y_coord]
        return {
            name: attrs_to_json(self.dataset[name].attrs)
            for name in dict.fromkeys(names)
            if name in self.dataset.variables
        }

    def grid(self) -> GridArrays:
        """The coordinates of the grid (all but time): name to (dims, values)."""
        names = [d for d in self.dims if d != self._time]
        out: GridArrays = {}
        for name in dict.fromkeys([*names, self._x_coord, self._y_coord]):
            if name in self.dataset.variables:
                var = self.dataset[name]
                out[name] = (tuple(map(str, var.dims)), np.asarray(var.values))
        return out

    @staticmethod
    def dataset_from_grid(
        meta: DatasetMeta, parts: list[PartMeta], grid: GridArrays
    ) -> xr.Dataset:
        """An empty dataset (zeros) on the grid of saved tracks."""
        time_coord = meta["time_coord"]
        var_name = meta["var_name"]
        attrs = meta["attrs"]
        times = sorted({t for p in parts for t in p["times"]})
        sizes = dict(parts[0]["sizes"]) if parts else {}
        sizes[time_coord] = len(times)
        coords: dict[Hashable, xr.DataArray] = {
            name: xr.DataArray(values, dims=dims, attrs=attrs.get(name, {}))
            for name, (dims, values) in grid.items()
        }
        time_attrs = {
            k: v
            for k, v in attrs.get(time_coord, {}).items()
            if k not in ("units", "calendar")
        }
        coords[time_coord] = xr.DataArray(
            cftime.num2date(
                np.asarray(times, dtype=float), MetaData.time_units, meta["calendar"]
            ),
            dims=(time_coord,),
            attrs=time_attrs,
        )
        var_attrs = dict(attrs.get(var_name, {}))
        var_attrs["history"] = f"{datetime.now().isoformat()}: Created empty dataset"
        dims = tuple(meta["dims"])
        data = xr.DataArray(
            dask_array.zeros([sizes[d] for d in dims]),
            dims=dims,
            attrs=var_attrs,
        ).chunk({time_coord: 1})
        return xr.Dataset({var_name: data}, coords=coords)

    @staticmethod
    def dataset_from_coords(buffer: pd.HDFStore) -> xr.Dataset:
        """Create a xarray Dataset from the metadata of an old HDF5 file."""
        dims_df = buffer.get("dims")
        storer_obj = get_storer(buffer, "dims")
        x_coords_attrs = get_storer(buffer, "x_coord").attrs.attrs.copy()
        y_coords_attrs = get_storer(buffer, "y_coord").attrs.attrs.copy()
        var_attrs = storer_obj.attrs.var_attrs.copy()
        var_attrs["history"] = f"{datetime.now().isoformat()}: Created empty dataset"
        coord_attrs = storer_obj.attrs.dim_attrs.copy()
        # the names, units and calendar were written as strings by save
        time_coord = str(var_attrs.pop("time_coord"))
        metadata = get_storer(buffer, "tintx_tracks").attrs.track_meta.copy()
        shape: list[int] = []
        data: dict[Hashable, xr.DataArray] = {}
        coords = [str(x_coords_attrs["short_name"]), str(y_coords_attrs["short_name"])]
        for dim in storer_obj.attrs.dims:
            data[dim] = xr.DataArray(
                dims_df[dim].dropna().values,
                name=dim,
                dims=(dim,),
                attrs=coord_attrs[dim],
            )
            shape.append(data[dim].shape[0])
        data[time_coord].data = cftime.num2date(
            data[time_coord].data,
            str(coord_attrs[time_coord]["units"]),
            str(coord_attrs[time_coord]["calendar"]),
        )
        data[metadata["var_name"]] = xr.DataArray(
            dask_array.zeros(shape),
            name=metadata["var_name"],
            attrs=var_attrs,
            dims=storer_obj.attrs.dims,
        ).chunk({time_coord: 1})
        data[coords[0]] = xr.DataArray(
            buffer.get("x_coord").values,
            dims=cast(tuple[str, ...], x_coords_attrs.pop("dims")),
            name=coords[0],
            attrs=x_coords_attrs,
        )
        data[coords[1]] = xr.DataArray(
            buffer.get("y_coord").values,
            dims=cast(tuple[str, ...], y_coords_attrs.pop("dims")),
            name=coords[1],
            attrs=y_coords_attrs,
        )
        return xr.Dataset(data).set_coords(coords)


class Counter:
    """Counter objects generate and keep track of unique cell ids.
    Currently only the uid attribute is used, but this framework can
    accomodate further development of merge/split detection.

    Attributes
    ----------
    uid : int
        Last uid assigned.
    cid : dict
        Record of cell genealogy.

    """

    def __init__(self) -> None:
        """Uid is an integer that tracks the number of independently formed
        cells. The cid dictionary keeps track of 'children' --i.e., cells that
        have split off from another cell.
        """
        self.uid: int = -1
        self.cid: dict[str, int] = {}

    def next_uid(self, count: int = 1) -> StrArray:
        """Incremented for every new independently formed cell."""
        new_uids = self.uid + np.arange(count) + 1
        self.uid += count
        return np.array([str(uid) for uid in new_uids])


class Record:
    """Record objects keep track of information related to the shift correction
    process.

    Attributes
    ----------
    scan : int
        Index of the current scan.
    time : datetime
        Time corresponding to scan.
    interval : timedelta
        Temporal difference between the next scan and the current scan.
    interval_ratio : float
        Ratio of current interval to previous interval.
    grid_size : array of floats
        Length 3 array containing z, y, and x mesh size in meters.
    shifts : dataframe
        Records inputs of shift correction process. See matching.correct_shift.
    new_shfits : dataframe
        Row of new shifts to be added to shifts dataframe.
    correction_tally : dict
        Tallies correction cases for performance analysis.


    Shift Correction Case Guide:
    case0 - new object, local_shift and global_shift disagree, returns global
    case1 - new object, returns local_shift
    case2 - local disagrees with last head and global, returns last head
    case3 - local disagrees with last head, returns local
    case4 - local and last head agree, returns average of both
    case5 - flow regions empty or at edge of frame, returns global_shift

    """

    def __init__(self, grid_obj: GridType) -> None:
        self.scan = -1
        self.time: Datetime64 | cftime.datetime | None = None
        self.interval: timedelta | Timedelta64 | None = None
        self.interval_ratio: float | None = None
        self.grid_size = get_grid_size(grid_obj)
        self.shifts = pd.DataFrame()
        self.new_shifts = pd.DataFrame()
        self.correction_tally = {
            "case0": 0,
            "case1": 0,
            "case2": 0,
            "case3": 0,
            "case4": 0,
            "case5": 0,
        }

    def count_case(self, case_num: int) -> None:
        """Updates correction_tally dictionary. This is used to monitor the
        shift correction process.
        """
        self.correction_tally["case" + str(case_num)] += 1

    def record_shift(
        self,
        corr: FloatArray,
        gl_shift: FloatArray,
        l_heads: FloatArray | None,
        local_shift: FloatArray,
        case: int,
    ) -> None:
        """Records corrected shift, phase shift, global shift, and last
        heads per object per timestep. This information can be used to
        monitor and refine the shift correction algorithm in the
        correct_shift function.
        """
        if l_heads is None:
            l_heads = np.ma.array([-999, -999], mask=[True, True])

        new_shift_record = pd.DataFrame(
            {
                "scan": [self.scan],
                "uid": ["uid"],
                "corrected": [corr],
                "global": [gl_shift],
                "last_heads": [l_heads],
                "phase": [local_shift],
                "case": [case],
            }
        )

        self.new_shifts = pd.concat([self.new_shifts, new_shift_record])

    def add_uids(self, current_objects: CurrentObjectType) -> None:
        """Because of the chronology of the get_tracks process, object uids
        cannot be added to the shift record at the time of correction, so they
        must be added later in the process.
        """
        if len(self.new_shifts) > 0:
            self.new_shifts["uid"] = current_objects["uid"]
            self.new_shifts = self.new_shifts.set_index(["scan", "uid"])
            self.shifts = pd.concat([self.shifts, self.new_shifts])
            self.new_shifts = pd.DataFrame()

    def update_scan_and_time(
        self, grid_obj1: GridType, grid_obj2: GridType | None = None
    ) -> None:
        """Updates the scan number and associated time. This information is
        used for obtaining object properties as well as for the interval ratio
        correction of last_heads vectors.
        """
        self.scan += 1
        self.time = parse_grid_datetime(grid_obj1)
        if grid_obj2 is None:
            # tracks for last scan are being written
            return
        time2 = parse_grid_datetime(grid_obj2)
        old_diff = self.interval
        if isinstance(time2, np.datetime64) and isinstance(self.time, np.datetime64):
            self.interval = time2 - self.time
        else:
            # one type for both: cftime (as from get_grids)
            self.interval = convert_to_cftime(time2) - convert_to_cftime(self.time)
        inter_val_s = get_interval(self.interval)
        if old_diff is not None:
            diff = get_interval(old_diff)
            self.interval_ratio = inter_val_s / diff


def get_interval(interval: timedelta | Timedelta64) -> float:
    """Get a timeinterval in total seconds."""
    if isinstance(interval, np.timedelta64):
        return float(interval / np.timedelta64(1, "s"))
    return interval.total_seconds()


def convert_to_cftime(time: Datetime64 | cftime.datetime) -> cftime.datetime:
    """Convert a dateim to a cftime object."""
    if isinstance(time, np.datetime64):
        t = datetime.fromisoformat(str(time).partition(".")[0])
        return cftime.DatetimeGregorian(
            t.year, t.month, t.day, t.hour, t.minute, t.second
        )
    return time


def get_grids(
    group: xr.Dataset,
    slices: tuple[int, int],
    lon: xr.DataArray,
    lat: xr.DataArray,
    times: xr.DataArray,
    varname: str = "rain_rate",
) -> Iterator[GridType]:
    from .core import block_steps

    da = group[varname]
    dims = da.dims
    # read several steps at once from stores chunked along time
    steps = block_steps(da, dims[0])
    for start in range(slices[0], slices[-1], steps):
        stop = min(start + steps, slices[-1])
        block = da[start:stop].values
        for k, s in enumerate(range(start, stop)):
            time = convert_to_cftime(
                cast("Datetime64 | cftime.datetime", times[s].values)
            )
            mask_data = np.ma.masked_invalid(block[k])
            if len(mask_data.shape) < 3:
                mask_data = mask_data[np.newaxis, :]
            yield GridType(
                x=group[dims[-1]],
                y=group[dims[-2]],
                lon=lon,
                lat=lat,
                data=mask_data,
                time=time,
            )
