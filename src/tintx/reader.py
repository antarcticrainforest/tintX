"""The :class:`RunDirectory` class is a convenience class to  access and apply
the tint tracking algorithm.
"""

from __future__ import annotations

import hashlib
import warnings
from collections.abc import Iterator, Mapping
from datetime import datetime
from pathlib import Path
from typing import ClassVar, Protocol, cast

import geopandas as gpd
import matplotlib as mpl
import pandas as pd
import pyproj
import shapely
import xarray as xr
from cartopy.crs import AzimuthalEquidistant, Projection
from cartopy.mpl.geoaxes import GeoAxesSubplot
from matplotlib.animation import FuncAnimation
from shapely import wkt
from tqdm.auto import tqdm

from .config import set as set_config
from .helpers import (
    MetaData,
    OpenArgs,
    TrackMeta,
    convert_to_cftime,
    get_grids,
    get_storer,
)
from .tracks import Cell_tracks
from .types import FloatArray, GridType, Outline, TrackingParams
from .units import has_unit
from .visualization import full_domain, plot_traj

__all__ = ["RunDirectory"]

CRSLike = str | pyproj.CRS | Projection
"""A coordinate reference system: a string, pyproj or cartopy."""


class _OpenMfdataset(Protocol):
    def __call__(self, paths: str | list[str], **kwargs: object) -> xr.Dataset: ...


METRIC_DEFAULTS = {
    "search_margin": 4000.0,
    "flow_margin": 10000.0,
    "iso_thresh": 8.0,
    "iso_smooth": 3.0,
}
"""Defaults of the original TINT where tintX had values tuned to the legacy
units (the margins are at least these, see :class:`tintx.core.RegularTracker`)."""


class RunDirectory(Cell_tracks):
    """Create an :class:`RunDirectory` object from a given xarray dataset.

    The :class:`RunDirectory` object gathers all necessary information of
    data that is stored in a ``xarray`` dataset. Once loaded the most
    important metadata will be stored in the run directory for faster
    access the second time.

    Parameters
    ----------
    dataset: xarray.DataArray, xarray.Dataset
        Input dataset/data array
    var_name: str
        Name of the variable that is tracked
    x_coord: str, default: lon
        Name of the X coordinate array/vector
    y_coord: str, default: lat
        Name of the Y coordinate array/vector
    time_coord: str, default: time
        Name of the time variable.

    Examples
    --------
    The sample data of the repository are in ``docs/source/_static/data``
    (``data_dir`` below):

    >>> import xarray as xr
    >>> from tintx import RunDirectory
    >>> dset = xr.open_dataset(data_dir / "CPOL_radar.nc")
    >>> run = RunDirectory(dset, "radar_estimated_rain_rate",
    ...                    x_coord="longitude", y_coord="latitude")
    >>> run.var_name, str(run.start), str(run.end)
    ('radar_estimated_rain_rate', '2006-11-16 00:00:00', '2006-11-16 23:50:00')

    A data array works as well, if the coordinates are attached to it:

    >>> rain = dset.set_coords(["longitude", "latitude"]).radar_estimated_rain_rate
    >>> run = RunDirectory(rain, "rain",
    ...                    x_coord="longitude", y_coord="latitude")
    >>> list(run.data.data_vars)
    ['rain']

    """

    _files: str | list[str] = ""
    _parameters: ClassVar[dict[str, dict[str, float | str]]] = {}
    """Nested dict of tracking parameters that are saved to file."""

    @classmethod
    def from_files(
        cls,
        input_files: Path | str | list[str] | list[Path] | Iterator[Path],
        var_name: str,
        *,
        x_coord: str = "lon",
        y_coord: str = "lat",
        time_coord: str = "time",
        start: str | datetime | pd.Timestamp | None = None,
        end: str | datetime | pd.Timestamp | None = None,
        crs: CRSLike = "epsg:4326",
        **kwargs: object,
    ) -> RunDirectory:
        """Create a :class:`RunDirectory` object from input file(s)/directory.

        The :class:`RunDirectory` object gathers all necessary information of
        the data that is stored in the run directory. Once loaded the most
        important metadata will be stored in the run directory for faster
        access the second time.

        Parameters
        ----------
        input_files: os.PathLike, list[os.PathLike]
            Input filenames or directory that is opened.
        var_name: str
            Name of the variable that is tracked
        start: str, pandas.Timestamp, datetime.datetime (default: None)
            first time step that is considered, if None given the first
            time step in the data is considered.
        end: str, pandas.Timestamp, datetime.datetime (default: None)
            last time step that is considered, if None given the last
            time step in the data is considered.
        x_coord: str (default: lon)
            The name of the longitude vector/array, can be 1D or 2D
        y_coord: str (default: lat)
            The name of the latitude vector/array, can be 1D or 2D
        time_coord: str, default: time
            The name of the time variable
        crs: str, pyproj.Proj, cartopy.crs.Projection (default: "epsg:4326")
            pyproj/cartopy projection object or string defining the Coordinate
            Reference System (CRS). If "aeqd", CRS will be computed as
            AzimuthalEquidistant Projection from the geodetic radar site
            coordinates "longitude" and "latitude".
        kwargs:
            Additional keyword arguments that are passed to open the dataset
            with xarray

        Examples
        --------
        Open five half-hourly CMORPH files:

        >>> from tintx import RunDirectory
        >>> run = RunDirectory.from_files(data_dir / "CMORPH*.nc", "cmorph",
        ...                               start="2020-01-25T00:00",
        ...                               end="2020-01-25T02:00")
        >>> run.data.sizes["time"]
        5

        Keyword arguments go to :func:`xarray.open_mfdataset`:

        >>> run = RunDirectory.from_files(data_dir / "CPOL_radar.nc",
        ...                               "radar_estimated_rain_rate",
        ...                               x_coord="longitude", y_coord="latitude",
        ...                               chunks={"time": 24})
        >>> run.data.radar_estimated_rain_rate.data.chunksize[0]
        24

        """
        defaults: dict[str, str | bool] = dict(
            combine="by_coords",
        )
        _files: str | list[str] = ""
        if isinstance(input_files, (str, Path)):
            _files = str(input_files)
        else:
            _files = [str(f) for f in input_files]
        for key, value in defaults.items():
            kwargs.setdefault(key, value)
        # the keyword arguments go to xarray, which checks them
        open_mfdataset = cast(_OpenMfdataset, xr.open_mfdataset)
        _dset = open_mfdataset(_files, **kwargs)
        start_time = start or _dset[time_coord].isel({time_coord: 0})
        end_time = end or _dset[time_coord].isel({time_coord: -1})

        # create AEQD CRS
        if crs == "aeqd":
            crs = AzimuthalEquidistant(
                central_latitude=_dset.latitude.mean().values.item(),
                central_longitude=_dset.longitude.mean().values.item(),
            )

        return cls(
            _dset.sel({time_coord: slice(start_time, end_time)}),
            var_name,
            x_coord=x_coord,
            y_coord=y_coord,
            time_coord=time_coord,
            crs=crs,
            _files=_files,
        )

    def __init__(
        self,
        dataset: xr.Dataset | xr.DataArray,
        var_name: str,
        *,
        time_coord: str = "time",
        x_coord: str = "lon",
        y_coord: str = "lat",
        crs: CRSLike = "epsg:4326",
        _files: list[str] | str = "",
    ) -> None:
        if isinstance(dataset, xr.DataArray):
            self.data = xr.Dataset({var_name: dataset})
        else:
            self.data = dataset
        self._files = _files
        self.lons = self.data[x_coord]
        self.lats = self.data[y_coord]
        self.var_name = var_name
        self.time = self.data[time_coord]
        self.start = convert_to_cftime(self.time.values[0])
        self.end = convert_to_cftime(self.time.values[-1])
        # transform crs to wkt in any case (crs is checked for untyped callers)
        given: object = crs
        if isinstance(given, Projection):
            self.crs = pyproj.CRS(given.proj4_init).to_wkt()
        elif isinstance(given, pyproj.CRS):
            self.crs = given.to_wkt()
        elif isinstance(given, str):
            self.crs = pyproj.CRS(given).to_wkt()
        else:
            raise TypeError(
                "crs parameter must be a string or pyproj/cartopy projection"
            )
        self._metadata_reader = MetaData(
            self.data,
            self.var_name,
            {"x_coord": x_coord, "y_coord": y_coord, "time_coord": time_coord},
        )
        super().__init__(var_name)

    def get_tracks(
        self,
        centre: tuple[float, float] | None = None,
        leave_bar: bool = True,
        flush: bool = True,
        *,
        legacy: bool = False,
        engine: str = "rust",
        merge_split: bool | float = False,
        periodic: bool | str | None = None,
        **tracking_parameters: float | str,
    ) -> int:
        """Apply the ``tint`` tracking algorithm.

        This is the primary method of the :class:`RunDirectory` class. This
        method applies the tracking algorithm to the data and saves
        the tracked cells to a pandas ``DataFrame`` for analysis.

        Parameters
        ----------
        centre: tuple, default: None
            The centre of the radar station
        leave_bar: bool, default: True
            Leave the progress bar after tracking is finished
        flush: bool, default: True
            Flush old tracking data. If false, the tracks will be added
            to the existing ::method::`tracks` DataFrame (uids and scans
            continue after the existing ones).
        legacy: bool, default: False
            Reproduce the results of tintX before the Rust core, including
            its errors: lengths divided by the number of rows and columns
            instead of the cell size, ``min_size`` in cells, a phase
            correlation shift one cell too large. With ``legacy=False``
            lengths are in metres (cell sizes from the coordinates) and
            ``min_size`` in km²; unless set, ``iso_thresh`` and
            ``iso_smooth`` are those of the original TINT (8, 3) and
            ``search_margin`` and ``flow_margin`` 4 and 10 cells, at least
            4000 m and 10000 m (see :class:`tintx.core.RegularTracker`).
        engine: str, default: "rust"
            ``"rust"`` for the Rust core, ``"python"`` for the old pure
            Python implementation (always legacy, slow).
        merge_split: bool or float, default: False
            Find merges and splits of tracks (TITAN style): ``True`` or the
            minimum overlap fraction (``True`` means 0.25). Adds the columns
            ``split_from`` (on the first row of a track that split off
            another) and ``merged_into`` (on the last row of a track that
            merged into another), with the uid of the other track.
        periodic: bool or str, default: None
            Periodic axes: ``"x"``, ``"y"``, ``"xy"`` or ``False``. ``None``
            (default) makes ``x`` periodic if the longitudes go once around
            the globe (see :func:`tintx.core.periodic_axes`): a storm that
            crosses the date line (or 0/360 degrees) keeps its track. ``"xy"``
            is for doubly periodic domains (e.g. RCE simulations).
        **tracking_parameters: float or str
            Overwrite the tint tracking parameters with these values for this
            specific tracking. The defaults will be restored afterwards.
            See :py:mod:`tintx.config` for details. Lengths, areas and speeds
            may carry a unit: ``search_margin="50 km"``, ``min_size="20 cells"``,
            ``max_flow_mag="0.5 deg/h"`` (see :mod:`tintx.units`).


        See Also
        --------
        :py:mod:`tintx.config`

        Returns
        -------
        int: Number of unique cells identified by the tracking

        Examples
        --------
        Track the CPOL rain rates: objects above 1 mm/h and at least 20 km²
        (``legacy=False``, the default, uses true units):

        >>> import xarray as xr
        >>> from tintx import RunDirectory
        >>> dset = xr.open_dataset(data_dir / "CPOL_radar.nc")
        >>> run = RunDirectory(dset, "radar_estimated_rain_rate",
        ...                    x_coord="longitude", y_coord="latitude")
        >>> run.get_tracks(field_thresh=1, min_size=20, leave_bar=False)
        255
        >>> len(run.tracks), int(run.tracks.groupby(level="uid").size().max())
        (769, 17)

        The parameters used are kept with the tracks:

        >>> params = run.get_parameters()
        >>> params["MIN_SIZE"], round(params["SEARCH_MARGIN"])
        (20.0, 10000)

        Lengths, areas and speeds can carry a unit (see :mod:`tintx.units`):
        CPOL has cells of 2.5 km, so 4 cells are 25 km² and 10 km:

        >>> run.get_tracks(field_thresh=1, min_size="4 cells",
        ...                search_margin="4 cells", leave_bar=False)
        253
        >>> params = run.get_parameters()
        >>> round(params["MIN_SIZE"], 2), round(params["SEARCH_MARGIN"])
        (25.0, 10000)

        The results of tintX before the Rust core (``min_size`` in cells):

        >>> run.get_tracks(field_thresh=1, min_size=2, legacy=True, leave_bar=False)
        414

        """
        if engine not in ("rust", "python"):
            raise ValueError(f"engine must be 'rust' or 'python', not {engine!r}")
        if merge_split and engine == "python":
            raise ValueError("merge_split needs engine='rust'")
        if periodic and engine == "python":
            raise ValueError("periodic needs engine='rust'")
        with_units = [k for k, v in tracking_parameters.items() if has_unit(v)]
        if with_units and engine == "python":
            raise ValueError(f"units ({', '.join(with_units)}) need engine='rust'")
        if engine == "rust":
            with set_config(**tracking_parameters) as cfg:
                parameters = cfg.config.copy()
            return self._get_tracks_rust(
                parameters,
                tracking_parameters,
                legacy,
                flush,
                leave_bar,
                merge_split,
                periodic,
            )
        if flush:
            self.reset_tracks()
        stored = self._parameters.get(self._track_hash(), {})
        stored.update({k: float(v) for k, v in tracking_parameters.items()})
        with tqdm(
            self.grids,
            total=self.time.size - 1,
            desc="Tracking",
            leave=leave_bar,
        ) as pbar:
            with set_config(**stored) as cfg:
                num_tracks = self._get_tracks(self.grids, pbar, centre)
                self._parameters[self._track_hash()] = cfg.config.copy()
            return num_tracks

    def _get_tracks_rust(
        self,
        config: Mapping[str, float | str],
        explicit: Mapping[str, float | str],
        legacy: bool,
        flush: bool,
        leave_bar: bool,
        merge_split: bool | float = False,
        periodic: bool | str | None = None,
    ) -> int:
        """Track with the Rust core and store the tracks DataFrame."""
        import numpy as np

        from .config import DEFAULTS
        from .core import RegularTracker, _periodic, cell_sizes, periodic_axes, prefetch

        params: dict[str, float | str] = {
            k.lower(): v if isinstance(v, str) else float(v) for k, v in config.items()
        }
        params.pop("gs_alt", None)
        if not legacy:
            # values tuned to the legacy units: use the defaults of the core
            # (true units) unless the user set them
            given = {k.lower() for k in explicit}
            for key in METRIC_DEFAULTS:
                if key not in given and params[key] == DEFAULTS[key.upper()]:
                    del params[key]
        grids = self.grids
        first = next(grids)
        levels, rows, cols = first.data.shape
        lon, lat = np.asarray(first.lon.values), np.asarray(first.lat.values)
        dy: FloatArray | None = None
        dx: FloatArray | None = None
        if not legacy:
            geographic = pyproj.CRS(self.crs).is_geographic or (
                np.nanmax(np.abs(lon)) <= 360 and np.nanmax(np.abs(lat)) <= 90
            )
            dy, dx = cell_sizes(lon, lat, geographic=geographic)
            if periodic is None:
                periodic = periodic_axes(lon, geographic)
        axes = _periodic(periodic)
        dtype = "float64" if first.data.dtype == np.float64 else "float32"
        tracker = RegularTracker(
            rows,
            cols,
            dy=dy,
            dx=dx,
            legacy=legacy,
            levels=levels,
            dtype=dtype,
            outlines=True,
            merge_split=merge_split,
            periodic=axes,
            # the keys left are the tuning parameters
            **cast(TrackingParams, params),
        )
        with tqdm(total=self.time.size, desc="Tracking", leave=leave_bar) as pbar:
            tracker.push(first.data, first.time)
            pbar.update()
            for grid in prefetch(grids):
                tracker.push(grid.data, grid.time)
                pbar.update()
            table = tracker.finish()
        x, y = np.asarray(first.x.values, float), np.asarray(first.y.values, float)
        dxm = np.diff(x)[0] if x.size > 1 else 1.0
        dym = np.diff(y)[0] if y.size > 1 else 1.0
        if legacy:
            # tintX put the corner of the first cell at its centre
            x0, y0 = x.min(), y.min()
        else:
            # corner of the first cell (also for descending coordinates)
            x0, y0 = x[0] - dxm / 2, y[0] - dym / 2

        def polygon(parts: list[Outline]) -> shapely.Polygon | shapely.MultiPolygon:
            polys = [
                shapely.Polygon(
                    np.c_[x0 + e[:, 0] * dxm, y0 + e[:, 1] * dym],
                    [np.c_[x0 + h[:, 0] * dxm, y0 + h[:, 1] * dym] for h in holes],
                )
                for e, holes in parts
            ]
            return polys[0] if len(polys) == 1 else shapely.MultiPolygon(polys)

        offset_uid, offset_scan = 0, 0
        if not flush and len(self._tracks):
            uids = self._tracks.index.get_level_values(1).astype(int)
            offset_uid = int(uids.max()) + 1
            offset_scan = int(self._tracks.index.get_level_values(0).max()) + 1
        r, c = table["row"].to_numpy(), table["col"].to_numpy()
        new = pd.DataFrame(
            {
                "scan": table["scan"].to_numpy(int) + offset_scan,
                "uid": (table["uid"].to_numpy(int) + offset_uid).astype(str),
                "time": table["time"],
                "grid_x": table["grid_x"],
                "grid_y": table["grid_y"],
                "lon": np.round(lon[r, c] if lon.ndim == 2 else lon[c], 4),
                "lat": np.round(lat[r, c] if lat.ndim == 2 else lat[r], 4),
                "area": table["area"].astype(float),
                "area_km2": table["area_km2"],
                "max": table["max"],
                "mean": table["mean"],
                "isolated": table["isolated"],
                "geometry": [polygon(o) for o in table["outlines"]]
                if "outlines" in table
                else None,
            }
        )
        for key in ("split_from", "merged_into"):
            if key in table:
                none = table[key].isna().to_numpy()
                other = table[key].fillna(0).to_numpy("int64") + offset_uid
                new[key] = np.where(none, None, other.astype(str))
        new = new.set_index(["scan", "uid"])
        if flush or not len(self._tracks):
            self._tracks = new
        else:
            self._tracks = pd.concat([self._tracks, new])
        stored: dict[str, float | str] = {
            k.upper(): v for k, v in tracker.params.items()
        }
        stored["LEGACY"] = float(legacy)
        stored["PERIODIC_X"] = float("x" in axes)
        stored["PERIODIC_Y"] = float("y" in axes)
        self._parameters[self._track_hash()] = stored
        self.timings = tracker.timings
        return tracker.cells_tracked

    @property
    def grids(self) -> Iterator[GridType]:
        """Iterator holding longitude/latitude/time and data."""
        yield from get_grids(
            self.data,
            (0, self.time.size),
            self.lons,
            self.lats,
            self.time,
            varname=self.var_name,
        )

    @property
    def tracks(self) -> pd.DataFrame:
        """Pandas ``DataFrame`` representation of the tracked cells."""
        # todo: cache GeoDataFrame like the normal DataFrame
        # only convert into GeoDataFrame if geometry-column is available
        # for backwards compatibility reasons
        if "geometry" in self._tracks.columns:
            return gpd.GeoDataFrame(self._tracks.copy(), crs=pyproj.CRS(self.crs))
        else:
            return self._tracks

    def save_tracks(self, output: str | Path) -> None:
        """Save tracked data to hdf5 table.

        Parameters
        ----------
        output: Path, str
            Filename where the output will be saved to.

        Examples
        --------
        >>> import xarray as xr
        >>> from tintx import RunDirectory
        >>> run = RunDirectory(xr.open_dataset(data_dir / "CPOL_radar.nc"),
        ...                    "radar_estimated_rain_rate",
        ...                    x_coord="longitude", y_coord="latitude")
        >>> _ = run.get_tracks(field_thresh=1, min_size=20, leave_bar=False)
        >>> run.save_tracks(tmp_path / "tracks.h5")
        >>> (tmp_path / "tracks.h5").is_file()
        True

        See Also
        --------
        :class:`from_dataframe`

        """
        output = Path(output).expanduser().absolute()
        metadata = self._metadata.copy()
        metadata["files"] = self._files
        with pd.HDFStore(output, "w") as hdf5:
            with warnings.catch_warnings():
                warnings.simplefilter(
                    action="ignore", category=pd.errors.PerformanceWarning
                )
                tracks = self._tracks.copy()
                # only save track geometries and crs as wkt strings if geometry-column
                # is available for backwards compatibility reasons
                if "geometry" in tracks.columns:
                    tracks["geometry"] = self.tracks.geometry.map(str)
                    metadata["crs"] = self.crs
                hdf5.put("tintx_tracks", tracks, track_times=False)
                self._metadata_reader.save(hdf5)
            table = get_storer(hdf5, "tintx_tracks")
            table.attrs.track_meta = metadata
            table.attrs.tracking_parameters = self._parameters[self._track_hash()]

    @classmethod
    def from_dataframe(
        cls, track_file: str | Path, dataset: xr.Dataset | None = None
    ) -> RunDirectory:
        """Create an instance of the :class:`RunDirectory` class from tintx tracks.

        Parameters
        ----------
        track_file: str, pathlib.Path
            Path to the hdf5 file containing the tint tracks
        dataset: xr.Dataset, default: None
            xarray Dataset holding the data of the tracked field.
            if None (default) the dataset will be re opened from the files.
            Note: this only works if the previous instance of the tracking
            class was instanciated with the :class:`from_files` method.

            If the dataset can't be opened an empty data set is created
            instead.

        Examples
        --------
        Save tracks and load them again, with the data:

        >>> import xarray as xr
        >>> from tintx import RunDirectory
        >>> dset = xr.open_dataset(data_dir / "CPOL_radar.nc")
        >>> run = RunDirectory(dset, "radar_estimated_rain_rate",
        ...                    x_coord="longitude", y_coord="latitude")
        >>> _ = run.get_tracks(field_thresh=1, min_size=20, leave_bar=False)
        >>> run.save_tracks(tmp_path / "tracks.h5")
        >>> loaded = RunDirectory.from_dataframe(tmp_path / "tracks.h5", dset)
        >>> len(loaded.tracks), loaded.get_parameters()["MIN_SIZE"]
        (769, 20.0)

        See Also
        --------
        :class:`save_tracks`

        """
        track_file = Path(track_file).expanduser().absolute()
        with pd.HDFStore(track_file) as hdf5:
            # save_tracks writes a DataFrame
            tracks = cast(pd.DataFrame, pd.read_hdf(hdf5, "tintx_tracks"))
            metadata = get_storer(hdf5, "tintx_tracks").attrs.track_meta.copy()
            coord_dataset = MetaData.dataset_from_coords(hdf5)

        files = metadata.pop("files", "")
        var_name = metadata.pop("var_name", "")
        start = metadata.pop("start", None) or None
        end = metadata.pop("end", None) or None
        open_args: OpenArgs = metadata
        try:
            if dataset is None:
                cls_instance = cls.from_files(
                    files,
                    var_name,
                    start=start,
                    end=end,
                    **open_args,
                )
            else:
                cls_instance = cls(dataset, var_name, _files=files, **open_args)
        except Exception as error:
            warnings.warn(
                "Could not access original data, creating empty dataset "
                f"the reason for the failure was:\n{error}",
                stacklevel=2,
            )
            cls_instance = cls(coord_dataset, var_name, **open_args)
        # the saved attrs.tracking_parameters are not restored (as before: the
        # old code wrote them into a copy, the _metadata property)
        # apply geometry conversion only if geometry-column is available
        # for backwards compatibility reasons
        if "geometry" in tracks.columns:
            tracks["geometry"] = pd.Series(
                [wkt.loads(g) for g in tracks["geometry"]], index=tracks.index
            )
            # add crs as wkt
            cls_instance.crs = metadata["crs"]
        cls_instance.reset_tracks(tracks)
        return cls_instance

    def get_parameters(
        self, tracks: pd.DataFrame | None = None
    ) -> dict[str, float | str]:
        """Get the parameters of given cell tracks.

        Parameters
        ----------
        tracks: pd.DataFrame, default: None
            The tracks ``DataFrame`` that is the result of the tuning
            parameters in question.

        Returns
        -------
        dict: dictionary holding the tuning parameters for the given tracks.

        Raises
        ------
        ValueError: if no parameters matching the input tracks ``DataFrame``
                    could be found.

        Examples
        --------
        >>> import xarray as xr
        >>> from tintx import RunDirectory
        >>> run = RunDirectory(xr.open_dataset(data_dir / "CPOL_radar.nc"),
        ...                    "radar_estimated_rain_rate",
        ...                    x_coord="longitude", y_coord="latitude")
        >>> _ = run.get_tracks(field_thresh=1, min_size=20, leave_bar=False)
        >>> params = run.get_parameters()
        >>> params["FIELD_THRESH"], params["LEGACY"]
        (1.0, 0.0)

        """
        try:
            return self._parameters[self._track_hash(tracks)]
        except KeyError as error:
            raise ValueError(
                "Could not retrieve parameters for given tracks"
            ) from error

    def _track_hash(self, tracks: pd.DataFrame | None = None) -> str:
        if tracks is None:
            tracks = self._tracks
        df_hash = hashlib.sha512(tracks.to_string().encode("utf-8"))
        return df_hash.hexdigest()

    @property
    def _metadata(self) -> TrackMeta:
        return {
            "x_coord": str(self.lons.name),
            "y_coord": str(self.lats.name),
            "time_coord": str(self.time.name),
            "var_name": self.var_name,
            "start": str(self.start),
            "end": str(self.end),
        }

    def reset_tracks(self, tracks: pd.DataFrame | None = None) -> None:
        """Override the tack data with a given DataFrame.

        Parameters
        ----------
        tracks: pd.DataFrame, default: None
            Tracking information used to override the current tarcks.
            If None (default) an empty DataFrame will be used.

        Examples
        --------
        >>> import xarray as xr
        >>> from tintx import RunDirectory
        >>> run = RunDirectory(xr.open_dataset(data_dir / "CPOL_radar.nc"),
        ...                    "radar_estimated_rain_rate",
        ...                    x_coord="longitude", y_coord="latitude")
        >>> _ = run.get_tracks(field_thresh=1, min_size=20, leave_bar=False)
        >>> len(run.tracks)
        769
        >>> run.reset_tracks()
        >>> len(run.tracks)
        0

        """
        self.record = None
        self.counter = None
        self.current_objects = None
        if tracks is None:
            self._tracks = pd.DataFrame()
        else:
            self._tracks = tracks
        self._save()

    def animate(
        self,
        vmin: float = 0.01,
        vmax: float = 15,
        ax: GeoAxesSubplot | None = None,
        cmap: str | mpl.colors.Colormap = "Blues",
        alt: float | None = None,
        fps: float = 5,
        isolated_only: bool = False,
        tracers: bool = False,
        dt: float = 0,
        plot_style: dict[str, float | int | str] | None = None,
    ) -> FuncAnimation:
        """Create a animation of tracked cells.

        Parameters
        ----------
        vmin : float, default: 0.01
            Minimum values for the colormap.
        vmax : float, default: 15.0
            Maximum values for the colormap.
        isolated_only: bool, default: False
            If true, only annotates uids for isolated objects.
        cmap: str, default: Blues
            Colormap used for plotting the tracked fields.
        alt: float, default: None
            Altitude to be plotted in meters, for 3D data only.
        tracers: bool, default: False
            Plot traces of animated cells
        dt: float, default: 0
            Time shift in hours that is applied to the data, this can be
            useful if time data is in utc but should be displayed in
            another time zone.
        fps: int, default: 5
            Frames per second for output.
        ax: cartopy.mpl.geoaxes.GeoAxesSubplot, default: None
            Axes object that is used to create the animation. If None (default)
            a new axes object will be created.
        plot_style: dict
            Additional keyword arguments passed to the plotting routine.

        Returns
        -------
        matplotlib.animation.FuncAnimation:
            See `FuncAnimation <https://matplotlib.org/stable/api/_as_gen/matplotlib.animation.FuncAnimation.html>`_
            for more details.

        Examples
        --------
        Animate the first two hours of the CPOL day and save the animation:

        >>> import xarray as xr
        >>> from tintx import RunDirectory
        >>> dset = xr.open_dataset(data_dir / "CPOL_radar.nc").isel(time=slice(0, 12))
        >>> run = RunDirectory(dset, "radar_estimated_rain_rate",
        ...                    x_coord="longitude", y_coord="latitude")
        >>> _ = run.get_tracks(field_thresh=1, min_size=20, leave_bar=False)
        >>> anim = run.animate(vmax=3, fps=2, plot_style={"lw": 1})
        >>> anim.save(tmp_path / "cpol.gif", writer="pillow")  # doctest: +SKIP

        """
        return full_domain(
            self,
            self.grids,
            vmin=vmin,
            vmax=vmax,
            ax=ax,
            cmap=cmap,
            alt=alt,
            fps=fps,
            isolated_only=isolated_only,
            tracers=tracers,
            dt=dt,
            plot_style=plot_style,
        )

    def plot_trajectories(
        self,
        label: bool = False,
        ax: GeoAxesSubplot | None = None,
        uids: list[str] | None = None,
        mintrace: int = 2,
        size: int = 50,
        thresh: float = -1.0,
        color: str | None = None,
        plot_style: dict[str, float | int | str] | None = None,
    ) -> GeoAxesSubplot:
        """Plot traces of trajectories for each cell track.

        This code is a fork of ``plot_traj`` method in the plot module from the
        trackpy project see http://soft-matter.github.io/trackpy for more
        details

        Parameters
        ----------
        label : boolean, default: False
            Set to True to write cell uids next to trajectories.
        ax: cartopy.mpl.geoaxes.GeoAxesSubplot, default: None
            Axes object that is used to create the animation. If None (default)
            a new axes object will be created.
        uids : list[str], default: None
            a preset of stroms to be drawn, instead of all (default)
        color : str, default: None
            A pre-defined color, if None (default) each track will be assigned
            a different color.
        thresh : float, default: -1
            Plot only trajectories with average intensity above this value.
        mintrace : int, default 2
            Minimum length of a trace to be plotted
        plot_style: dict
            Additional keyword arguments passed through to the
            ``Axes.plot(...)``

        Returns
        -------
        cartopy.mpl.geoaxes.GeoAxesSubplot


        Examples
        --------
        >>> import xarray as xr
        >>> from tintx import RunDirectory
        >>> run = RunDirectory(xr.open_dataset(data_dir / "CPOL_radar.nc"),
        ...                    "radar_estimated_rain_rate",
        ...                    x_coord="longitude", y_coord="latitude")
        >>> _ = run.get_tracks(field_thresh=1, min_size=20, leave_bar=False)
        >>> ax = run.plot_trajectories(thresh=2, mintrace=4,
        ...                            plot_style={"ms": 25, "lw": 1})
        >>> ax.figure.savefig(tmp_path / "tracks.png")

        """
        return plot_traj(
            self.tracks,
            self.lons,
            self.lats,
            ax=ax,
            label=label,
            uids=uids,
            mintrace=mintrace,
            size=size,
            thresh=thresh,
            color=color,
            plot_style=plot_style,
        )
