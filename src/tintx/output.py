"""Write and read tracks as GeoParquet.

Tracks are saved in a directory, on a local disk or on object storage (any
`fsspec <https://filesystem-spec.readthedocs.io>`_ URL, e.g. ``s3://``)::

    tracks.parquet/
        _tintx.json            metadata of the whole dataset
        part-<name>.parquet    the tracks of one writer (GeoParquet 1.1)
        _parts/<name>.json     files, period and time steps of that part
        _grid/<hash>.parquet   coordinates of the grid of a part

The tracks of all parts are one table: read it with :func:`open_tracks`,
:meth:`tintx.RunDirectory.from_dataframe` or any Parquet reader
(``tracks.parquet/part-*.parquet``). Readers skip the files that start with
``_``. Several writers (e.g. the jobs of a Slurm array) can add their own
part to the same dataset at the same time, see :func:`write_tracks`.

Examples
--------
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
>>> path = tintx.write_tracks(tracks, tmp_path / "tracks.parquet", data=ds)
>>> sorted(p.name for p in (tmp_path / "tracks.parquet").iterdir())
['_grid', '_parts', '_tintx.json', 'part-0.parquet']
>>> tintx.open_tracks(tmp_path / "tracks.parquet", columns=["uid", "lon"])
  uid  lon
0   0  1.4
1   0  1.6
2   0  1.8
3   0  2.0

"""

from __future__ import annotations

import hashlib
import io
import json
import re
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from importlib.metadata import version as _version
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeAlias, TypedDict, cast

import cftime
import fsspec
import geopandas as gpd
import numpy as np
import numpy.typing as npt
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pads
import pyarrow.parquet as pq
import xarray as xr

from .helpers import MetaData, TrackMeta, convert_to_cftime, get_storer
from .types import Datetime64

if TYPE_CHECKING:
    from fsspec import AbstractFileSystem

__all__ = [
    "FORMAT_VERSION",
    "open_dataset",
    "open_tracks",
    "read_metadata",
    "write_tracks",
]

FORMAT_VERSION = 1
"""Version of the layout written by :func:`write_tracks`."""
ROW_GROUP_SIZE = 50_000
"""Rows per row group: about 10 to 50 MB of compressed tracks with outlines."""
HDF5_SUFFIXES = (".h5", ".hdf5", ".hdf", ".he5")
"""Suffixes of the HDF5 files written by older tintX versions."""
TIME_UNITS = "seconds since 1970-01-01T00:00:00"
"""Units of the time steps in the part metadata."""
_HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
_STANDARD = ("standard", "gregorian", "proleptic_gregorian")
_PART = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_ISO = re.compile(
    r"^(-?\d+)-(\d+)-(\d+)[T ](\d+):(\d+):(\d+)(?:\.(\d{1,6}))?$",
)

JsonValue: TypeAlias = (
    "str | int | float | bool | list[JsonValue] | dict[str, JsonValue] | None"
)
"""A value that can be written to JSON."""
PathLike: TypeAlias = "str | Path"
"""A local path or an fsspec URL (``s3://bucket/tracks.parquet``)."""
StorageOptions: TypeAlias = "Mapping[str, object]"
"""Keyword arguments of the fsspec file system (e.g. ``endpoint_url``)."""
Filter: TypeAlias = "tuple[str, str, object]"
"""A filter ``(column, operator, value)``, e.g. ``("uid", "==", "12")``."""
Filters: TypeAlias = "pc.Expression | Sequence[Filter] | Sequence[Sequence[Filter]]"
"""A pyarrow expression or filters as in :func:`pandas.read_parquet`."""
TimeEncoding = Literal["timestamp", "string", "number"]


class HealpixMeta(TypedDict):
    """The HEALPix grid of the tracks."""

    depth: int
    indexing: str
    regional: bool


class DatasetMeta(TypedDict):
    """Metadata of a track dataset (``_tintx.json``)."""

    format: str
    format_version: int
    tintx_version: str
    grid: str
    var_name: str
    x_coord: str
    y_coord: str
    time_coord: str
    crs: str | None
    healpix: HealpixMeta | None
    partitioned: bool
    time_encoding: TimeEncoding
    calendar: str
    dims: list[str]
    parameters: dict[str, float | str]
    attrs: dict[str, dict[str, JsonValue]]


class PartMeta(TypedDict):
    """Metadata of one part (``_parts/<name>.json``)."""

    part: str
    rows: int
    files: str | list[str]
    start: str
    end: str
    time_units: str
    times: list[float]
    sizes: dict[str, int]
    grid: str | None
    written: str


GridArrays: TypeAlias = (
    "dict[str, tuple[tuple[str, ...], npt.NDArray[np.generic[object]]]]"
)
"""Coordinates of a grid: name to (dims, values)."""
_COMPARED = (
    "format",
    "grid",
    "var_name",
    "x_coord",
    "y_coord",
    "time_coord",
    "crs",
    "healpix",
    "partitioned",
    "time_encoding",
    "calendar",
    "dims",
    "parameters",
)
"""Keys of ``_tintx.json`` that all parts must share."""


def time_numbers(
    values: npt.NDArray[np.generic[object]],
) -> tuple[list[float], str]:
    """Return times as numbers in :data:`TIME_UNITS` and their calendar.

    Examples
    --------
    >>> time_numbers(np.array(["2020-01-01T01"], dtype="datetime64[s]"))
    ([1577840400.0], 'standard')

    """
    if values.dtype.kind in "iuf":
        return [float(v) for v in values.reshape(-1)], "standard"
    dates = [
        convert_to_cftime(cast("Datetime64 | cftime.datetime", t))
        for t in values.reshape(-1)
    ]
    if not dates:
        return [], "standard"
    calendar = dates[0].calendar
    numbers = np.asarray(cftime.date2num(dates, TIME_UNITS, calendar=calendar))
    return [float(n) for n in numbers], calendar


def to_json(value: object) -> JsonValue:
    """Make a netCDF attribute writable to JSON.

    Examples
    --------
    >>> to_json(np.float32(1.5)), to_json(np.arange(3)), to_json(b"mm")
    (1.5, [0, 1, 2], 'mm')

    """
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, np.generic):
        return to_json(value.item())
    if isinstance(value, np.ndarray):
        return [to_json(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [to_json(v) for v in value]
    if isinstance(value, Mapping):
        return {str(k): to_json(v) for k, v in value.items()}
    return str(value)


def attrs_to_json(attrs: Mapping[Hashable, object]) -> dict[str, JsonValue]:
    """Attributes of a variable as JSON values."""
    return {str(k): to_json(v) for k, v in attrs.items()}


def is_hdf5(path: PathLike) -> bool:
    """Return ``True`` for an HDF5 track file of older tintX versions.

    Detected by the suffix or, for a local file, by its first bytes.
    """
    text = str(path)
    if text.lower().endswith(HDF5_SUFFIXES):
        return True
    local = Path(text).expanduser()
    if "://" not in text and local.is_file():
        with local.open("rb") as stream:
            return stream.read(8) == _HDF5_MAGIC
    return False


def _filesystem(
    path: PathLike, storage_options: StorageOptions | None
) -> tuple[AbstractFileSystem, str]:
    text = str(path)
    if "://" not in text:
        text = str(Path(text).expanduser().absolute())
    fs, root = fsspec.url_to_fs(text, **dict(storage_options or {}))
    return fs, root.rstrip("/")


def _part_name(part: str | int | None) -> str:
    name = "0" if part is None else str(part)
    if not _PART.match(name):
        raise ValueError(
            f"part must be letters, digits, '_', '.' or '-' (not first): {name!r}"
        )
    return name


def _read_json(fs: AbstractFileSystem, path: str) -> object:
    return json.loads(fs.cat_file(path))


def _write_json(fs: AbstractFileSystem, path: str, value: Mapping[str, object]) -> None:
    fs.pipe_file(path, json.dumps(value, indent=1, sort_keys=True).encode())


def read_metadata(
    path: PathLike, *, storage_options: StorageOptions | None = None
) -> tuple[DatasetMeta, list[PartMeta]]:
    """Read the metadata of a track dataset and of its parts (sorted by name).

    Examples
    --------
    >>> import pandas as pd, tintx
    >>> tracks = pd.DataFrame({"scan": [0, 1], "uid": ["0", "0"],
    ...                        "time": pd.date_range("2020", periods=2, freq="h"),
    ...                        "lon": [1.0, 1.5], "lat": [0.0, 0.0]})
    >>> _ = tintx.write_tracks(tracks, tmp_path / "t.parquet",
    ...                        parameters={"FIELD_THRESH": 1.0})
    >>> meta, parts = tintx.read_metadata(tmp_path / "t.parquet")
    >>> meta["parameters"], [p["rows"] for p in parts]
    ({'FIELD_THRESH': 1.0}, [2])

    """
    fs, root = _filesystem(path, storage_options)
    meta_file = f"{root}/_tintx.json"
    if not fs.exists(meta_file):
        raise FileNotFoundError(f"no tintX track dataset: {path} (no _tintx.json)")
    meta = cast(DatasetMeta, _read_json(fs, meta_file))
    if meta.get("format") != "tintx-tracks":
        raise ValueError(f"not a tintX track dataset: {path}")
    if int(meta["format_version"]) > FORMAT_VERSION:
        raise ValueError(
            f"{path} has format version {meta['format_version']}, this tintX "
            f"reads up to {FORMAT_VERSION}: update tintX"
        )
    parts = [
        cast(PartMeta, _read_json(fs, f))
        for f in sorted(fs.glob(f"{root}/_parts/*.json"))
    ]
    return meta, parts


def _clear(fs: AbstractFileSystem, root: str) -> None:
    """Remove the files of a track dataset (and nothing else)."""
    if not fs.exists(root):
        return
    if not fs.isdir(root):
        raise FileExistsError(f"{root} exists and is not a directory")
    files = [
        *fs.glob(f"{root}/part-*.parquet"),
        *fs.glob(f"{root}/_parts/*.json"),
        *fs.glob(f"{root}/_grid/*.parquet"),
    ]
    if fs.exists(f"{root}/_tintx.json"):
        files.append(f"{root}/_tintx.json")
    for file in files:
        fs.rm_file(file)


def _check_same(old: DatasetMeta, new: DatasetMeta, path: str) -> None:
    for key in _COMPARED:
        if old.get(key) != new.get(key):
            raise ValueError(
                f"{path}: the parts must share {key!r}: the dataset has "
                f"{old.get(key)!r}, this part {new.get(key)!r}"
            )


def encode_time(df: pd.DataFrame, column: str = "time") -> tuple[str, TimeEncoding]:
    """Store the times of a column as Parquet can: ``(calendar, encoding)``.

    Times of the standard calendars become timestamps, those of other
    calendars (cftime) ISO strings; numbers are kept. ``df`` is changed.

    Examples
    --------
    >>> df = pd.DataFrame({"time": [cftime.Datetime360Day(2000, 2, 30, 12)]})
    >>> encode_time(df), df.time.tolist()
    (('360_day', 'string'), ['2000-02-30T12:00:00'])

    """
    times = df[column]
    if pd.api.types.is_datetime64_any_dtype(times):
        return "standard", "timestamp"
    if pd.api.types.is_numeric_dtype(times) or not len(times):
        return "standard", "number"
    # 0-d arrays (of cftime dates) as their values
    items: list[object] = [
        v.item() if isinstance(v, np.ndarray) else v for v in times.tolist()
    ]
    first = items[0]
    if isinstance(first, cftime.datetime):
        calendar = first.calendar
        iso = [
            t.isoformat() if isinstance(t, cftime.datetime) else "NaT" for t in items
        ]
        if calendar in _STANDARD:
            df[column] = pd.to_datetime(iso)
            return calendar, "timestamp"
        strings = [None if t == "NaT" else t for t in iso]
        df[column] = pd.Series(strings, index=df.index, dtype=object)
        return calendar, "string"
    df[column] = pd.to_datetime(pd.Series([str(v) for v in items], index=df.index))
    return "standard", "timestamp"


def decode_time(
    df: pd.DataFrame, calendar: str, encoding: TimeEncoding, column: str = "time"
) -> None:
    """Turn times written by :func:`encode_time` back into cftime dates.

    Examples
    --------
    >>> df = pd.DataFrame({"time": [cftime.Datetime360Day(2000, 2, 30, 12)]})
    >>> decode_time(df, *encode_time(df))
    >>> df.time[0]
    cftime.datetime(2000, 2, 30, 12, 0, 0, 0, calendar='360_day', has_year_zero=True)

    """
    if encoding != "string":
        return
    dates: list[cftime.datetime | None] = []
    for value in df[column].tolist():
        match = _ISO.match(str(value)) if value is not None else None
        if match is None:
            dates.append(None)
            continue
        y, mo, d, h, mi, s, frac = match.groups()
        dates.append(
            cftime.datetime(
                int(y),
                int(mo),
                int(d),
                int(h),
                int(mi),
                int(s),
                int((frac or "0").ljust(6, "0")),
                calendar=calendar,
            )
        )
    df[column] = pd.Series(dates, index=df.index, dtype=object)


def _flat(tracks: pd.DataFrame) -> pd.DataFrame:
    """Return the tracks as a flat table (the index as columns)."""
    names = [n for n in tracks.index.names if n is not None]
    return tracks.reset_index() if names else tracks.reset_index(drop=True)


def _prefix(df: pd.DataFrame, column: str, name: str) -> None:
    """Prefix the uids of a column with the part name (missing stay missing)."""
    values = [None if pd.isna(v) else f"{name}:{v}" for v in df[column].astype(object)]
    df[column] = pd.Series(values, index=df.index, dtype=object)


def _grid_table(
    grid: GridArrays,
) -> tuple[pa.Table, str]:
    """One row, one list column per coordinate; dims and shapes as metadata."""
    columns: dict[str, pa.Array] = {}
    layout: dict[str, dict[str, list[str] | list[int]]] = {}
    digest = hashlib.sha256()
    for name, (dims, values) in sorted(grid.items()):
        flat = np.ascontiguousarray(values).reshape(-1)
        if flat.dtype.kind in "OUS":
            flat = flat.astype(str)
        columns[name] = pa.ListArray.from_arrays([0, flat.size], pa.array(flat))
        layout[name] = {"dims": list(dims), "shape": list(values.shape)}
        digest.update(f"{name}{dims}{values.shape}{flat.dtype}".encode())
        digest.update(flat.tobytes())
    table = pa.table(columns).replace_schema_metadata(
        {"tintx": json.dumps(layout, sort_keys=True)}
    )
    return table, digest.hexdigest()[:16]


def read_grid(
    path: PathLike, grid: str, *, storage_options: StorageOptions | None = None
) -> GridArrays:
    """Read the coordinates of a part's grid (``grid`` of its metadata)."""
    fs, root = _filesystem(path, storage_options)
    with fs.open(f"{root}/_grid/{grid}.parquet", "rb") as stream:
        table = pq.read_table(stream)
    metadata = table.schema.metadata or {}
    layout = cast(
        dict[str, dict[str, list[int] | list[str]]],
        json.loads(metadata.get(b"tintx", b"{}")),
    )
    out: GridArrays = {}
    for name, info in layout.items():
        values = np.asarray(table.column(name)[0].values.to_numpy(zero_copy_only=False))
        shape = tuple(int(s) for s in info["shape"])
        dims = tuple(str(d) for d in info["dims"])
        out[name] = (dims, values.reshape(shape))
    return out


def save(
    tracks: pd.DataFrame,
    path: PathLike,
    meta: DatasetMeta,
    part_meta: PartMeta,
    grid: GridArrays,
    *,
    part: str | int | None = None,
    storage_options: StorageOptions | None = None,
    row_group_size: int = ROW_GROUP_SIZE,
) -> str:
    """Write one part of a track dataset; return the URL of the part file.

    The building block of :func:`write_tracks` and
    :meth:`tintx.RunDirectory.save_tracks`: ``meta`` and ``part_meta`` are
    completed here (rows, grid, encoding, partitioned).
    """
    text = str(path)
    if text.lower().endswith(HDF5_SUFFIXES):
        raise ValueError(
            f"tintX writes GeoParquet, not HDF5: use a name like "
            f"{Path(text).with_suffix('.parquet').name!r}"
        )
    name = _part_name(part)
    fs, root = _filesystem(path, storage_options)
    df = _flat(tracks)
    if part is not None and len(df):
        for key in ("uid", "split_from", "merged_into"):
            if key in df.columns:
                _prefix(df, key, name)
        df.insert(0, "part", name)
    calendar = meta["calendar"]
    encoding: TimeEncoding = meta["time_encoding"]
    if "time" in df.columns and len(df):
        calendar, encoding = encode_time(df)
        df = df.sort_values(["time", "uid"], kind="stable", ignore_index=True)
    meta = cast(
        DatasetMeta,
        {
            **meta,
            "partitioned": part is not None,
            "calendar": calendar,
            "time_encoding": encoding,
        },
    )
    meta_file = f"{root}/_tintx.json"
    if part is None:
        _clear(fs, root)
    elif fs.exists(meta_file):
        _check_same(cast(DatasetMeta, _read_json(fs, meta_file)), meta, text)
    elif fs.exists(root) and not fs.isdir(root):
        raise FileExistsError(f"{root} exists and is not a directory")
    fs.makedirs(f"{root}/_parts", exist_ok=True)
    grid_name: str | None = None
    if grid:
        table, grid_name = _grid_table(grid)
        grid_file = f"{root}/_grid/{grid_name}.parquet"
        if not fs.exists(grid_file):
            fs.makedirs(f"{root}/_grid", exist_ok=True)
            buffer = io.BytesIO()
            pq.write_table(table, buffer, compression="zstd")
            fs.pipe_file(grid_file, buffer.getvalue())
    buffer = io.BytesIO()
    if "geometry" in df.columns:
        gdf = gpd.GeoDataFrame(df, geometry="geometry", crs=meta["crs"])
        gdf.to_parquet(
            buffer,
            index=False,
            compression="zstd",
            schema_version="1.1.0",
            write_covering_bbox=True,
            row_group_size=row_group_size,
        )
    else:
        pq.write_table(
            pa.Table.from_pandas(df, preserve_index=False),
            buffer,
            compression="zstd",
            row_group_size=row_group_size,
        )
    part_file = f"{root}/part-{name}.parquet"
    if part is None or not fs.exists(meta_file):
        _write_json(fs, meta_file, meta)
    fs.pipe_file(part_file, buffer.getvalue())
    part_meta = cast(
        PartMeta,
        {
            **part_meta,
            "part": name,
            "rows": len(df),
            "grid": grid_name,
            "written": datetime.now(UTC).isoformat(timespec="seconds"),
        },
    )
    _write_json(fs, f"{root}/_parts/{name}.json", part_meta)
    return fs.unstrip_protocol(part_file)


def open_dataset(
    path: PathLike, *, storage_options: StorageOptions | None = None
) -> pads.Dataset:
    """Open the tracks as a lazy :class:`pyarrow.dataset.Dataset` (all parts).

    Nothing is read but the footers of the part files: filter and select
    columns with :meth:`~pyarrow.dataset.Dataset.to_table` or
    :meth:`~pyarrow.dataset.Dataset.scanner`.
    """
    fs, root = _filesystem(path, storage_options)
    files = sorted(fs.glob(f"{root}/part-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no track files (part-*.parquet) in {path}")
    return pads.dataset(files, filesystem=fs, format="parquet")


def _term(column: str, op: str, value: object) -> pc.Expression:
    field = pc.field(column)
    if op in ("in", "not in"):
        if not isinstance(value, Iterable) or isinstance(value, str):
            raise TypeError(f"{op!r} needs a collection of values, not {value!r}")
        expr = field.isin(list(value))
        return ~expr if op == "not in" else expr
    ops = {
        "=": field == value,
        "==": field == value,
        "!=": field != value,
        "<": field < value,
        "<=": field <= value,
        ">": field > value,
        ">=": field >= value,
    }
    if op not in ops:
        raise ValueError(f"unknown filter operator {op!r}")
    return ops[op]


def _filters(filters: Sequence[Filter] | Sequence[Sequence[Filter]]) -> pc.Expression:
    """Turn filters as of :func:`pandas.read_parquet` into an expression."""
    groups = (
        [cast("Sequence[Filter]", filters)]
        if filters and isinstance(filters[0][0], str)
        else cast("Sequence[Sequence[Filter]]", filters)
    )
    if not groups or not all(groups):
        raise ValueError("filters must not be empty")
    expr: pc.Expression | None = None
    for group in groups:
        terms = [_term(*f) for f in group]
        both = terms[0]
        for term in terms[1:]:
            both = both & term
        expr = both if expr is None else expr | both
    assert expr is not None
    return expr


def _expression(
    filters: Filters | None,
    bbox: tuple[float, float, float, float] | None,
    schema: pa.Schema,
) -> pc.Expression | None:
    expr: pc.Expression | None = None
    if filters is not None:
        if isinstance(filters, pc.Expression):
            expr = filters
        else:
            expr = _filters(filters)
    if bbox is not None:
        xmin, ymin, xmax, ymax = bbox
        if "bbox" in schema.names:
            box = (
                (pc.field("bbox", "xmin") <= xmax)
                & (pc.field("bbox", "xmax") >= xmin)
                & (pc.field("bbox", "ymin") <= ymax)
                & (pc.field("bbox", "ymax") >= ymin)
            )
        else:
            box = (
                (pc.field("lon") >= xmin)
                & (pc.field("lon") <= xmax)
                & (pc.field("lat") >= ymin)
                & (pc.field("lat") <= ymax)
            )
        expr = box if expr is None else expr & box
    return expr


def read_hdf5(
    path: PathLike,
) -> tuple[pd.DataFrame, TrackMeta, dict[str, float | str], Callable[[], xr.Dataset]]:
    """Tracks, metadata, parameters and grid of an HDF5 file of older tintX versions.

    Needs PyTables (``pip install 'tintx[hdf5]'``).
    """
    if find_spec("tables") is None:
        raise ImportError(
            "reading HDF5 track files needs PyTables: pip install 'tintx[hdf5]'"
        )
    from shapely import wkt

    with pd.HDFStore(Path(path).expanduser().absolute(), "r") as hdf5:
        # save_tracks wrote a DataFrame
        tracks = cast(pd.DataFrame, pd.read_hdf(hdf5, "tintx_tracks"))
        attrs = get_storer(hdf5, "tintx_tracks").attrs
        metadata = attrs.track_meta.copy()
        parameters = dict(getattr(attrs, "tracking_parameters", None) or {})
        coords = MetaData.dataset_from_coords(hdf5)
    if "geometry" in tracks.columns:
        # outlines were saved as WKT strings
        tracks["geometry"] = pd.Series(
            [wkt.loads(g) for g in tracks["geometry"]], index=tracks.index
        )
    return tracks, metadata, parameters, lambda: coords


def open_tracks(
    path: PathLike,
    *,
    columns: Sequence[str] | None = None,
    filters: Filters | None = None,
    bbox: tuple[float, float, float, float] | None = None,
    storage_options: StorageOptions | None = None,
) -> pd.DataFrame:
    """Read tracks: a :class:`geopandas.GeoDataFrame` if they have outlines.

    Only the row groups and columns needed are read (also from S3).

    Parameters
    ----------
    path:
        The dataset written by :func:`write_tracks` or
        :meth:`tintx.RunDirectory.save_tracks`: a local path or a URL like
        ``s3://bucket/tracks.parquet``. Old HDF5 files (``.h5``) are read
        whole (needs ``tintx[hdf5]``).
    columns:
        Columns to read (default: all, without the ``bbox`` column).
    filters:
        Rows to read: a :mod:`pyarrow.compute` expression, a list of
        ``(column, op, value)`` (all must hold) or a list of such lists
        (one must hold), e.g. ``[("time", ">=", pd.Timestamp("2006-11-16T03"))]``.
    bbox:
        ``(xmin, ymin, xmax, ymax)``: outlines that touch the box, or, without
        outlines (HEALPix), centres ``lon``, ``lat`` in it.
    storage_options:
        Options of the file system, e.g. ``{"endpoint_url": ...}`` for S3.

    Examples
    --------
    >>> import pandas as pd, tintx
    >>> tracks = pd.DataFrame({"scan": [0, 0, 1], "uid": ["0", "1", "0"],
    ...                        "time": pd.date_range("2020", periods=3, freq="h"),
    ...                        "lon": [1.0, 9.0, 1.5], "lat": [0.0, 5.0, 0.0]})
    >>> path = tintx.write_tracks(tracks, tmp_path / "t.parquet")
    >>> tintx.open_tracks(tmp_path / "t.parquet", filters=[("uid", "==", "0")])
       scan uid                time  lon  lat
    0     0   0 2020-01-01 00:00:00  1.0  0.0
    1     1   0 2020-01-01 02:00:00  1.5  0.0
    >>> len(tintx.open_tracks(tmp_path / "t.parquet", bbox=(5, 0, 10, 10)))
    1

    """
    if is_hdf5(path):
        if filters is not None or bbox is not None:
            raise ValueError(
                "filters need GeoParquet: convert the HDF5 file with "
                "RunDirectory.from_dataframe(old).save_tracks(new)"
            )
        tracks, metadata, _, _ = read_hdf5(path)
        df = _flat(tracks)
        if "geometry" in df.columns:
            df = gpd.GeoDataFrame(df, geometry="geometry", crs=metadata.get("crs"))
        return df if columns is None else df[list(columns)]
    meta, _ = read_metadata(path, storage_options=storage_options)
    dataset = open_dataset(path, storage_options=storage_options)
    names = [n for n in dataset.schema.names if n != "bbox"]
    table = dataset.to_table(
        columns=list(columns) if columns is not None else names,
        filter=_expression(filters, bbox, dataset.schema),
    )
    df = table.to_pandas()
    if "time" in df.columns:
        decode_time(df, meta["calendar"], meta["time_encoding"])
    if "geometry" in df.columns:
        geometry = gpd.GeoSeries.from_wkb(df["geometry"].to_numpy(), crs=meta["crs"])
        return gpd.GeoDataFrame(df.drop(columns="geometry"), geometry=geometry)[
            list(df.columns)
        ]
    return df


def write_tracks(
    tracks: pd.DataFrame,
    path: PathLike,
    *,
    data: xr.Dataset | xr.DataArray | None = None,
    var_name: str | None = None,
    part: str | int | None = None,
    parameters: Mapping[str, float | str] | None = None,
    crs: str | None = None,
    time_coord: str = "time",
    storage_options: StorageOptions | None = None,
    row_group_size: int = ROW_GROUP_SIZE,
) -> str:
    """Write tracks (e.g. of ``ds.tint.track``) as GeoParquet.

    Parameters
    ----------
    tracks:
        The tracks, e.g. of :meth:`tintx.accessor.TintAccessor.track`
        (regular grids and HEALPix).
    path:
        The dataset directory: a local path or an fsspec URL like
        ``s3://bucket/tracks.parquet``.
    data:
        The tracked dataset: its grid, coordinates and attributes are saved
        with the tracks (default: none).
    var_name:
        The tracked variable of ``data`` (not needed for one variable).
    part:
        Name of this writer's part (letters, digits, ``_``, ``.``, ``-``).
        ``None`` (default) replaces the whole dataset with one part. With a
        name only ``part-<name>.parquet`` is written (replaced) and the other
        parts are kept: several jobs can write to the same dataset. The uids
        become ``<part>:<uid>`` (and so ``split_from``, ``merged_into``) and
        a ``part`` column is added. Tracks are not joined across parts.
        All parts must share variable, grid type, crs and parameters.
    parameters:
        The tracking parameters (default: those that ``ds.tint.track`` puts
        into ``tracks.attrs``).
    crs:
        Coordinate reference system of the outlines (default: WGS 84 for
        tracks with outlines).
    time_coord:
        Name of the time coordinate of ``data``.
    storage_options:
        Options of the file system, e.g. ``{"endpoint_url": ...}`` for S3.
    row_group_size:
        Rows per Parquet row group (the unit that filters skip).

    Returns
    -------
    str: URL of the part file written.

    """
    from .accessor import _X_NAMES, _Y_NAMES, _coord, healpix_grid

    if parameters is None:
        stored = tracks.attrs.get("tintx_parameters", {})
        parameters = cast(dict[str, float | str], stored)
    if crs is None and isinstance(tracks, gpd.GeoDataFrame) and tracks.crs:
        crs = tracks.crs.to_wkt()
    elif crs is None and "geometry" in tracks.columns:
        crs = "EPSG:4326"
    meta: DatasetMeta = {
        "format": "tintx-tracks",
        "format_version": FORMAT_VERSION,
        "tintx_version": _version("tintx"),
        "grid": "unknown",
        "var_name": var_name or "",
        "x_coord": "",
        "y_coord": "",
        "time_coord": time_coord,
        "crs": crs,
        "healpix": None,
        "partitioned": part is not None,
        "time_encoding": "timestamp",
        "calendar": "standard",
        "dims": [],
        "parameters": dict(parameters),
        "attrs": {},
    }
    part_meta: PartMeta = {
        "part": "",
        "rows": 0,
        "files": "",
        "start": "",
        "end": "",
        "time_units": "",
        "times": [],
        "sizes": {},
        "grid": None,
        "written": "",
    }
    grid: GridArrays = {}
    if data is not None:
        ds = (
            data.to_dataset(name=var_name or str(data.name or "data"))
            if isinstance(data, xr.DataArray)
            else data
        )
        if var_name is None:
            fields = [str(k) for k, v in ds.data_vars.items() if v.ndim > 0]
            if len(fields) != 1:
                raise ValueError("name the tracked variable: var_name=")
            var_name = fields[0]
        da = ds[var_name]
        meta["var_name"] = var_name
        meta["dims"] = [str(d) for d in da.dims]
        names: list[str] = [str(d) for d in da.dims if d != time_coord]
        hp = healpix_grid(ds, var_name)
        if hp is None:
            meta["grid"] = "regular"
            meta["x_coord"] = _coord(ds, da, _X_NAMES, str(da.dims[-1]))
            meta["y_coord"] = _coord(ds, da, _Y_NAMES, str(da.dims[-2]))
            names += [meta["x_coord"], meta["y_coord"]]
        else:
            depth, cells, dim = hp
            meta["grid"] = "healpix"
            meta["healpix"] = {
                "depth": depth,
                "indexing": "nested",
                "regional": cells is not None,
            }
            if cells is None:
                names.remove(dim)
        for name in dict.fromkeys(names):
            if name in ds.variables:
                grid[name] = (
                    tuple(str(d) for d in ds[name].dims),
                    np.asarray(ds[name].values),
                )
        meta["attrs"] = {
            name: attrs_to_json(ds[name].attrs)
            for name in dict.fromkeys([var_name, *meta["dims"], *names])
            if name in ds.variables
        }
        part_meta["sizes"] = {str(k): int(v) for k, v in da.sizes.items()}
        if time_coord in ds.variables:
            times = ds[time_coord].values
            part_meta["times"], meta["calendar"] = time_numbers(times)
            part_meta["time_units"] = TIME_UNITS
            part_meta["start"] = str(times[0])
            part_meta["end"] = str(times[-1])
    return save(
        tracks,
        path,
        meta,
        part_meta,
        grid,
        part=part,
        storage_options=storage_options,
        row_group_size=row_group_size,
    )
