# Output and reading tracks

**You learn:** how tintX saves tracks, how to write them locally and to S3,
how several jobs write one dataset, how to read only the rows you need, and
how to query the tracks with DuckDB and Polars.

tintX saves tracks as [GeoParquet](https://geoparquet.org) 1.1: one table
row per object and time step, compressed with zstd, sorted by time. Parquet
files can be read in parts: a reader fetches only the columns and the row
groups it needs, also over the network. Any Parquet reader can open the
tracks, tintX is not needed to read them.

## Layout

`save_tracks("tracks.parquet")` writes a directory:

```console
tracks.parquet/
    _tintx.json            variable, coordinates, crs, parameters, attributes
    part-0.parquet         the tracks (GeoParquet, outlines as WKB)
    _parts/0.json          input files, period and time steps of the part
    _grid/<hash>.parquet   the coordinates of the grid
```

The tracks are in the `part-*.parquet` files: one per writer, see
[several writers](#several-writers). pyarrow, pandas and GeoPandas read the
directory `tracks.parquet` (they skip the files that start with `_`);
DuckDB and Polars take the files `tracks.parquet/part-*.parquet`. The outlines (`geometry`) come with a `bbox` column, so that a
reader can skip row groups outside a region.

## Write

Track the CPOL radar day (see [the radar example](examples/radar.md)) and
save the tracks:

```python
import tempfile
from pathlib import Path

import pandas as pd
import xarray as xr
import tintx
from tintx import RunDirectory

work = Path(tempfile.mkdtemp(prefix="tintx-"))
ds = xr.open_dataset("docs/source/_static/data/CPOL_radar.nc")
run = RunDirectory(ds, "radar_estimated_rain_rate",
                   x_coord="longitude", y_coord="latitude")
run.get_tracks(field_thresh=1, min_size=20, leave_bar=False)
run.save_tracks(work / "tracks.parquet")
print(sorted(p.name for p in (work / "tracks.parquet").iterdir()))
```

```text
['_grid', '_parts', '_tintx.json', 'part-0.parquet']
```

The metadata is plain JSON:

```python
meta, parts = tintx.read_metadata(work / "tracks.parquet")
print(meta["var_name"], meta["grid"], meta["parameters"]["MIN_SIZE"])
print(parts[0]["rows"], parts[0]["start"], parts[0]["end"])
```

```text
radar_estimated_rain_rate regular 20.0
769 2006-11-16 00:00:00 2006-11-16 23:50:00
```

Tracks from the accessor, also on HEALPix, are saved with
`tintx.write_tracks`. Give the tracked data, so that the grid and the
attributes are saved too; the parameters come with the tracks:

```python
tracks = ds.tint.track("radar_estimated_rain_rate", x="longitude", y="latitude",
                       field_thresh=1, min_size=20)
tintx.write_tracks(tracks, work / "accessor.parquet",
                   data=ds, var_name="radar_estimated_rain_rate")
print(len(tintx.open_tracks(work / "accessor.parquet")))
```

```text
769
```

## Read only what you need

`tintx.open_tracks` returns a `GeoDataFrame` (a `DataFrame` for tracks
without outlines, like HEALPix). `columns` picks columns, `filters` rows, as
in `pandas.read_parquet`: a list of `(column, op, value)` that must all
hold, or a list of such lists of which one must hold. Times are compared
with `pd.Timestamp`:

```python
path = work / "tracks.parquet"
evening = tintx.open_tracks(
    path,
    columns=["uid", "time", "area_km2", "max"],
    filters=[("time", ">=", pd.Timestamp("2006-11-16T18:00")),
             ("time", "<", pd.Timestamp("2006-11-16T21:00"))],
)
print(len(evening), evening.time.min(), evening.time.max())
```

```text
121 2006-11-16 18:40:00 2006-11-16 20:50:00
```

One track:

```python
one = tintx.open_tracks(path, filters=[("uid", "==", "133")])
print(one[["scan", "time", "area_km2"]].round(1).to_string(index=False))
```

```text
 scan                time  area_km2
   57 2006-11-16 09:30:00      56.2
   58 2006-11-16 09:40:00     112.5
   59 2006-11-16 09:50:00     112.5
   60 2006-11-16 10:00:00     175.0
```

`bbox=(xmin, ymin, xmax, ymax)` keeps the objects whose outline touches the
box. The outlines are in the `x`/`y` coordinates of the data, metres from
the radar for CPOL (centres `lon`, `lat` for tracks without outlines):

```python
near = tintx.open_tracks(path, bbox=(-20_000, -20_000, 20_000, 20_000))
print(len(near), near.uid.nunique())
```

```text
91 24
```

`RunDirectory.from_dataframe` takes the same arguments and gives back a
`RunDirectory` for plotting:

```python
late = RunDirectory.from_dataframe(path, ds,
                                   filters=[("time", ">=", pd.Timestamp("2006-11-16T12"))])
print(len(late.tracks), late.get_parameters()["FIELD_THRESH"])
```

```text
419 1.0
```

For other queries `tintx.open_dataset` gives the lazy
[`pyarrow.dataset`](https://arrow.apache.org/docs/python/dataset.html):

```python
import pyarrow.compute as pc

dset = tintx.open_dataset(path)
big = dset.to_table(columns=["uid", "area_km2"], filter=pc.field("area_km2") > 1000)
print(big.num_rows, dset.count_rows())
```

```text
19 769
```

## Several writers

Long periods or many regions can be tracked by several jobs at once, e.g.
a Slurm job array. Give every job a `part` name: each job writes only its
own `part-<name>.parquet` and keeps the parts of the others.

* The uids become `<part>:<uid>` (also in `split_from` and `merged_into`),
  so they stay unique, and a `part` column is added.
* Tracks are not joined across parts: a storm that lives across the border
  of two periods is two tracks. Let the periods overlap, or split at quiet
  times, if that matters.
* All parts must share the variable, the grid type, the crs and the
  parameters. A part with other values is refused.
* Writing again with the same name replaces that part. `part=None` (the
  default) replaces the whole dataset.

Two "jobs", one per half day:

```python
for name, hours in [("am", slice("2006-11-16T00", "2006-11-16T11:59")),
                    ("pm", slice("2006-11-16T12", "2006-11-16T23:59"))]:
    job = RunDirectory(ds.sel(time=hours), "radar_estimated_rain_rate",
                       x_coord="longitude", y_coord="latitude")
    job.get_tracks(field_thresh=1, min_size=20, leave_bar=False)
    job.save_tracks(work / "days.parquet", part=name)

both = tintx.open_tracks(work / "days.parquet", columns=["part", "uid"])
print(both.groupby("part").uid.agg(["first", "nunique"]))
```

```text
     first  nunique
part
am    am:0      140
pm    pm:0      117
```

A job array script, one month per task (`track_month.py` reads
`SLURM_ARRAY_TASK_ID`, tracks that month and calls
`run.save_tracks("/work/project/tracks.parquet", part=f"2020-{month:02d}")`):

```console
#SBATCH --array=1-12
python track_month.py
```

## Query with DuckDB and Polars

DuckDB and Polars read the part files directly. They are not tintX
dependencies (`pip install duckdb polars`, or `tintx[examples]`):

```python
import duckdb

print(duckdb.sql(f"""
    SELECT uid, count(*) AS steps, round(max(max), 1) AS peak
    FROM read_parquet('{path}/part-*.parquet')
    GROUP BY uid ORDER BY steps DESC, uid LIMIT 3
""").fetchall())
```

```text
[('174', 17, 39.7), ('26', 17, 27.8), ('156', 16, 24.7)]
```

```python
import polars as pl

longest = (
    pl.scan_parquet(f"{path}/part-*.parquet")
    .filter(pl.col("isolated"))
    .group_by("uid")
    .agg(pl.len().alias("steps"), pl.col("area_km2").max().round(0).alias("area"))
    .sort(["steps", "uid"], descending=[True, False])
    .head(3)
    .collect()
)
print(longest.rows())
```

```text
[('174', 15, 1881.0), ('75', 12, 1719.0), ('202', 11, 1100.0)]
```

The outlines are WKB in the `geometry` column: DuckDB's `spatial`
extension (`ST_GeomFromWKB(geometry)`) and GeoPandas read them.

## S3 and other object stores

Paths can be [fsspec](https://filesystem-spec.readthedocs.io) URLs; S3
needs `s3fs` (`pip install 'tintx[s3]'`). Keys come from the usual
places (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `~/.aws`); options of
the file system, like the endpoint of a server that is not AWS, go into
`storage_options`. The examples below run against a local S3 server whose
endpoint is in `AWS_ENDPOINT_URL` (the CI uses
[versitygw](https://github.com/versity/versitygw)).

<!-- s3 -->
```python
import os

import s3fs

options = {"endpoint_url": os.environ["AWS_ENDPOINT_URL"]}
s3 = s3fs.S3FileSystem(**options)
if not s3.exists("tintx-examples"):
    s3.mkdir("tintx-examples")           # a bucket
url = "s3://tintx-examples/cpol/tracks.parquet"
print(run.save_tracks(url, storage_options=options))
```

```text
s3://tintx-examples/cpol/tracks.parquet/part-0.parquet
```

Reading with filters fetches only the row groups needed:

<!-- s3 -->
```python
remote = tintx.open_tracks(url, filters=[("uid", "==", "133")], storage_options=options)
print(len(remote), RunDirectory.from_dataframe(url, ds, storage_options=options).var_name)
```

```text
4 radar_estimated_rain_rate
```

Jobs write their parts to S3 just as to a disk:

<!-- s3 -->
```python
job.save_tracks("s3://tintx-examples/cpol/days.parquet", part="pm",
                storage_options=options)
print(s3.ls("tintx-examples/cpol/days.parquet"))
```

```text
['tintx-examples/cpol/days.parquet/_grid', 'tintx-examples/cpol/days.parquet/_parts', 'tintx-examples/cpol/days.parquet/_tintx.json', 'tintx-examples/cpol/days.parquet/part-pm.parquet']
```

DuckDB needs a secret with the endpoint; `URL_STYLE 'path'` and
`USE_SSL false` are for servers like this one on plain http:

<!-- s3 -->
```python
from urllib.parse import urlparse

endpoint = urlparse(os.environ["AWS_ENDPOINT_URL"])
con = duckdb.connect()
con.sql(f"""
    CREATE SECRET (
        TYPE s3,
        KEY_ID '{os.environ["AWS_ACCESS_KEY_ID"]}',
        SECRET '{os.environ["AWS_SECRET_ACCESS_KEY"]}',
        ENDPOINT '{endpoint.netloc}',
        URL_STYLE 'path',
        USE_SSL {str(endpoint.scheme == "https").lower()},
        REGION 'us-east-1'
    )
""")
print(con.sql(f"""
    SELECT count(*), count(DISTINCT uid)
    FROM read_parquet('{url}/part-*.parquet')
    WHERE time >= TIMESTAMP '2006-11-16 12:00'
""").fetchall()[0])
```

```text
(419, 117)
```

Polars takes the options of its object store:

<!-- s3 -->
```python
polars_options = {
    "aws_endpoint_url": os.environ["AWS_ENDPOINT_URL"],
    "aws_access_key_id": os.environ["AWS_ACCESS_KEY_ID"],
    "aws_secret_access_key": os.environ["AWS_SECRET_ACCESS_KEY"],
    "aws_region": "us-east-1",
    "aws_allow_http": "true",
}
lazy = pl.scan_parquet(f"{url}/part-*.parquet", storage_options=polars_options)
print(lazy.select(pl.len(), pl.col("uid").n_unique()).collect().row(0))
```

```text
(769, 255)
```

## HEALPix

`write_tracks` saves the level and the indexing of the grid (and the cells
of a regional grid); the tracks have centres `lon`, `lat` and no outlines,
so `bbox` selects by centre. HEALPix tracks have no `RunDirectory`: read
them with `open_tracks`. See [Tracking on HEALPix](healpix.md).

## Old HDF5 files

Older tintX versions wrote HDF5 (`.h5`). These files are still read,
whole (filters need GeoParquet), with PyTables installed
(`pip install 'tintx[hdf5]'`). Convert them once:

```python
old = "tests/data/cpol-tracks-hdf5.h5"     # written by an older tintX
converted = RunDirectory.from_dataframe(old)  # warns: the data are not there
converted.save_tracks(work / "converted.parquet")
print(len(tintx.open_tracks(work / "converted.parquet")))
```

```text
9
```

`tintx plot` reads both formats.
