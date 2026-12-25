# Quick start

There are three ways to track:

| interface | for | returns |
|---|---|---|
| `ds.tint.track(var, ...)` | any dataset, regular or HEALPix | `pandas.DataFrame` |
| `RunDirectory(ds, var, ...)` | regular grids, with plots and saving | object with `.tracks` |
| `tintx.core.RegularTracker`, `HealpixTracker` | frames from anywhere, one at a time | `pandas.DataFrame` |

All three use the same Rust core.

## The accessor

Importing `tintx` adds a `tint` accessor to every `xarray.Dataset` and
`xarray.DataArray`:

```python
import xarray as xr
import tintx

ds = xr.open_mfdataset("CPOL_*.nc")
tracks = ds.tint.track(
    "radar_estimated_rain_rate",
    x="longitude", y="latitude",      # names of the coordinates
    field_thresh=0.5,                 # mm/h, units of the field
    min_size=20,                      # km²
)
```

Lengths, areas and speeds can carry a unit: `min_size="8 cells"`,
`search_margin="10 km"`, `flow_margin="0.2 deg"`, `max_flow_mag="90 km/h"`
(see [Choosing the parameters](tuning.md)). Global longitudes are periodic
by default (`periodic=`, see the [global example](examples/global.md)).

The coordinates are found by name if not given (`lon`, `longitude`, `x` and
`lat`, `latitude`, `y`). A dataset on a HEALPix grid is tracked on the sphere,
see [Tracking on HEALPix](healpix.md).

## RunDirectory

`RunDirectory` keeps the data and the tracks together and adds plotting,
animation and saving.

=== "Loaded dataset"

    ```python
    from tintx import RunDirectory

    run = RunDirectory(ds, "radar_estimated_rain_rate",
                       x_coord="longitude", y_coord="latitude")
    ```

=== "Files"

    ```python
    from tintx import RunDirectory

    run = RunDirectory.from_files(
        "/path/to/CPOL_*.nc", "radar_estimated_rain_rate",
        start="2006-11-16T03:00", end="2006-11-16T11:00",
        x_coord="longitude", y_coord="latitude",
    )
    ```

=== "Saved tracks"

    ```python
    from tintx import RunDirectory

    run = RunDirectory.from_dataframe("tracks.parquet")
    ```

Track, look at the tracks and plot them:

```python
n_cells = run.get_tracks(field_thresh=0.5, min_size=20)
run.tracks                     # pandas/geopandas DataFrame, index (scan, uid)
run.get_parameters()           # the parameters used, incl. LEGACY
ax = run.plot_trajectories(thresh=2, plot_style={"ms": 25, "lw": 1})
anim = run.animate(vmax=3, fps=2, plot_style={"res": "10m", "lw": 1})
run.save_tracks("tracks.parquet")  # GeoParquet: tracks, parameters, metadata
```

`get_tracks(flush=False)` appends to the tracks of an earlier call: scans and
uids continue after the existing ones.

`save_tracks` writes a GeoParquet directory, locally or to S3
(`s3://bucket/tracks.parquet`). `tintx.open_tracks("tracks.parquet",
filters=[...])` reads only the rows you need; DuckDB and Polars read it too.
See [Output and reading tracks](output.md).

### Columns of the tracks

| column | meaning |
|---|---|
| `scan`, `uid` (index) | time step, track id (string) |
| `time` | time of the step |
| `grid_x`, `grid_y` | centroid in grid cells (column, row) |
| `lon`, `lat` | coordinates of the cell nearest to the centroid |
| `area`, `area_km2` | size in grid cells and in km² (`area_km2` is missing with `legacy=True`) |
| `max`, `mean` | maximum and mean of the field in the object |
| `isolated` | no other object above `iso_thresh` touches it and it has one maximum |
| `geometry` | outline as a shapely polygon in the `x`/`y` coordinates |
| `split_from`, `merged_into` | with `merge_split=True`: uid of the track this one split from (first row) or merged into (last row), see [merging and splitting](algorithm.md#merging-and-splitting) |

## Frame by frame

For data that does not fit into an `xarray` object, or that arrives one step
at a time, push frames into a tracker yourself:

```python
import numpy as np
from tintx.core import RegularTracker, cell_sizes, prefetch

dy, dx = cell_sizes(lon, lat)                 # metres, one value per row
tracker = RegularTracker(lat.size, lon.size, dy=dy, dx=dx,
                         field_thresh=1.0, min_size=100.0)
for time, frame in prefetch(read_frames()):  # reads the next frame in a thread
    tracker.push(frame, time)
tracks = tracker.finish()
```

`prefetch` reads the next frame while the core works on the current one; the
core releases the GIL.

## Old results

`legacy=True` reproduces tintX before the Rust core, including its errors
(lengths divided by the grid shape, `min_size` in cells, see
[The algorithm](algorithm.md)). Use it to compare with earlier studies:

```python
run.get_tracks(legacy=True, field_thresh=0.5, min_size=4)
```

`engine="python"` runs the old pure Python code (slow, legacy only).

## Command line

```console
tintx track radar_estimated_rain_rate CPOL_*.nc -o tracks.parquet \
    --x-coord longitude --y-coord latitude --field-thresh 0.5 --min-size 20
tintx plot tracks.parquet -o tracks.mp4 --animate
```

Lengths are in metres and `--min-size` in km²; `--legacy` gives the old
results, `--merge-split 0.25` links merges and splits. `tintx plot` also
reads the HDF5 files of older tintX versions (with `pip install 'tintx[hdf5]'`).

`tintx --help` lists all options.
