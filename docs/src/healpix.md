# Tracking on HEALPix

[HEALPix](https://healpix.jpl.nasa.gov) divides the sphere into cells of equal
area. tintX tracks on the nested scheme directly, on the whole sphere or on a
regional subset, without regridding to latitude-longitude.

## Usage

A dataset is on HEALPix if its grid mapping variable (named in the
`grid_mapping` attribute of the variable, or `crs`) has
`grid_mapping_name: healpix` and `refinement_level` (or `healpix_nside`), as
written by [easygems](https://easy.gems.dkrz.de) and grid-doctor. The cells are
the values of the `cell` coordinate.

```python
import xarray as xr
import tintx

ds = xr.open_zarr("cmorph.zarr", group="30min/mean/level_10")
day = ds.sel(time="2020-01-25")
tracks = day.tint.track(
    "pr",
    field_thresh=3.0,          # mm/h if pr is in mm/h
    min_size=433.0,            # km², about 7 cells at level 10
    search_margin=27_000.0,    # m
    flow_margin=500_000.0,     # m
    max_flow_mag=40.0,         # m/s
)
```

A regional subset is tracked the same way; only the cells in `cell` are used,
the rest of the sphere counts as empty:

```python
europe = day.where((day.lat > 35) & (day.lat < 72) & (day.lon > -15)
                   & (day.lon < 40), drop=True)
tracks = europe.tint.track("pr", field_thresh=3.0, min_size=433.0)
```

Data with a level dimension, e.g. `(time, plev, cell)`, are tracked on the
maximum over the levels.

The data are read in blocks of time steps that fit the chunks of the store
(at most 256 MiB, e.g. 4 steps at level 10 for chunks of 16 steps), and the
next block is read while the current one is tracked. Reading one step at a
time decodes every chunk again for each of its steps: one day of CMORPH at
level 10 from a Zarr store on S3 took 20 s that way and 9 s in blocks.
`read_steps=` sets the block length.

## How it works

The steps are those of TINT, adapted to the sphere:

1. **Detection.** Cells above `field_thresh` are joined with their four edge
   neighbours (north-east, north-west, south-east, south-west in the nested
   scheme), objects smaller than `min_size` km² are dropped.
2. **Prediction.** Phase correlation needs a plane, so the motion comes from
   the track history instead: an object moves with its own velocity of the
   last step (`motion = "own"`); a new object takes the mean velocity of the
   tracked objects within `flow_margin` metres (`"ambient"`); without
   neighbours it is assumed not to move (`"none"`). Speeds are clipped to
   `max_flow_mag`.
3. **Matching.** Objects of the next frame within `search_margin` metres of
   the predicted centre are candidates. The cost is the great circle distance
   in cells plus the size change, as in TINT, and the assignment is solved
   exactly (Hungarian method) on each group of objects that compete.
4. **Isolation.** As on regular grids: no other object may be connected to
   the object by cells above `iso_thresh`, and the field smoothed with a
   Gaussian of `iso_smooth` cells may have only one maximum there (compared
   with the 8 neighbours). The smoothing is a diffusion: ⌈2.5 σ²⌉ steps of the
   mean of a cell and its 4 edge neighbours, computed only around candidate
   regions.

## Columns of the tracks

| column | meaning |
|---|---|
| `scan`, `uid` | time step, track id |
| `time` | time of the step |
| `obs_num` | number of the step within the track |
| `lon`, `lat` | centre of the object (degrees, area weighted on the sphere) |
| `area`, `area_km2` | size in cells and in km² |
| `max`, `mean` | maximum and mean of the field |
| `isolated` | result of the isolation test |
| `split_from`, `merged_into` | with `merge_split=True`: uid of the parent or of the track merged into, missing for none ([details](algorithm.md#merging-and-splitting)) |
| `u`, `v` | velocity east and north (m/s) used for the prediction |
| `motion` | where `u`, `v` came from: `own`, `ambient`, `none`, `last` (last frame) |

With `tintx.core.HealpixTracker(..., keep_cells=True)` the cells of every
object are listed in a `cells` column.

Save the tracks with `tintx.write_tracks(tracks, "tracks.parquet", data=ds)`
(GeoParquet, also on S3) and read them with `tintx.open_tracks`, see
[Output and reading tracks](output.md).

## Not yet available on HEALPix

- Outlines (`geometry`); use `keep_cells=True` instead.
- `RunDirectory` plotting and animation.

## Performance

One day of CMORPH at level 10 (12.6 million cells, 48 half-hourly steps) takes
8.8 s and 370 MiB, with 10 042 tracks. See [Performance](performance.md).
