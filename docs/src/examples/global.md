# Global data: across 0° and the date line

**You learn:** track on a global longitude-latitude grid, why the grid has
to be periodic, how to switch it off, plot longitudes from 0 to 360, and how
to give the parameters in degrees.

On a global grid the first and the last column are neighbours: a storm at
359.5° E that moves 1° east is at 0.5° E. tintX makes the longitudes
periodic by itself when they go once around the globe (see
`tintx.core.periodic_axes`), so objects, search boxes and shifts continue
across the edge.

## A storm crosses 0°

A round storm of 4° radius on a global 1° grid moves 3° east per hour, from
352° E across 0° to 7° E:

```python
import numpy as np
import pandas as pd
import xarray as xr
import tintx

lon = np.arange(0.5, 360, 1.0)
lat = np.arange(-30.5, 31, 1.0)
lons, lats = np.meshgrid(lon, lat)
frames = []
for hour in range(6):
    centre = (352 + 3 * hour) % 360
    distance = np.hypot((lons - centre + 180) % 360 - 180, lats)
    frames.append(np.where(distance < 4, 5.0, 0.0))
storm = xr.Dataset(
    {"pr": (("time", "lat", "lon"), np.stack(frames))},
    coords={"time": pd.date_range("2020-01-01", periods=6, freq="h"),
            "lat": lat, "lon": lon},
)
print(tintx.core.periodic_axes(storm.lon))
```

```text
x
```

The parameters can be given in degrees (one degree of a great circle,
111.2 km) or in cells:

```python
params = dict(field_thresh=1, min_size="20 cells", search_margin="5 deg")
tracks = storm.tint.track("pr", **params)
print(tracks.reset_index()[["scan", "uid", "lon", "lat"]].to_string(index=False))
```

```text
 scan uid   lon  lat
    0   0 352.5 -0.5
    1   0 354.5 -0.5
    2   0 358.5 -0.5
    3   0   0.5 -0.5
    4   0   4.5 -0.5
    5   0   6.5 -0.5
```

One track, one object per hour. `lon` and `lat` are the centre of the cell
nearest to the centroid of the object (the exact centroid, in cells, is in
`grid_x` and `grid_y`), hence steps of 2 and 4 degrees. The outline of the storm on the edge goes
on beyond 360°, so it stays one polygon:

```python
print(tracks.geometry.bounds.loc[[2, 3]])
```

```text
           minx  miny   maxx  maxy
scan uid
2    0    354.0  -4.0  362.0   4.0
3    0    357.0  -4.0  365.0   4.0
```

Without the periodic edge the storm is cut in two while it is on the edge:
the smaller piece is below `min_size`, the centre jumps, and the track
breaks:

```python
flat = storm.tint.track("pr", periodic=False, **params)
print("tracks:", flat.index.get_level_values("uid").nunique())
print("objects per hour:", flat.groupby(level="scan").size().tolist())
```

```text
tracks: 2
objects per hour: [1, 1, 1, 1, 1, 1]
```

`periodic=False` is for data that only look global, e.g. a 0..360 grid with
a gap; `periodic="x"` forces it on.

## Plotting longitudes from 0 to 360

Maps of regional data are centred on the data, whatever the longitude
convention (a region from 300 to 340° E is drawn around 320°). Maps of
global data show the whole globe with the edge of the map where there are
no tracks, so a track across 0° (or 180°) is drawn in one piece:

```python
from tintx import RunDirectory

run = RunDirectory(storm, "pr")
run.get_tracks(leave_bar=False, **params)
ax = run.plot_trajectories(label=True)
print("map centre:", ax.projection.proj4_params["pm"])
ax.set_extent([-30, 30, -20, 20], crs=tintx.visualization.GEO)  # zoom in
ax.set_title("A storm across 0° E")
```

```text
map centre: -0.5
```

<!-- figure: global-seam.png -->

![Seam](../assets/examples/global-seam.png)

## Real data: CMORPH

Four hours of CMORPH satellite precipitation (8 km, 30 minutes, 60° S to
60° N, longitudes 0 to 360) from the repository data:

```python
from pathlib import Path

files = sorted(Path("docs/source/_static/data").glob("CMORPH_*.nc"))[:4]
cmorph = xr.open_mfdataset(files, combine="by_coords")[["cmorph"]]
print(dict(cmorph.sizes), cmorph.cmorph.attrs["units"])
print("periodic:", tintx.core.periodic_axes(cmorph.lon))
```

```text
{'time': 8, 'lat': 1649, 'lon': 4948} mm/hr
periodic: x
```

The cells are 8 km at the equator and 4 km at 60°: `"10 cells"` means ten
cells of the *mean* size (about 6.6 km), so give sizes in km² or degrees
when that matters.

```python
tracks = cmorph.tint.track(
    "cmorph",
    field_thresh=2,             # mm/h
    min_size="500 km2",
    search_margin="0.5 deg",    # 56 km in 30 minutes
    flow_margin="150 km",
    max_flow_mag="30 m/s",
)
uids = tracks.index.get_level_values("uid")
print(len(tracks), "objects in", uids.nunique(), "tracks")
life = tracks.reset_index().groupby("uid")["time"].agg(lambda t: t.max() - t.min())
print("tracks over the whole 4 hours:", int((life >= "3.5h").sum()))
```

```text
5789 objects in 1665 tracks
tracks over the whole 4 hours: 254
```

## Next

* [An idealised, doubly periodic domain](idealised.md)
* [HEALPix](healpix.md): the sphere without edges at all.
