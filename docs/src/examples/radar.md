# Radar: storms over Darwin

**You learn:** track a regional dataset with the accessor, give the
parameters in the units you think in, look at the tracks with pandas, plot
trajectories and animate them.

The data are 24 hours of rain rate from the CPOL radar in Darwin, Australia:
144 scans, 10 minutes apart, on a 117 x 117 grid of 2.5 km cells. The file
is in the repository under `docs/source/_static/data`.

```python
import xarray as xr
import tintx  # adds the .tint accessor

ds = xr.open_dataset("docs/source/_static/data/CPOL_radar.nc")
rain = ds["radar_estimated_rain_rate"]
print(dict(rain.sizes), rain.attrs.get("units"))
print(f"largest rain rate: {float(rain.max()):.0f}")
```

```text
{'time': 144, 'x': 117, 'y': 117} mm h-1
largest rain rate: 87
```

## Track

Objects are connected cells above `field_thresh` (in the units of the field,
here mm/h). Sizes and distances can be given with a unit: `"4 cells"` is
four cells of this grid (25 km²), `"10 km"` is ten kilometres.

```python
tracks = ds.tint.track(
    "radar_estimated_rain_rate",
    x="longitude", y="latitude",   # the coordinates are 2-D here
    field_thresh=1,                # mm/h
    min_size="4 cells",            # drop objects below 25 km²
    search_margin="10 km",         # look for the next position within 10 km
    flow_margin="25 km",           # window of the local motion estimate
)
print(len(tracks), "objects in", tracks.index.get_level_values("uid").nunique(), "tracks")
print(tracks[["time", "lon", "lat", "area_km2", "max", "isolated"]].head(3).round(2))
```

```text
765 objects in 247 tracks
                         time     lon    lat  area_km2    max  isolated
scan uid
0    0    2006-11-16 00:00:00  130.33 -11.64    293.74  26.43      True
1    1    2006-11-16 00:10:00  131.98 -11.44    837.45  76.35      True
2    2    2006-11-16 00:20:00  130.33 -11.64    399.98  33.10      True
```

Every row is one object at one time (`scan`), `uid` is the track. `area` is
the number of cells and `area_km2` the area, `max` and `mean` are in the
units of the field, `isolated` says whether the object stands alone (see
[the algorithm](../algorithm.md)).

!!! warning "`tracks.area` is not the `area` column"
    The table is a `geopandas.GeoDataFrame` (it has the outlines in
    `geometry`), and `tracks.area` is the area of the polygons in the units
    of the coordinates. Use `tracks["area"]` and `tracks["area_km2"]`.

## Look at the tracks

The table is a `pandas.DataFrame`, so the usual tools work. How long do the
storms live, and how large do they get?

```python
per_track = tracks.reset_index().groupby("uid")
life = per_track["time"].agg(lambda t: t.max() - t.min())
print("tracks longer than 1 hour:", int((life >= "1h").sum()))
print("longest:", life.max())
print("largest area (km²):", round(per_track["area_km2"].max().max()))
```

```text
tracks longer than 1 hour: 27
longest: 0 days 02:40:00
largest area (km²): 1881
```

The speed of a storm follows from its positions. `tintx.core` has the
haversine distance in metres:

```python
import numpy as np
from tintx.core import _haversine

longest = tracks.xs(life.idxmax(), level="uid")
dist = _haversine(longest.lon.values[:-1], longest.lat.values[:-1],
                  longest.lon.values[1:], longest.lat.values[1:])
seconds = np.diff(longest.time.values).astype("timedelta64[s]").astype(float)
print(f"mean speed of the longest track: {np.mean(dist / seconds):.1f} m/s")
```

```text
mean speed of the longest track: 9.2 m/s
```

## Plot

`RunDirectory` keeps data and tracks together and plots them on a map.
`mintrace` hides tracks with fewer points:

```python
from tintx import RunDirectory

run = RunDirectory(ds, "radar_estimated_rain_rate",
                   x_coord="longitude", y_coord="latitude")
run.get_tracks(field_thresh=1, min_size="4 cells", search_margin="10 km",
               flow_margin="25 km", leave_bar=False)
ax = run.plot_trajectories(mintrace=6, label=True)
ax.set_title("CPOL tracks with at least 6 points")
```

<!-- figure: radar-trajectories.png -->

![Trajectories](../assets/examples/radar-trajectories.png)

`run.animate()` draws the field and the objects for every scan (an
animation like the one on the [home page](../index.md)); `run.save_tracks()`
writes the tracks and their metadata as GeoParquet and
`RunDirectory.from_dataframe()` reads them back (see
[Output and reading tracks](../output.md)).

## Next

* [Choosing the parameters](../tuning.md): what changes when you change them.
* [Merging and splitting](merge-split.md) on this radar.
