# HEALPix: the sphere without edges

**You learn:** put data on a HEALPix grid, mark it so that tintX finds the
grid, track a regional subset of the sphere, and compare with the same data
on longitudes and latitudes.

HEALPix cells all have the same area and the sphere has no edges, so there
is no periodic option and no latitude-dependent cell size. The parameters
take the same units as on regular grids; `cells` are the cells of the level
(about 12.5 km at depth 9).

## CMORPH on HEALPix

We take the same four hours of CMORPH as in [global data](global.md) and
sample them onto HEALPix depth 9, nearest neighbour, which is good enough
here. Only the cells between 60° S and 60° N are kept: a regional subset.

```python
from pathlib import Path

import healpix_geo.nested as hpn
import numpy as np
import xarray as xr
import tintx

files = sorted(Path("docs/source/_static/data").glob("CMORPH_*.nc"))[:4]
cmorph = xr.open_mfdataset(files, combine="by_coords")["cmorph"].load()

depth = 9
cell = np.arange(12 * 4**depth, dtype="uint64")
lon, lat = (np.asarray(a) for a in hpn.healpix_to_lonlat(cell, depth, ellipsoid="sphere"))
keep = np.abs(lat) < 59.9
cell, lon, lat = cell[keep], lon[keep], lat[keep]

# index of the nearest CMORPH cell
la, lo = cmorph.lat.values, cmorph.lon.values
i = np.clip(np.round((lat - la[0]) / (la[1] - la[0])).astype(int), 0, la.size - 1)
j = np.round((lon % 360 - lo[0]) / (lo[1] - lo[0])).astype(int) % lo.size
print(f"{cell.size} of {12 * 4**depth} cells,",
      f"{np.sqrt(4 * np.pi * 6371.0088**2 / (12 * 4**depth)):.1f} km each")
```

```text
2721928 of 3145728 cells, 12.7 km each
```

tintX recognises HEALPix data by a grid mapping variable with
`grid_mapping_name: healpix` and the `refinement_level`, as written by
grid-doctor and easygems; the cells are the `cell` coordinate:

```python
hp = xr.Dataset(
    {"pr": (("time", "cell"), cmorph.values[:, i, j],
            {"units": "mm/h", "grid_mapping": "crs"})},
    coords={
        "time": cmorph.time,
        "cell": ("cell", cell),
        "lon": ("cell", lon),
        "lat": ("cell", lat),
        "crs": ((), 0, {"grid_mapping_name": "healpix",
                        "refinement_level": depth, "indexing_scheme": "nested"}),
    },
)
print(dict(hp.sizes))
```

```text
{'time': 8, 'cell': 2721928}
```

## Track

The same call and the same parameters as for the longitude-latitude grid:

```python
params = dict(
    field_thresh=2,
    min_size="500 km2",
    search_margin="0.5 deg",
    flow_margin="150 km",
    max_flow_mag="30 m/s",
)
on_healpix = hp.tint.track("pr", **params)
on_lonlat = cmorph.to_dataset().tint.track("cmorph", **params)
for name, table in [("HEALPix", on_healpix), ("lon-lat", on_lonlat)]:
    uids = table.index.get_level_values("uid") if "uid" in table.index.names else table.uid
    print(f"{name:>8}: {len(table):5d} objects, {uids.nunique():4d} tracks,",
          f"mean area {table['area_km2'].mean():.0f} km²")
```

```text
 HEALPix:  5549 objects, 2007 tracks, mean area 8353 km²
 lon-lat:  5789 objects, 1665 tracks, mean area 8059 km²
```

The objects agree well, the tracks less: the same rain areas seen on cells
of 12.7 km instead of 4 to 8 km, sampled by nearest neighbour, are a bit
more ragged, so more of them break up between two steps. Compare grids at
similar resolution when the numbers matter (depth 10 is 6.4 km).

## What the table holds

```python
print(on_healpix.columns.tolist())
print(on_healpix[["lon", "lat", "area", "area_km2", "max"]].describe().loc[["min", "max"]].round(1))
```

```text
['scan', 'uid', 'time', 'obs_num', 'lon', 'lat', 'area', 'area_km2', 'max', 'mean', 'isolated', 'u', 'v', 'motion']
       lon   lat    area  area_km2   max
min    2.3 -58.9     4.0     648.6   2.0
max  357.5  59.0  5063.0  820943.1  67.6
```

`lon` and `lat` are the centre of the object on the sphere (in the
longitude convention of the data), `area` is the number of cells, `u` and
`v` the velocity used for the prediction and `motion` where it came from
(see [Tracking on HEALPix](../healpix.md#columns-of-the-tracks)). The table
is a plain `DataFrame`; draw it with any map library, e.g. cartopy:

```python
import cartopy.crs as ccrs
import matplotlib.pyplot as plt

table = on_healpix.reset_index() if "uid" in on_healpix.index.names else on_healpix
ax = plt.axes(projection=ccrs.Robinson(central_longitude=150))
ax.coastlines(lw=0.5)
for uid, one in table.groupby("uid"):
    if len(one) >= 8:   # tracks over the whole four hours
        ax.plot(one.lon, one.lat, transform=ccrs.Geodetic(), lw=1.5)
ax.set_global()
ax.set_title("CMORPH tracks over 4 hours on HEALPix depth 9")
```

<!-- figure: healpix-tracks.png -->

![HEALPix tracks](../assets/examples/healpix-tracks.png)

## Next

* [Tracking on HEALPix](../healpix.md): how it works, reading from Zarr.
* [Choosing the parameters](../tuning.md)
