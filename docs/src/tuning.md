# Choosing the parameters

The tracking has a handful of tuning parameters. Most are lengths, areas or
speeds, and those can be given in the unit you think in: metres, kilometres,
grid cells or degrees. This page says what each parameter does, what values
to start from on different kinds of data, and how to check the choice.

## The parameters

| parameter | what it does | native unit | other units |
|---|---|---|---|
| `field_thresh` | objects are connected cells above it | field | (none) |
| `min_size` | smaller objects are dropped | km² | `m2`, `km2`, `cells`, `deg2` |
| `search_margin` | radius of the search for the next position, around the predicted one | m | `m`, `km`, `cells`, `deg` |
| `flow_margin` | margin around an object for its local motion (phase correlation) | m | `m`, `km`, `cells`, `deg` |
| `max_flow_mag` | the global motion is clipped to this speed | m/s | `m/s`, `km/h`, `kt`, `deg/h`, `cells/h` |
| `max_shift_disp` | two motion estimates that differ by less agree | m/s | as `max_flow_mag` |
| `iso_thresh` | an object is isolated if no other object is connected to it above this | field | (none) |
| `iso_smooth` | Gaussian smoothing before the maxima of an object are counted | cells | `m`, `km`, `cells`, `deg` |
| `max_disparity` | matches with a larger cost are not made | (none) | (none) |

A plain number is in the native unit. A string carries its unit:
`min_size="20 cells"`, `search_margin="15 km"`, `flow_margin="0.5 deg"`,
`max_flow_mag="90 km/h"`. The same works on the command line:
`tintx track pr data.nc --min-size "20 cells" --search-margin "15 km"`.
See `tintx.units` for all spellings.

How the units are converted:

* `cells` are cells of the mean size of the grid: the square root of the mean
  cell area. On a longitude-latitude grid the cells shrink towards the poles,
  so a size in cells means something else at 60° than at the equator. Use
  km or km² when that matters.
* `deg` is a degree of a great circle, 111.2 km, and `deg2` the area of a
  1° x 1° box at the equator, 12 364 km².
* `cells/h` and `deg/h` are per hour, not per time step.

The same physical value is a different number of cells on every grid:

```python
from tintx.units import to_native

grids = {"radar 2.5 km": 2500.0, "satellite 8 km": 8000.0,
         "model 0.25°": 27_800.0, "HEALPix depth 10": 6400.0}
for name, cell in grids.items():
    margin = to_native("search_margin", "4 cells", cell=cell) / 1000
    size = to_native("min_size", "8 cells", cell=cell)
    print(f"{name:>17}: 4 cells = {margin:5.1f} km, 8 cells = {size:6.0f} km²")
```

```text
     radar 2.5 km: 4 cells =  10.0 km, 8 cells =     50 km²
   satellite 8 km: 4 cells =  32.0 km, 8 cells =    512 km²
      model 0.25°: 4 cells = 111.2 km, 8 cells =   6183 km²
 HEALPix depth 10: 4 cells =  25.6 km, 8 cells =    328 km²
```

## Where to start

Start from the physics of what you track, then check that it is at least a
few cells on your grid.

| | radar (0.5-2.5 km, 5-10 min) | satellite (4-10 km, 30 min) | global model (0.1-1°, 1 h) | idealised CRM / LES (0.1-4 km) |
|---|---|---|---|---|
| `field_thresh` | 1-5 mm/h, 30-40 dBZ | 1-3 mm/h; OLR < 230 W/m² (track `-olr`) | 1-3 mm/h | 1-5 mm/h, w > 1 m/s |
| `min_size` | `"10 km2"`-`"50 km2"` | `"100 km2"`-`"500 km2"` | `"8 cells"` and more | `"4 cells"`-`"10 cells"` |
| `search_margin` | `"5 km"`-`"15 km"` | `"30 km"`-`"80 km"` | `"1 deg"`-`"3 deg"` | `"5 cells"`-`"10 cells"` |
| `flow_margin` | `"10 km"`-`"30 km"` | `"100 km"`-`"300 km"` | `"3 deg"`-`"10 deg"` | `"10 cells"`-`"30 cells"` |
| `max_flow_mag` | `"30 m/s"` | `"30 m/s"` | `"40 m/s"` | twice the mean wind |

Rules of thumb:

* **`search_margin`**: about the distance a storm moves in one time step
  *beyond* what the prediction expects, say 5 to 10 m/s times the step. It
  must be at least 2.5 cells (the search box needs 5 cells), and a margin
  far larger than the storm spacing links the wrong storms.
* **`flow_margin`**: a few times the storm size, so that the window around
  an object holds the object in both frames. Too large a window picks up
  the motion of the neighbours.
* **`min_size`**: a few cells at least; objects of one or two cells are
  noise for the motion estimate. Give it in km² to compare grids.
* **`field_thresh`**: the tracks follow what is above it. A lower value
  gives larger, longer-lived objects that merge more often.
* **`max_flow_mag`**: the largest speed you believe; it only clips the
  global motion.

## Check the choice

Run the tracking for a few values and look at the numbers of tracks and
their lifetimes. Here for the Darwin radar of the [radar example](examples/radar.md):

```python
import xarray as xr
import tintx

ds = xr.open_dataset("docs/source/_static/data/CPOL_radar.nc")

def summary(**params):
    tracks = ds.tint.track("radar_estimated_rain_rate", x="longitude", y="latitude",
                           **params).reset_index()
    life = tracks.groupby("uid")["time"].agg(lambda t: (t.max() - t.min()).seconds / 60)
    return tracks.uid.nunique(), life.mean(), (life >= 60).sum()

print("search_margin  tracks  mean life (min)  >= 1 h")
for margin in ["2.5 km", "5 km", "10 km", "20 km", "40 km"]:
    n, life, long = summary(field_thresh=1, min_size="4 cells", search_margin=margin)
    print(f"{margin:>13}  {n:6d}  {life:15.0f}  {long:6d}")
```

```text
search_margin  tracks  mean life (min)  >= 1 h
       2.5 km     765                0       0
         5 km     363               11      15
        10 km     246               21      26
        20 km     192               30      28
        40 km     150               41      36
```

At 2.5 km (one cell) the search box is smaller than the 5 cells the
matching needs: no object is matched, and every one of the 765 objects is
a track of its own. From 5 km on the tracks get fewer and longer the larger
the margin. The numbers alone do not show where storms start to be linked
to the wrong neighbours; a map of a few tracks does (see
`RunDirectory.plot_trajectories`). Here 10 km, about the distance a storm
moves in 10 minutes at 15 m/s, is a good start.

The same for the threshold:

```python
print("field_thresh  tracks  mean life (min)  >= 1 h")
for thresh in [0.5, 1, 2, 5, 10]:
    n, life, long = summary(field_thresh=thresh, min_size="4 cells", search_margin="10 km")
    print(f"{thresh:>12}  {n:6d}  {life:15.0f}  {long:6d}")
```

```text
field_thresh  tracks  mean life (min)  >= 1 h
         0.5     302               19      30
           1     246               21      26
           2     197               23      28
           5     165               23      20
          10     127               16      11
```

A higher threshold tracks the cores of the storms: fewer tracks, and at
10 mm/h the cores are small and short-lived.

## The legacy mode

`legacy=True` reproduces tintX before the Rust core, with its units:
lengths divided by the grid shape instead of the cell size and `min_size` in
cells (see [the algorithm](algorithm.md#units-and-the-legacy-switch)).
Values with units are refused there; plain numbers keep their old meaning.
