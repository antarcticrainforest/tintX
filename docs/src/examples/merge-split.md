# Merging and splitting

**You learn:** switch on the TITAN-style merge and split detection, read
the `split_from` and `merged_into` columns, and follow the family of a
storm.

Without the option a track ends when its storm merges into another one, and
a storm that splits off starts a new track with no link to its parent. With
`merge_split=True` the tracks stay the same, but the links are added: the
first row of a track that split off has the uid of its parent in
`split_from`, the last row of a track that merged has the uid of the track
it merged into in `merged_into`. How the overlap is found is described in
[the algorithm](../algorithm.md#merging-and-splitting).

## Two storms merge, one splits

A storm moves east into a still one and merges with it at step 5. At
step 8 a new storm splits off the merged one and moves on east:

```python
import numpy as np
from tintx.core import RegularTracker

n, dx = 60, 2000.0
y, x = np.mgrid[0:n, 0:n]

def disc(cx, r=4.0):
    return np.hypot(y - 30, x - cx) < r

frames = []
for k in range(11):
    rain = disc(30)                       # the still storm at x = 30
    if k <= 5:
        rain |= disc(10 + 3 * k)          # moves east, touches it at k = 5
    if k >= 7:
        rain |= disc(30 + 4 * (k - 6))    # leaves it, apart from k = 8 on
    frames.append(np.where(rain, 5.0, 0.0).astype("float32"))

tracker = RegularTracker(n, n, dy=dx, dx=dx, field_thresh=1, min_size="10 cells",
                         search_margin="10 km", merge_split=True)
for k, frame in enumerate(frames):
    tracker.push(frame, 600.0 * k)
tracks = tracker.finish()
print(tracks[["scan", "uid", "grid_x", "area", "split_from", "merged_into"]].to_string(index=False))
```

```text
 scan  uid  grid_x  area  split_from  merged_into
    0    0    10.0    45        <NA>         <NA>
    0    1    30.0    45        <NA>         <NA>
    1    0    13.0    45        <NA>         <NA>
    1    1    30.0    45        <NA>         <NA>
    2    0    16.0    45        <NA>         <NA>
    2    1    30.0    45        <NA>         <NA>
    3    0    19.0    45        <NA>         <NA>
    3    1    30.0    45        <NA>         <NA>
    4    0    22.0    45        <NA>            1
    4    1    30.0    45        <NA>         <NA>
    5    1    27.5    80        <NA>         <NA>
    6    1    30.0    45        <NA>         <NA>
    7    1    32.0    73        <NA>         <NA>
    8    1    30.0    45        <NA>         <NA>
    8    2    38.0    45           1         <NA>
    9    1    30.0    45        <NA>         <NA>
    9    2    42.0    45        <NA>         <NA>
   10    1    30.0    45        <NA>         <NA>
   10    2    46.0    45        <NA>         <NA>
```

Read the table from the top: two tracks; at step 5 the two storms are one
object, and the track that ends gets the uid of the one that goes on in
`merged_into` on its last row. At step 8 a new track starts, with the uid
of its parent in `split_from` on its first row.

`split_from` and `merged_into` are nullable integers (`<NA>` for none) on
`RegularTracker`, strings like the uid in `RunDirectory` tables.

## Radar storms

On the Darwin radar ([radar example](radar.md)):

```python
import xarray as xr
import tintx

ds = xr.open_dataset("docs/source/_static/data/CPOL_radar.nc")
tracks = ds.tint.track(
    "radar_estimated_rain_rate", x="longitude", y="latitude",
    field_thresh=1, min_size="4 cells", search_margin="10 km",
    flow_margin="25 km", merge_split=True,
)
uids = tracks.index.get_level_values("uid")
print("tracks:", uids.nunique())
print("splits:", int(tracks["split_from"].notna().sum()),
      "merges:", int(tracks["merged_into"].notna().sum()))
```

```text
tracks: 247
splits: 50 merges: 43
```

The minimum overlap is 0.25 of the smaller object by default;
`merge_split=0.5` asks for more.

## The family of a storm

A storm system is the set of tracks linked by splits and merges. With
`networkx`, or a small union-find as here, the systems come out of the two
columns:

```python
table = tracks.reset_index()
parent = {u: u for u in table.uid.unique()}

def root(u):
    while parent[u] != u:
        parent[u] = parent[parent[u]]
        u = parent[u]
    return u

for column in ("split_from", "merged_into"):
    for uid, other in table[["uid", column]].dropna().itertuples(index=False):
        parent[root(uid)] = root(other)

systems = table.groupby(table.uid.map(root)).uid.nunique()
print("storm systems:", len(systems))
print("largest system:", systems.max(), "tracks")
```

```text
storm systems: 161
largest system: 42 tracks
```

## On other grids

The option works the same on periodic grids ([global](global.md),
[idealised](idealised.md)) and on [HEALPix](healpix.md).
