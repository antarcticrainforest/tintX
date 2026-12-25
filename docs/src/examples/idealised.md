# Idealised runs: a doubly periodic domain

**You learn:** track frame by frame with `RegularTracker`, on a grid in
metres without longitudes, with both axes periodic, as in radiative-convective
equilibrium (RCE) or large-eddy simulations.

In a doubly periodic domain a cell that leaves through the east edge comes
back in through the west edge, and the same for north and south. tintX
cannot guess this from the coordinates, so it is switched on with
`periodic="xy"`.

## A synthetic RCE field

A 256 km x 256 km domain with 2 km cells. Thirty convective cells with a
lifetime of one to three hours drift with a mean wind of 12 m/s east and
6 m/s north, every five minutes:

```python
import numpy as np

n, dx, dt = 128, 2000.0, 300.0           # cells, metres, seconds
wind = np.array([6.0, 12.0])             # m/s north, east
rng = np.random.default_rng(42)
born = rng.uniform(0, 4 * 3600, 30)      # seconds
life = rng.uniform(3600, 3 * 3600, 30)
start = rng.uniform(0, n * dx, (30, 2))  # metres
radius = rng.uniform(4000, 9000, 30)

y, x = np.mgrid[0:n, 0:n] * dx
times = np.arange(0, 5 * 3600, dt)
frames = []
for t in times:
    rain = np.zeros((n, n), dtype="float32")
    for k in range(30):
        age = (t - born[k]) / life[k]
        if not 0 <= age <= 1:
            continue
        cy, cx = (start[k] + wind * (t - born[k])) % (n * dx)
        # distances the short way round the periodic domain
        ddy = (y - cy + n * dx / 2) % (n * dx) - n * dx / 2
        ddx = (x - cx + n * dx / 2) % (n * dx) - n * dx / 2
        peak = 40 * np.sin(np.pi * age)      # grows and decays
        rain += peak * np.exp(-(ddx**2 + ddy**2) / (2 * radius[k] ** 2))
    frames.append(rain)
print(len(frames), "frames of", frames[0].shape)
```

```text
60 frames of (128, 128)
```

## Track frame by frame

`RegularTracker` takes one frame at a time (`push`), from any source, and
gives the table at the end (`finish`). The cell sizes `dy` and `dx` are in
metres; the parameters can be in km or cells:

```python
from tintx.core import RegularTracker

def track(periodic):
    tracker = RegularTracker(
        n, n, dy=dx, dx=dx, periodic=periodic,
        field_thresh=5,             # mm/h
        min_size="10 cells",        # 40 km²
        search_margin="10 km",
        flow_margin="40 km",
        max_flow_mag="20 m/s",
    )
    for t, frame in zip(times, frames):
        tracker.push(frame, t)
    return tracker.finish()

tracks = track("xy")
flat = track(False)
for name, table in [("periodic", tracks), ("not periodic", flat)]:
    long = (table.groupby("uid").size() >= 12).sum()
    print(f"{name:>12}: {table.uid.nunique():3d} tracks, {long} longer than one hour")
```

```text
    periodic:  28 tracks, 19 longer than one hour
not periodic:  35 tracks, 21 longer than one hour
```

With the periodic edges every cell that crosses the edge keeps its track;
without them it gets a new one on the other side.

## Positions across the edge

`grid_x` and `grid_y` are the centroid in cells, always inside the domain.
For a continuous path unwrap them with the domain size; the speed then
comes out as the drift that was put in:

```python
longest = tracks[tracks.uid == tracks.groupby("uid").size().idxmax()]
gx = np.unwrap(longest.grid_x.to_numpy(), period=n)
gy = np.unwrap(longest.grid_y.to_numpy(), period=n)
seconds = longest.time.to_numpy(float)
u = np.polyfit(seconds, gx * dx, 1)[0]
v = np.polyfit(seconds, gy * dx, 1)[0]
print(f"longest track: {len(longest)} steps, u = {u:.1f} m/s, v = {v:.1f} m/s")
outside = (gx < 0) | (gx >= n) | (gy < 0) | (gy >= n)  # unwrapped beyond an edge
print("crosses an edge:", bool(outside.any()))
```

```text
longest track: 47 steps, u = 11.6 m/s, v = 6.2 m/s
crosses an edge: True
```

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6, 6))
for uid, one in tracks.groupby("uid"):
    if len(one) < 12:
        continue
    gx = np.unwrap(one.grid_x.to_numpy(), period=n) * dx / 1000
    gy = np.unwrap(one.grid_y.to_numpy(), period=n) * dx / 1000
    ax.plot(gx, gy, "-", lw=1.5)
    ax.plot(gx[0], gy[0], "o", ms=4, color="k")
size = n * dx / 1000
ax.add_patch(plt.Rectangle((0, 0), size, size, fill=False, lw=1, ls="--"))
ax.set(xlabel="x (km)", ylabel="y (km)", aspect="equal",
       title="Tracks longer than 1 h, unwrapped (dashed: domain)")
```

<!-- figure: idealised-tracks.png -->

![Tracks](../assets/examples/idealised-tracks.png)

Paths that leave the dashed square crossed an edge and kept their track. The
sharp turn of one path near x = 150 km is two cells that merged: the track
follows the larger one (see [Merging and splitting](merge-split.md)).

## Only one periodic axis

Channel simulations are periodic along the channel only: `periodic="x"`
(columns) or `periodic="y"` (rows). Merging and splitting
(`merge_split=True`) and the outlines work on periodic grids as well; an
outline across the edge goes on beyond it.

## Next

* [Choosing the parameters](../tuning.md)
* [Merging and splitting](merge-split.md)
