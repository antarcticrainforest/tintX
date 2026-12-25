# The algorithm

tintX follows TINT ([Raut et al. 2021](https://doi.org/10.1175/JAMC-D-20-0119.1))
on regular grids. Each pair of consecutive frames goes through these steps.

1. **Detection.** Cells above `field_thresh` (on any level) are joined into
   objects with their four neighbours. Objects smaller than `min_size` are
   dropped and the rest are numbered.
2. **Global shift.** Phase correlation of the two whole frames gives the mean
   displacement of the field (FFT of both frames, normalised cross power
   spectrum, Gaussian smoothing, position of the maximum). It is clipped to
   `max_flow_mag`.
3. **Local flow.** For every object, the phase correlation of a window around
   it (the object extent plus `flow_margin`) gives its own displacement.
   `correct_shift` compares it with the global shift and with the object's
   displacement in the last step (`max_shift_disp`) and decides which to use.
4. **Matching.** Objects of the second frame within `search_margin` of the
   predicted centre are candidates. The cost (disparity) is the distance in
   cells plus the change of size; costs above `max_disparity` are excluded.
   The Hungarian method gives the assignment with the smallest total cost.
5. **Bookkeeping.** Matched objects keep their uid, others get a new one.
   For every object the centroid, size, maximum, mean, an outline and the
   isolation test are written.

The *isolation test* marks an object as isolated if no other object is
connected to it by cells above `iso_thresh` and if the field, smoothed with a
Gaussian of `iso_smooth` cells, has only one maximum in it. `iso_thresh`
should be below `field_thresh` (TINT: 8 and 32 dBZ); an object without cells
above `iso_thresh` is never isolated.

## Merging and splitting

TINT links every object to at most one object of the next frame. When two
storms merge, the track of one of them ends; when a storm splits, the parts
that are not matched start new tracks. With `merge_split=True` (off by
default) these events are linked, in the manner of TITAN (Dixon and Wiener,
1993):

1. Every object of a frame is moved by its predicted shift (the corrected
   shift on regular grids, the predicted velocity on HEALPix), and its cells
   are counted in the objects of the next frame.
2. **Merge:** an object whose track ends covers at least the fraction
   `min_overlap` of its own cells with an object that continues another
   track. Its last row gets `merged_into` = the uid of that track.
3. **Split:** an object that starts a new track has at least the fraction
   `min_overlap` of its cells covered by an object whose track continues.
   Its first row gets `split_from` = the uid of that track.
4. If several objects qualify, the largest overlap wins.

`merge_split=True` uses `min_overlap = 0.25`; pass a number for another
fraction (`merge_split=0.5`). The matching itself and so the tracks do not
change. On the CPOL sample (`field_thresh=1`, `min_size=20`, 255 tracks) it
finds 54 splits and 51 merges; on a day of CMORPH at HEALPix level 10 (10 042
tracks) 948 splits and 1146 merges, for 0.15 s more.

```python
tracks = ds.tint.track("pr", merge_split=True)
children = tracks[tracks.split_from.notna()]
```

## Periodic domains

On a global longitude grid the last column touches the first; in idealised
runs both axes can be periodic. With `periodic="x"`, `"y"` or `"xy"` (and by
default `"x"` for longitudes that go once around the globe):

* objects join across the edge (the labelling links the last column, or
  row, to the first);
* the shape of an object is computed on its cells *unwrapped* at the
  largest gap between them, so an object on the edge has one centre, one
  size and one bounding box; centres are moved back into the grid;
* search boxes and phase-correlation windows wrap around instead of being
  cut at the edge, distances and headings are taken the short way round;
* the isolation test smooths with wrap-around boundaries;
* merge/split overlap wraps the moved cells;
* outlines are traced on the unwrapped cells, so the polygon of an object on
  the edge goes beyond the last column (e.g. up to 365° E).

Grids that are not periodic are unchanged: cut at the edges as before.
`legacy=True` does not support periodic grids. See the
[global](examples/global.md) and [idealised](examples/idealised.md)
examples.

## Units and the `legacy` switch

The Python versions of tintX had errors that change the results. They are
fixed by default; `legacy=True` keeps them, so that earlier studies can be
reproduced. In legacy mode the Rust core gives the same tracks as the old
Python code on the test cases (uid, position, size, maximum and mean
identical). On three global CMORPH steps (2055 objects) all objects are
identical, and 11 of 1371 tracks are matched differently: their local shifts
depend on the rounding of the FFT (error 6), so no other FFT library can
reproduce them (numpy and `scipy.fft` differ there too).

| | default | `legacy=True` |
|---|---|---|
| cell size | from the coordinates, per row (m) | rows and columns of the grid: `grid_size = (rows, cols)` |
| `search_margin`, `flow_margin` | metres | divided by the number of rows (columns): a cell counts as `rows` (`cols`) metres |
| `max_flow_mag`, `max_shift_disp` | m/s | m/s with the same wrong cell size |
| `min_size` | km² | grid cells in the detection; in the isolation test divided by (rows/1000)·(cols/1000) |
| phase correlation | exact lag, rounding noise dropped | one cell too far for even frame sizes, noise normalised |
| missing values | 0 in all steps | 1e20 in the isolation smoothing |
| isolation array | computed for every object | as default (old code: uninitialised for objects below `iso_thresh`) |

The errors in detail:

1. `grid_size` was the shape of the array instead of the cell size in
   metres, so every length and speed had wrong units and depended on the
   size of the domain.
2. `min_size` was used as a number of cells. TINT converts km² to cells.
3. The peak of the cross correlation was taken one cell too far for even
   frame sizes (an offset of +1 in the shift).
4. The isolation column was taken from an array created with `np.empty`.
   Objects without a cell above `iso_thresh` were never set and got whatever
   was in memory: on three global CMORPH steps (`iso_thresh` 10,
   `field_thresh` 3) 776 of 1452 such objects came out isolated. The Rust
   core marks them as not isolated, also with `legacy=True`, so the
   `isolated` column of old results can differ for these objects.
5. Missing values were filled with 1e20 before the isolation smoothing; every
   object near a gap had many maxima.
6. The phase correlation divides the cross power spectrum by its magnitude.
   Where one image has no power the product is rounding noise (1e-16), and
   dividing makes it a vector of length 1 with a random direction. On the
   small windows of the local shift (often 8 x 6 cells) a seventh of the
   entries can be such noise, and the peak moves by several cells
   depending on the FFT library. The default mode sets entries below 1e-10
   of the largest to zero.

### Defaults

| parameter | default | `legacy=True` | units (default mode) |
|---|---|---|---|
| `field_thresh` | 32 | 32 | units of the field |
| `iso_thresh` | 8 | 4 | units of the field |
| `iso_smooth` | 3 | 4 | cells |
| `min_size` | 8 | 8 | km² (cells in legacy) |
| `search_margin` | 4 cells, at least 4000 | 250 | m |
| `flow_margin` | 10 cells, at least 10000 | 750 | m |
| `max_disparity` | 999 | 999 | |
| `max_flow_mag` | 50 | 50 | m/s |
| `max_shift_disp` | 15 | 15 | m/s |

TINT's margins of 4 km and 10 km are 4 and 10 cells of its 1 km radar grids.
On coarser grids a search box of less than 5 cells cannot find any match, so
the default margins grow with the cell size.

!!! warning "Legacy results on large grids"

    In legacy mode lengths are divided by the domain size. On a global
    0.07° grid (1649 x 4948 cells) the `search_margin` of the CMORPH example
    (8750) is 5.3 rows but only 1.8 columns, so objects moving east or west are
    rarely matched: one day of CMORPH gives 21 063 tracks for 37 912 objects,
    against 8 432 tracks for 37 598 objects in the default mode with the same
    parameters converted to metres.
    Use the default mode for anything but reproducing old results.

## Parallelism

Detection, phase correlation, the windows of the isolation test and the
matching run in parallel (rayon). Labelling large grids uses a parallel
union-find per block with a merge of the block borders; the sizes of the
objects are summed per block in a fixed order, so the results do not depend on
the number of threads. The number of threads follows `RAYON_NUM_THREADS`.
