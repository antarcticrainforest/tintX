# Examples

Learning by example: every page is a complete run, from the data to the
result, with the output it prints. The code runs as it is from the root of
the [repository](https://github.com/antarcticrainforest/tintX) (the data are
in `docs/source/_static/data`), and it is run by the tests, so the outputs
on these pages are the real ones.

| example | grid | you learn |
|---|---|---|
| [Radar: storms over Darwin](radar.md) | regional, 2.5 km, 10 min | the accessor, parameters in km and cells, the table, trajectories |
| [Global data](global.md) | global 1° and 8 km, 0..360 | periodic longitudes, crossing 0°, maps of 0..360 data, degrees |
| [Idealised runs](idealised.md) | doubly periodic, 2 km, x/y in metres | frame by frame with `RegularTracker`, `periodic="xy"`, unwrapping |
| [HEALPix](healpix.md) | HEALPix depth 9, regional subset | marking HEALPix data, the same parameters on the sphere |
| [Merging and splitting](merge-split.md) | regional radar and synthetic | `merge_split=True`, the link columns, storm systems |

[Choosing the parameters](../tuning.md) explains every parameter, its units
and how to check a choice.

To run all examples and check their outputs:

```console
python docs/run_examples.py
```

`--update` writes new outputs into the pages and `--figures` saves the
figures.
