# tintX

tintX tracks rain cells, storms or any other objects in gridded data: model
output, radar, satellite products. It is an adaptation of the TINT algorithm
([Raut et al. 2021][raut]) for any `xarray` data, with a core written in Rust.

![Tracked CPOL radar cells](assets/cpol_tracking.gif)

- **Fast and small.** The tracking runs in Rust, in parallel, with two frames
  in memory. The CPOL radar sample takes 0.3 s instead of 11 s with the old
  Python code, a global 8 km CMORPH day 11 s (see [Performance](performance.md)).
- **Any grid.** Regular latitude-longitude or projected grids, and nested
  [HEALPix](healpix.md) grids, global or regional.
- **Correct units.** Lengths in metres, speeds in m/s and sizes in km², from
  the cell sizes of the grid. The old results are still available with
  `legacy=True` (see [The algorithm](algorithm.md)).
- **xarray native.** `ds.tint.track("pr")` returns a `pandas.DataFrame` of
  tracks; `RunDirectory` adds plots, animations and saving.

## Installation

```console
python -m pip install tintx
```

or from conda-forge:

```console
conda install -c conda-forge tintx
```

Wheels contain the compiled core for Linux, macOS and Windows and Python
3.11 to 3.14. To build from source you need a Rust compiler (1.85 or newer)
and [maturin](https://www.maturin.rs):

```console
git clone https://github.com/antarcticrainforest/tintX
cd tintX
python -m pip install -e .
```

## A first track

```python
import numpy as np, pandas as pd, xarray as xr
import tintx

lon, lat = np.arange(0, 6, 0.1), np.arange(-3, 3, 0.1)
time = pd.date_range("2020-01-01", periods=4, freq="30min")
data = np.zeros((4, lat.size, lon.size), dtype="float32")
for k in range(4):                       # a block moving east
    data[k, 25:35, 10 + 2 * k:20 + 2 * k] = 5.0
ds = xr.Dataset({"pr": (("time", "lat", "lon"), data)},
                coords={"time": time, "lat": lat, "lon": lon})

tracks = ds.tint.track("pr", field_thresh=1.0, min_size=100.0)
print(tracks[["lon", "lat", "area", "area_km2"]].round(1))
```

```text
          lon  lat   area  area_km2
scan uid
0    0    1.4  0.0  100.0   12364.2
1    0    1.6  0.0  100.0   12364.2
2    0    1.8  0.0  100.0   12364.2
3    0    2.0  0.0  100.0   12364.2
```

`area` is in grid cells, `area_km2` in km²; `min_size` is in km², or give it
with a unit: `min_size="10 cells"`. Continue with the
[Quick start](quickstart.md), the [examples](examples/index.md) and
[Choosing the parameters](tuning.md).

## Examples

Complete runs on different grids, with their real output:
[radar](examples/radar.md), [global data across 0°](examples/global.md),
[doubly periodic idealised runs](examples/idealised.md),
[HEALPix](examples/healpix.md), [merging and splitting](examples/merge-split.md).

The notebooks of tintX before the Rust core:

- [Tracking data from files](https://github.com/antarcticrainforest/tintX/blob/main/docs/source/I_Tracking_data_from_files.ipynb)
- [Tracking already loaded datasets](https://github.com/antarcticrainforest/tintX/blob/main/docs/source/II_Tracking_already_loaded_datasets.ipynb)
- [Using the command line interface](https://github.com/antarcticrainforest/tintX/blob/main/docs/source/III_Using_the_command_line_interface.ipynb)

## Citation

The TINT algorithm:

> Raut, B. A., Jackson, R., Picel, M., Collis, S. M., Bergemann, M., & Jakob,
> C. (2021). An Adaptive Tracking Algorithm for Convection in Simulated and
> Remote Sensing Data. *Journal of Applied Meteorology and Climatology*, 60(4),
> 513-526. [doi:10.1175/JAMC-D-20-0119.1][raut]

tintX:

> Bergemann, M., Lane, T. P., Wales, S., Narsey, S., & Louf, V. (2022). High
> Resolution Simulations of Tropical Island Thunderstorms: Does an Increase in
> Resolution Improve the Representation of Extreme Rainfall? *Quarterly Journal
> of the Royal Meteorological Society*. [doi:10.1002/qj.4360][qj]

## Acknowledgements

This work is the adaptation of tracking code in R created by Bhupendra Raut
at Monash University, Australia, in the Australian Research Council's Centre
of Excellence for Climate System Science led by Christian Jakob. It was
supported by the Department of Energy, Atmospheric Systems Research (ASR)
under Grant DE-SC0014063. The development of this software was funded by the
Australian Research Council's Centre of Excellence for Climate Extremes
(CE170100023).

[raut]: https://doi.org/10.1175/JAMC-D-20-0119.1
[qj]: https://doi.org/10.1002/qj.4360
