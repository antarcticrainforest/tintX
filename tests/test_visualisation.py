"""Test data vis."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import xarray as xr


def test_animation(real_data_files: xr.Dataset) -> None:
    """Simple test for creating animations."""

    from tintx import RunDirectory

    rd = RunDirectory.from_files(
        real_data_files / "CPOL_radar.nc",
        "radar_estimated_rain_rate",
        start="2006-11-16T03:00:00",
        end="2006-11-16T11:00:00",
        x_coord="longitude",
        y_coord="latitude",
    )
    _ = rd.get_tracks(field_thresh=0.1)
    animation = rd.animate(tracers=True, plot_style={"title": "test"})
    with TemporaryDirectory() as temp_dir:
        animation.save(Path(temp_dir) / "test.gif")
        assert (Path(temp_dir) / "test.gif").is_file()


def test_plot_tracks(data_with_a_blob: xr.Dataset) -> None:
    """Simple test for plotting tracks."""
    from tintx import RunDirectory

    rd = RunDirectory(data_with_a_blob, "precip", x_coord="x", y_coord="y")
    _ = rd.get_tracks(field_thresh=1000)
    with pytest.raises(TypeError):
        _ = rd.plot_trajectories(ax=1)
    with pytest.raises(ValueError):
        _ = rd.plot_trajectories()


def test_plot_real_data(real_data_files: Path) -> None:
    """Run the tracking with real data and plot it."""
    from cartopy.mpl.geoaxes import GeoAxesSubplot

    from tintx import RunDirectory

    files = list(real_data_files.rglob("*CPOL*.nc"))
    first = "2006-11-16 03:00"
    last = "2006-11-16 11:00"
    rd = RunDirectory.from_files(
        files,
        "radar_estimated_rain_rate",
        x_coord="longitude",
        y_coord="latitude",
        start=first,
        end=last,
    )
    _ = rd.get_tracks(field_thresh=0.001, min_size=0)
    ax = rd.plot_trajectories(label=True)
    assert isinstance(ax, GeoAxesSubplot)


def test_plot_kwargs() -> None:
    """Test the keyword correction of plotting."""
    from tintx.visualization import _normalize_kwargs

    kwargs = _normalize_kwargs(
        {
            "c": "yellow",
        }
    )
    assert "color" in kwargs
    assert kwargs["color"] == "yellow"

    kwargs = _normalize_kwargs({"ms": 20}, kind="line2d")
    assert "markersize" in kwargs
    assert kwargs["markersize"] == 20


def test_plot_longitudes_0_to_360() -> None:
    """Data on 0..360 are shown whole (issue #93), also in the animation."""
    import numpy as np
    import pandas as pd

    import tintx  # noqa: F401
    from tintx.visualization import central_longitude

    lon = np.arange(0.5, 360, 1.0)
    lat = np.arange(-20.5, 21, 1.0)
    lons, lats = np.meshgrid(lon, lat)
    frames = [
        np.where(np.hypot(lons - (200 + 3 * k), lats) < 4, 5.0, 0.0) for k in range(4)
    ]
    ds = xr.Dataset(
        {"pr": (("time", "lat", "lon"), np.stack(frames).astype("float32"))},
        coords={
            "time": pd.date_range("2020", periods=4, freq="h"),
            "lat": lat,
            "lon": lon,
        },
    )
    run = ds.tint.run("pr")
    run.get_tracks(field_thresh=1, min_size=1000, search_margin=600_000)
    ax = run.plot_trajectories(mintrace=1)
    assert central_longitude(lon) == 180
    # global data: the whole globe, centred on the tracks (200-209 degrees east)
    x0, x1, _, _ = ax.get_extent()
    assert x1 - x0 == pytest.approx(360, abs=0.5)
    centre = ax.projection.proj4_params["pm"] % 360
    assert 200 < centre < 210
    line = ax.lines[0]
    to_map = line.get_transform() - ax.transData
    x = (to_map.transform_path(line.get_path()).vertices[:, 0] + centre) % 360
    assert 199 < x.min() < x.max() < 211
    anim = run.animate()
    with TemporaryDirectory() as td:
        anim.save(Path(td) / "a.gif", writer="pillow")
