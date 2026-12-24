"""Periodic domains: objects and tracks continue across the edges (#92)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from tintx.core import RegularTracker, periodic_axes


def global_blob(steps: int = 6, speed: float = 3.0) -> xr.Dataset:
    """A round blob on a global 1-degree grid that crosses 0/360 degrees."""
    lon = np.arange(0.5, 360, 1.0)
    lat = np.arange(-30.5, 31, 1.0)
    lons, lats = np.meshgrid(lon, lat)
    frames = []
    for k in range(steps):
        c = (352 + speed * k) % 360
        d = np.hypot((lons - c + 180) % 360 - 180, lats)
        frames.append(np.where(d < 4, 5.0, 0.0).astype("f4"))
    return xr.Dataset(
        {"pr": (("time", "lat", "lon"), np.stack(frames))},
        coords={
            "time": pd.date_range("2020", periods=steps, freq="h"),
            "lat": lat,
            "lon": lon,
        },
    )


PARAMS = {"field_thresh": 1, "min_size": 1000, "search_margin": 600_000}


def test_global_longitudes_are_periodic_by_default() -> None:
    tracks = global_blob().tint.track("pr", **PARAMS).reset_index()
    assert tracks.uid.nunique() == 1
    assert tracks.groupby("scan").size().tolist() == [1] * 6
    # the centre moves east across the edge: 352, 355, 358, 1, 4, 7
    lon = tracks.sort_values("scan").lon.to_numpy()
    step = (np.diff(lon) + 180) % 360 - 180
    # (positions of cell centres: 2 or 4 degrees per step, 3 on average)
    assert step.min() >= 2 and step.max() <= 4 and abs(step.mean() - 3.0) < 0.5
    # the centroid (in cells) stays inside the grid and moves 3 cells per hour
    x = tracks.sort_values("scan").grid_x.to_numpy()
    assert ((x >= 0) & (x < 360)).all()
    assert np.allclose((np.diff(x) + 180) % 360 - 180, 3.0, atol=0.5)


def test_periodic_off_splits_the_track() -> None:
    tracks = global_blob().tint.track("pr", periodic=False, **PARAMS).reset_index()
    assert tracks.uid.nunique() > 1
    assert tracks.groupby("scan").size().max() == 2


def test_doubly_periodic_domain() -> None:
    """An RCE-like domain in metres: a blob leaves through the north-east corner."""
    n, cell = 40, 2000.0
    t = RegularTracker(
        n, n, dy=cell, dx=cell, periodic="xy", field_thresh=1, min_size=16
    )
    flat = RegularTracker(n, n, dy=cell, dx=cell, field_thresh=1, min_size=16)
    rows, cols = np.mgrid[0:n, 0:n]
    for k in range(8):
        r0 = c0 = (34 + 2 * k) % n
        dr = (rows - r0 + n // 2) % n - n // 2
        dc = (cols - c0 + n // 2) % n - n // 2
        f = np.where(np.hypot(dr, dc) < 3.5, 5.0, 0.0).astype("f4")
        t.push(f, 600.0 * k)
        flat.push(f, 600.0 * k)
    tracks = t.finish()
    assert tracks.uid.nunique() == 1
    assert tracks.groupby("scan").size().tolist() == [1] * 8
    assert flat.finish().uid.nunique() > 1


def test_periodic_merge_split_and_outlines() -> None:
    run = global_blob().tint.run("pr")
    run.get_tracks(merge_split=True, leave_bar=False, **PARAMS)
    tracks = run.tracks.reset_index()
    assert tracks.uid.nunique() == 1
    assert tracks.split_from.isna().all() and tracks.merged_into.isna().all()
    # outlines of objects on the edge reach beyond the last column
    assert all(g.is_valid and g.area > 0 for g in tracks.geometry)


def test_periodic_axes() -> None:
    assert periodic_axes(np.arange(0, 360, 2.5)) == "x"
    assert periodic_axes(np.tile(np.arange(-180, 180, 1.0), (4, 1))) == "x"
    assert periodic_axes(np.arange(0, 350, 2.5)) == ""
    assert periodic_axes([0.0, 1.0]) == ""


def test_periodic_errors() -> None:
    with pytest.raises(ValueError, match="legacy"):
        RegularTracker(10, 10, legacy=True, periodic="x")
    with pytest.raises(ValueError, match="periodic must be"):
        RegularTracker(10, 10, dy=1.0, dx=1.0, periodic="z")
    with pytest.raises(ValueError, match="engine='rust'"):
        global_blob().tint.run("pr").get_tracks(periodic="x", engine="python")


@pytest.mark.parametrize(("option", "tracks"), [("auto", 1), ("none", 2)])
def test_cli_periodic(tmp_path: Path, option: str, tracks: int) -> None:
    from tintx.cli import tintx

    global_blob().to_netcdf(tmp_path / "blob.nc")
    out = tmp_path / f"tracks-{option}.h5"
    params = ["--field-thresh=1", "--min-size=1000", "--search-margin=600000"]
    with pytest.raises(SystemExit) as exit_code:
        tintx(
            [
                "track",
                "pr",
                str(tmp_path / "blob.nc"),
                "-o",
                str(out),
                *params,
                "--periodic",
                option,
            ]
        )
    assert exit_code.value.code == 0
    table = pd.read_hdf(out, "tintx_tracks")
    assert table.index.get_level_values("uid").nunique() >= tracks
    if option == "auto":
        assert table.index.get_level_values("uid").nunique() == 1
