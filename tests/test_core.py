"""Tests of the Rust core through the Python API."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr


@pytest.fixture(scope="module")
def cpol(real_data_files: Path) -> xr.Dataset:
    """Ten steps of the CPOL radar sample."""
    with xr.open_dataset(real_data_files / "CPOL_radar.nc") as dset:
        return dset.isel(time=slice(0, 10)).load()


def _run(dset: xr.Dataset):  # type: ignore[no-untyped-def]
    from tintx import RunDirectory

    return RunDirectory(
        dset, "radar_estimated_rain_rate", x_coord="longitude", y_coord="latitude"
    )


def test_legacy_reproduces_python(cpol: xr.Dataset) -> None:
    """legacy=True gives the tracks of the pure Python engine."""
    params = {"field_thresh": 0.5, "min_size": 4.0}
    python = _run(cpol)
    python.get_tracks(engine="python", leave_bar=False, **params)
    rust = _run(cpol)
    rust.get_tracks(legacy=True, leave_bar=False, **params)
    a, b = python.tracks, rust.tracks
    assert len(a) > 20
    assert a.index.equals(b.index)
    for col in ("grid_x", "grid_y", "lon", "lat", "area", "max"):
        np.testing.assert_array_equal(a[col].to_numpy(float), b[col].to_numpy(float))
    np.testing.assert_allclose(a["mean"].to_numpy(float), b["mean"].to_numpy(float))
    assert all(g1.equals(g2) for g1, g2 in zip(a.geometry, b.geometry, strict=True))


def test_fixed_mode_in_metres(cpol: xr.Dataset) -> None:
    """The default mode tracks in true units and records the parameters."""
    run = _run(cpol)
    cells = run.get_tracks(field_thresh=0.5, min_size=20.0, leave_bar=False)
    assert cells > 0
    params = run.get_parameters()
    assert params["LEGACY"] == 0.0
    assert params["MIN_SIZE"] == 20.0
    # CPOL has 2.5 km cells: the margins are the TINT values (4 and 10 cells)
    assert params["SEARCH_MARGIN"] == pytest.approx(10_000, rel=0.02)
    assert params["FLOW_MARGIN"] == pytest.approx(25_000, rel=0.02)
    assert (run.tracks.area * 2.5**2 >= 20.0 - 1e-9).all()


def test_flush_false_continues(cpol: xr.Dataset) -> None:
    """Tracks added with flush=False continue the scan and uid numbers."""
    run = _run(cpol.isel(time=slice(0, 5)))
    first = run.get_tracks(field_thresh=0.5, min_size=20.0, leave_bar=False)
    rows = len(run.tracks)
    run.data = cpol.isel(time=slice(5, 10))
    run.time = run.data["time"]
    run.get_tracks(field_thresh=0.5, min_size=20.0, leave_bar=False, flush=False)
    scans = run.tracks.index.get_level_values(0)
    uids = run.tracks.index.get_level_values(1).astype(int)
    assert len(run.tracks) > rows
    assert scans.max() == 9
    assert uids[rows:].min() == first


def test_accessor_regular(cpol: xr.Dataset) -> None:
    """ds.tint.track equals RunDirectory.get_tracks."""
    import tintx  # noqa: F401

    run = _run(cpol)
    run.get_tracks(field_thresh=0.5, leave_bar=False)
    tracks = cpol.tint.track(
        "radar_estimated_rain_rate", x="longitude", y="latitude", field_thresh=0.5
    )
    pd.testing.assert_frame_equal(
        pd.DataFrame(tracks.drop(columns="geometry")),
        pd.DataFrame(run.tracks.drop(columns="geometry")),
    )


def _healpix(depth: int, steps: int) -> xr.Dataset:
    import healpix_geo.nested as hpn

    cell = np.arange(12 * 4**depth, dtype="uint64")
    lon, lat = (
        np.asarray(a) for a in hpn.healpix_to_lonlat(cell, depth, ellipsoid="sphere")
    )
    lon = np.where(lon > 180, lon - 360, lon)
    frames = [
        np.where(np.hypot(lon - (5 + k), lat - 50) < 2.5, 4.0, 0.0)
        for k in range(steps)
    ]
    return xr.Dataset(
        {
            "pr": (("time", "cell"), np.stack(frames).astype("float32")),
            "crs": ((), 0, {"grid_mapping_name": "healpix", "refinement_level": depth}),
        },
        coords={
            "cell": cell,
            "lon": ("cell", lon),
            "lat": ("cell", lat),
            "time": pd.date_range("2020-01-01", periods=steps, freq="h"),
        },
    )


def test_accessor_healpix_regional() -> None:
    """A regional subset gives the same tracks as the whole sphere."""
    import tintx  # noqa: F401

    ds = _healpix(7, 4)
    region = ds.where((abs(ds.lon - 8) < 15) & (abs(ds.lat - 50) < 12), drop=True)
    region["cell"] = region["cell"].astype("uint64")
    region["crs"] = ds["crs"]
    assert 0 < region.sizes["cell"] < ds.sizes["cell"] // 50
    params = {"field_thresh": 1.0, "min_size": 1000.0, "search_margin": 200_000.0}
    full = ds.tint.track("pr", **params)
    part = region.tint.track("pr", **params)
    assert full.uid.nunique() == part.uid.nunique() == 1
    cols = ["scan", "uid", "lon", "lat", "area", "max"]
    pd.testing.assert_frame_equal(full[cols], part[cols])


def test_errors() -> None:
    """Missing cell sizes and legacy on HEALPix are refused."""
    import tintx  # noqa: F401
    from tintx.core import RegularTracker

    with pytest.raises(ValueError, match="dy and dx"):
        RegularTracker(10, 10)
    with pytest.raises(ValueError, match="legacy"):
        _healpix(2, 2).tint.track("pr", legacy=True)
