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


@pytest.mark.parametrize(
    "params",
    [
        {"field_thresh": 0.5, "min_size": 4.0},
        # small objects: the isolation test of the Python engine runs
        {"field_thresh": 0.5, "min_size": 0.05, "iso_thresh": 0.5},
    ],
)
def test_legacy_reproduces_python(cpol: xr.Dataset, params: dict[str, float]) -> None:
    """legacy=True gives the tracks of the pure Python engine."""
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
    with pytest.raises(ValueError, match="overlap fraction"):
        RegularTracker(10, 10, dy=1.0, dx=1.0, merge_split=1.5)
    with pytest.raises(ValueError, match="overlap fraction"):
        _healpix(2, 2).tint.track("pr", merge_split=0.0)


def _boxes(
    shape: tuple[int, int], boxes: list[tuple[int, int, int, int]]
) -> np.ndarray:
    frame = np.zeros(shape, "float32")
    for r0, r1, c0, c1 in boxes:
        frame[r0:r1, c0:c1] = 5.0
    return frame


def test_merge_split_regular() -> None:
    """A box that splits and two boxes that merge are linked."""
    import tintx  # noqa: F401

    still = (22, 30, 10, 55)
    frames = [
        _boxes((30, 60), [(10, 20, 5, 17), (10, 20, 35, 40), (10, 20, 43, 48), still]),
        _boxes((30, 60), [(10, 20, 5, 10), (10, 20, 12, 17), (10, 20, 35, 48), still]),
        _boxes((30, 60), [(10, 20, 5, 10), (10, 20, 12, 17), (10, 20, 35, 48), still]),
    ]
    lat = np.linspace(-0.135, 0.135, 30)
    lon = np.linspace(0, 0.54, 60)
    ds = xr.Dataset(
        {"pr": (("time", "lat", "lon"), np.stack(frames))},
        coords={
            "time": pd.date_range("2020", periods=3, freq="10min"),
            "lat": lat,
            "lon": lon,
        },
    )
    params = {"field_thresh": 1.0, "min_size": 4.0}
    tracks = ds.tint.track("pr", merge_split=True, **params).reset_index()
    split = tracks[tracks.split_from.notna()]
    merged = tracks[tracks.merged_into.notna()]
    assert len(split) == len(merged) == 1
    # the parent of the split is the track of the left box in scan 0
    first = tracks[tracks.scan == 0]
    left = first.loc[first.lon.idxmin(), "uid"]
    assert split.iloc[0].scan == 1 and split.iloc[0].split_from == left
    # a right box ends in scan 0 and merges into the track that goes on
    m = merged.iloc[0]
    assert m.scan == 0 and m.merged_into != m.uid
    assert m.merged_into in set(tracks[tracks.scan == 2].uid)
    assert not len(tracks[(tracks.uid == m.uid) & (tracks.scan > 0)])
    # without the option: no columns
    assert "split_from" not in ds.tint.track("pr", **params).columns
    with pytest.raises(ValueError, match="engine='rust'"):
        ds.tint.run("pr").get_tracks(engine="python", merge_split=True)


def test_read_in_blocks() -> None:
    """Reading HEALPix data in blocks of time steps gives the same tracks."""
    import tintx  # noqa: F401
    from tintx.core import block_steps

    ds = _healpix(5, 6)
    params = {"field_thresh": 1.0, "min_size": 1000.0, "search_margin": 400_000.0}
    one = ds.tint.track("pr", read_steps=1, **params)
    assert len(one) == 6
    chunked = ds.chunk(time=4)
    assert block_steps(chunked.pr) == 4
    pd.testing.assert_frame_equal(one, chunked.tint.track("pr", **params))
    pd.testing.assert_frame_equal(one, ds.tint.track("pr", read_steps=5, **params))
    with pytest.raises(ValueError, match="first dimension"):
        from tintx.core import time_blocks

        next(time_blocks(ds.pr.transpose("cell", "time")))


def test_merge_split_healpix() -> None:
    """The same on a HEALPix grid."""
    import tintx  # noqa: F401
    from tintx.core import _healpix_lonlat

    depth = 7
    lon, lat = _healpix_lonlat(depth, 12 * 4**depth)

    def boxes(spans: list[tuple[float, float]]) -> np.ndarray:
        inside = np.zeros(lon.shape, bool)
        for a, b in spans:
            inside |= (lon >= a) & (lon < b) & (abs(lat) < 5)
        return np.where(inside, 5.0, 0.0).astype("float32")

    frames = [
        boxes([(10, 20), (40, 44), (46, 50)]),
        boxes([(10, 14), (16, 20), (40, 50)]),
    ]
    ds = xr.Dataset(
        {
            "pr": (("time", "cell"), np.stack(frames)),
            "crs": ((), 0, {"grid_mapping_name": "healpix", "refinement_level": depth}),
        },
        coords={
            "cell": np.arange(lon.size, dtype="uint64"),
            "time": pd.date_range("2020", periods=2, freq="h"),
        },
    )
    tracks = ds.tint.track(
        "pr",
        merge_split=0.25,
        field_thresh=1,
        min_size=5000,
        search_margin=400_000,
        flow_margin=1_000_000,
    )
    assert tracks.split_from.notna().sum() == 1
    assert tracks.merged_into.notna().sum() == 1
    left = tracks[(tracks.scan == 0) & (tracks.lon < 30)].uid.item()
    assert tracks[tracks.split_from.notna()].split_from.item() == left


def test_healpix_grid_detection() -> None:
    """Grid mappings by name, nside, missing or wrong attributes."""
    from tintx.accessor import healpix_grid

    data = np.zeros((2, 48), dtype="float32")
    base = xr.Dataset({"pr": (("time", "cell"), data)})
    hp = {"grid_mapping_name": "healpix"}
    ds = base.assign(grid=((), 0, {**hp, "healpix_nside": 2}))
    ds["pr"].attrs["grid_mapping"] = "grid"
    assert healpix_grid(ds, "pr") == (1, None, "cell")
    da = base.pr.assign_coords(crs=((), 0, {**hp, "refinement_level": 1}))
    assert healpix_grid(da) == (1, None, "cell")
    assert healpix_grid(base, "pr") is None
    with pytest.raises(ValueError, match="refinement_level"):
        healpix_grid(base.assign(crs=((), 0, hp)), "pr")
    ring = {**hp, "refinement_level": 1, "indexing_scheme": "ring"}
    with pytest.raises(ValueError, match="nested"):
        healpix_grid(base.assign(crs=((), 0, ring)), "pr")


def test_accessor_variables_and_levels() -> None:
    """Variable choice, level dimensions and errors of the accessor."""
    import tintx  # noqa: F401

    ds = _healpix(5, 3)
    two = ds.assign(other=ds.pr)
    with pytest.raises(ValueError, match="name the variable"):
        two.tint.track()
    with pytest.raises(ValueError, match="regular grid"):
        ds.tint.run("pr")
    params = {"field_thresh": 1.0, "min_size": 1000.0, "search_margin": 300_000.0}
    assert len(ds.tint.track(**params)) == 3  # crs is not a field
    assert len(ds.pr.assign_coords(crs=ds.crs).tint.track(**params)) == 3
    levels = xr.concat([ds.pr, ds.pr * 0], dim="plev").transpose("time", "plev", "cell")
    tracks = ds.assign(pr=levels).tint.track("pr", **params)
    assert tracks.uid.nunique() == 1
    many = levels.expand_dims(member=2).transpose("time", "member", "plev", "cell")
    with pytest.raises(ValueError, match="at most one level"):
        ds.assign(pr=many).tint.track("pr", **params)


def test_trackers_frame_by_frame() -> None:
    """Direct use of the trackers, empty results and cell lists."""
    from tintx.core import HealpixTracker, RegularTracker, cell_sizes

    empty = HealpixTracker(2, field_thresh=1.0)
    empty.push(np.zeros(192, dtype="float32"), 0.0)
    assert empty.finish().empty
    tracker = HealpixTracker(2, field_thresh=1.0, min_size=1.0, keep_cells=True)
    frame = np.zeros(192, dtype="float32")
    frame[:4] = 2.0
    tracker.push(frame, 0.0)
    tracker.push(frame, 3600.0)
    tracks = tracker.finish()
    assert tracker.cells_tracked == 1
    assert sorted(tracks.cells.iloc[0]) == [0, 1, 2, 3]
    assert set(tracker.timings) >= {"detect", "matching"}
    regular = RegularTracker(10, 10, dy=1000.0, dx=1000.0, field_thresh=1.0)
    regular.push(np.zeros((10, 10)), 0.0)
    assert regular.finish().empty
    assert regular.cells_tracked == 0 and isinstance(regular.timings, dict)
    with pytest.raises(ValueError, match="same shape"):
        cell_sizes(np.zeros(3), np.zeros((2, 2)))
    with pytest.raises(ValueError, match="two rows"):
        cell_sizes(np.zeros(1), np.zeros(3))
