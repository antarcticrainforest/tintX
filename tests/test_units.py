"""Tuning parameters with units (tintx.units)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from tintx import config
from tintx.core import EARTH_RADIUS, HealpixTracker, RegularTracker
from tintx.units import DEGREE, parse, resolve, to_native


@pytest.mark.parametrize(
    ("name", "value", "native"),
    [
        ("search_margin", "12 km", 12_000.0),
        ("search_margin", "12000 m", 12_000.0),
        ("search_margin", "3 cells", 6_000.0),
        ("search_margin", "3 gridpoints", 6_000.0),
        ("search_margin", "1 deg", DEGREE),
        ("search_margin", "1°", DEGREE),
        ("min_size", "5 cells", 20.0),
        ("min_size", "20 km²", 20.0),
        ("min_size", "2e7 m2", 20.0),
        ("min_size", "1 deg2", DEGREE**2 / 1e6),
        ("max_flow_mag", "36 km/h", 10.0),
        ("max_flow_mag", "10 m/s", 10.0),
        ("max_flow_mag", "1 kt", 1852 / 3600),
        ("max_flow_mag", "18 cells/h", 10.0),
        ("max_flow_mag", "1 deg/h", DEGREE / 3600),
        ("iso_smooth", "6 km", 3.0),
        ("iso_smooth", "3 cells", 3.0),
        ("iso_smooth", 3, 3.0),
    ],
)
def test_to_native(name: str, value: str, native: float) -> None:
    assert to_native(name, value, cell=2000.0) == pytest.approx(native)


def test_degree() -> None:
    assert math.isclose(DEGREE, EARTH_RADIUS * math.pi / 180)
    assert round(DEGREE) == 111_195


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("min_size", "3 km", "area"),
        ("search_margin", "3 km2", "length"),
        ("max_flow_mag", "3 km", "speed"),
        ("field_thresh", "3 mm/h", "plain number"),
        ("search_margin", "3 parsec", "unknown unit"),
        ("search_margin", "far", "cannot read"),
    ],
)
def test_bad_units(name: str, value: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        to_native(name, value, cell=1000.0)


def test_parse_plain_numbers() -> None:
    assert parse(" 4.5 ") == (4.5, None)
    assert parse(".5km") == (0.5, "km")
    assert resolve({"min_size": "4"}, cell=None) == {"min_size": 4.0}


def blobs(n: int = 60) -> list[np.ndarray]:
    frames = []
    for k in range(4):
        f = np.zeros((n, n), dtype="float32")
        f[10:20, 10 + 2 * k : 20 + 2 * k] = 5
        f[35:38, 35:38] = 5  # 9 cells: below a min_size of 10 cells
        frames.append(f)
    return frames


def test_regular_tracker_units_equal_numbers() -> None:
    cell = 3000.0
    with_units = RegularTracker(
        60,
        60,
        dy=cell,
        dx=cell,
        field_thresh=1,
        min_size="10 cells",
        search_margin="5 cells",
        flow_margin="30 km",
        max_flow_mag="180 km/h",
    )
    plain = RegularTracker(
        60,
        60,
        dy=cell,
        dx=cell,
        field_thresh=1,
        min_size=90.0,
        search_margin=15_000.0,
        flow_margin=30_000.0,
        max_flow_mag=50.0,
    )
    for k, frame in enumerate(blobs()):
        with_units.push(frame, 600.0 * k)
        plain.push(frame, 600.0 * k)
    assert with_units.params == plain.params
    a, b = with_units.finish(), plain.finish()
    pd.testing.assert_frame_equal(a, b)
    assert a.uid.nunique() == 1  # the 9-cell object is dropped


def test_units_need_the_default_mode() -> None:
    with pytest.raises(ValueError, match="default mode"):
        RegularTracker(10, 10, legacy=True, min_size="4 cells")
    t = RegularTracker(10, 10, legacy=True, min_size="4")
    assert t.params["min_size"] == 4.0


def test_healpix_cells() -> None:
    depth = 6
    cell = math.sqrt(4 * math.pi * EARTH_RADIUS**2 / (12 * 4**depth))
    t = HealpixTracker(depth, field_thresh=1, min_size="4 cells", search_margin="2 deg")
    assert t.params["min_size"] == pytest.approx(4 * cell**2 / 1e6)
    assert t.params["search_margin"] == pytest.approx(2 * DEGREE)


def test_config_keeps_units() -> None:
    with config.set(min_size="4 cells", field_thresh="2"):
        assert config.get("min_size") == "4 cells"
        assert config.get("field_thresh") == 2.0
    assert config.get("min_size") == 8.0


def test_run_directory_units(tmp_path: Path) -> None:
    lat = np.linspace(-1, 1, 60)
    lon = np.linspace(10, 12, 60)
    ds = xr.Dataset(
        {"pr": (("time", "lat", "lon"), np.stack(blobs()))},
        coords={
            "time": pd.date_range("2020", periods=4, freq="10min"),
            "lat": lat,
            "lon": lon,
        },
    )
    run = ds.tint.run("pr")
    run.get_tracks(field_thresh=1, min_size="10 cells", leave_bar=False)
    cell = run.get_parameters()["MIN_SIZE"] / 10
    assert cell == pytest.approx((2 / 59 * DEGREE / 1e3) ** 2, rel=1e-3)
    with pytest.raises(ValueError, match="engine='rust'"):
        run.get_tracks(min_size="10 cells", engine="python")

    from tintx.cli import tintx

    ds.to_netcdf(tmp_path / "blobs.nc")
    out = tmp_path / "tracks.parquet"
    with pytest.raises(SystemExit) as exit_code:
        tintx(
            [
                "track",
                "pr",
                str(tmp_path / "blobs.nc"),
                "-o",
                str(out),
                "--field-thresh=1",
                "--min-size",
                "10 cells",
                "--search-margin",
                "0.1 deg",
            ]
        )
    assert exit_code.value.code == 0
    with pytest.raises(SystemExit) as exit_code:
        tintx(["track", "pr", str(tmp_path / "blobs.nc"), "--min-size", "ten"])
    assert exit_code.value.code == 2
