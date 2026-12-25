"""Tests for the GeoParquet output (tintx.output)."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Generator
from pathlib import Path

import cftime
import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pytest
import shapely
import xarray as xr

import tintx
from tintx import RunDirectory, open_tracks, read_metadata, write_tracks
from tintx.output import decode_time, encode_time, is_hdf5, to_json

DATA = Path(__file__).parent.parent / "docs" / "source" / "_static" / "data"
OLD = Path(__file__).parent / "data" / "cpol-tracks-hdf5.h5"


@pytest.fixture(scope="module")
def cpol() -> RunDirectory:
    dset = xr.open_dataset(DATA / "CPOL_radar.nc").isel(time=slice(0, 36))
    run = RunDirectory(
        dset, "radar_estimated_rain_rate", x_coord="longitude", y_coord="latitude"
    )
    run.get_tracks(field_thresh=1, min_size=20, leave_bar=False, merge_split=True)
    return run


def healpix_blobs(depth: int = 5) -> xr.Dataset:
    import healpix_geo.nested as hpn

    cell = np.arange(12 * 4**depth, dtype="uint64")
    lon, lat = hpn.healpix_to_lonlat(cell, depth, ellipsoid="sphere")
    lon, lat = np.asarray(lon), np.asarray(lat)
    frames = []
    for k in range(3):
        a = np.hypot(lon - (20 + 2 * k), lat - 10) < 8
        b = np.hypot(lon - 120, lat + 30) < 8
        frames.append(np.where(a | b, 5.0, 0.0).astype("float32"))
    crs = {"grid_mapping_name": "healpix", "refinement_level": depth}
    return xr.Dataset(
        {
            "pr": (("time", "cell"), np.stack(frames), {"units": "mm/h"}),
            "crs": ((), 0, crs),
        },
        coords={"cell": cell, "time": pd.date_range("2020", periods=3, freq="h")},
    )


def test_round_trip_regular(cpol: RunDirectory, tmp_path: Path) -> None:
    out = tmp_path / "tracks.parquet"
    url = cpol.save_tracks(out)
    assert url.endswith("part-0.parquet")
    assert (out / "_tintx.json").is_file()
    meta, parts = read_metadata(out)
    assert meta["grid"] == "regular"
    assert meta["crs"] == cpol.crs
    assert meta["parameters"] == cpol.get_parameters()
    assert meta["attrs"]["radar_estimated_rain_rate"]["units"] == "mm h-1"
    assert parts[0]["rows"] == len(cpol.tracks)
    loaded = RunDirectory.from_dataframe(out, cpol.data)
    assert loaded.crs == cpol.crs
    assert loaded.get_parameters() == cpol.get_parameters()
    old = cpol.tracks.sort_index()
    new = loaded.tracks.sort_index()
    assert isinstance(new, gpd.GeoDataFrame)
    assert list(new.columns) == list(old.columns)
    pd.testing.assert_frame_equal(
        pd.DataFrame(new.drop(columns="geometry")),
        pd.DataFrame(old.drop(columns="geometry")),
        check_dtype=False,
    )
    assert new.geometry.geom_equals_exact(old.geometry, 0).all()
    # the table is sorted by time (row groups can be skipped)
    times = open_tracks(out, columns=["time"]).time
    assert times.is_monotonic_increasing
    # a GeoParquet 1.1 file with a bbox covering
    import pyarrow.parquet as pq

    geo = json.loads(pq.read_schema(out / "part-0.parquet").metadata[b"geo"])
    assert geo["version"] == "1.1.0"
    assert "covering" in geo["columns"]["geometry"]


def test_empty_dataset_from_grid(cpol: RunDirectory, tmp_path: Path) -> None:
    out = tmp_path / "tracks.parquet"
    cpol.save_tracks(out)
    with pytest.warns(UserWarning, match="Could not access"):
        run = RunDirectory.from_dataframe(out)
    var = "radar_estimated_rain_rate"
    assert run.data[var].shape == cpol.data[var].shape
    assert np.allclose(run.data.longitude, cpol.data.longitude)
    assert run.data[var].attrs["units"] == "mm h-1"
    assert str(run.start) == str(cpol.start)
    assert len(run.tracks) == len(cpol.tracks)


def test_curvilinear_reopen(netcdf_files_with_blob: Path, tmp_path: Path) -> None:
    run = RunDirectory.from_files(
        netcdf_files_with_blob, "precip", x_coord="Lg", y_coord="Lt"
    )
    run.get_tracks(field_thresh=0.0)
    run.save_tracks(tmp_path / "t.parquet")
    again = RunDirectory.from_dataframe(tmp_path / "t.parquet")
    assert again._files == run._files
    assert len(again.tracks) == len(run.tracks)


def test_columns_filters_bbox(cpol: RunDirectory, tmp_path: Path) -> None:
    out = tmp_path / "tracks.parquet"
    cpol.save_tracks(out, row_group_size=20)
    flat = open_tracks(out)
    assert {"scan", "uid", "geometry"} <= set(flat.columns)
    assert "bbox" not in flat.columns
    two = open_tracks(out, columns=["uid", "area_km2"])
    assert list(two.columns) == ["uid", "area_km2"]
    assert not isinstance(two, gpd.GeoDataFrame)
    uid = str(flat.uid.iloc[0])
    one = open_tracks(out, filters=[("uid", "==", uid)])
    assert set(one.uid) == {uid}
    start = pd.Timestamp("2006-11-16T02:00")
    expr = pc.field("time") >= pc.scalar(start)
    late = open_tracks(out, filters=expr)
    assert late.time.min() >= start
    pick = open_tracks(out, filters=[("uid", "in", [uid]), ("area", ">", 0)])
    assert set(pick.uid) == {uid}
    rest = open_tracks(out, filters=[("uid", "not in", {uid}), ("area", "!=", -1)])
    assert len(rest) == len(flat) - len(one)
    assert len(open_tracks(out, filters=[("scan", "<", 2), ("scan", "<=", 2)])) > 0
    assert len(open_tracks(out, filters=[("scan", "=", 0)])) > 0
    with pytest.raises(ValueError, match="operator"):
        open_tracks(out, filters=[("uid", "~", uid)])
    with pytest.raises(TypeError, match="collection"):
        open_tracks(out, filters=[("uid", "in", uid)])
    with pytest.raises(ValueError, match="empty"):
        open_tracks(out, filters=[])
    either = open_tracks(out, filters=[[("uid", "==", uid)], [("time", ">=", start)]])
    assert len(either) == len(one) + len(late[late.uid != uid])
    # the outlines are in the x/y coordinates of the data (metres for CPOL)
    x, y = flat.geometry.iloc[0].centroid.coords[0]
    box = (x - 5000, y - 5000, x + 5000, y + 5000)
    inside = open_tracks(out, bbox=box)
    assert 0 < len(inside) < len(flat)
    area = shapely.box(*box)
    assert inside.envelope.intersects(area).all()
    assert flat.envelope.intersects(area).sum() == len(inside)
    run = RunDirectory.from_dataframe(
        out, cpol.data, columns=["area"], filters=[("uid", "==", uid)]
    )
    assert list(run.tracks.columns) == ["area"]
    assert run.tracks.index.names == ["scan", "uid"]


def test_parts(cpol: RunDirectory, tmp_path: Path) -> None:
    out = tmp_path / "parts.parquet"
    var = "radar_estimated_rain_rate"
    data = cpol.data
    runs = []
    for name, sl in [("a", slice(0, 18)), ("b", slice(18, 36))]:
        run = RunDirectory(
            data.isel(time=sl), var, x_coord="longitude", y_coord="latitude"
        )
        run.get_tracks(field_thresh=1, min_size=20, leave_bar=False, merge_split=True)
        run.save_tracks(out, part=name)
        runs.append(run)
    assert sorted(p.name for p in out.glob("part-*")) == [
        "part-a.parquet",
        "part-b.parquet",
    ]
    flat = open_tracks(out)
    assert len(flat) == sum(len(r.tracks) for r in runs)
    assert set(flat.part) == {"a", "b"}
    assert flat.groupby("uid").part.nunique().max() == 1
    assert (flat.uid.str.split(":").str[0] == flat.part).all()
    links = flat.split_from.dropna()
    assert (links.str.split(":").str[0] == flat.part[links.index]).all()
    meta, parts = read_metadata(out)
    assert meta["partitioned"]
    assert [p["part"] for p in parts] == ["a", "b"]
    # rewriting one part keeps the other
    runs[0].save_tracks(out, part="a")
    assert len(open_tracks(out)) == len(flat)
    one = RunDirectory.from_dataframe(out, filters=[("part", "==", "b")])
    assert len(one.tracks) == len(runs[1].tracks)
    assert str(one.start) == str(runs[0].start)
    # the parts must share the parameters
    other = RunDirectory(
        data.isel(time=slice(0, 6)), var, x_coord="longitude", y_coord="latitude"
    )
    other.get_tracks(field_thresh=2, min_size=20, leave_bar=False)
    with pytest.raises(ValueError, match="must share 'parameters'"):
        other.save_tracks(out, part="c")
    # without a part the dataset is replaced; files of others are kept
    (out / "notes.txt").write_text("mine")
    other.save_tracks(out)
    assert sorted(p.name for p in out.iterdir()) == [
        "_grid",
        "_parts",
        "_tintx.json",
        "notes.txt",
        "part-0.parquet",
    ]
    with pytest.raises(ValueError, match="'partitioned'"):
        other.save_tracks(out, part="x")
    with pytest.raises(ValueError, match="part must be"):
        other.save_tracks(out, part="../x")


def test_healpix(tmp_path: Path) -> None:
    ds = healpix_blobs()
    params = {"field_thresh": 1, "min_size": 5000, "search_margin": 600_000}
    tracks = ds.tint.track("pr", max_flow_mag=100, merge_split=True, **params)
    assert tracks.attrs["tintx_parameters"]["field_thresh"] == 1
    out = tmp_path / "hp.parquet"
    write_tracks(tracks, out, data=ds)
    meta, parts = read_metadata(out)
    assert meta["grid"] == "healpix"
    assert meta["healpix"] == {"depth": 5, "indexing": "nested", "regional": False}
    assert meta["parameters"] == tracks.attrs["tintx_parameters"]
    assert parts[0]["grid"] is None  # the global grid needs no coordinates
    back = open_tracks(out)
    pd.testing.assert_frame_equal(
        back, tracks.sort_values(["time", "uid"]).reset_index(drop=True)
    )
    with pytest.raises(ValueError, match="HEALPix"):
        RunDirectory.from_dataframe(out)
    inside = open_tracks(out, bbox=(0, 0, 60, 30))
    assert set(inside.uid) == {tracks.uid[tracks.lon < 60].iloc[0]}
    # a regional grid keeps its cells; a part turns uids into strings
    region = ds.isel(cell=slice(0, 12 * 4**5 // 2))
    tracks = region.tint.track("pr", **params)
    out = tmp_path / "region.parquet"
    write_tracks(tracks, out, data=region, var_name="pr", part="north")
    meta, parts = read_metadata(out)
    assert meta["healpix"] is not None and meta["healpix"]["regional"]
    grid = tintx.output.read_grid(out, str(parts[0]["grid"]))
    assert grid["cell"][1].size == region.cell.size
    assert open_tracks(out).uid.iloc[0] == "north:0"


def test_time_encodings(tmp_path: Path) -> None:
    t360 = [cftime.Datetime360Day(2000, 2, 30, h) for h in range(3)]
    tracks = pd.DataFrame({"scan": [0, 1, 2], "uid": ["0"] * 3, "time": t360})
    write_tracks(tracks, tmp_path / "a.parquet")
    back = open_tracks(tmp_path / "a.parquet")
    assert back.time.tolist() == t360
    assert read_metadata(tmp_path / "a.parquet")[0]["calendar"] == "360_day"
    tracks["time"] = [cftime.DatetimeGregorian(2000, 1, 1, h) for h in range(3)]
    write_tracks(tracks, tmp_path / "b.parquet")
    back = open_tracks(tmp_path / "b.parquet")
    assert back.time.tolist() == list(pd.date_range("2000", periods=3, freq="h"))
    tracks["time"] = [0.0, 600.0, 1200.0]
    write_tracks(tracks, tmp_path / "c.parquet")
    assert open_tracks(tmp_path / "c.parquet").time.tolist() == [0.0, 600.0, 1200.0]
    tracks["time"] = ["2000-01-01", "2000-01-02", "2000-01-03"]
    assert encode_time(tracks)[1] == "timestamp"
    nones = pd.DataFrame({"time": [None, "2000-01-01T00:00:00.5"]}, dtype=object)
    decode_time(nones, "noleap", "string")
    assert nones.time.tolist() == [
        None,
        cftime.datetime(2000, 1, 1, 0, 0, 0, 500000, calendar="noleap"),
    ]
    # an empty table and data without time steps
    empty = pd.DataFrame({"scan": [], "uid": []})
    write_tracks(empty, tmp_path / "e.parquet")
    assert len(open_tracks(tmp_path / "e.parquet")) == 0


def test_write_tracks_data(tmp_path: Path) -> None:
    lon, lat = np.arange(0, 6, 0.1), np.arange(-3, 3, 0.1)
    data = np.zeros((4, lat.size, lon.size), dtype="float32")
    for k in range(4):
        data[k, 25:35, 10 + 2 * k : 20 + 2 * k] = 5.0
    ds = xr.Dataset(
        {"pr": (("time", "lat", "lon"), data), "other": (("lat",), lat)},
        coords={
            "time": pd.date_range("2020", periods=4, freq="h"),
            "lat": lat,
            "lon": lon,
        },
    )
    tracks = ds.tint.track("pr", field_thresh=1.0, min_size=100.0)
    with pytest.raises(ValueError, match="var_name"):
        write_tracks(tracks, tmp_path / "t.parquet", data=ds)
    write_tracks(tracks, tmp_path / "t.parquet", data=ds.pr)
    meta, parts = read_metadata(tmp_path / "t.parquet")
    assert (meta["x_coord"], meta["y_coord"]) == ("lon", "lat")
    assert meta["crs"] == tracks.crs.to_wkt()
    assert len(parts[0]["times"]) == 4
    run = RunDirectory.from_dataframe(tmp_path / "t.parquet", ds)
    assert len(run.tracks) == len(tracks)
    # numeric times and a GeoDataFrame without crs
    plain = pd.DataFrame(tracks).reset_index()
    plain["geometry"] = list(plain.geometry)
    numeric = ds.assign_coords(time=[0, 1, 2, 3])
    write_tracks(plain, tmp_path / "n.parquet", data=numeric, var_name="pr")
    meta, parts = read_metadata(tmp_path / "n.parquet")
    assert meta["crs"] == "EPSG:4326"
    assert parts[0]["times"] == [0.0, 1.0, 2.0, 3.0]


def test_errors(cpol: RunDirectory, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not HDF5"):
        cpol.save_tracks(tmp_path / "tracks.h5")
    with pytest.raises(FileNotFoundError, match=r"_tintx\.json"):
        open_tracks(tmp_path)
    (tmp_path / "file.parquet").write_text("x")
    with pytest.raises(FileExistsError):
        cpol.save_tracks(tmp_path / "file.parquet")
    with pytest.raises(FileExistsError):
        cpol.save_tracks(tmp_path / "file.parquet", part="a")
    out = tmp_path / "t.parquet"
    cpol.save_tracks(out)
    meta = json.loads((out / "_tintx.json").read_text())
    (out / "_tintx.json").write_text(json.dumps({**meta, "format_version": 99}))
    with pytest.raises(ValueError, match="update tintX"):
        open_tracks(out)
    (out / "_tintx.json").write_text(json.dumps({**meta, "format": "x"}))
    with pytest.raises(ValueError, match="not a tintX"):
        open_tracks(out)
    (out / "_tintx.json").write_text(json.dumps(meta))
    (out / "part-0.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="part-"):
        open_tracks(out)


def test_old_hdf5(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.warns(UserWarning, match="Could not access"):
        run = RunDirectory.from_dataframe(OLD)
    assert len(run.tracks) == 9
    assert run.tracks.index.names == ["scan", "uid"]
    assert isinstance(run.tracks, gpd.GeoDataFrame)
    assert run.get_parameters()["FIELD_THRESH"] == 1.0
    assert run.data.radar_estimated_rain_rate.shape == (6, 60, 60)
    flat = open_tracks(OLD)
    assert isinstance(flat, gpd.GeoDataFrame)
    assert len(flat) == 9
    assert list(open_tracks(OLD, columns=["uid", "area"]).columns) == ["uid", "area"]
    with pytest.warns(UserWarning):
        cols = RunDirectory.from_dataframe(OLD, columns=["area", "xx"])
    assert list(cols.tracks.columns) == ["area"]
    with pytest.raises(ValueError, match="GeoParquet"):
        open_tracks(OLD, filters=[("uid", "==", "0")])
    with pytest.raises(ValueError, match="GeoParquet"):
        RunDirectory.from_dataframe(OLD, bbox=(0, 0, 1, 1))
    # converted to GeoParquet
    with pytest.warns(UserWarning):
        RunDirectory.from_dataframe(OLD).save_tracks(tmp_path / "new.parquet")
    assert len(open_tracks(tmp_path / "new.parquet")) == 9
    # an HDF5 file without the suffix
    plain = tmp_path / "tracks"
    plain.write_bytes(OLD.read_bytes())
    assert is_hdf5(plain)
    assert not is_hdf5(tmp_path / "new.parquet")
    import tintx.output

    monkeypatch.setattr(tintx.output, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match=r"tintx\[hdf5\]"):
        open_tracks(OLD)


def test_to_json() -> None:
    assert to_json({"a": (1, np.int8(2))}) == {"a": [1, 2]}
    assert to_json(pd.Timestamp("2020")) == "2020-01-01 00:00:00"


# S3: runs when a server is configured, e.g. the versitygw container of the CI
S3_ENV = ("AWS_ENDPOINT_URL", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")
s3 = pytest.mark.skipif(
    not all(os.environ.get(k) for k in S3_ENV),
    reason="no S3 server: set " + ", ".join(S3_ENV),
)


@pytest.fixture
def bucket() -> Generator[str, None, None]:
    import s3fs

    fs = s3fs.S3FileSystem(endpoint_url=os.environ["AWS_ENDPOINT_URL"])
    name = os.environ.get("TINTX_TEST_BUCKET", "tintx-test")
    if not fs.exists(name):
        fs.mkdir(name)
    prefix = f"{name}/{uuid.uuid4().hex}"
    yield f"s3://{prefix}"
    if fs.exists(prefix):
        fs.rm(prefix, recursive=True)


@s3
def test_s3_round_trip(cpol: RunDirectory, bucket: str) -> None:
    options = {"endpoint_url": os.environ["AWS_ENDPOINT_URL"]}
    url = cpol.save_tracks(f"{bucket}/tracks.parquet", storage_options=options)
    assert url.startswith("s3://")
    cpol.save_tracks(f"{bucket}/parts.parquet", part="a", storage_options=options)
    cpol.save_tracks(f"{bucket}/parts.parquet", part="b", storage_options=options)
    assert len(open_tracks(f"{bucket}/parts.parquet", storage_options=options)) == (
        2 * len(cpol.tracks)
    )
    uid = str(cpol.tracks.index.get_level_values("uid")[0])
    one = open_tracks(
        f"{bucket}/tracks.parquet",
        filters=[("uid", "==", uid)],
        storage_options=options,
    )
    assert set(one.uid) == {uid}
    run = RunDirectory.from_dataframe(
        f"{bucket}/tracks.parquet", cpol.data, storage_options=options
    )
    assert len(run.tracks) == len(cpol.tracks)
    assert run.get_parameters() == cpol.get_parameters()
    with pytest.warns(UserWarning):
        empty = RunDirectory.from_dataframe(
            f"{bucket}/tracks.parquet", storage_options=options
        )
    assert empty.data.longitude.shape == cpol.data.longitude.shape
