"""Test for the command line interface."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest


def test_help() -> None:
    """Test the help."""

    from tintx.cli import tintx

    with pytest.raises(SystemExit):
        tintx()


def test_tracking_and_plotting(real_data_files: Path) -> None:
    """Test plotting and tracking."""

    from tintx.cli import tintx

    with TemporaryDirectory() as td:
        save_file = Path(td) / "test.parquet"
        tintx(
            [
                "track",
                "radar_estimated_rain_rate",
                str(real_data_files / "CPOL_radar.nc"),
                "--x-coord=longitude",
                "--y-coord=latitude",
                "--field-thresh=0.1",
                "--start=2006-11-16T03:00:00",
                "--end=2006-11-16T11:00:00",
                f"--output={save_file}",
                "--merge-split=0.25",
            ],
            standalone_mode=False,
        )
        assert (save_file / "_tintx.json").is_file()
        from tintx import RunDirectory

        tracks = RunDirectory.from_dataframe(save_file).tracks
        assert {"split_from", "merged_into"} <= set(tracks.columns)
        tintx(
            [
                "plot",
                str(save_file),
                "--animate",
                "-o",
                str(save_file.with_suffix(".mp4")),
            ],
            standalone_mode=False,
        )
        tintx(
            [
                "plot",
                str(save_file),
                "-o",
                str(save_file.with_suffix(".png")),
            ],
            standalone_mode=False,
        )


def test_get_files(netcdf_files_with_blob: Path) -> None:
    """Test getting the files."""

    from tintx.cli import _get_file_names

    wild_card = (netcdf_files_with_blob.parent / "*.nc",)
    files1 = tuple(_get_file_names((netcdf_files_with_blob,)))
    files2 = tuple(_get_file_names((netcdf_files_with_blob.parent,)))
    files3 = tuple(_get_file_names(wild_card))
    assert files1 == files2 == files3


def test_plot_old_hdf5(tmp_path: Path) -> None:
    """tintx plot reads the HDF5 files of older tintX versions."""

    from tintx.cli import tintx

    old = Path(__file__).parent / "data" / "cpol-tracks-hdf5.h5"
    with pytest.warns(UserWarning, match="Could not access"):
        tintx(
            ["plot", str(old), "-o", str(tmp_path / "old.png")], standalone_mode=False
        )
    assert (tmp_path / "old.png").is_file()
