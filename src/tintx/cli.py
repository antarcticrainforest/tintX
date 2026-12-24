"""Command line interface for tintX tracking."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import cast

import click
import xarray as xr
from matplotlib.figure import Figure
from typing_extensions import TypedDict

from tintx import RunDirectory, __version__
from tintx.types import TrackingParams
from tintx.units import parse

CONTEXT_SETTINGS = dict(
    help_option_names=["-h", "--help"],
)
PROG_NAME = "tintx"


class Quantity(click.ParamType[float | str, float | str]):
    """A number, or a number with a unit (see :mod:`tintx.units`)."""

    name = "quantity"

    def convert(
        self,
        value: float | str,
        param: click.Parameter | None,
        ctx: click.Context | None,
    ) -> float | str:
        """Return a float for a plain number, else the checked string."""
        try:
            number, unit = parse(value)
        except ValueError as error:
            self.fail(str(error), param, ctx)
        return number if unit is None else str(value)


QUANTITY = Quantity()


class _DecodeTimes(TypedDict, total=False):
    decode_times: xr.coders.CFDatetimeCoder
    use_cftime: bool


@click.group(context_settings=CONTEXT_SETTINGS)
@click.version_option(__version__, "-V", "--version", prog_name=PROG_NAME)
def tintx(argv: list[str] | None = None, standalone_mode: bool = True) -> None:
    """Command line interface (cli) of the tintX tracking algorithm.

    The cli offers two sub commands. One for applying the tracking algorithm,
    one for visualisation of already tracked data.
    """
    return


def _get_file_names(input_paths: tuple[Path, ...]) -> Iterator[Path]:
    suffixes = (".nc", ".nc4", ".grb", ".grib")
    for input_path in input_paths:
        if input_path.is_file() and input_path.suffix in suffixes:
            yield input_path
        elif input_path.is_dir():
            for input_file in input_path.rglob("*.*"):
                if input_file.suffix in suffixes:
                    yield input_file
        else:
            # This is a long shot, we assume that a glob pattern was given
            for input_file in input_path.parent.rglob(input_path.name):
                yield input_file


@tintx.command()
@click.argument(
    "input_file",
    nargs=1,
    type=click.Path(resolve_path=True, path_type=Path, exists=True, dir_okay=False),
)
@click.option(
    "-o",
    "--output",
    type=click.Path(resolve_path=True, path_type=Path, dir_okay=False),
    default=None,
    help=(
        "Path to a visualisation of the tracking. If `None` is given, no "
        "visualisation will be created. The type of visualisation will be "
        "determined from the file type. E.i for `.png` or `.jpg` files "
        "trajectory plots will be created for `.mp4`, `.gif` animations "
        "will be created."
    ),
)
@click.option("--animate", is_flag=True, help="Create animation")
@click.option(
    "--dt",
    type=click.FLOAT,
    default=0,
    help="Offset in hours from UTC. Animation only",
)
@click.option(
    "--fps",
    type=click.FLOAT,
    default=2,
    help="Play back speed of an animation. Animation only",
)
@click.option(
    "--cmap",
    type=click.STRING,
    default="Blues",
    help="Colormap used for animations.",
)
@click.option(
    "--vmin", type=click.FLOAT, default=0, help="minimum values to be plotted"
)
@click.option(
    "--vmax",
    type=click.FLOAT,
    default=3,
    help="Maximum values to display. Animation only",
)
@click.option(
    "--mintrace",
    type=click.FLOAT,
    default=2,
    help="Minimum length of a trace to be plotted: Trajectory plot only",
)
@click.option(
    "--markersize",
    "-ms",
    type=click.FLOAT,
    default=25,
    help="Help marker size of the trijectory plot",
)
@click.option(
    "--linewidth",
    "-lw",
    type=click.FLOAT,
    default=1,
    help="Line width to be plotted.",
)
def plot(
    input_file: Path,
    output: Path | None = None,
    cmap: str = "Blues",
    animate: bool = False,
    **kwargs: float,
) -> None:
    """Plot/Animate existing tracking data.

    Arguments:
    input_files:
        Filename of the HDF5 file contaning the tracking data.

    """
    run_dir = RunDirectory.from_dataframe(input_file)
    time_suffix = (
        f"{run_dir.start.strftime('%Y%m%dT%H%M')}-{run_dir.end.strftime('%Y%m%dT%H%M')}"
    )
    outf = Path(".").absolute() / f"tintx_tracks_{run_dir.var_name}_{time_suffix}"
    if animate:
        output = output or outf.with_suffix(".mp4")
        output.parent.mkdir(exist_ok=True, parents=True)
        anim = run_dir.animate(
            cmap=cmap,
            vmin=kwargs["vmin"],
            vmax=kwargs["vmax"],
            dt=kwargs["dt"],
            fps=kwargs["fps"],
            plot_style={"lw": kwargs["linewidth"]},
        )
        # matplotlib takes a float, its stubs say int
        anim.save(output, fps=kwargs["fps"])  # type: ignore[arg-type]

    else:
        output = output or outf.with_suffix(".png")
        output.parent.mkdir(exist_ok=True, parents=True)
        axes = run_dir.plot_trajectories(
            thresh=kwargs["vmin"],
            mintrace=int(kwargs["mintrace"]),
            plot_style={"lw": kwargs["linewidth"], "ms": kwargs["markersize"]},
        )
        # plot_trajectories made a Figure (not a SubFigure)
        cast(Figure, axes.figure).savefig(output, bbox_inches="tight")


@tintx.command()
@click.argument("variable", nargs=1, type=click.STRING)
@click.argument(
    "input_files",
    nargs=-1,
    type=click.Path(resolve_path=True, path_type=Path),
)
@click.option(
    "--start",
    "-s",
    type=click.STRING,
    default=None,
    help="ISO-8601 string representation of the first tracking time step.",
)
@click.option(
    "--end",
    "-e",
    type=click.STRING,
    default=None,
    help="ISO-8601 string representation of the last tracking time step.",
)
@click.option(
    "--x-coord",
    type=click.STRING,
    default="lon",
    help="Name of the X (eastward) coordinate",
)
@click.option(
    "--y-coord",
    type=click.STRING,
    default="lat",
    help="Name of the Y (northward) coordinate",
)
@click.option(
    "--time-coord",
    type=click.STRING,
    default="time",
    help="Name of the time coordinate",
)
@click.option(
    "-o",
    "--output",
    type=click.Path(resolve_path=True, path_type=Path),
    default=None,
    help=(
        "Output file where the tracking results pandas DataFrame is saved "
        "to. If `None` given (default) the output filename will be set from "
        "the input meta data and the variable name."
    ),
)
@click.option(
    "--field-thresh",
    type=click.FLOAT,
    default=None,
    help="Threshold for the object detection, in units of the field. [default: 32]",
)
@click.option(
    "--iso-thresh",
    type=click.FLOAT,
    default=None,
    help=(
        "Isolated objects are not connected to another object by cells above "
        "this threshold. [default: 8, 4 with --legacy]"
    ),
)
@click.option(
    "--min-size",
    type=QUANTITY,
    default=None,
    help=(
        "Minimum object size: km², or with a unit, e.g. '20 cells', '100 km2', "
        "'0.1 deg2' (grid cells with --legacy). [default: 8]"
    ),
)
@click.option(
    "--search-margin",
    type=QUANTITY,
    default=None,
    help=(
        "Radius of the search box around the predicted centre: metres, or "
        "e.g. '50 km', '4 cells', '0.5 deg'. "
        "[default: 4 cells, at least 4000 m; 250 with --legacy]"
    ),
)
@click.option(
    "--flow-margin",
    type=QUANTITY,
    default=None,
    help=(
        "Margin around an object for the local phase correlation: metres, or "
        "e.g. '100 km', '10 cells', '1 deg'. "
        "[default: 10 cells, at least 10000 m; 750 with --legacy]"
    ),
)
@click.option(
    "--max-disparity",
    type=click.FLOAT,
    default=None,
    help="Maximum disparity of a match. [default: 999]",
)
@click.option(
    "--max-flow-mag",
    type=QUANTITY,
    default=None,
    help="Maximum global shift: m/s, or e.g. '180 km/h', '2 cells/h'. [default: 50]",
)
@click.option(
    "--max-shift-disp",
    type=QUANTITY,
    default=None,
    help=(
        "Maximum difference of two shifts that agree: m/s, or e.g. '54 km/h'. "
        "[default: 15]"
    ),
)
@click.option(
    "--gs-alt",
    type=click.FLOAT,
    default=None,
    help="Altitude in metres of the global shift (3D data). [default: 1500]",
)
@click.option(
    "--iso-smooth",
    type=QUANTITY,
    default=None,
    help=(
        "Gaussian smoothing before the peak count of the isolation test: "
        "grid cells, or e.g. '10 km'. [default: 3, 4 with --legacy]"
    ),
)
@click.option(
    "--merge-split",
    type=click.FloatRange(0, 1, min_open=True),
    default=None,
    help=(
        "Link merges and splits of tracks; the value is the minimum overlap "
        "fraction, e.g. 0.25. Adds the columns split_from and merged_into."
    ),
)
@click.option(
    "--periodic",
    type=click.Choice(["auto", "x", "y", "xy", "none"]),
    default="auto",
    show_default=True,
    help=(
        "Periodic axes: x for global longitudes (auto: x if the longitudes "
        "go once around the globe), xy for doubly periodic domains."
    ),
)
@click.option(
    "--legacy",
    is_flag=True,
    help="Reproduce tintX before the Rust core: lengths divided by the grid shape, "
    "min_size in cells.",
)
def track(
    variable: str,
    input_files: tuple[Path, ...],
    start: str | None = None,
    end: str | None = None,
    x_coord: str = "lon",
    y_coord: str = "lat",
    time_coord: str = "time",
    output: Path | None = None,
    legacy: bool = False,
    merge_split: float | None = None,
    periodic: str = "auto",
    **parameters: float | str | None,
) -> None:
    """Apply the tintX tracking algorithm.

    The sub command takes at least two arguments and attempts of read data
    saved in netcdf/grib format and apply the tracking to a data variable
    within the dataset.

    Arguments:
    variable:
        Variable name of the data that is tracked

    input_files:
        Filename(s) or Directory where the data is stored.

    """
    # the options left are the tuning parameters
    given = cast(TrackingParams, {k: v for k, v in parameters.items() if v is not None})
    kwargs: _DecodeTimes = {}
    try:
        kwargs["decode_times"] = xr.coders.CFDatetimeCoder(use_cftime=True)
    except AttributeError:
        kwargs["use_cftime"] = True
    run_d = RunDirectory.from_files(
        _get_file_names(input_files),
        variable,
        start=start,
        end=end,
        x_coord=x_coord,
        y_coord=y_coord,
        time_coord=time_coord,
        combine="by_coords",
        **kwargs,
    )
    time_suffix = (
        f"{run_d.start.strftime('%Y%m%dT%H%M')}-{run_d.end.strftime('%Y%m%dT%H%M')}"
    )
    outf = Path(".").absolute() / f"tintx_tracks_{variable}_{time_suffix}.hdf5"
    output = output or outf
    num_tracks = run_d.get_tracks(
        legacy=legacy,
        merge_split=merge_split or False,
        periodic=None if periodic == "auto" else periodic,
        **given,
    )
    click.echo(f"Found and tracked {num_tracks} objects.")
    output.parent.mkdir(exist_ok=True, parents=True)
    run_d.save_tracks(output)
