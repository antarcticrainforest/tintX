"""Visualization tools for tracks objects."""

from __future__ import annotations

from collections.abc import Hashable, Iterator
from datetime import timedelta
from functools import partial
from typing import ClassVar, Literal, cast

import matplotlib as mpl
import numpy as np
import numpy.typing as npt
import pandas as pd
from cartopy import crs
from cartopy.mpl.geoaxes import GeoAxesSubplot
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from tqdm.auto import tqdm

from .helpers import convert_to_cftime
from .tracks import Cell_tracks
from .types import GridType

#: Coordinates of the data: longitude and latitude in degrees.
GEO = crs.PlateCarree()


def _is_global(lon: npt.ArrayLike) -> bool:
    """``True`` if the longitudes go (almost) once around the globe."""
    lon = np.asarray(lon, dtype=float)
    return bool(np.nanmax(lon) - np.nanmin(lon) > 355)


def central_longitude(lon: npt.ArrayLike, focus: npt.ArrayLike | None = None) -> float:
    """Centre of a map that shows the longitudes ``lon``.

    0 for data within -180..180, else the middle of the longitude range, so
    that data on 0..360 (or any other range) are shown whole. For global
    data with ``focus`` (e.g. the longitudes of the tracks to draw) the edge
    of the map goes into the largest gap between them, so nothing in
    ``focus`` is cut by the edge.

    Examples
    --------
    >>> import numpy as np
    >>> central_longitude(np.array([-170.0, 10.0]))
    0.0
    >>> central_longitude(np.arange(0.5, 360, 1.0))
    180.0
    >>> central_longitude(np.array([100.0, 300.0]))
    200.0

    Tracks from 350 to 10 degrees on a global grid: the map is centred at 0,
    its edge at 180 degrees:

    >>> central_longitude(np.arange(0.5, 360, 1.0), focus=[350.0, 355.0, 5.0, 10.0])
    0.0

    """
    lon = np.asarray(lon, dtype=float)
    lo, hi = float(np.nanmin(lon)), float(np.nanmax(lon))
    f = np.asarray([] if focus is None else focus, dtype=float)
    f = np.sort(f[np.isfinite(f)] % 360)
    if _is_global(lon) and f.size:
        gaps = np.diff(np.r_[f, f[0] + 360])
        i = int(np.argmax(gaps))
        edge = f[i] + gaps[i] / 2
        return float(np.round(((edge + 180) % 360 + 180) % 360 - 180, 6))
    if lo >= -180 and hi <= 180:
        return 0.0
    return float(np.round((lo + hi) / 2, 6))


class Tracer:
    colors: ClassVar[list[str]] = [
        "yellow",
        "darkgreen",
        "b",
        "k",
        "darkorange",
        "lime",
        "r",
        "m",
    ]

    def __init__(self, tobj: Cell_tracks) -> None:
        self.tobj = tobj
        self.color_stack = self.colors * 10
        self.cell_color = pd.Series([], dtype=str)
        self.history: pd.DataFrame = pd.DataFrame()
        self.current: pd.DataFrame = pd.DataFrame()

    def update(self, nframe: int) -> None:
        self.history = self.tobj.tracks.loc[:nframe]
        # one scan of the (scan, uid) index
        self.current = cast(pd.DataFrame, self.tobj.tracks.loc[nframe])

    def _check_uid(self, uid: str) -> None:
        if uid not in self.cell_color.keys():
            try:
                self.cell_color[uid] = self.color_stack.pop()
            except IndexError:
                self.color_stack += self.colors * 5
                self.cell_color[uid] = self.color_stack.pop()

    def plot(self, ax: GeoAxesSubplot) -> None:
        for uid, group in self.history.groupby(level="uid"):
            self._check_uid(str(uid))
            tracer = group[["lon", "lat"]]
            if uid in self.current.index:
                ax.plot(
                    tracer.lon,
                    tracer.lat,
                    self.cell_color[str(uid)],
                    transform=crs.Geodetic(),
                )


def _get_axes(
    X: npt.ArrayLike,
    Y: npt.ArrayLike,
    ax: GeoAxesSubplot | None,
    focus: npt.ArrayLike | None = None,
    **kwargs: float | int | str,
) -> GeoAxesSubplot:
    centre = central_longitude(X, focus)
    axes: Axes | None = ax  # checked for untyped callers
    if axes is None:
        fig = plt.figure(figsize=(10, 8))
        projection = crs.PlateCarree(central_longitude=centre)
        axes = fig.add_subplot(111, projection=projection)
    if not isinstance(axes, GeoAxesSubplot):
        raise TypeError("Ax should be a cartopy GeoAxesSubplot object")
    lon, lat = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
    extent = [
        float(np.nanmin(lon)),
        float(np.nanmax(lon)),
        float(np.nanmin(lat)),
        float(np.nanmax(lat)),
    ]
    if _is_global(lon):
        # the whole globe, from edge to edge of the map
        extent[:2] = [centre - 179.999, centre + 179.999]
    axes.set_extent(extent, crs=GEO)
    resolution = kwargs.pop("resolution", "10m")
    axes.coastlines(str(resolution), **kwargs)
    return axes


def _gen_from_grids(
    total_num: int, grid_0: GridType, grids: Iterator[GridType]
) -> Iterator[GridType]:
    with tqdm(total=total_num, desc="Animating", leave=False) as pbar:
        pbar.update()
        yield grid_0
        for grid in grids:
            pbar.update()
            yield grid


def full_domain(
    tobj: Cell_tracks,
    grids: Iterator[GridType],
    vmin: float = 0.01,
    vmax: float = 15,
    ax: GeoAxesSubplot | None = None,
    cmap: str | mpl.colors.Colormap = "Blues",
    alt: float | None = None,
    fps: float = 5,
    isolated_only: bool = False,
    tracers: bool = False,
    dt: float = 0,
    plot_style: dict[str, float | int | str] | None = None,
) -> FuncAnimation:
    alt = alt or tobj.params["GS_ALT"]
    plot_style = plot_style or {}
    # checked by matplotlib
    shading = cast(
        Literal["flat", "nearest", "gouraud", "auto"],
        plot_style.pop("shading", "auto"),
    )
    if tracers:
        tracer = Tracer(tobj)
    # the tracks have a (scan, uid) index
    index = cast(pd.MultiIndex, tobj._tracks.index)
    nframes = index.levels[0].max()
    title = plot_style.pop("title", "")
    grid = next(grids)
    new_ax = _get_axes(grid.lon, grid.lat, ax, **plot_style)
    try:
        data = grid.data[0].filled(np.nan)
    except AttributeError:  # pragma: no cover
        data = grid.data[0]  # pragma: no cover
    im = new_ax.pcolormesh(
        grid.lon,
        grid.lat,
        data,
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
        shading=shading,
        transform=GEO,
    )

    ann: dict[Hashable, mpl.text.Annotation] = {}

    def _update(enum: tuple[int, GridType], title: float | int | str = "") -> None:
        for annotation in ann.values():
            try:
                annotation.remove()
            except ValueError:  # pragma: no cover
                pass  # pragma: no cover
        nframe, grid = enum
        try:
            im.set_array(grid.data[0].filled(np.nan).ravel())
        except AttributeError:  # pragma: no cover
            im.set_array(grid.data[0].ravel())  # pragma: no cover
        title_text = ""
        if title:
            title_text = f"{title} at "
        time_str = (convert_to_cftime(grid.time) + timedelta(hours=dt)).strftime(
            "%Y-%m-%d %H:%M"
        )
        new_ax.set_title(f"{title_text}{time_str}")
        if nframe in index.levels[0]:
            frame_tracks = cast(pd.DataFrame, tobj._tracks.loc[nframe])
            if tracers:
                tracer.update(nframe)
                tracer.plot(new_ax)
            for ind, uid in enumerate(frame_tracks.index):
                if isolated_only and not frame_tracks["isolated"].iloc[ind]:
                    continue
                x = frame_tracks["lon"].iloc[ind]
                y = frame_tracks["lat"].iloc[ind]
                xy = new_ax.projection.transform_point(x, y, GEO)
                ann[uid] = new_ax.annotate(str(uid), xy, fontsize=20)

    frames = enumerate(_gen_from_grids(nframes, grid, grids))
    animation = FuncAnimation(
        # the figure of the axes (FuncAnimation also works with a SubFigure)
        cast(Figure, new_ax.get_figure()),
        partial(_update, title=title),
        cache_frame_data=False,
        frames=frames,
        interval=1000 / fps,
    )
    plt.close()
    return animation


def plot_traj(
    traj: pd.DataFrame,
    X: npt.ArrayLike,
    Y: npt.ArrayLike,
    label: bool = False,
    ax: GeoAxesSubplot | None = None,
    uids: list[str] | None = None,
    mintrace: int = 2,
    size: int = 50,
    thresh: float = -1.0,
    color: str | None = None,
    plot_style: dict[str, float | int | str] | None = None,
) -> GeoAxesSubplot:
    """This code is a fork of plot_traj method in the plot module from the
    trackpy project see http://soft-matter.github.io/trackpy fro more details

    Plot traces of trajectories for each particle.

    Parameters
    ----------
    tobj : trajectory containing the tracking object
    X : 1D array of the X vector
    Y : 1D array of the Y vector
    label : boolean, default: False
        Set to True to write particle ID numbers next to trajectories.
    cmap : colormap, Default matplotlib.colormap.winter
        Colormap used to color different tracks
    ax: cartopy.mpl.geoaxes.GeoAxesSubplot, default: None
        Axes object that is used to create the animation. If None (default)
        a new axes object will be created.
    uids : list[str], default: None
    a preset of stroms to be drawn, instead of all
        (default)
    color : str, default: None
    A pre-defined color, if None (default) each track will be assigned a
    different color
    thresh : float, default: -1
        plot only trajectories with average intensity above this value.
    mintrace : int, default 2
        Minimum length of a trace to be plotted
    plot_style : dictionary
        Keyword arguments passed through to the `Axes.plot(...)` command

    Returns
    -------
    Axes object

    """
    plot_style = plot_style or {}
    _plot_style: dict[str, float | int | str] = dict(linewidth=1)
    resolution = plot_style.pop("resolution", "10m")
    _plot_style.update(**_normalize_kwargs(plot_style, "line2d"))
    marker_size = _plot_style.pop("markersize", 50)
    ax = _get_axes(X, Y, ax, focus=traj["lon"], resolution=resolution, **_plot_style)
    proj = ax.projection
    if len(traj) == 0:
        raise ValueError("DataFrame of trajectories is empty.")

    # Read http://www.scipy.org/Cookbook/Matplotlib/MulticoloredLine
    y = traj["lat"]
    x = traj["lon"]
    val = traj["mean"]
    if uids is None:
        uid = np.unique(x.index.get_level_values("uid")).astype(np.int32)
        uid.sort()
        uids = [str(u) for u in uid]

    for particle in uids:
        x1 = x[:, particle].values
        y1 = y[:, particle].values
        mean1 = val[:, particle].to_numpy().mean()
        if x1.shape[0] > int(mintrace) and mean1 >= thresh:
            # geodetic lines: a track that crosses the edge of the map (e.g.
            # 360 -> 0 degrees) is not drawn across the whole map
            # scalex, scaley and data named so that the style goes to **kwargs
            im = ax.plot(
                x1,
                y1,
                scalex=True,
                scaley=True,
                data=None,
                color=color,
                transform=crs.Geodetic(),
                **_plot_style,
            )
            sc_color = im[0].get_color()
            ax.scatter(
                x1[0], y1[0], marker="o", color=sc_color, s=[marker_size], transform=GEO
            )
            ax.scatter(
                x1[-1],
                y1[-1],
                marker="*",
                color=sc_color,
                s=[marker_size],
                transform=GEO,
            )
            if label:
                mid = int(x1.size / 2)
                cx, cy = proj.transform_point(x1[mid], y1[mid], GEO)
                dx, dy = 0.0, 0.0
                if len(x1) > 1:
                    nx, ny = proj.transform_point(x1[1], y1[1], GEO)
                    px, py = proj.transform_point(x1[0], y1[0], GEO)
                    dx, dy = (nx - px) / 8.0, (ny - py) / 8.0
                ax.annotate(
                    str(particle),
                    xy=(cx, cy),
                    xytext=(cx + dx, cy + dy),
                    fontsize=16,
                    horizontalalignment="center",
                    verticalalignment="center",
                )
        else:
            im = None
    return ax


def _normalize_kwargs(
    kwargs: dict[str, float | int | str], kind: str = "patch"
) -> dict[str, float | int | str]:
    """Convert matplotlib keywords from short to long form."""
    # Source:
    # github.com/tritemio/FRETBursts/blob/fit_experim/fretbursts/burst_plot.py
    if kind == "line2d":
        long_names = dict(
            c="color",
            ls="linestyle",
            lw="linewidth",
            mec="markeredgecolor",
            mew="markeredgewidth",
            mfc="markerfacecolor",
            ms="markersize",
        )
    elif kind == "patch":
        long_names = dict(
            c="color",
            ls="linestyle",
            lw="linewidth",
            ec="edgecolor",
            fc="facecolor",
        )
    _ = kwargs.pop("resolution", None)
    for short_name in long_names.keys():
        if short_name in kwargs:
            kwargs[long_names[short_name]] = kwargs.pop(short_name)
    return kwargs
