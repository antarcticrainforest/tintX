"""Stubs for the parts of cartopy.mpl.geoaxes that tintX uses."""

from collections.abc import Sequence

from cartopy.crs import CRS, Projection
from cartopy.mpl.feature_artist import FeatureArtist
from matplotlib.axes import Axes

class GeoAxes(Axes):
    projection: Projection
    def set_extent(self, extents: Sequence[float], crs: CRS | None = None) -> None: ...
    # color and the other keywords are properties of the FeatureArtist
    def coastlines(
        self, resolution: str = "auto", **kwargs: object
    ) -> FeatureArtist: ...

GeoAxesSubplot = GeoAxes
