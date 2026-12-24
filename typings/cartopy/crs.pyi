"""Stubs for the parts of cartopy.crs that tintX uses."""

import pyproj

class Globe:
    def __init__(
        self,
        datum: str | None = None,
        ellipse: str | None = "WGS84",
        semimajor_axis: float | None = None,
        semiminor_axis: float | None = None,
        flattening: float | None = None,
        inverse_flattening: float | None = None,
        towgs84: str | None = None,
        nadgrids: str | None = None,
    ) -> None: ...

class CRS(pyproj.CRS):
    proj4_init: str
    def transform_point(
        self, x: float, y: float, src_crs: CRS, trap: bool = True
    ) -> tuple[float, float]: ...

class Geodetic(CRS):
    def __init__(self, globe: Globe | None = None) -> None: ...

class Projection(CRS): ...

class PlateCarree(Projection):
    def __init__(
        self, central_longitude: float = 0.0, globe: Globe | None = None
    ) -> None: ...

class AzimuthalEquidistant(Projection):
    def __init__(
        self,
        central_longitude: float = 0.0,
        central_latitude: float = 0.0,
        false_easting: float = 0.0,
        false_northing: float = 0.0,
        globe: Globe | None = None,
    ) -> None: ...
