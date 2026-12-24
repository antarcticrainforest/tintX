"""Stubs for the parts of healpix_geo.nested that tintX uses."""

import numpy as np
import numpy.typing as npt

def healpix_to_lonlat(
    ipix: npt.NDArray[np.uint64],
    depth: int | npt.NDArray[np.uint8],
    ellipsoid: str = "sphere",
    num_threads: int = 0,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...
