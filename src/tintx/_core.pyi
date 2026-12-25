"""Type stubs of the Rust extension ``tintx._core``."""

import numpy as np
import numpy.typing as npt

from tintx.types import HealpixTable, RegularTable

Frame = npt.NDArray[np.float32] | npt.NDArray[np.float64]

class RegularTracker:
    def __init__(
        self,
        rows: int,
        cols: int,
        *,
        dy: float | npt.NDArray[np.float64] | None = None,
        dx: float | npt.NDArray[np.float64] | None = None,
        legacy: bool = False,
        levels: int = 1,
        dtype: str = "float32",
        outlines: bool = True,
        merge_split: float | None = None,
        periodic: str = "",
        field_thresh: float | None = None,
        iso_thresh: float | None = None,
        iso_smooth: float | None = None,
        min_size: float | None = None,
        search_margin: float | None = None,
        flow_margin: float | None = None,
        max_disparity: float | None = None,
        max_flow_mag: float | None = None,
        max_shift_disp: float | None = None,
        gs_alt: float | None = None,
    ) -> None: ...
    @property
    def params(self) -> dict[str, float]: ...
    @property
    def legacy(self) -> bool: ...
    @property
    def correction_tally(self) -> list[int]: ...
    @property
    def timings(self) -> dict[str, float]: ...
    @property
    def cells_tracked(self) -> int: ...
    def push(self, data: Frame, time: float) -> None: ...
    def finish(self) -> None: ...
    def take_table(self) -> RegularTable: ...

class HealpixTracker:
    def __init__(
        self,
        depth: int,
        *,
        cells: npt.NDArray[np.uint64] | None = None,
        levels: int = 1,
        dtype: str = "float32",
        keep_cells: bool = False,
        merge_split: float | None = None,
        field_thresh: float | None = None,
        iso_thresh: float | None = None,
        iso_smooth: float | None = None,
        min_size: float | None = None,
        search_margin: float | None = None,
        flow_margin: float | None = None,
        max_disparity: float | None = None,
        max_flow_mag: float | None = None,
    ) -> None: ...
    @property
    def params(self) -> dict[str, float]: ...
    @property
    def timings(self) -> dict[str, float]: ...
    @property
    def cells_tracked(self) -> int: ...
    def push(self, data: Frame, time: float) -> None: ...
    def finish(self) -> None: ...
    def take_table(self) -> HealpixTable: ...
