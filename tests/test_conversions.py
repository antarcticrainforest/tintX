"""Small conversion helpers: error paths and edge cases."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from tintx.accessor import _as_int, _coord
from tintx.core import _periodic, _seconds


def test_as_int_takes_numbers_and_strings():
    assert _as_int("12") == 12
    assert _as_int(np.int64(7)) == 7
    assert _as_int(3.9) == 3


def test_as_int_refuses_other_types():
    with pytest.raises(TypeError, match="not 'list'"):
        _as_int([1])


def test_seconds_of_none_is_nat():
    assert _seconds(None) == pd.Timestamp(None).value / 1e9


def test_seconds_refuses_other_types():
    with pytest.raises(TypeError, match="Cannot convert input"):
        _seconds(object())  # type: ignore[arg-type]


def test_periodic_true_means_x():
    assert _periodic(True) == "x"
    assert _periodic(None) == ""
    assert _periodic("XY") == "xy"


def test_coord_falls_back_to_the_dimension():
    da = xr.DataArray(np.zeros((2, 3)), dims=("y", "x"))
    ds = da.to_dataset(name="v")
    assert _coord(ds, ds["v"], ("lon", "longitude"), "x") == "x"
