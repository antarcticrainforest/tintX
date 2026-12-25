"""Tuning parameters with units.

Lengths, areas and speeds of the tracking can be given with a unit, as a
string: ``"50 km"``, ``"4 cells"``, ``"0.5 deg"``, ``"100 km2"``,
``"54 km/h"``. A plain number keeps the native unit of the parameter.

| parameter | kind | native unit | other units |
|---|---|---|---|
| `min_size` | area | km² | `m2`, `km2`, `cells`, `deg2` |
| `search_margin` | length | m | `m`, `km`, `cells`, `deg` |
| `flow_margin` | length | m | `m`, `km`, `cells`, `deg` |
| `iso_smooth` | length | cells | `m`, `km`, `cells`, `deg` |
| `max_flow_mag` | speed | m/s | `m/s`, `km/h`, `kt`, `deg/h`, `cells/h` |
| `max_shift_disp` | speed | m/s | `m/s`, `km/h`, `kt`, `deg/h`, `cells/h` |

Conversions:

* ``cells`` uses the mean cell size of the grid: the square root of the mean
  cell area (``dy * dx`` of a regular grid, ``4 pi R² / npix`` on HEALPix).
  On a lat-lon grid cells shrink towards the poles, so ``"4 cells"`` is four
  *mean* cells, not four cells at every latitude.
* ``deg`` is a degree of a great circle: ``R pi / 180`` = 111.195 km with
  the mean earth radius ``R`` = 6371.0088 km. ``deg2`` is the square of it
  (12 364 km²), the area of a 1 x 1 degree box at the equator.
* ``cells/h`` and ``deg/h`` are per hour of real time, not per time step.

``field_thresh``, ``iso_thresh`` and ``max_disparity`` are in the units of
the field (or have none) and take plain numbers only.

Examples
--------
>>> to_native("search_margin", "50 km", cell=5000.0)
50000.0
>>> to_native("search_margin", "4 cells", cell=5000.0)
20000.0
>>> to_native("min_size", "20 cells", cell=5000.0)   # 20 cells of 25 km²
500.0
>>> round(to_native("flow_margin", "0.5 deg", cell=5000.0))
55598
>>> to_native("max_flow_mag", "54 km/h", cell=5000.0)
15.0
>>> to_native("iso_smooth", "15 km", cell=5000.0)    # 3 cells of 5 km
3.0
>>> to_native("min_size", 8, cell=5000.0)            # plain numbers: km²
8.0

"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping

__all__ = ["DEGREE", "KINDS", "NATIVE", "has_unit", "parse", "resolve", "to_native"]

#: Mean earth radius (m), as :data:`tintx.core.EARTH_RADIUS`.
EARTH_RADIUS = 6_371_008.8
#: Length of one degree of a great circle (m).
DEGREE = EARTH_RADIUS * math.pi / 180

#: Kind of each parameter that takes units.
KINDS: dict[str, str] = {
    "min_size": "area",
    "search_margin": "length",
    "flow_margin": "length",
    "iso_smooth": "length",
    "max_flow_mag": "speed",
    "max_shift_disp": "speed",
}
#: Native unit of each parameter (the unit of a plain number).
NATIVE: dict[str, str] = {
    "min_size": "km2",
    "search_margin": "m",
    "flow_margin": "m",
    "iso_smooth": "cells",
    "max_flow_mag": "m/s",
    "max_shift_disp": "m/s",
}

_ALIASES = {
    # lengths
    "m": "m",
    "metre": "m",
    "metres": "m",
    "meter": "m",
    "meters": "m",
    "km": "km",
    "cell": "cells",
    "cells": "cells",
    "gp": "cells",
    "gridpoint": "cells",
    "gridpoints": "cells",
    "grid point": "cells",
    "grid points": "cells",
    "pixel": "cells",
    "pixels": "cells",
    "px": "cells",
    "deg": "deg",
    "degree": "deg",
    "degrees": "deg",
    "°": "deg",
    # areas
    "m2": "m2",
    "km2": "km2",
    "deg2": "deg2",
    "cells2": "cells",
    # speeds
    "m/s": "m/s",
    "ms-1": "m/s",
    "km/h": "km/h",
    "kmh": "km/h",
    "kph": "km/h",
    "kt": "kt",
    "kts": "kt",
    "knot": "kt",
    "knots": "kt",
    "deg/h": "deg/h",
    "cells/h": "cells/h",
    "cell/h": "cells/h",
}
_NUMBER = re.compile(r"^\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(.*?)\s*$")


def _unit_name(text: str) -> str:
    """Normalise a unit: lower case, ``km²``/``km^2``/``sq km`` -> ``km2``."""
    u = text.lower().strip()
    u = u.replace("²", "2").replace("^2", "2").replace("**2", "2")
    u = re.sub(r"^sq\.?\s*", "", u + "2") if u.startswith("sq") else u
    u = re.sub(r"\s*(/|\bper\b)\s*", "/", u)
    u = re.sub(r"/(hour|hr)$", "/h", u)
    base, slash, rest = u.partition("/")
    if slash and rest == "h" and _ALIASES.get(base) in ("cells", "deg"):
        return f"{_ALIASES[base]}/h"
    if u not in _ALIASES:
        raise ValueError(f"unknown unit {text!r}")
    return _ALIASES[u]


def parse(value: float | str) -> tuple[float, str | None]:
    """Split a value into number and unit (``None`` for a plain number).

    Examples
    --------
    >>> parse("50 km")
    (50.0, 'km')
    >>> parse("1e3m")
    (1000.0, 'm')
    >>> parse("100 km²"), parse("2 grid points"), parse("20 km/h")
    ((100.0, 'km2'), (2.0, 'cells'), (20.0, 'km/h'))
    >>> parse("100 sq km"), parse("3 degrees per hour"), parse("1 cell/hr")
    ((100.0, 'km2'), (3.0, 'deg/h'), (1.0, 'cells/h'))
    >>> parse(4), parse("4")
    ((4.0, None), (4.0, None))
    >>> parse("fast")
    Traceback (most recent call last):
    ...
    ValueError: cannot read a number with a unit from 'fast'

    """
    if not isinstance(value, str):
        return float(value), None
    match = _NUMBER.match(value)
    if match is None:
        raise ValueError(f"cannot read a number with a unit from {value!r}")
    number, unit = match.groups()
    return float(number), (_unit_name(unit) if unit else None)


def has_unit(value: object) -> bool:
    """Return ``True`` if ``value`` is a string with a unit.

    >>> has_unit("4 cells"), has_unit("4"), has_unit(4.0)
    (True, False, False)

    """
    return isinstance(value, str) and parse(value)[1] is not None


_UNITS = {
    "length": ("m", "km", "cells", "deg"),
    "area": ("m2", "km2", "cells", "deg2"),
    "speed": ("m/s", "km/h", "kt", "deg/h", "cells/h"),
}


def to_native(name: str, value: float | str, cell: float) -> float:
    """Return ``value`` of parameter ``name`` in its native unit.

    Parameters
    ----------
    name:
        Parameter name (case insensitive), e.g. ``"search_margin"``.
    value:
        A number (native unit) or a string with a unit.
    cell:
        Mean cell size of the grid (m), used for ``cells``.

    Examples
    --------
    >>> to_native("SEARCH_MARGIN", "10 km", cell=1000.0)
    10000.0
    >>> to_native("max_shift_disp", "2 cells/h", cell=1800.0)
    1.0
    >>> to_native("min_size", "1 deg", cell=1000.0)
    Traceback (most recent call last):
    ...
    ValueError: min_size is an area: use one of m2, km2, cells, deg2, not 'deg'

    """
    key = name.lower()
    match = _NUMBER.match(value) if isinstance(value, str) else None
    if key not in KINDS and match and match.group(2):
        raise ValueError(f"{key} takes a plain number, not {value!r}")
    number, unit = parse(value)
    if unit is None:
        return number
    kind = KINDS[key]
    if unit not in _UNITS[kind]:
        raise ValueError(
            f"{key} is a{'n' if kind == 'area' else ''} {kind}: "
            f"use one of {', '.join(_UNITS[kind])}, not {unit!r}"
        )
    if kind == "area":
        m2 = {"m2": 1.0, "km2": 1e6, "cells": cell**2, "deg2": DEGREE**2}[unit]
        return number * m2 / 1e6
    if kind == "speed":
        per_s = {
            "m/s": 1.0,
            "km/h": 1000 / 3600,
            "kt": 1852 / 3600,
            "deg/h": DEGREE / 3600,
            "cells/h": cell / 3600,
        }[unit]
        return number * per_s
    metres = number * {"m": 1.0, "km": 1000.0, "cells": cell, "deg": DEGREE}[unit]
    return metres / cell if NATIVE[key] == "cells" else metres


def resolve(
    params: Mapping[str, float | str], cell: float | None, where: str = "legacy=True"
) -> dict[str, float]:
    """Convert all parameters with units to native units.

    ``cell`` is the mean cell size (m); ``None`` where lengths are not in
    metres (legacy mode): values with units are refused there, plain
    numbers (also as strings) are passed on.

    Examples
    --------
    >>> resolve({"min_size": "4 cells", "field_thresh": 1}, cell=2000.0)
    {'min_size': 16.0, 'field_thresh': 1.0}
    >>> resolve({"min_size": "4"}, cell=None)
    {'min_size': 4.0}
    >>> resolve({"min_size": "4 cells"}, cell=None)
    Traceback (most recent call last):
    ...
    ValueError: min_size='4 cells': units need the default mode, not legacy=True

    """
    out: dict[str, float] = {}
    for name, value in params.items():
        if cell is None:
            if has_unit(value):
                raise ValueError(
                    f"{name}={value!r}: units need the default mode, not {where}"
                )
            out[name] = parse(value)[0]
        else:
            out[name] = to_native(name, value, cell)
    return out
