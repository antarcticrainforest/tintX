"""Tuning parameters of the tracking.

The parameters can be given to :meth:`tintx.RunDirectory.get_tracks`,
``ds.tint.track`` and the trackers of :mod:`tintx.core` directly, or set for
a block of code with :class:`set`.

| parameter | units | default | legacy | meaning |
|---|---|---|---|---|
| `field_thresh` | field | 32 | 32 | objects are connected cells above this |
| `iso_thresh` | field | 8 | 4 | isolated objects are not connected to another object by cells above this |
| `iso_smooth` | cells | 3 | 4 | Gaussian smoothing before counting the maxima of an object |
| `min_size` | km² (cells in legacy) | 8 | 8 | smaller objects are dropped |
| `search_margin` | m | 4 cells, at least 4000 | 250 | radius of the search box around the predicted centre |
| `flow_margin` | m | 10 cells, at least 10000 | 750 | margin around an object for the local phase correlation |
| `max_disparity` | | 999 | 999 | matches with a larger cost are excluded |
| `max_flow_mag` | m/s | 50 | 50 | the global shift is clipped to this speed |
| `max_shift_disp` | m/s | 15 | 15 | two shifts that differ by less agree |
| `gs_alt` | m | 1500 | 1500 | altitude of the global shift (3D data) |

Lengths, areas and speeds can also be given with a unit, as a string:
``search_margin="50 km"``, ``min_size="20 cells"``, ``max_flow_mag="54 km/h"``,
``flow_margin="0.5 deg"`` (see :mod:`tintx.units` and
[Choosing the parameters](../tuning.md)). Plain numbers are in the units of the
table.

The values stored here are those of the legacy mode. In the default mode
``iso_thresh``, ``iso_smooth``, ``search_margin`` and ``flow_margin`` take
the defaults of the table unless they are set explicitly. See
[The algorithm](../algorithm.md) for the units in legacy mode.

Examples
--------
>>> from tintx import config
>>> config.get("field_thresh")
32.0
>>> with config.set(field_thresh=5, min_size=20):
...     config.get("field_thresh"), config.get("min_size")
(5.0, 20.0)
>>> config.get("field_thresh")
32.0
>>> with config.set(min_size="20 cells"):   # converted with the cell size
...     config.get("min_size")
'20 cells'

"""

from __future__ import annotations

from typing import Literal

from .units import has_unit

DEFAULTS: dict[str, float] = dict(
    ISO_THRESH=4.0,
    FIELD_THRESH=32.0,
    ISO_SMOOTH=4.0,
    MIN_SIZE=8.0,
    SEARCH_MARGIN=250.0,
    FLOW_MARGIN=750.0,
    MAX_DISPARITY=999.0,
    MAX_FLOW_MAG=50.0,
    MAX_SHIFT_DISP=15.0,
    GS_ALT=1500.0,
)
"""The default values (not changed by :class:`set`)."""
config: dict[str, float | str] = dict(DEFAULTS)
"""The current values (changed by :class:`set`)."""
global_config: dict[str, float | str] = config  # alias


def get(key: str, default: float | None = None) -> float | str | None:
    """Get a tuning parameter (case insensitive).

    Examples
    --------
    >>> from tintx import config
    >>> config.get("min_size")
    8.0
    >>> config.get("bar", default=123.0)
    123.0

    See Also
    --------
    tintx.config.set

    """
    return config.get(key.upper(), default)


class set:
    """Set tuning parameters, for a ``with`` block or for good.

    Parameters
    ----------
    **kwargs : float or str
        key-value pairs of the config values to set. Lengths, areas and
        speeds may carry a unit, e.g. ``search_margin="50 km"`` (see
        :mod:`tintx.units`).

    Examples
    --------
    In a ``with`` block the values are set back afterwards:

    >>> from tintx import config
    >>> with config.set(field_thresh=5):
    ...     config.get("field_thresh")
    5.0
    >>> config.get("field_thresh")
    32.0

    Without ``with`` the change stays:

    >>> _ = config.set(field_thresh=5)
    >>> config.get("field_thresh")
    5.0
    >>> _ = config.set(field_thresh=32)


    See Also
    --------
    tintx.config.get

    """

    config: dict[str, float | str]
    _record: list[tuple[Literal["insert", "replace"], str, float | str | None]]

    def __init__(
        self,
        **kwargs: float | str,
    ):
        self.config = config
        self._record = []

        for key, value in kwargs.items():
            # values with units (e.g. "50 km", see tintx.units) stay strings
            keep = isinstance(value, str) and has_unit(value)
            self._assign(key.upper(), value if keep else float(value), config)

    def __enter__(self) -> set:
        return self

    def __exit__(self, *args: object) -> None:
        for op, key, value in reversed(self._record):
            if op == "replace" and value is not None:
                self.config[key] = value
            else:  # insert
                self.config.pop(key, None)

    def get(self, key: str, default: float | None = None) -> float | str | None:
        """Get a tuning parameter, as :func:`tintx.config.get`.

        Examples
        --------
        >>> from tintx import config
        >>> with config.set(field_thresh=5) as cfg:
        ...     cfg.get("field_thresh")
        5.0

        """
        return get(key, default)

    def _assign(
        self,
        key: str,
        value: float | str,
        cfg: dict[str, float | str],
        record: bool = True,
    ) -> None:
        """Set ``cfg[key] = value``, recorded for the rollback of ``with``.

        Parameters
        ----------
        key : str
            Name of the parameter (upper case).
        value : float or str
            New value (a string has a unit, see :mod:`tintx.units`).
        cfg : dict
            The configuration to change.
        record : bool, optional
            Whether this operation needs to be recorded to allow for rollback.

        """
        if record:
            if key in cfg:
                self._record.append(("replace", key, cfg[key]))
            else:
                self._record.append(("insert", key, None))
        cfg[key] = value
