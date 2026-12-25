"""Names for the doctests: ``data_dir`` (sample data) and ``tmp_path``."""

from pathlib import Path
from typing import Any

import pytest


@pytest.fixture(autouse=True)
def _doctest_names(doctest_namespace: dict[str, Any], tmp_path: Path) -> None:
    doctest_namespace["data_dir"] = (
        Path(__file__).parent / "docs" / "source" / "_static" / "data"
    )
    doctest_namespace["tmp_path"] = tmp_path
