"""The code of the example pages runs and prints what the pages show."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "run_examples", ROOT / "docs" / "run_examples.py"
)
assert spec is not None and spec.loader is not None
run_examples = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_examples)


@pytest.mark.parametrize("page", run_examples.PAGES, ids=lambda p: p.stem)
def test_example_page(page: Path) -> None:
    # raises if a block fails or prints something else than the page shows
    run_examples.run_page(page)


def test_mismatch_is_reported(tmp_path: Path) -> None:
    page = tmp_path / "page.md"
    page.write_text("```python\nprint(1 + 1)\n```\n\n```text\n3\n```\n")
    with pytest.raises(run_examples.Mismatch, match="output differs"):
        run_examples.run_page(page)
    run_examples.run_page(page, update=True)
    assert "```text\n2\n```" in page.read_text()
    assert run_examples.run_page(page) == 1
