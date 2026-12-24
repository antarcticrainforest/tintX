"""Run the code of the example pages and check (or update) their output.

Every ```python block of a page runs in one namespace, in order, from the
root of the repository. A ```text block right after a code block is the
printed output of that block: it is compared with what the code prints
(``--update`` writes the new output into the page instead). A line
``<!-- figure: name.png -->`` after a block saves the current matplotlib
figure as ``docs/src/assets/examples/name.png`` (with ``--figures``).

Usage::

    python docs/run_examples.py                    # check all pages
    python docs/run_examples.py --update --figures # refresh outputs and figures
    python docs/run_examples.py docs/src/examples/radar.md
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import re
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES = [
    *sorted((ROOT / "docs" / "src" / "examples").glob("*.md")),
    ROOT / "docs" / "src" / "tuning.md",
    ROOT / "docs" / "src" / "index.md",
]
FIGURES = ROOT / "docs" / "src" / "assets" / "examples"

FENCE = re.compile(r"^```(\w+)[^\n]*\n(.*?)^```\s*$", re.S | re.M)
FIGURE = re.compile(r"\A\s*<!-- figure: ([\w.-]+) -->")


class Mismatch(AssertionError):
    """The printed output differs from the page."""


def _normalise(text: str) -> str:
    """Drop blank lines at both ends and trailing spaces (keep indentation)."""
    return "\n".join(line.rstrip() for line in text.splitlines()).strip("\n")


def run_page(page: Path, update: bool = False, figures: bool = False) -> int:
    """Run the blocks of one page; return the number of code blocks."""
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    text = page.read_text()
    blocks = list(FENCE.finditer(text))
    namespace: dict[str, object] = {"__name__": f"example_{page.stem}"}
    replacements: list[tuple[int, int, str]] = []
    count = 0
    cwd = Path.cwd()
    os.chdir(ROOT)
    try:
        for i, block in enumerate(blocks):
            if block.group(1) != "python":
                continue
            count += 1
            out = io.StringIO()
            with warnings.catch_warnings(), contextlib.redirect_stdout(out):
                warnings.simplefilter("ignore")
                code = compile(block.group(2), f"{page.name}:block{count}", "exec")
                exec(code, namespace)
            printed = out.getvalue()
            nxt = blocks[i + 1] if i + 1 < len(blocks) else None
            has_output = (
                nxt is not None
                and nxt.group(1) == "text"
                and not text[block.end() : nxt.start()].strip()
            )
            tail = nxt.end() if has_output and nxt is not None else block.end()
            after = text[tail : tail + 200]
            if has_output and nxt is not None:
                if update:
                    replacements.append(
                        (nxt.start(2), nxt.end(2), _normalise(printed) + "\n")
                    )
                elif _normalise(printed) != _normalise(nxt.group(2)):
                    raise Mismatch(
                        f"{page.name} block {count}: output differs\n"
                        f"--- page\n{nxt.group(2)}\n--- printed\n{printed}"
                    )
            match = FIGURE.match(after)
            if match and figures:
                FIGURES.mkdir(parents=True, exist_ok=True)
                fig = plt.gcf()
                fig.savefig(FIGURES / match.group(1), dpi=110, bbox_inches="tight")
            if match:
                plt.close("all")
    finally:
        os.chdir(cwd)
        plt.close("all")
    if update and replacements:
        for start, end, new in reversed(replacements):
            text = text[:start] + new + text[end:]
        page.write_text(text)
    return count


def main() -> None:
    """Command line entry."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pages", nargs="*", type=Path, default=PAGES)
    parser.add_argument("--update", action="store_true", help="write the outputs")
    parser.add_argument("--figures", action="store_true", help="save the figures")
    args = parser.parse_args()
    failed = 0
    for page in args.pages:
        try:
            n = run_page(page.resolve(), args.update, args.figures)
            print(f"ok   {page.name}: {n} blocks")
        except Exception as error:
            failed += 1
            print(f"FAIL {page.name}: {error}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
