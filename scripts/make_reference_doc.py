#!/usr/bin/env python3
"""Write docs/reference.md from the Python package's docstrings; --check only says whether it is up to date."""
import inspect
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
PATH = os.path.join(ROOT, "docs", "reference.md")


def text() -> str:
    import e2gscore
    out = ["# Reference", "", "Every function of the Python package. The [guide](quickstart.md) shows how they are used. In Python, `help(e2gscore.score)` prints the same.", ""]
    for name in sorted({*e2gscore.__all__, "help"}, key=lambda n: (n != "score", n)):
        takes = inspect.signature(getattr(e2gscore, name))
        takes = takes.replace(parameters=[p.replace(annotation=p.empty) for p in takes.parameters.values()], return_annotation=takes.empty)
        out += [f"## {name}", "", "```python", f"e2gscore.{name}{takes}", "```", "", "```text", inspect.getdoc(getattr(e2gscore, name)), "```", ""]
    return "\n".join(out)


if __name__ == "__main__":
    if "--check" in sys.argv:
        with open(PATH, encoding="utf-8") as fh:
            sys.exit("docs/reference.md is out of date: run scripts/make_reference_doc.py" if fh.read() != text() else 0)
    with open(PATH, "w", encoding="utf-8") as fh:
        fh.write(text())
