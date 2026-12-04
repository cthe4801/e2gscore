#!/usr/bin/env python3
"""make_settings_table.py -- e2gscore/data/settings.tsv, what e2g.help() says about each of the engine's settings: its group, the values it takes, and
what it does, as docs/parameters.md has them.

    python3 scripts/make_settings_table.py            # writes it
    python3 scripts/make_settings_table.py --check    # exit 1 if it is not what it would write
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC, OUT = os.path.join(ROOT, "docs", "parameters.md"), os.path.join(ROOT, "e2gscore", "data", "settings.tsv")


def table():
    group, rows = "", {}
    with open(DOC, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("## "):
                group = line[3:].strip()
            cells = [c.strip() for c in line.strip().strip("|").split(" | ")] if line.startswith("| `") else []
            name = next(iter(re.findall(r"^`(\w+)`", cells[0] if cells else "")), "")
            if len(cells) == 5 and name and name not in rows and not group.startswith(("Protocol", "The matched")):      # the sections of one table each
                rows[name] = [group, cells[1], cells[4]]
            elif cells and cells[0].endswith("(new)"):                                  # the one that score.py adds
                rows[name] = ["Gene readout", cells[1].partition(" (default")[0], cells[3]]
    return "name\tgroup\tvalues\tmeaning\n" + "".join("\t".join([k, *(re.sub("`", "", x) for x in v)]) + "\n" for k, v in rows.items())


if __name__ == "__main__":
    if "--check" in sys.argv:
        with open(OUT, encoding="utf-8") as fh:
            sys.exit("settings.tsv is out of date: run scripts/make_settings_table.py" if fh.read() != table() else 0)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(table())
    print(f"{table().count(chr(10)) - 1} settings")
