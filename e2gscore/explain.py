"""help(): the settings of the engine, what each one does, the values it takes, and the one that is used unless you change it."""
from __future__ import annotations

import os
from functools import lru_cache
from typing import List, Tuple

from .genes import DATA


@lru_cache(maxsize=None)
def settings() -> List[Tuple[str, str, str, str]]:
    """(name, group, values, meaning) for every setting, as docs/parameters.md has them. scripts/make_settings_table.py makes the table."""
    with open(os.path.join(DATA, "settings.tsv"), encoding="utf-8") as fh:
        next(fh)
        return [tuple(line.rstrip("\n").split("\t")) for line in fh]


def help(search=None, model="flashzoi", readout=None):
    """Show every setting that score(), predict_links() and profile() take besides their own arguments: what it does, the values it can have, and the one
    that is used unless you change it.

        e2g.help()                  # all of them
        e2g.help("gaussian")        # those that match a word
        e2g.score("MYC", "K562", "peaks.bed", gaussian_sigma=200)           # change one

    model, readout      the model and the kind of data, whose matched protocol the values are: the same for every model, apart from its own needs"""
    import yaml

    from . import catalog, engine
    from .scoring import INSTEAD
    m = catalog.find(model)
    readout = readout and catalog.celltypes.readout_name(readout) or next(iter(m.readouts))
    S, _ = engine.load()
    with open(os.path.join(engine.folder(), catalog.config(m.code, readout)["config"]), encoding="utf-8") as fh:
        used = S.fill_defaults(yaml.safe_load(fh))
    print(f"Settings of the matched protocol, for {m.title} and {catalog.celltypes.READOUT_NAMES[readout]}. Change one by adding it to a call, such as gaussian_sigma=200.")
    group = None
    for name, section, values, meaning in settings():
        if name in INSTEAD or search and search.lower() not in f"{name} {meaning} {section}".lower():
            continue
        if section != group:
            print(f"\n{section}")
        group, now = section, {True: "true", False: "false", None: "unset"}.get(used[name], used[name])
        others = [v for v in values.split(" · ") if v not in (str(now), "")]
        free = isinstance(used[name], (int, float)) and not isinstance(used[name], bool)
        print(f"  {name} = {now}\n      {meaning}" + (". Any number works" if free else f". Other values: {', '.join(others)}" if others else ""))
