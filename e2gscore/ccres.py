"""Where a gene's enhancers may be: ENCODE's registry of candidate cis-regulatory elements (cCREs), version 4. scripts/build_ccre_table.py makes the
table, and E2GMap scores the same elements."""
from __future__ import annotations

import os
from functools import lru_cache
from typing import List

import numpy as np

from .enhancers import Element
from .genes import DATA

#: ENCODE's classes, in the order the table numbers them, in a few words
CLASSES = {"PLS": "promoter", "pELS": "proximal enhancer", "dELS": "distal enhancer", "CA-H3K4me3": "H3K4me3 site", "CA-CTCF": "CTCF site",
           "CA-TF": "TF binding site", "CA": "open chromatin", "TF": "TF binding site"}


@lru_cache(maxsize=4)
def _chromosome(chrom):
    with np.load(os.path.join(DATA, "ccres.npz")) as table:
        if f"{chrom}/start" not in table:
            return None
        start = np.cumsum(table[f"{chrom}/start"], dtype=np.int64)
        return start, start + table[f"{chrom}/width"], table[f"{chrom}/id"], table[f"{chrom}/class"]


def around(chrom: str, middle: int, far: int) -> List[Element]:
    """The cCREs that begin within `far` bp of a place."""
    table, kinds = _chromosome(chrom), list(CLASSES.values())
    if table is None:
        return []
    start, end, number, kind = table
    here = range(*np.searchsorted(start, [middle - far, middle + far]))
    return [Element(-1, chrom, int(start[i]), int(end[i]), f"EH38E{number[i]:07d}", (), kinds[kind[i]]) for i in here]
