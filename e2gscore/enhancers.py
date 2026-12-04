"""Enhancers: reading people's lists of them, and finding them along a stretch of DNA."""
from __future__ import annotations

import csv
import gzip
import os
import re
from typing import List, NamedTuple, Tuple

import numpy as np

#: the places that the sliding search scores, in bp: a width, and the steps between them, which are those of a profile
TILE, STEP = 500, 128
PROMOTER = 192                          # bp either side of a transcript's start: the 384 bp that CAGE is read in
NEAR = 500                              # ... within which an element's score is mostly that of the gene's own promoter, which the kernel blurs over
#: names a column may have in a person's table, the most specific first
COLUMNS = {"chrom": ("enhancer_chr", "enhancer_chrom", "element_chr", "element_chrom", "chrom", "chr", "chromosome", "seqnames"),
           "start": ("enhancer_start", "element_start", "chromstart", "start"),
           "end": ("enhancer_end", "element_end", "chromend", "end", "stop"),
           "name": ("enhancer", "enhancer_id", "element", "element_id", "name", "peak", "peakid", "peak_id", "id")}
#: ... for the gene, every one that it has: an ID first, then names
GENE = ("gene_id", "ensembl_gene_id", "ensembl_id", "targetgeneensemblid", "gene", "gene_symbol", "gene_name", "symbol",
        "target_gene", "targetgene")
MISSING = {"", ".", "na", "nan", "none", "null", "n/a", "<na>"}
REGION = re.compile(r"^(chr\w+)[:\s]+([\d,]+)\s*[-\s]\s*([\d,]+)$", re.I)


class Element(NamedTuple):
    row: int                            # its place in the person's list
    chrom: str
    start: int
    end: int
    name: str
    genes: Tuple[str, ...]              # the names its table gives the gene it is paired with; none in a plain list
    kind: str = ""                      # what it is, for an element of ENCODE's registry


class Enhancers(NamedTuple):
    """A person's enhancers."""
    elements: List[Element]
    source: object                      # their own table (a DataFrame), or None
    paired: bool                        # whether it names a gene for each enhancer
    used: List[str]                     # the columns of the table that were read


def read(enhancers) -> Enhancers:
    """A BED file, a table (file or DataFrame) with chrom, start and end columns, "chr1:100-600", or a list of those."""
    import pandas as pd
    if isinstance(enhancers, pd.DataFrame):
        return _table(enhancers)
    if isinstance(enhancers, (str, os.PathLike)):
        if os.path.exists(enhancers):
            return _table(_typed(_file(os.fspath(enhancers))))
        if not REGION.match(str(enhancers).strip()):
            raise ValueError(f"enhancers={enhancers!r} is neither a file nor a region such as 'chr1:100-600'")
        enhancers = [enhancers]
    rows = []
    for e in enhancers:
        found = REGION.match(e.strip()) if isinstance(e, str) else None
        if isinstance(e, str) and not found:
            raise ValueError(f"{e!r} is not a region such as 'chr1:100-600'")
        rows.append(found.groups() if found else tuple(e))
    names = ["chrom", "start", "end", "name", "gene"]
    return _table(pd.DataFrame(rows, columns=names[:max(map(len, rows), default=3)]))


def _file(path):
    """A BED file (no header) or a table with one: tabs, commas, semicolons or spaces, quoted or not, gzipped or not; or Excel."""
    import pandas as pd
    with open(path, "rb") as fh:
        excel = fh.read(4) in (b"PK\x03\x04", b"\xd0\xcf\x11\xe0")           # not by its name: MACS2 calls a text file .xls
    if excel:
        try:
            return pd.read_excel(path)
        except ImportError:
            raise ValueError(f"{path}: save it as CSV, or run pip install openpyxl to read Excel files") from None
    with (gzip.open(path, "rt", encoding="utf-8-sig") if path.endswith(".gz") else open(path, encoding="utf-8-sig")) as fh:
        lines = [x for x in fh.read().splitlines() if x.strip() and not x.startswith(("track ", "browser ", "##"))]
    while lines and lines[0].startswith("#") and not _names_columns(lines[0]):                  # a comment, not a header
        lines.pop(0)
    if not lines:
        raise ValueError(f"{path} is empty")
    sep = next((s for s in "\t,;" if s in lines[0]), None)
    rows = [[x.strip() for x in next(csv.reader([line], delimiter=sep))] if sep else line.split() for line in lines]
    if len(rows[0]) > 2 and _numeric(rows[0][1]) and _numeric(rows[0][2]):                      # BED: no header
        return pd.DataFrame([(r + [""])[:4] for r in rows], columns=["chrom", "start", "end", "name"])
    head, rows = [x.lstrip("# ") for x in rows[0]], [r for r in rows[1:] if not r[0].startswith("#")]
    if rows and len(rows[0]) == len(head) + 1 and [r[0] for r in rows[:9]] == [str(i + 1) for i in range(len(rows[:9]))]:
        rows = [r[1:] for r in rows]                                                            # R's row names
    return pd.DataFrame([(r + [""] * len(head))[:len(head)] for r in rows], columns=head)


def _typed(d):
    """A file's numbers and TRUE/FALSE as such, not as text."""
    import io

    import pandas as pd
    return pd.read_csv(io.StringIO(d.to_csv(index=False)))


def _names_columns(line: str) -> bool:
    words = set(re.split(r"[\t,; ]+", line.lower().strip("# ")))
    return all(words & set(COLUMNS[k]) for k in ("chrom", "start"))


def _numeric(x: str) -> bool:
    try:
        return float(x.replace(",", "")) >= 0
    except ValueError:
        return False


def _number(x) -> int:
    """1000, "1,000", "5e+06", 1000.0"""
    return int(float(str(x).replace(",", "")))


def _chromosome(x) -> str:
    """chr11, however it was written: 11, "Chr11", 11.0"""
    name = re.sub(r"^chr|\.0$", "", str(x).strip(), flags=re.I)
    return "chr" + {"MT": "M"}.get(name.upper(), name.upper() if len(name) < 3 else name)


def _table(d) -> Enhancers:
    have = {str(c).lower().strip("# "): c for c in reversed(d.columns)}                             # of two like names, the first
    col = {k: next((have[n] for n in names if n in have), None) for k, names in COLUMNS.items()}
    missing = [k for k in ("chrom", "start", "end") if col[k] is None]
    if missing:
        raise ValueError(f"the enhancer table has no {' or '.join(missing)} column; it has {', '.join(map(str, d.columns))}")
    gene = [have[n] for n in GENE if n in have]
    out = []
    for row, cells in enumerate(zip(d[col["chrom"]], d[col["start"]], d[col["end"]],
                                    d[col["name"]] if col["name"] is not None else [None] * len(d), *(d[g] for g in gene))):
        try:
            chrom, start, end = _chromosome(cells[0]), _number(cells[1]), _number(cells[2])
        except ValueError:
            raise ValueError(f"row {row + 1} of the enhancers has no usable position: {cells[0]}, {cells[1]}, {cells[2]}") from None
        if end <= start:
            raise ValueError(f"row {row + 1} of the enhancers ends before it starts: {chrom}:{start}-{end}")
        name = f"{chrom}:{start}-{end}" if blank(cells[3]) else str(cells[3])
        out.append(Element(row, chrom, start, end, name, tuple(str(g) for g in cells[4:] if not blank(g))))
    return Enhancers(out, d, bool(gene), [c for c in (*col.values(), *gene) if c is not None])


def blank(x) -> bool:
    return str(x).strip().lower() in MISSING


def summits(scores, cutoff: float) -> List[int]:
    """Which tiles are enhancers: in each run of neighbouring tiles at or above the cutoff, every local maximum."""
    s = np.array([-np.inf if x is None else x for x in scores])
    high, left, right = s >= cutoff, np.r_[-np.inf, s[:-1]], np.r_[s[1:], -np.inf]
    left, right = np.where(left >= cutoff, left, -np.inf), np.where(right >= cutoff, right, -np.inf)
    return list(np.nonzero(high & (s > left) & (s >= right))[0])


def in_gene(gene, start: int, end: int, near: int = PROMOTER) -> str:
    """"promoter" or "exon" where start-end touches the gene's own, where a high score does not mean an enhancer; else "". `near`: how far around a
    transcript's start counts as its promoter."""
    if any(start < t + near and end > t - near for t in gene.starts):
        return "promoter"
    return "exon" if any(start < b and end > a for a, b in gene.exons) else ""
