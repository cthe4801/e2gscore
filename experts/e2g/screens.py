"""The CRISPRi screens the expert models are refit on, and the hold-one-chromosome-out folds.

A screen is the repository's own pair table in inputs/ (one row per tested pair; columns in docs/extending.md), read in
its row order, which the feature tables, predictions and score tables all follow. load_screen adds the key they are
joined on, pair_id = "<gene_id>|<enhancer_id>".
"""
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]                     # experts/

#: stem -> the screen's table. The stem names the screen's feature table and score tables, as the shipped tables do:
#: k562 is the screen `gschwind` as released, all 10,356 pairs (inputs/gschwind.hg38.tsv.gz drops 3 whose genes
#: GENCODE v50 lacks, which these models do not need); nha is the astrocyte screen, `green`.
SCREENS = {"k562": "gschwind.full10356.hg38.tsv.gz", "nha": "green.hg38.tsv.gz"}


def read_table(path):
    """Read a TSV exactly: pandas' default float parser can be off by one bit in the last digit."""
    return pd.read_csv(path, sep="\t", float_precision="round_trip")


def load_screen(stem):
    pairs = read_table(ROOT.parent / "inputs" / SCREENS[stem])
    pairs["pair_id"] = pairs["gene_id"] + "|" + pairs["enhancer_id"]
    assert pairs["pair_id"].is_unique, f"{stem}: a pair is listed twice"
    return pairs


def hold_one_chromosome_out(chrom):
    """Test masks, one per chromosome: every pair is predicted once, by a model that never saw its chromosome."""
    chrom = np.asarray(chrom)
    for c in sorted(set(chrom)):
        yield chrom == c


def tsv(table):
    return table.to_csv(sep="\t", index=False, lineterminator="\n")


def write_gz(path, text):
    """Gzip with no file name or time in the header, so the bytes depend only on the text (and the zlib build)."""
    with open(path, "wb") as fh, gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0) as gz:
        gz.write(text.encode())


def read_gz(path):
    with gzip.open(path) as fh:
        return fh.read().decode()
