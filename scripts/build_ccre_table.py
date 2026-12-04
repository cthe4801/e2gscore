#!/usr/bin/env python3
"""build_ccre_table.py -- the package's cCREs: e2gscore/data/ccres.npz, ENCODE's registry of candidate cis-regulatory elements (SCREEN v4,
inputs/screen_ccres_v4.GRCh38.bed.gz) in a file that is a third of the size and opens one chromosome at a time.

    python3 scripts/build_ccre_table.py            # writes it
    python3 scripts/build_ccre_table.py --check    # compares it with the registry, writes nothing

For every chromosome: start (the gap to the one before), width, the number in the ID (EH38E...), and the class (its place in CLASSES).
"""
import argparse
import gzip
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE, OUT = os.path.join(ROOT, "inputs", "screen_ccres_v4.GRCh38.bed.gz"), os.path.join(ROOT, "e2gscore", "data", "ccres.npz")
CLASSES = ("PLS", "pELS", "dELS", "CA-H3K4me3", "CA-CTCF", "CA-TF", "CA", "TF")


def table():
    rows = {}
    with gzip.open(SOURCE, "rt") as fh:
        for line in fh:
            chrom, start, end, _, name, kind = line.rstrip("\n").split("\t")
            rows.setdefault(chrom, []).append((int(start), int(end), int(name[len("EH38E"):]), CLASSES.index(kind)))
    out = {}
    for chrom, r in rows.items():
        start, end, number, kind = np.array(sorted(r)).T
        out.update({f"{chrom}/start": np.diff(start, prepend=0).astype(np.uint32), f"{chrom}/width": (end - start).astype(np.uint16),
                    f"{chrom}/id": number.astype(np.uint32), f"{chrom}/class": kind.astype(np.uint8)})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare the shipped file with the registry; write nothing")
    new = table()
    if ap.parse_args().check:
        with np.load(OUT) as old:
            same = set(old) == set(new) and all((old[k] == v).all() for k, v in new.items())
        print(f"ccres.npz {'matches' if same else 'DIFFERS from'} the registry")
        return 0 if same else 1
    with open(OUT, "wb") as fh:
        np.savez_compressed(fh, **new)
    print(f"{sum(len(v) for k, v in new.items() if k.endswith('/id')):,} cCREs, {os.path.getsize(OUT) / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
