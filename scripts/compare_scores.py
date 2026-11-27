#!/usr/bin/env python3
"""compare_scores.py -- a re-run against its shipped score table, pair by pair. No model; numpy only.

    python3 scripts/compare_scores.py one_gene.tsv scores/preprint/astrocytes/green-t1-enf-cage-mane.scores.tsv.gz
    python3 scripts/compare_scores.py NEW SHIPPED [--rtol 1e-3] [--atol 1e-5]

The oracle of a re-run, a second implementation or a new device. Rows are matched on (gene, enhancer), and NEW may
hold a subset of SHIPPED's pairs (a --only-genes or --shard run). The identity columns both tables carry (screen,
chrom, start, end, distance_to_tss, in_window) must agree exactly. For each score column both carry (score,
score__*, nu_*) it prints the largest relative difference and its pair, and for `score` the Spearman rank
correlation. Score columns SHIPPED has and NEW lacks are listed: the shipped run had --free-grid or
--free-mean-subtract, or kept each replicate's score (score__rep*, which score.py does not write).

PASS when every pair's `score` is within rtol of the shipped value, or within atol of its gene's largest finite
shipped |score|: a score far below its gene's scale is mostly round-off. A CPU re-run of a table computed on GPUs
differs by up to about 2e-3 relative: pass --rtol 2e-3 (docs/scoring.md, Determinism). A cell that is not a number
(empty, NA, NaN) reads as NaN and matches only NaN; an infinity matches only itself. Exit 1 on FAIL, on a mismatched
identity column, on a NEW pair that SHIPPED lacks, or on a pair listed twice with different values.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import sys

import numpy as np

ID = ("screen", "chrom", "start", "end", "distance_to_tss", "in_window")


def _open(path):
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path)


def read(path):
    """(columns, {(gene, enhancer): row}); a pair may repeat only with the same row, as the engine writes it."""
    rows = {}
    with _open(path) as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        for r in rd:
            k = (r["gene"], r["enhancer"])
            if rows.setdefault(k, r) != r:      # else only its last copy would be compared
                raise SystemExit(f"FAIL: {path} lists {k} twice with different values")
        return rd.fieldnames or [], rows


def num(cell: str) -> float:
    """A score cell; one that is not a number (empty, NA, missing from a short row) reads as NaN, which matches
    only NaN."""
    try:
        return float(cell)
    except (TypeError, ValueError):
        return float("nan")


def agree(x, y):
    """Equal values, NaN matching NaN."""
    return (x == y) | (np.isnan(x) & np.isnan(y))


def is_score(column: str) -> bool:
    return column == "score" or column.startswith(("score__", "nu_"))


def ranks(x):
    """Average ranks, ties sharing the mean of their positions."""
    order = np.argsort(x, kind="mergesort")
    _, first, count = np.unique(x[order], return_index=True, return_counts=True)
    r = np.empty(len(x))
    r[order] = np.repeat(first + (count - 1) / 2.0, count)
    return r


def spearman(a, b) -> float:
    ra, rb = ranks(a), ranks(b)
    if len(a) < 2 or ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("new", help="the re-run's score table")
    ap.add_argument("shipped", help="the shipped table it should reproduce")
    ap.add_argument("--rtol", type=float, default=1e-3,
                    help="relative tolerance of `score` (default 1e-3; a CPU re-run of a GPU table may need 2e-3)")
    ap.add_argument("--atol", type=float, default=1e-5,
                    help="tolerance as a fraction of the gene's largest finite shipped |score| (default 1e-5)")
    a = ap.parse_args(argv)

    new_cols, new = read(a.new)
    old_cols, old = read(a.shipped)
    keys = [k for k in old if k in new]                  # the shipped order
    extra = [k for k in new if k not in old]
    print(f"{a.new}: {len(new):,} pairs, {len(keys):,} of the {len(old):,} in {a.shipped}")
    if extra:
        print(f"FAIL: {len(extra):,} pairs are not in the shipped table (e.g. {extra[:3]}): another screen or config?")
        return 1
    if not keys:
        print("FAIL: no pair to compare")
        return 1
    if [k for k in new if k in old] != keys:
        print("note: the rows are in another order than the shipped table's")

    bad = []
    for c in ID:
        if c in new_cols and c in old_cols:
            diff = [k for k in keys if new[k][c] != old[k][c]]
            if diff:
                bad.append(c)
                k = diff[0]
                print(f"FAIL: {c} differs on {len(diff):,} pairs (e.g. {k}: {new[k][c]} vs {old[k][c]})")
    cols = [c for c in old_cols if is_score(c) and c in new_cols]
    missing = [c for c in old_cols if is_score(c) and c not in new_cols]
    if "score" not in cols:
        print("FAIL: a table has no `score` column")
        return 1

    print(f"\n{'column':<34} {'max rel diff':>12}  pair")
    for c in cols:
        x = np.array([num(new[k][c]) for k in keys])
        y = np.array([num(old[k][c]) for k in keys])
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(agree(x, y), 0.0, np.abs(x - y) / np.abs(y))
        i = int(np.argmax(rel))
        print(f"{c:<34} {rel[i]:>12.3e}  {keys[i][0]} {keys[i][1]}")
        if c == "score":
            score_new, score_old = x, y
    print(f"\nSpearman rank correlation of score: {spearman(score_new, score_old):.6f} over {len(keys):,} pairs")
    added = [c for c in new_cols if is_score(c) and c not in old_cols]
    for what, names in (("the shipped table has", missing), ("NEW has", added)):
        if names:
            print(f"{what} {len(names)} score columns the other lacks ({', '.join(names[:3])}"
                  f"{', ...' if len(names) > 3 else ''})")
    if any(not c.startswith("score__rep") for c in missing):
        print("  (a shipped run's extra columns come from its --free-grid and --free-mean-subtract)")
    if any(c.startswith("score__rep") for c in missing):
        print("  (score__rep* hold each model replicate's score, which score.py does not write)")

    finite = np.isfinite(score_old)
    mag = np.where(finite, np.abs(score_old), 0.0)       # an infinity would make every tolerance of its gene infinite
    scale = {}
    for k, v in zip(keys, mag):
        scale[k[0]] = max(scale.get(k[0], 0.0), v)
    tol = np.maximum(a.rtol * mag, a.atol * np.array([scale[k[0]] for k in keys]))
    with np.errstate(invalid="ignore"):
        # NaN compares False, so asking "within tolerance?" fails a NaN on one side; agree() matches NaN to NaN
        ok = agree(score_new, score_old) | (finite & (np.abs(score_new - score_old) <= tol))
    over = np.flatnonzero(~ok)
    if len(over) or bad:
        if len(over):
            k = keys[over[0]]
            print(f"FAIL: score differs beyond tolerance on {len(over):,} pairs (e.g. {k}: "
                  f"{score_new[over[0]]!r} vs {score_old[over[0]]!r})")
        return 1
    print(f"PASS: score agrees on all {len(keys):,} pairs (rtol {a.rtol:g}, atol {a.atol:g} of the gene's largest)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
