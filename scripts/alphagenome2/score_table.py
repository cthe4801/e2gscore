#!/usr/bin/env python3
"""Per-pair AlphaGenome 2 scores from the gradients fetch.py wrote: one row per tested pair of the screen's cohort.

    python3 scripts/alphagenome2/score_table.py --fetched ag2 --screen gschwind     # ag2_scores_k562.scores.tsv.gz
    python3 scripts/alphagenome2/score_table.py --fetched ag2 --screen green --window-normalised    # ..._nha...
    python3 scripts/alphagenome2/score_table.py --fetched ag2 --screen gschwind --split
    python3 scripts/evaluate.py ag2_scores_k562.ag2-rna.scores.tsv.gz \\
        scores/preprint/k562/gschwind-t1-ag-cage-mane.scores.tsv.gz

No key and no API call: this reads what fetch.py wrote. --screen is gschwind (K562) or green (astrocytes); k562 and
nha, the names of the fetched folders and of the shipped tables, are accepted too. The table has a column per readout
(`ag2-rna` RNA-seq, `ag2-sc` single-cell gene expression) and an `in_window_<column>` per readout. A pair's score is
DeepMind's `enhancer_scoring.score_enhancers` gradient score of its element (sigma 300, 2,400 bp), computed during the
fetch; it is 0, with in_window False, when the element's midpoint lies outside the gene's 1 Mb window or the gene was
not fetched. With --window-normalised, `<column>-norm` also divides each score by the mean per-base score over the
gene's 1 Mb window. The tables in scores/preprint/alphagenome2/ were written this way (the astrocyte one with
--window-normalised). --split also writes each column as a score table of its own (screen, gene, enhancer,
in_window, score), which scripts/evaluate.py reads like any other table, reach included.
"""
import argparse
import csv
import glob
import gzip
import os
import re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
#: screen -> (the table fetch.py indexed, the pairs written, [(column, fetched arm folder)], the shipped tables' name)
SCREENS = {"gschwind": ("gschwind.hg38.tsv.gz", "gschwind.full10356.hg38.tsv.gz",
                        [("ag2-rna", "k562-ref-rnaseq"), ("ag2-sc", "k562-ref-scexpr")], "k562"),
           "green": ("green.hg38.tsv.gz", "green.hg38.tsv.gz",
                     [("ag2-sc", "nha-ref-scexpr"), ("ag2-rna", "nha-ref-rnaseq")], "nha")}
ALIASES = {"k562": "gschwind", "nha": "green"}


def _op(p, mode="rt"):
    return gzip.open(p, mode) if p.endswith(".gz") else open(p, mode[0])


def arm_scores(rows: list, folder: str, keys: list, normalise: bool):
    """One arm's (score, window-normalised score or None, in_window) per key, its fetched genes and unfetched pairs."""
    files = sorted(glob.glob(os.path.join(folder, "*.npz")))
    raw, norm, inwin = {}, {}, {}
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            pair_rows, dm = z["pair_rows"], z["dm_score"]
            m = float(np.mean(z["absgrad"], dtype=np.float64)) if normalise else 0.0   # the window's mean
        for i, s in zip(pair_rows, dm):
            r = rows[int(i)]
            k = (r["gene_id"], r["enhancer_id"])
            ok = bool(np.isfinite(s))
            raw[k] = float(s) if ok else 0.0
            norm[k] = float(s) / m if ok and m > 0 else 0.0
            inwin[k] = ok
    return (np.array([raw.get(k, 0.0) for k in keys]),
            np.array([norm.get(k, 0.0) for k in keys]) if normalise else None,
            np.array([inwin.get(k, False) for k in keys]), len(files), sum(k not in raw for k in keys))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetched", required=True, help="the --out folder of fetch.py")
    ap.add_argument("--screen", required=True, choices=sorted(SCREENS) + sorted(ALIASES))
    ap.add_argument("--window-normalised", action="store_true", help="also write <column>-norm")
    ap.add_argument("--split", action="store_true", help="also write one score table per column")
    ap.add_argument("--out", help="output table, .tsv or .tsv.gz (default ag2_scores_<k562|nha>.scores.tsv.gz)")
    a = ap.parse_args()
    screen = ALIASES.get(a.screen, a.screen)
    fetch_table, cohort, arms, name = SCREENS[screen]
    out = a.out or f"ag2_scores_{name}.scores.tsv.gz"
    with _op(os.path.join(ROOT, "inputs", cohort)) as fh:
        keys = [(r["gene_id"], r["enhancer_id"]) for r in csv.DictReader(fh, delimiter="\t")]
    with _op(os.path.join(ROOT, "inputs", fetch_table)) as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    S, Wd = {}, {}
    for col, folder in arms:
        raw, norm, w, n_files, unfetched = arm_scores(rows, os.path.join(a.fetched, folder), keys, a.window_normalised)
        if n_files == 0:
            print(f"{col}: no fetched genes, skipped")
            continue
        print(f"{col}: {n_files} genes; {int(w.sum())} pairs in a window; {unfetched} pairs unfetched")
        S[col], Wd[col] = raw, w
        if norm is not None:
            S[col + "-norm"], Wd[col + "-norm"] = norm, w
    cols = list(S)
    reach = [c for c in cols if not c.endswith("-norm")]         # a -norm column shares its readout's reach
    with _op(out, "wt") as fh:
        fh.write("gene\tenhancer\t" + "\t".join(cols) + "\t" + "\t".join(f"in_window_{c}" for c in reach) + "\n")
        for i, k in enumerate(keys):
            fh.write(f"{k[0]}\t{k[1]}\t" + "\t".join(f"{S[c][i]:.6g}" for c in cols) + "\t" +
                     "\t".join(str(bool(Wd[c][i])) for c in reach) + "\n")
    print("wrote", out)
    if a.split:
        stem, gz = re.sub(r"(\.scores)?\.tsv(\.gz)?$", "", out), (".gz" if out.endswith(".gz") else "")
        for c in cols:
            path = f"{stem}.{c}.scores.tsv{gz}"
            with _op(path, "wt") as fh:
                fh.write("screen\tgene\tenhancer\tin_window\tscore\n")
                for i, k in enumerate(keys):
                    fh.write(f"{screen}\t{k[0]}\t{k[1]}\t{bool(Wd[c][i])}\t{S[c][i]:.6g}\n")
            print("wrote", path)


if __name__ == "__main__":
    main()
