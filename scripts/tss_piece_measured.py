#!/usr/bin/env python3
"""tss_piece_measured.py -- measured FANTOM5 CAGE of every TSS piece of a cache, over exactly the genomic spans of the
cache's readout bins (rule: tss_piece_lib.py), for the measured anchors. No model; CPU.

    python3 scripts/tss_piece_measured.py --cache-dir cache --ctss-dir fantom5_ctss --out measured.tsv.gz

--cache-dir holds tss_piece_cache.py shards; --spans-only ones suffice, since only the spans are read (from the rows of
replicate 1: spans do not depend on the replicate). --ctss-dir holds the ten FANTOM5 hg38 CTSS files, each saved as
<library>.hg38.ctss.bed.gz (URLs in tss_piece_lib.py). Writes one row per piece and cell type: each library's tags per
million over the span, summed over the strand(s) the cache row names, averaged within each library group, then over the
cell type's two groups (tss_piece_lib.POOL).
"""
import argparse
import csv
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import builder_lib as B  # noqa: E402  the table write
import tss_piece_lib as P  # noqa: E402

CELLCOL = {"k562": ("k562_span", "k562_strands"), "astrocytes": ("astro_span", "astro_strands")}


def pooled(libs, cell, chrom, ivs, strands):
    """The cell type's pooled CPM over the spans ivs on the given strand(s) ('both', '+' or '-')."""
    sel = ("+", "-") if strands == "both" else (strands,)
    per = {}
    for grp in P.POOL[cell]:
        for lib in P.GROUPS[grp]:
            per[lib] = sum(sum(libs[lib].tags(chrom, lo, hi, st) for lo, hi in ivs) for st in sel)
    return P.pool_libs(per, cell)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", required=True, help="the cache shards (tss_piece_cache.py)")
    ap.add_argument("--ctss-dir", required=True, help="folder of the FANTOM5 CTSS files, <library>.hg38.ctss.bed.gz")
    ap.add_argument("--out", required=True, help="the measured table to write (.tsv.gz)")
    a = ap.parse_args(argv)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rows = []
    for path in sorted(glob.glob(os.path.join(a.cache_dir, "*.tsv"))):
        with open(path) as fh:
            rows += [r for r in csv.DictReader(fh, delimiter="\t") if r["replicate"] == "1"]
    models = sorted({r["model"] for r in rows})
    if len(models) != 1:
        raise SystemExit(f"{a.cache_dir}: expected the shards of one model, found {models or 'no rows'}")
    libs = P.load_libs(a.ctss_dir)
    seen = set()
    lines = ["model\tgene_id\tmane\tpiece\tcell\tstrands\tspan\tvalue\n"]
    for r in rows:
        key = (r["gene_id"], int(r["mane"]), int(r["piece"]))
        if key in seen:
            raise SystemExit(f"{key} twice in the cache (overlapping shards?)")
        seen.add(key)
        for cell in P.CELLS:
            span, strands = (r[c] for c in CELLCOL[cell])
            value = pooled(libs, cell, r["chrom"], P.ivs_parse(span), strands)
            lines.append(f"{r['model']}\t{r['gene_id']}\t{int(r['mane'])}\t{r['piece']}\t{cell}\t{strands}\t{span}\t"
                         f"{value!r}\n")
    # no file name or time in the gzip header: the anchors' sidecars record this file's sha256
    return B.check_or_write("".join(lines).encode(), a.out, False, None,
                            f"measured {len(seen)} pieces of {models[0]}, libraries {sorted(libs)}")


if __name__ == "__main__":
    raise SystemExit(main())
