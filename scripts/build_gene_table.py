#!/usr/bin/env python3
"""build_gene_table.py -- the gene tables of the Python package: e2gscore/data/genes.tsv.gz (every gene of GENCODE
release 50, one line each) and gene_aliases.tsv.gz (its former symbols, everyday names and full names).

    python3 scripts/build_gene_table.py                          # writes genes.tsv.gz
    python3 scripts/build_gene_table.py --check                  # compares it with the shipped one, writes nothing
    python3 scripts/build_gene_table.py --hgnc hgnc_complete_set.txt      # also writes gene_aliases.tsv.gz

genes.tsv.gz holds what the engine's own annotation files hold (data/gencode_v50_*), in one file that opens in a
fraction of a second. Columns: gene ID, symbol, chromosome, strand, TSS, gene type, every transcript's start, merged
exons. The TSS is the start of the gene's MANE Select transcript, or of its Ensembl canonical transcript where it has
none: the TSS of the CRISPRi tables inputs/*.maneTSS.hg38.tsv.gz. Transcript starts and the TSS are 1-based, as in
GENCODE; exons are 0-based and half-open.

gene_aliases.tsv.gz comes from HGNC's complete set (https://www.genenames.org/download): a former symbol of one gene is
that gene even where another gene uses it as an alias.
"""
import argparse
import csv
import gzip
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "e2gscore", "data")


def read(name):
    path = os.path.join(ROOT, "data", name)
    with (gzip.open(path, "rt") if name.endswith(".gz") else open(path)) as fh:
        return json.load(fh)


def gene_table():
    canonical, genes = read("gencode_v50_canonical_tss.json"), read("gencode_v50_tssdefs.json.gz")
    exons = read("gencode_v50_exon_spans.json.gz")
    lines = []
    for gene_id, g in genes.items():
        lines.append("\t".join([
            gene_id, g["name"], g["chrom"], g["strand"], str(canonical[gene_id]["tss"] + 1), g["type"],
            ",".join(map(str, g["all_tss"])), ",".join(f"{a}-{b}" for a, b in exons.get(gene_id, ()))]))
    return ("\n".join(lines) + "\n").encode()


def alias_table(genes, hgnc):
    ids = {}                                    # symbol -> gene IDs
    for line in genes.decode().splitlines():
        gene_id, name = line.split("\t", 2)[:2]
        ids.setdefault(name.upper(), set()).add(gene_id)
    known = set().union(*ids.values())
    former, alias = {}, {}
    with open(hgnc, newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            here = {r["ensembl_gene_id"]} & known or ids.get(r["symbol"].upper(), set())
            for table, names in ((former, [r["symbol"]] + r["prev_symbol"].split("|")),
                                 (alias, r["alias_symbol"].split("|") + [r["name"]])):
                for n in names:
                    if n and here and n.upper() not in ids:
                        table.setdefault(n.upper(), set()).update(here)
    return "".join(f"{n}\t{','.join(sorted(g))}\n" for n, g in sorted({**alias, **former}.items())).encode()


def write(name, data):
    with open(os.path.join(OUT, name), "wb") as fh:
        fh.write(gzip.compress(data, 9, mtime=0))
    print(f"{name}: {data.count(10):,} lines")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare genes.tsv.gz with data/gencode_v50_*; write nothing")
    ap.add_argument("--hgnc", help="hgnc_complete_set.txt: also write gene_aliases.tsv.gz")
    a = ap.parse_args()
    genes = gene_table()
    if a.check:
        with gzip.open(os.path.join(OUT, "genes.tsv.gz")) as fh:
            same = fh.read() == genes
        print(f"genes.tsv.gz {'matches' if same else 'DIFFERS from'} data/gencode_v50_*")
        return 0 if same else 1
    write("genes.tsv.gz", genes)
    if a.hgnc:
        write("gene_aliases.tsv.gz", alias_table(genes, a.hgnc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
