#!/usr/bin/env python3
"""build_gschwind_full_table.py -- the K562 CRISPRi benchmark of Gschwind et al., all 10,356 pairs
(inputs/gschwind.full10356.hg38.tsv.gz).

    python3 scripts/build_gschwind_full_table.py --check            # rebuild; compare with the shipped table
    python3 scripts/build_gschwind_full_table.py --out FILE.tsv.gz  # write it

Base environment (standard library only). --check rebuilds the table in memory and compares it with the shipped one
(or with --out); it writes nothing and exits 1 on any difference.

SOURCE. EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz of EngreitzLab/CRISPR_comparison (10,356 rows, all
ValidConnection TRUE, 471 Regulated TRUE), shipped as inputs/epcrispr_benchmark_K562.tsv.gz, the default --src:
https://raw.githubusercontent.com/EngreitzLab/CRISPR_comparison/50587422e6b11259ead6fbc6f867681c788f39b7/resources/crispr_data/EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz
(SHA-256 9eddfe18f6797ba33db8ba7e75378cc6af6b79cbb83f62d470c6e0cefed79405)

One row per source row, in the source's order, in nine columns (fewer than the screen tables the engine reads):
  screen          "gschwind"
  chrom, enhancer_start, enhancer_end   chrom, chromStart, chromEnd
  enhancer_id     chrom:start-end
  gene_symbol     measuredGeneSymbol
  gene_id         measuredGeneEnsemblId without its version
  distance        |distanceToTSS|
  significant     1 if Regulated else 0
Rows end in CRLF (the csv module's default), as in the shipped table. inputs/gschwind.hg38.tsv.gz, the table the engine
reads, holds 10,353 of these pairs: it lacks the 3 whose gene id is absent from the GENCODE annotation (MTRNR2L8,
2 pairs; HOMEZ, 1 pair; none of them a positive).
"""
import argparse
import csv
import gzip
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import builder_lib as B  # noqa: E402  --check and --out

ROOT = os.path.dirname(HERE)
SHIPPED = os.path.join(ROOT, "inputs", "gschwind.full10356.hg38.tsv.gz")
COLS = ["screen", "chrom", "enhancer_start", "enhancer_end", "enhancer_id", "gene_symbol", "gene_id", "distance",
        "significant"]


def build(src):
    """(table text, rows, positives)."""
    buf = io.StringIO()
    w = csv.writer(buf, delimiter="\t")
    w.writerow(COLS)
    n = pos = 0
    with gzip.open(src, "rt", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            chrom, start, end = r["chrom"], int(r["chromStart"]), int(r["chromEnd"])
            sig = int(r["Regulated"] == "TRUE")
            w.writerow(["gschwind", chrom, start, end, f"{chrom}:{start}-{end}", r["measuredGeneSymbol"],
                        r["measuredGeneEnsemblId"].split(".")[0], abs(int(r["distanceToTSS"])), sig])
            n += 1
            pos += sig
    return buf.getvalue(), n, pos


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=os.path.join(ROOT, "inputs", "epcrispr_benchmark_K562.tsv.gz"))
    B.add_args(ap, "the shipped table")
    a = ap.parse_args(argv)
    B.check_args(ap, a)
    text, n, pos = build(a.src)
    return B.check_or_write(text.encode(), a.out, a.check, SHIPPED, f"{n} pairs, {pos} positives")


if __name__ == "__main__":
    raise SystemExit(main())
