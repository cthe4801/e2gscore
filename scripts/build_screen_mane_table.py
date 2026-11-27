#!/usr/bin/env python3
"""build_screen_mane_table.py -- a screen's table with every gene's TSS moved to its MANE Select TSS (GENCODE v50, which
carries MANE v1.5): the TSS of the screens gschwind-mane and green-mane (addons/tss_rules.py).

    python3 scripts/build_screen_mane_table.py --gtf gencode.v50.annotation.gtf.gz --src inputs/gschwind.hg38.tsv.gz \
        --check
    python3 scripts/build_screen_mane_table.py --gtf gencode.v50.annotation.gtf.gz --src inputs/green.hg38.tsv.gz \
        --check
    python3 scripts/build_screen_mane_table.py --gtf gencode.v50.annotation.gtf.gz --src <screen>.hg38.tsv.gz \
        --out <screen>.maneTSS.hg38.tsv.gz

Needs pandas beside the base environment (pip install pandas; tested with 2.0.3 on Python 3.8, 2.3.3 and 3.0.5).
--check rebuilds the table in memory and compares it with inputs/<screen>.maneTSS.hg38.tsv.gz (or with --out), writes
nothing and exits 1 on any difference. The table's layout, and what pandas does to its other columns:
scripts/build_screen_tss_variant_table.py. --gtf is GENCODE release 50's annotation:
https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_50/gencode.v50.annotation.gtf.gz
(SHA-256 83fba3e9b03f0b8c958f3595c6c350adc55f468abf8b0e47b6d5284cfe13a453)

RULE. tss = the 5' end (GTF 1-based: start on +, end on -) of the gene's first MANE_Select transcript in the GTF, else
of its first Ensembl_canonical one, else the table's own TSS (tss_source MANE_Select, Ensembl_canonical or screen).
Transcripts match on the table's own unversioned gene_id and the row's chromosome, so chrY PAR copies never match and
score_eg.GENE_ID_ALIASES is not followed: the two ids GENCODE v50 retired (LINC01033, C9orf142/PAXX) keep the screen's
TSS (v50 merged LINC01033 with a neighbour, whose promoter, 10.2 kb away, is the new id's canonical start).
The table needs gene_id, chrom, tss, distance, enhancer_mid and significant columns. A table whose gene ids match no
transcript (symbols, versioned ids) is refused: written, it would be the screen's own TSS under the MANE name.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_screen_tss_variant_table as V  # noqa: E402  the GTF reader and the layout
import builder_lib as B  # noqa: E402  --check and --out


def mane_tss(gtf, chrom_of):
    """gene_id -> (tss, source) for the genes of chrom_of (gene_id -> its chromosome in the table)."""
    mane, canon = {}, {}
    for chrom, start, end, strand, attr in V.gtf_records(gtf, "transcript"):
        gid = V.RX_GENE_ID.search(attr).group(1)
        if chrom_of.get(gid) != chrom:
            continue
        tss = start if strand == "+" else end
        if 'tag "MANE_Select"' in attr:
            mane.setdefault(gid, tss)
        if 'tag "Ensembl_canonical"' in attr:
            canon.setdefault(gid, tss)
    pick = {g: (t, "Ensembl_canonical") for g, t in canon.items()}
    pick.update((g, (t, "MANE_Select")) for g, t in mane.items())
    return pick


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gtf", required=True, help="gencode.v50.annotation.gtf.gz (download URL above)")
    ap.add_argument("--src", required=True, help="the screen table whose TSS moves")
    B.add_args(ap, "the shipped table")
    a = ap.parse_args(argv)
    B.check_args(ap, a)
    g = V.read_table(a.src)
    missing = {"gene_id", "chrom", "tss", "distance", "enhancer_mid", "significant"} - set(g.columns)
    if missing:
        raise SystemExit(f"{a.src}: no {', '.join(sorted(missing))} column")
    u = g.drop_duplicates("gene_id")
    pick = mane_tss(a.gtf, dict(zip(u.gene_id, u.chrom)))
    if not pick:
        raise SystemExit(f"{a.src}: no gene_id matches a transcript of {a.gtf}; the table needs unversioned Ensembl "
                         "gene ids")
    return V.finish(V.retarget(g, pick), a.out, a.check, V.shipped_table(a.src, "maneTSS"))


if __name__ == "__main__":
    raise SystemExit(main())
