#!/usr/bin/env python3
"""build_screen_tss_variant_table.py -- a screen's table with every gene's TSS moved to another TSS rule: the 5' end of
the GENCODE gene record (gene5p) or the RefSeq collapsed TSS of ABC and ENCODE-rE2G (refseq). With the MANE Select
rule (build_screen_mane_table.py) each screen can be read at its own rule and at the other screen's
(inputs/<screen>.{maneTSS,gene5pTSS,refseqTSS}.hg38.tsv.gz, registered by addons/tss_rules.py).

    python3 scripts/build_screen_tss_variant_table.py --rule gene5p --annot gencode.v32.annotation.gtf.gz \
        --src inputs/gschwind.hg38.tsv.gz --validate inputs/green.hg38.tsv.gz --check
    python3 scripts/build_screen_tss_variant_table.py --rule refseq --annot CollapsedGeneBounds.hg38.TSS500bp.bed \
        --src inputs/green.hg38.tsv.gz --validate inputs/gschwind.hg38.tsv.gz --check

Needs pandas beside the base environment (pip install pandas; the shipped tables rebuild identically with pandas 2.0.3
on Python 3.8, 2.3.3 and 3.0.5). --out FILE.tsv.gz writes the table; --check rebuilds it in memory and compares it with
inputs/<screen>.<rule>TSS.hg38.tsv.gz (or with --out), writes nothing and exits 1 on any difference. Paths are relative
to the working directory.

RULES
  gene5p   the 5' end of the GENCODE gene record (start on +, end on -; GTF 1-based), matched on gene id and
           chromosome, else on a symbol unique on that chromosome: the rule behind Green et al.'s NHA `tss` (v32).
  refseq   ABC's RefSeq collapsed TSS (one 500-bp window per gene; the TSS is the window centre), matched on gene id
           and chromosome, else on symbol, each only when it gives one TSS: the rule behind the K562 table's `tss`.
           ABC's file holds RefSeqCurated.170308's TSSs for every shared symbol plus GENCODE v29 Ensembl ids; the ids
           place genes renamed since 2017 (SEPT9 -> SEPTIN9).
A gene the rule cannot place keeps its table TSS. Before building, the rule is applied to the OTHER screen
(--validate), whose own `tss` it should reproduce: of the genes it places there, the share within 1 bp of the
table's TSS must reach --min-agree.

--annot sources:
  gencode.v32.annotation.gtf.gz
      (SHA-256 da9dc827e9a111c9bde60c55f55b7d37ffebc4649fc01f0745a670240e939ed4)
      https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_32/gencode.v32.annotation.gtf.gz
  CollapsedGeneBounds.hg38.TSS500bp.bed
      (SHA-256 d5b7c813943f451ee5a53b7afc5ce01681cbddf2e6cc0a009e2e259eeaf88968)
      https://raw.githubusercontent.com/broadinstitute/ABC-Enhancer-Gene-Prediction/ba9a790/reference/hg38/CollapsedGeneBounds.hg38.TSS500bp.bed

LAYOUT of every TSS-rule table (also build_screen_mane_table.py's): the screen table's rows, order, labels and gene
keys; `tss` moved to the rule's TSS and `distance` recomputed as |enhancer_mid - tss|; the table's own kept as
tss_screen / distance_screen; tss_source names where each gene's TSS came from (`screen`: unplaced). The table is read
and written with pandas, so effect_size and adjusted_p are re-printed through its float parser: some values change in
their last digits (about 1e-14 relative) and integral values gain a ".0"; only tss and distance change in substance.
"""
import argparse
import collections
import gzip
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import builder_lib as B  # noqa: E402  --check and --out

RX_GENE_ID = re.compile(r'gene_id "([^".]+)')
RX_GENE_NAME = re.compile(r'gene_name "([^"]+)"')


def gtf_records(path, feature):
    """(chrom, start, end, strand, attributes) of each `feature` line of a GTF. Streamed, so the attribute strings of
    the other features are never parsed."""
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.split("\t", 8)
            if f[2] == feature:
                yield f[0], int(f[3]), int(f[4]), f[6], f[8]


def gene5p(gtf):
    """(by id, by symbol): (gene_id, chrom) -> [the first gene record's 5' end]; (gene_name, chrom) -> every record's.
    chrY PAR copies are left out."""
    by_id, by_name = {}, collections.defaultdict(list)
    for chrom, start, end, strand, attr in gtf_records(gtf, "gene"):
        if "_PAR_Y" in attr:
            continue
        tss = start if strand == "+" else end
        by_id.setdefault((RX_GENE_ID.search(attr).group(1), chrom), [tss])
        by_name[(RX_GENE_NAME.search(attr).group(1), chrom)].append(tss)
    return by_id, by_name


def refseq(bed):
    """(by id, by symbol): (gene id, chrom) and (symbol, chrom) -> the sorted distinct window centres."""
    by_id, by_name = collections.defaultdict(set), collections.defaultdict(set)
    with open(bed) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            chrom, start, end, name, _score, _strand, gid = line.rstrip("\n").split("\t")[:7]
            if int(end) - int(start) != 500:
                raise SystemExit(f"{bed}: a window of {int(end) - int(start)} bp, not 500")
            # The K562 table's TSS (recovered from rE2G's distanceToTSS) sits at start + 249 or start + 251 on either
            # strand, never elsewhere: start + 250 is its centre, and the validation reports the +-1.
            by_id[(gid.split(".")[0], chrom)].add(int(start) + 250)
            by_name[(name, chrom)].add(int(start) + 250)
    return ({k: sorted(v) for k, v in by_id.items()}, {k: sorted(v) for k, v in by_name.items()})


def place(g, by_id, by_name, rule):
    """gene_id -> (tss, source) for the genes of table g that the rule places: by id, else by symbol, each only when
    it gives one TSS."""
    out = {}
    for gid, sym, chrom in g.drop_duplicates("gene_id")[["gene_id", "gene_symbol", "chrom"]].itertuples(index=False):
        for ts, how in ((by_id.get((gid, chrom)), "id"), (by_name.get((sym, chrom)), "symbol")):
            if ts is not None and len(ts) == 1:
                out[gid] = (int(ts[0]), f"{rule}_{how}")
                break
    return out


def read_table(path):
    return pd.read_csv(path, sep="\t")


def retarget(g, pick):
    """Table g with each picked gene's TSS moved (pick: gene_id -> (tss, source)), in the layout above."""
    g["tss_screen"], g["distance_screen"] = g.tss, g.distance
    g["tss_source"] = [pick[x][1] if x in pick else "screen" for x in g.gene_id]
    g["tss"] = [pick[x][0] if x in pick else s for x, s in zip(g.gene_id, g.tss_screen)]
    g["distance"] = (g.enhancer_mid - g.tss).abs()
    return g


def shipped_table(src, tag):
    """inputs/<screen>.<tag>.hg38.tsv.gz beside the screen table src."""
    return os.path.join(os.path.dirname(src), os.path.basename(src).split(".")[0] + f".{tag}.hg38.tsv.gz")


def finish(g, out, check, shipped):
    """Print what moved, then compare with the shipped table (or out) under --check, else write out."""
    u = g.drop_duplicates("gene_id")
    shift = (u.tss - u.tss_screen).abs()
    moved = g.tss != g.tss_screen
    print(f"{len(g)} pairs, {u.gene_id.nunique()} genes; source {u.tss_source.value_counts().to_dict()}; identical to "
          f"the table's TSS {int((shift == 0).sum())}, moved > 500 bp {int((shift > 500).sum())}, > 10 kb "
          f"{int((shift > 10_000).sum())}; pairs whose TSS moved {int(moved.sum())} "
          f"({int((moved & (g.significant == 1)).sum())} positives)")
    return B.check_or_write(g.to_csv(sep="\t", index=False).encode(), out, check, shipped)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rule", required=True, choices=("gene5p", "refseq"))
    ap.add_argument("--annot", required=True, help="the rule's annotation (sources above)")
    ap.add_argument("--src", required=True, help="the screen table whose TSS moves")
    ap.add_argument("--validate", required=True, help="the other screen's table, whose own TSS the rule should give")
    ap.add_argument("--min-agree", type=float, default=0.95,
                    help="share of the validation genes the rule places whose table TSS it gives within 1 bp")
    B.add_args(ap, "the shipped table")
    a = ap.parse_args(argv)
    B.check_args(ap, a)
    ref = gene5p(a.annot) if a.rule == "gene5p" else refseq(a.annot)

    v = read_table(a.validate)
    pv = place(v, *ref, a.rule)
    uv = v.drop_duplicates("gene_id")
    d = np.array([pv[x][0] - t for x, t in zip(uv.gene_id, uv.tss) if x in pv])
    within1 = float((np.abs(d) <= 1).mean())
    print(f"validation on {a.validate}: the rule places {len(pv)} of {len(uv)} genes; gives the table's tss exactly "
          f"for {float((d == 0).mean()):.1%}, within 1 bp {within1:.1%}, within 500 bp "
          f"{float((np.abs(d) <= 500).mean()):.1%} (offset median {int(np.median(d))} bp)")
    if within1 < a.min_agree:
        raise SystemExit(f"the rule gives the validation screen's TSS for only {within1:.1%} (< {a.min_agree:.0%})")

    g = read_table(a.src)
    return finish(retarget(g, place(g, *ref, a.rule)), a.out, a.check, shipped_table(a.src, a.rule + "TSS"))


if __name__ == "__main__":
    raise SystemExit(main())
