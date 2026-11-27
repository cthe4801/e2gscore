#!/usr/bin/env python3
"""
build_v50_canonical_tss.py -- one TSS per gene from GENCODE v50, by transcript tag, not by position:

    MANE_Select -> Ensembl_canonical -> basic 5'-most -> 5'-most

The map's link files use it for TargetGeneTSS and isSelfPromoter (map_derive.py). TSS = the 0-based first base of the
transcript on its strand.

    python3 scripts/build_v50_canonical_tss.py --gtf gencode.v50.annotation.gtf.gz --check
    python3 scripts/build_v50_canonical_tss.py --gtf gencode.v50.annotation.gtf.gz \
        --out data/gencode_v50_canonical_tss.json

--check rebuilds the file in memory and compares it with data/gencode_v50_canonical_tss.json (or with --out), writes
nothing and exits 1 on any difference. --gtf is GENCODE release 50's annotation:
https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_50/gencode.v50.annotation.gtf.gz
(SHA-256 83fba3e9b03f0b8c958f3595c6c350adc55f468abf8b0e47b6d5284cfe13a453)

WHY NOT THE 5'-MOST TSS. Taking the 5'-most transcript start is the obvious rule and it is wrong for genes with a
readthrough transcript: GENCODE annotates HBE1 and HBG2 with readthrough transcripts that start ~235-250 kb upstream of
the real promoters, so their 5'-most TSS lands in the olfactory-receptor cluster, a quarter of a megabase from the
beta-globin promoters that CRISPRi screens target. The `basic` tag does not exclude those transcripts. MANE Select, the
RefSeq/Ensembl-agreed representative transcript of a protein-coding gene, is chosen for representativeness rather than
for extent; within a tier the 5'-most start is kept.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                                           # the repository
sys.path.insert(0, HERE)
import builder_lib as B  # noqa: E402  --check and --out

OUT = os.path.join(ROOT, "data", "gencode_v50_canonical_tss.json")
RANK = ["MANE_Select", "Ensembl_canonical", "basic", "any"]


def build(gtf):
    per = {}          # gene_id -> {tier: (chrom, tss, strand, name)}
    with gzip.open(gtf, "rt") as fh:
        for line in fh:
            if line[0] == "#":
                continue
            f = line.split("\t", 9)
            if f[2] != "transcript":
                continue
            attr = f[8]
            gid = re.search(r'gene_id "([^"]+)"', attr).group(1)
            gname = re.search(r'gene_name "([^"]+)"', attr)
            gname = gname.group(1) if gname else gid
            chrom, start, end, strand = f[0], int(f[3]) - 1, int(f[4]), f[6]
            tss = start if strand == "+" else end - 1
            tags = set(re.findall(r'tag "([^"]+)"', attr))
            tier = ("MANE_Select" if "MANE_Select" in tags else
                    "Ensembl_canonical" if "Ensembl_canonical" in tags else
                    "basic" if "basic" in tags else "any")
            d = per.setdefault(gid, {})
            prev = d.get(tier)
            if prev is None or (tss < prev[1] if strand == "+" else tss > prev[1]):     # the 5'-most within a tier
                d[tier] = (chrom, tss, strand, gname)
    out = {}
    stats = {t: 0 for t in RANK}
    for gid, d in per.items():
        for t in RANK:
            if t in d:
                chrom, tss, strand, name = d[t]
                out[gid.split(".")[0]] = {"chrom": chrom, "tss": tss, "strand": strand, "name": name, "tier": t}
                stats[t] += 1
                break
    print(f"{len(out)} genes: " + ", ".join(f"{t}={stats[t]}" for t in RANK))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gtf", required=True, help="GENCODE release 50's comprehensive annotation on the reference "
                                                 "chromosomes, gencode.v50.annotation.gtf.gz")
    B.add_args(ap, "data/gencode_v50_canonical_tss.json")
    a = ap.parse_args(argv)
    B.check_args(ap, a, gz=False)
    out = build(a.gtf)
    return B.check_or_write(json.dumps(out, sort_keys=True).encode(), a.out, a.check, OUT, f"{len(out)} genes",
                            gz=False)


if __name__ == "__main__":
    raise SystemExit(main())
