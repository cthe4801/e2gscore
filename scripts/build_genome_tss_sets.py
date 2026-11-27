#!/usr/bin/env python3
"""
build_genome_tss_sets.py -- the genome-wide TSS-set file for readout_tss_file=genome (e2gmap/tssset_genome.py).

    python3 scripts/build_genome_tss_sets.py --check   # rebuild, compare with data/gencode_v50_genome_tss_sets.json
    python3 scripts/build_genome_tss_sets.py --out data/gencode_v50_genome_tss_sets.json

One set per gene, `all`: the sorted unique 5' ends of every transcript, from data/gencode_v50_tssdefs.json `all_tss`
(78,733 genes), keyed by the stripped v50 gene id. That is the set the map reads (all transcripts). The other sets of
the per-screen files need the GTF and no map readout uses them, so this file omits them, and the readout refuses a
protein-coding choice on it.

The check (--check, and before every write): (1) for every gene, `all` equals tssdefs `all_tss`; (2) for every gene of
every per-screen file, `all` equals that file's `all` (screen keys that are retired ids map to their reissued id
through score_eg.GENE_ID_ALIASES).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                                           # the repository
sys.path[:0] = [HERE, ROOT]
import builder_lib as B  # noqa: E402  --check and --out
from score_eg import GENE_ID_ALIASES as ALIAS            # noqa: E402

OUT = os.path.join(ROOT, "data", "gencode_v50_genome_tss_sets.json")
TSSDEFS = os.path.join(ROOT, "data", "gencode_v50_tssdefs.json")
SCREEN_FILES = ("data/gencode_v50_gschwind_tss_sets.json", "data/gencode_v50_green_tss_sets.json")


def tssdefs() -> dict:
    """data/gencode_v50_tssdefs.json, or its gzipped copy (the repository ships the .gz)."""
    if os.path.exists(TSSDEFS):
        return json.load(open(TSSDEFS))
    with gzip.open(TSSDEFS + ".gz", "rt") as fh:
        return json.load(fh)


def build() -> dict:
    defs = tssdefs()
    genes = {gid.split(".")[0]: {"all": sorted(set(int(t) for t in d["all_tss"]))} for gid, d in defs.items()}
    if len(genes) != len(defs):
        raise SystemExit("two tssdefs ids share a stripped id: refusing to write")
    return {"_provenance": {"source": "data/gencode_v50_tssdefs.json all_tss (78,733 genes)",
                            "convention": "5' end as data/gencode_v50_tssdefs.json all_tss",
                            "screen": "genome", "sets": ["all"]}, "genes": genes}


def check(doc: dict) -> list:
    """The two comparisons; returns the mismatches."""
    bad = []
    genes = doc["genes"]
    defs = tssdefs()
    for gid, d in defs.items():
        if genes.get(gid.split(".")[0], {}).get("all") != sorted(d["all_tss"]):
            bad.append(("tssdefs", gid))
    for rel in SCREEN_FILES:
        for gid, sets in json.load(open(os.path.join(ROOT, rel)))["genes"].items():
            if genes.get(ALIAS.get(gid, gid), {}).get("all") != sets["all"]:
                bad.append((os.path.basename(rel), gid))
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    B.add_args(ap, "data/gencode_v50_genome_tss_sets.json")
    a = ap.parse_args(argv)
    B.check_args(ap, a, gz=False)
    doc = build()
    bad = check(doc)
    n_screen = sum(len(json.load(open(os.path.join(ROOT, r)))["genes"]) for r in SCREEN_FILES)
    print(f"check: {len(doc['genes'])} genes vs tssdefs, {n_screen} screen genes vs their per-screen files: "
          f"{len(bad)} mismatches{(' e.g. ' + str(bad[:3])) if bad else ''}")
    if bad:
        return 1
    return B.check_or_write(json.dumps(doc, indent=0, sort_keys=True).encode(), a.out, a.check, OUT,
                            f"{len(doc['genes'])} genes", gz=False)


if __name__ == "__main__":
    sys.exit(main())
