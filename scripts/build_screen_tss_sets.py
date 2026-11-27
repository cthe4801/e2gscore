#!/usr/bin/env python3
"""
build_screen_tss_sets.py -- the GENCODE v50 transcript-start sets of every gene of a screen, for the every-TSS readout
(addons/readout_tss_set.py), which reads data/gencode_v50_<screen>_tss_sets.json only under `readout_tss_set:
protein-coding` (all-transcripts reads the annotation itself).

    python3 scripts/build_screen_tss_sets.py --screen gschwind --gtf gencode.v50.annotation.gtf.gz --check
    python3 scripts/build_screen_tss_sets.py --screen green --gtf gencode.v50.annotation.gtf.gz --check
    python3 scripts/build_screen_tss_sets.py --screen <yours> --addon <module> --gtf gencode.v50.annotation.gtf.gz \
        --out data/gencode_v50_<yours>_tss_sets.json

Base environment. --screen is any screen whose table is keyed on gene_id: a built-in one, or yours, registered by the
add-on named with --addon (as score.py --addon takes it). --check rebuilds the file in memory and compares it with
data/gencode_v50_<screen>_tss_sets.json (or with --out); it writes nothing and exits 1 on any difference. --gtf is
GENCODE release 50's annotation:
https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_50/gencode.v50.annotation.gtf.gz
(SHA-256 83fba3e9b03f0b8c958f3595c6c350adc55f468abf8b0e47b6d5284cfe13a453)

SETS, per gene, as sorted unique 5' positions:
  all            every transcript                                  (= region: all-tss)
  protein_coding transcript_type protein_coding
  basic          tag "basic"
  pc_basic       protein_coding AND basic
  pc_complete    protein_coding AND NOT tag mRNA_start_NF / cds_start_NF (5'-complete coding models)
  mane           tag "MANE_Select"
A gene with no transcript in a set has that set EMPTY; the fallback is the scorer's decision
(addons/readout_tss_set.py) and is recorded where it is made.

GENES as the engine resolves them: the screen's table as score_eg.load_screen finds and reads it, each id without its
version (the key the readout looks up); an id GENCODE v50 reissued reads the transcripts of its new id
(score_eg.GENE_ID_ALIASES), an id in score_eg.GENE_ID_RETIRED is left out, and any other gene without a v50 transcript
stops the build.

REFUSES TO WRITE unless the all-transcripts set equals data/gencode_v50_tssdefs.json.gz `all_tss` for every
gene -- the convention gate, because `region: all-tss` reads `all_tss` and the two must agree or the
"all-transcripts" arm would not be the all-tss arm.
"""
import argparse
import collections
import csv
import gzip
import json
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, ROOT]
import builder_lib as B  # noqa: E402  --check and --out
import score  # noqa: E402  registers the built-in add-ons' screens, as a score.py run does; loads --addon modules
import score_eg as S  # noqa: E402

SETS = ["all", "protein_coding", "basic", "pc_basic", "pc_complete", "mane"]


def screen_genes(screen):
    """The screen table's gene ids without version, minus the retired ones."""
    try:
        path, key = S._screen_table_path(screen)
    except S.ConfigError as exc:        # a registered table that is missing: a message, not a traceback
        raise SystemExit(f"error: {exc}") from None
    if key != "gene_id":
        raise SystemExit(f"screen {screen} is keyed on {key}; the TSS sets are keyed on gene_id")
    with (gzip.open if path.endswith(".gz") else open)(path, "rt") as fh:
        ids = {r["gene_id"].split(".")[0] for r in csv.DictReader(fh, delimiter="\t")}
    return sorted(ids - set(S.GENE_ID_RETIRED))


def build(screen: str, gtf: str) -> dict:
    genes = screen_genes(screen)
    want = {S.GENE_ID_ALIASES.get(g, g): g for g in genes}
    tx = collections.defaultdict(list)
    rx_gid, rx_tt = re.compile(r'gene_id "([^".]+)'), re.compile(r'transcript_type "([^"]+)"')
    rx_tag = re.compile(r'tag "([^"]+)"')
    with gzip.open(gtf, "rt") as fh:
        for ln in fh:
            if ln.startswith("#"):
                continue
            f = ln.split("\t", 8)
            if f[2] != "transcript":
                continue
            gid = rx_gid.search(f[8]).group(1)
            if gid not in want:
                continue
            start, end, strand = int(f[3]), int(f[4]), f[6]
            tags = set(rx_tag.findall(f[8]))
            tx[want[gid]].append(dict(tss=start if strand == "+" else end,
                                      tt=rx_tt.search(f[8]).group(1), tags=tags))
    defs = {k.split(".")[0]: v for k, v in
            json.load(gzip.open(os.path.join(ROOT, "data", "gencode_v50_tssdefs.json.gz"), "rt")).items()}
    out, bad, missing = {}, [], []
    for g in genes:
        T = tx[g]
        if not T:
            missing.append(g)
            continue
        pc = [t for t in T if t["tt"] == "protein_coding"]
        s = {"all": T, "protein_coding": pc, "basic": [t for t in T if "basic" in t["tags"]],
             "pc_basic": [t for t in pc if "basic" in t["tags"]],
             "pc_complete": [t for t in pc if not ({"mRNA_start_NF", "cds_start_NF"} & t["tags"])],
             "mane": [t for t in T if "MANE_Select" in t["tags"]]}
        out[g] = {k: sorted({t["tss"] for t in v}) for k, v in s.items()}
        ref = defs.get(S.GENE_ID_ALIASES.get(g, g)) or defs.get(g)
        if ref is None:
            bad.append((g, "absent from tssdefs"))
            continue
        if out[g]["all"] != sorted(ref["all_tss"]):
            bad.append((g, "all != tssdefs all_tss"))
    if missing:
        raise SystemExit(f"{len(missing)} screen genes have no v50 transcript record (e.g. {missing[:3]}); a gene "
                         "GENCODE retired belongs in score_eg.GENE_ID_RETIRED (as addons/astrocytes.py does)")
    if bad:
        raise SystemExit(f"{len(bad)} genes fail the convention gate (e.g. {bad[:3]}): refusing to write")
    return {"_provenance": {"gtf": "gencode.v50.annotation.gtf.gz (Ensembl 116, 2026-04-08)",
                            "convention": "5' end as data/gencode_v50_tssdefs.json all_tss "
                                          "(checked equal for every gene)",
                            "screen": screen, "sets": SETS}, "genes": out}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--screen", required=True, help="a registered screen keyed on gene_id")
    ap.add_argument("--addon", action="append", default=[], metavar="MODULE",
                    help="import an add-on that registers your screen, as score.py --addon does (repeatable)")
    ap.add_argument("--gtf", required=True, help="gencode.v50.annotation.gtf.gz (download URL above)")
    B.add_args(ap, "data/gencode_v50_<screen>_tss_sets.json")
    a = ap.parse_args(argv)
    B.check_args(ap, a, gz=False)
    score.load_addons(a.addon)
    if a.screen not in S.SCREEN_TABLES:
        raise SystemExit(f"unknown screen {a.screen}; known: {sorted(S.SCREEN_TABLES)}; pass --addon MODULE, the "
                         "add-on that registers it")
    doc = build(a.screen, a.gtf)
    out = doc["genes"]
    rc = B.check_or_write(json.dumps(doc, indent=0, sort_keys=True).encode(), a.out, a.check,
                          os.path.join(ROOT, "data", f"gencode_v50_{a.screen}_tss_sets.json"), f"{len(out)} genes",
                          gz=False)
    if a.check:
        return rc
    for k in SETS:
        n = [len(v[k]) for v in out.values()]
        nz = sorted(x for x in n if x) or [0]
        print(f"  {k:<15} TSSs/gene median {statistics.median(nz):>4}  IQR {nz[len(nz)//4]}-{nz[3*len(nz)//4]}  "
              f"max {max(nz):>3}   genes with none: {sum(x == 0 for x in n)}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except S.ConfigError as exc:        # a wrong add-on name or a missing input is a message, not a traceback
        raise SystemExit(f"error: {exc}") from None
