#!/usr/bin/env python3
"""
build_green_table.py -- Green et al. (2026) NHA (primary astrocyte) CRISPRi screen -> inputs/green.hg38.tsv.gz

    python3 scripts/build_green_table.py --src TrainingDataframe_Astrocytes.csv --check            # compare
    python3 scripts/build_green_table.py --src TrainingDataframe_Astrocytes.csv --out FILE.tsv.gz  # write

Base environment (standard library only). --check rebuilds the table in memory and compares it with the shipped one
(or with --out); it writes nothing and exits 1 on any difference.

SOURCE. `TrainingDataframe_Astrocytes.csv` (Green et al. (2026), AstroREG), the
2,307-row power-filtered training table their EGrf model is trained on. hg38 already; no liftOver.
https://raw.githubusercontent.com/Voineagulab/astrocyte_crispri/ec6e4e08f64b322935bc0dca2f5392ec1779b1a8/6_PredictiveModels/1.Data/TrainingData/TrainingDataframe_Astrocytes.csv
(SHA-256 cea5fabfb953c07a3209bf1c9aa3e6102d480658b49adc5f5a169403b8a870ec)

LABEL. `significant` = HitPermissive_NegZ (133 positives), NOT bare HitPermissive (139): the former is
what Green et al.'s own predictive code trains and PR-evaluates on (RunRFmodels.R:80,86), defined as
HitPermissive & logfc.vst < 0. The six permissive hits with logfc.vst > 0 are negatives here, as in
Gschwind et al.'s treatment of significant increases. `hit_permissive` carries the 139-label as an extra
column so the alternative can be evaluated without rebuilding.

COLUMNS. The canonical pair-table schema (the same 14 columns as inputs/gschwind.hg38.tsv.gz, which
score_eg.load_screen reads), plus two extras that every DictReader consumer ignores:
  chrom            "chr" + Enh.chr                     (the CSV's Enh.chr lacks the prefix)
  enhancer_start/end  Enh.start / Enh.end, as given    (R-derived; a 1 bp base convention offset
                                                        is immaterial to a >=196 kb window score)
  enhancer_mid     (start + end) // 2, i.e. score_eg.Enhancer.mid() -- NOT the CSV's Enh.Midpoint,
                   which uses R's half-to-even rounding and differs by +1 bp on 491 odd-size rows
  enhancer_id      chrom:start-end                     (745 unique, one per candidate enhancer)
  gene_symbol / gene_id   Gene / EnsID                 (1,054 genes; keyed on gene_id, see SCREEN_TABLES)
  tss              Gene.TSS -- an endpoint of Gene.Pos chosen by strand, i.e. a real strand-aware TSS
  distance         the CSV's own Distance = |round((start+end)/2) - TSS|, kept verbatim so the
                   evaluator's distance bins are the screen's own
  significant      1 if HitPermissive_NegZ else 0
  effect_size      logfc (log fold change of the target gene under CRISPRi; negative for hits)
  adjusted_p       FDR.N50 -- the empirical-null FDR consistent with the hit calls (max 0.096 among
                   positives); FDR.SCEPTRE is NOT the calling column (positives reach 0.88)
  re2g_start_tss   = tss (no separate ENCODE-rE2G TSS exists for this screen; column kept for schema)
  enhancer_name    Green et al.'s own Enh1.. label     (extra)
  hit_permissive   1 if HitPermissive else 0           (extra)

ROW ORDER is the CSV's own, unchanged. Every score table of this screen follows its row order, so
the file is written once, in a deterministic order, and never re-sorted.

PRE-REGISTERED COUNTS, asserted before writing: 2,307 rows / 133 significant / 139 hit_permissive /
745 enhancers / 1,054 genes / 23 chromosomes (chr1-22, chrX; chrY and chrM absent).
"""
import argparse
import csv
import io
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import builder_lib as B  # noqa: E402  --check and --out

ROOT = os.path.dirname(HERE)
SHIPPED = os.path.join(ROOT, "inputs", "green.hg38.tsv.gz")
COLS = ["screen", "chrom", "enhancer_start", "enhancer_end", "enhancer_mid", "enhancer_id",
        "gene_symbol", "gene_id", "tss", "distance", "significant", "effect_size", "adjusted_p",
        "re2g_start_tss", "enhancer_name", "hit_permissive"]
EXPECT = dict(rows=2307, significant=133, hit_permissive=139, enhancers=745, genes=1054, chroms=23)


def build(src_path):
    """(table text, counts); stops on any row or count that breaks the rules above."""
    with open(src_path, newline="") as fh:
        src = list(csv.DictReader(fh))
    out = []
    for r in src:
        chrom = "chr" + r["Enh.chr"]
        s, e = int(r["Enh.start"]), int(r["Enh.end"])
        if r["Enh.Pos"] != f"{chrom}:{s}-{e}":
            sys.exit(f"Enh.Pos disagrees with Enh.chr/start/end on {r['Pair']}: {r['Enh.Pos']}")
        tss = int(r["Gene.TSS"])
        dist = int(r["Distance"])
        if abs(round((s + e) / 2) - tss) != dist and abs((s + e) // 2 - tss) != dist:
            sys.exit(f"Distance not reproducible from coordinates on {r['Pair']}")
        if r["HitPermissive_NegZ"] not in ("TRUE", "FALSE") or r["HitPermissive"] not in ("TRUE", "FALSE"):
            sys.exit(f"non-boolean label on {r['Pair']}")
        if not re.fullmatch(r"ENSG\d{11}", r["EnsID"]):
            sys.exit(f"bad Ensembl id {r['EnsID']!r} on {r['Pair']}")
        out.append({
            "screen": "green", "chrom": chrom, "enhancer_start": s, "enhancer_end": e,
            "enhancer_mid": (s + e) // 2, "enhancer_id": f"{chrom}:{s}-{e}",
            "gene_symbol": r["Gene"], "gene_id": r["EnsID"], "tss": tss, "distance": dist,
            "significant": int(r["HitPermissive_NegZ"] == "TRUE"),
            "effect_size": r["logfc"], "adjusted_p": r["FDR.N50"], "re2g_start_tss": tss,
            "enhancer_name": r["Enh"], "hit_permissive": int(r["HitPermissive"] == "TRUE"),
        })
    got = dict(rows=len(out), significant=sum(o["significant"] for o in out),
               hit_permissive=sum(o["hit_permissive"] for o in out),
               enhancers=len({o["enhancer_id"] for o in out}), genes=len({o["gene_id"] for o in out}),
               chroms=len({o["chrom"] for o in out}))
    if got != EXPECT:
        sys.exit(f"pre-registered counts violated: expected {EXPECT}, got {got}")
    if len({(o["gene_id"], o["enhancer_id"]) for o in out}) != len(out):
        sys.exit("duplicate (gene_id, enhancer_id) pair")
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLS, delimiter="\t", lineterminator="\n")
    w.writeheader()
    w.writerows(out)
    return buf.getvalue(), got


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="TrainingDataframe_Astrocytes.csv (download URL above)")
    B.add_args(ap, "the shipped table")
    a = ap.parse_args(argv)
    B.check_args(ap, a)
    text, got = build(a.src)
    return B.check_or_write(text.encode(), a.out, a.check, SHIPPED, str(got))


if __name__ == "__main__":
    sys.exit(main())
