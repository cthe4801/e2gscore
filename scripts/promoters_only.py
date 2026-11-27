#!/usr/bin/env python3
"""promoters_only.py -- a CAGE@every TSS table read at promoters only. No GPU, no model.

    python3 scripts/promoters_only.py --config <cfg> --scores run.scores.tsv --out <run>-promoters.scores.tsv \
        [--log run.log ...] [--manifest run.manifest.json]

--scores is the table of a run at anchor gene-midpoint, region all-tss and readout_tss_set all-transcripts (the
CAGE@every TSS arms), or an ISM statistic table of such a run (scripts/ism_strand_auto.py); --config is that run's
config. --log is the run's stderr (one file per shard for a sharded run) and --manifest its manifest; both optional
(a shipped manifest has no `resolved` block, so its model geometry is not cross-checked; the manifest your run wrote
has one).

THE RULE. A gene none of whose annotated TSSs lies in the model's predicted region cannot be read at a promoter, so
its pairs cannot be scored: each gets 0 in every score column (`score` and each `score__*`) and in_window false, as a
pair whose enhancer lies outside the input window does. The engine's every-TSS readout
(addons/readout_tss_set.py) instead falls back to the window centre for such a gene, which under a
gene-midpoint anchor is the exon centroid: gene body, not a promoter. A gene's readout and its pairs' scores depend on that gene
alone, so every row of every other gene is the source row, field for field. Other columns are kept (every recovery of
a score from them maps a 0 score to 0).

GEOMETRY. A gene is unreadable when every GENCODE v50 transcript start of it (the `all` set the every-TSS readout
reads, readout_tss_set.tss_sets) lies more than half the model's predicted span (score_eg.MODEL_META) from its exon
centroid (score_eg.exon_centroid over data/gencode_v50_exon_spans.json, the gene-midpoint anchor). Within 512 bp of
that boundary bin alignment decides, and the run's log is the authority: the engine names on stderr each gene it read
at the window centre.

CHECKS (nothing is written on failure):
  1. with --log and --manifest: each log closes with one line "scored N pairs, dropped D, C model calls", and these
     add up to the manifest's pairs_scored and gpu_calls, with N the table's row count;
  2. with --log: the genes the logs name as window-centre fallbacks are exactly the table's genes with a pair in the
     window that geometry calls unreadable. Without --log, a gene within 512 bp of the boundary that has a pair in
     the window stops the script: only the log can decide it;
  3. every out-of-window row scores 0.0; read back, every row of every other gene equals the source row, and the rows
     keep the source's order.
With --manifest, also writes the output's manifest beside it: the run's, renamed, with a `derived` block that records
the rule and each unreadable gene.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import score  # noqa: E402  registers the add-ons, as a score.py run does; loads --addon modules
import score_eg as S  # noqa: E402
import readout_tss_set  # noqa: E402  the every-TSS readout (score put addons/ on the path)

BAND = 512
FALLBACK = re.compile(r"note: readout_tss_set: (ENSG\d+)\S* has no predicted annotated TSS at all; "
                      r"fell back to the window centre")
CLOSING = re.compile(r"^scored (\d+) pairs, dropped (\d+), (\d+) model calls")
RULE_KEYS = ("model", "screen", "anchor", "region", "readout_tss_set")


def _open(path):
    return gzip.open(path, "rt", newline="") if path.endswith(".gz") else open(path, newline="")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="the run's config")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="the run's overrides")
    ap.add_argument("--scores", required=True, help="the run's table, or an ISM statistic table of it")
    ap.add_argument("--out", required=True)
    ap.add_argument("--log", action="append", default=[], help="the run's stderr; once per shard")
    ap.add_argument("--manifest", help="the run's manifest")
    ap.add_argument("--addon", action="append", default=[], metavar="MODULE",
                    help="an add-on that registers the run's screen, model or track set, as score.py --addon takes it "
                         "(repeatable)")
    a = ap.parse_args(argv)
    score.load_addons(a.addon)

    c = S.fill_defaults(S.apply_overrides(S.load_config(a.config), a.set))
    S.validate(c)
    if c.get("region") != "all-tss" or c.get("readout_tss_set") != "all-transcripts" or c.get("anchor") != "gene-midpoint":
        raise SystemExit(f"not a gene-midpoint all-transcripts every-TSS arm: {c.get('region')} "
                         f"{c.get('readout_tss_set')} {c.get('anchor')}")
    if c["gencode"] != "v50":
        raise SystemExit(f"the rule reads GENCODE v50; the run reads {c['gencode']}")
    meta = S.MODEL_META[c["model"]]
    span = meta.n_bins * meta.bin_size          # the predicted region: the central part of the input
    man = None
    if a.manifest:
        man = json.load(open(a.manifest))
        mc = man["config"]
        if any(mc.get(k) != c.get(k) for k in RULE_KEYS):
            raise SystemExit(f"{a.manifest} is not a run of {a.config}: "
                             f"{[(k, mc.get(k), c.get(k)) for k in RULE_KEYS if mc.get(k) != c.get(k)]}")
        res = man.get("resolved")
        if res and (res["seq_len"], res["bin_size"]) != (meta.seq_len, meta.bin_size):
            raise SystemExit(f"geometry differs from the manifest: {res['seq_len']} {res['bin_size']}")
    half = span // 2

    with _open(a.scores) as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        fields, rows = rd.fieldnames, list(rd)
    score_cols = [f for f in fields if f == "score" or f.startswith("score__")]

    # CHECK 1: the logs belong to this table
    logged, closing = set(), []
    for path in a.log:
        log = open(path).read().splitlines()
        logged |= {m.group(1) for ln in log for m in [FALLBACK.search(ln)] if m}
        closing.append((path, [m for m in map(CLOSING.match, log) if m]))
    if a.log and man is not None:
        tot = [0, 0]
        for path, close in closing:
            if len(close) != 1:
                raise SystemExit(f"{path}: expected one closing 'scored ...' line, found {len(close)}")
            n_scored, _, calls = (int(x) for x in close[0].groups())
            tot = [tot[0] + n_scored, tot[1] + calls]
        st = man["stats"]
        if tuple(tot) != (st["pairs_scored"], st["gpu_calls"]) or tot[0] != len(rows):
            raise SystemExit(f"logs {tot[0]} pairs / {tot[1]} calls vs manifest {st['pairs_scored']} / "
                             f"{st['gpu_calls']}, table {len(rows)} rows")

    # CHECK 2: geometry names the genes
    spans = S._load_exon_spans("v50")
    names = S._load_gencode_defs("v50")
    sets = readout_tss_set.tss_sets(c)                                       # keyed by the screen's id
    alias = S.GENE_ID_ALIASES                                                # screen id -> reissued v50 id
    genes = list(dict.fromkeys(r["gene"].split(".")[0] for r in rows))
    # The engine reads a gene only if one of its pairs is in the window (a gene with none costs no model call and
    # leaves no note), so the log can name only those genes; a gene with no pair in the window is already all zeros.
    scored = {r["gene"].split(".")[0] for r in rows if r["in_window"] == "True"}
    geo, near, band = set(), {}, []
    for g in genes:
        v = alias.get(g, g)
        centroid = S.exon_centroid(types.SimpleNamespace(gid=v, exons=spans[v]))
        d = min(abs(int(t) - int(centroid)) for t in sets[g]["all"])
        near[g] = d
        if abs(d - half) <= BAND:
            band.append(g)                                # bin alignment decides: the log is the authority
        elif d > half:
            geo.add(g)
    if a.log:
        geo |= {g for g in band if g in logged}
        if logged != geo & scored:
            raise SystemExit(f"log and geometry disagree on the scored genes: log only {sorted(logged - geo)}, "
                             f"geometry only {sorted((geo & scored) - logged)}")
    else:
        undecided = sorted(g for g in band if g in scored)
        if undecided:
            raise SystemExit(f"genes {undecided} lie within {BAND} bp of the predicted region's edge and have a pair "
                             "in the window: pass the run's --log, which names the genes the engine could not read")
    idle = sorted(geo - scored)
    if idle:
        print(f"  {len(idle)} more genes have no TSS in the predicted region but no pair in the window either: "
              f"their rows are already 0 and out of window")
    for g in band:
        print(f"  boundary gene {g}: nearest TSS {near[g]:,} bp vs half span {half:,}; "
              f"{'unreadable (log)' if g in geo else 'read by the engine' if g in scored else 'no pair in window'}")

    # CHECK 3: out-of-window rows score 0.0, then read back
    zero = {r["score"] for r in rows if r["in_window"] == "False"}
    if zero - {"0.0"}:
        raise SystemExit(f"out-of-window rows carry {sorted(zero)[:5]}, not '0.0'")
    out_rows, per = [], {}
    for r in rows:
        g = r["gene"].split(".")[0]
        if g in geo:
            p = per.setdefault(g, {"name": names[alias.get(g, g)]["name"], "nearest_tss_bp": near[g], "pairs": 0,
                                   "pairs_in_window_before": 0})
            p["pairs"] += 1
            p["pairs_in_window_before"] += r["in_window"] == "True"
            r = dict(r, in_window="False", **{f: "0.0" for f in score_cols})
        out_rows.append(r)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".part", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields, delimiter="\t", lineterminator="\n")
        wr.writeheader()
        wr.writerows(out_rows)
    with open(a.out + ".part", newline="") as fh:
        back = list(csv.DictReader(fh, delimiter="\t"))
    # not assert, which python -O drops: on a failure the .part file is never renamed
    if len(back) != len(rows):
        raise SystemExit(f"read-back check failed: {len(back):,} of {len(rows):,} rows read back; {a.out} not written")
    for r0, r1 in zip(rows, back):
        if r0["gene"].split(".")[0] in geo:
            ok = (r1["gene"], r1["enhancer"]) == (r0["gene"], r0["enhancer"]) and r1["in_window"] == "False" \
                and all(r1[f] == "0.0" for f in score_cols)
        else:
            ok = r1 == r0
        if not ok:
            raise SystemExit(f"read-back check failed at {r0['gene']} {r0['enhancer']}: {a.out} not written")
    os.replace(a.out + ".part", a.out)

    if man is not None:
        out_man = dict(man, name=man["name"] + "-promoters")
        out_man["derived"] = {
            "from_scores": os.path.basename(a.scores),
            "from_manifest": os.path.basename(a.manifest),
            "from_log": [os.path.basename(p) for p in a.log],
            "rule": "promoters only: a gene with no annotated TSS in the predicted region cannot be read, so each of its "
                    "pairs scores 0 (every score column) with in_window false, as an out-of-window pair does; "
                    "every other row is the source row",
            "predicted_half_span_bp": half, "unreadable_genes": per,
            "n_pairs_zeroed": sum(p["pairs"] for p in per.values()),
            "script": "scripts/promoters_only.py"}
        dest = re.sub(r"(\.scores)?\.tsv$", ".manifest.json", a.out)
        if dest == a.out:
            dest = a.out + ".manifest.json"
        with open(dest, "w") as fh:
            json.dump(out_man, fh, indent=2, sort_keys=True, default=str)
    print(f"{os.path.basename(a.scores)}: {len(geo)} unreadable genes ({'log = geometry' if a.log else 'geometry'}), "
          f"{sum(p['pairs'] for p in per.values())} pairs zeroed, "
          f"{sum(p['pairs_in_window_before'] for p in per.values())} of them were in the window")
    for g, p in sorted(per.items(), key=lambda kv: kv[1]["nearest_tss_bp"]):
        print(f"  {p['name']:<9} {g}  nearest TSS {p['nearest_tss_bp']:>7,} bp from the exon centroid "
              f"(half span {half:,})  {p['pairs']} pairs, {p['pairs_in_window_before']} in window")
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except S.ConfigError as exc:
        raise SystemExit(f"error: {exc}") from None
