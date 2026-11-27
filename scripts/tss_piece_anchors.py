#!/usr/bin/env python3
"""tss_piece_anchors.py -- the major-TSS anchor tables of data/anchors/ (rule: tss_piece_lib.py), from the predicted
piece cache or from the measured FANTOM5 table: one table per screen and cell type. CPU only.

    python3 scripts/tss_piece_cache.py --k562-config K --nha-config N --spans-only --out cache/shard0.tsv
    python3 scripts/tss_piece_measured.py --cache-dir cache --ctss-dir fantom5_ctss --out measured.tsv.gz
    python3 scripts/tss_piece_anchors.py --source measured --cache-dir cache --measured measured.tsv.gz \
        --k562-config K --nha-config N --check

The measured route (above) needs no model. The predicted route reads the values of a full tss_piece_cache.py run (the
model's weights; a GPU for whole screens) with --source predicted and no --measured. K and N are the model's CAGE
configs at the MANE TSS, the parents of the shipped tables:
  enformer      configs/preprint/gschwind-t1-enf-cage-mane.yaml, configs/preprint/green-t1-enf-cage-mane.yaml
  borzoi        configs/preprint/gschwind-t1-brz-cage-mane-none-rafter.yaml,
                configs/preprint/green-t1-brz-cage-mane.yaml
  alphagenome   configs/preprint/gschwind-t1-ag-cage-mane.yaml, configs/preprint/green-t1-ag-cage-mane.yaml

A piece's value: predicted, the mean over the model's replicates (Borzoi's 4, each in coverage space because the arm's
inverse_transform is on); measured, the pooled FANTOM5 CPM over the same spans, which are checked against the cache.
Writes <model>.<pred|meas>.major_tss.<gschwind|green>.<k562|astrocytes>.tsv.gz into --out-dir, each with a sidecar
<file>.json (counts of genes, pieces, fallbacks, ties and agreement with MANE; the inputs' SHA-256). --check writes
nothing: it compares each table with data/anchors/<file> (or the one in --out-dir) and exits 1 on any difference.

COLUMNS: gene_key, chrom, major_tss (the anchor), value (the winning piece's, 6 significant digits), n_candidate_tss
(the gene's pieces), tss_span_bp (first to last TSS), offset_from_5p_bp (the anchor's distance from the gene's 5'-most
TSS, strand-aware). The `#!` line is what score_eg.validate_anchors checks against a run (--anchors).
"""
import argparse
import csv
import glob
import gzip
import hashlib
import io
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import builder_lib as B  # noqa: E402  --check and the table writes
import tss_piece_lib as P  # noqa: E402
S = P.S
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAGS = (("gschwind", "k562"), ("green", "astrocytes"))     # (screen tag of the cache, cell type), as tss_piece_cache.py
CHECKPOINT = {"enformer": "enformer-official-rough"}       # the `#!` model token is <model>:<checkpoint>


def sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def load_cache(cache_dir):
    """{(gene_id, mane): {"chrom", "strand", "screens", "pieces": {idx: {"members", "rep", "span", "vals":
    {replicate: (k562, astro)}}}}} and the shard manifests."""
    out = {}
    for path in sorted(glob.glob(os.path.join(cache_dir, "*.tsv"))):
        with open(path) as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                e = out.setdefault((r["gene_id"], int(r["mane"])), {"chrom": r["chrom"], "strand": r["strand"],
                                                                    "screens": set(r["screens"].split("+")),
                                                                    "pieces": {}})
                p = e["pieces"].setdefault(int(r["piece"]), {"members": [int(x) for x in r["members"].split(",")],
                                                             "rep": int(r["rep"]), "vals": {}})
                rp = int(r["replicate"])
                if rp in p["vals"]:
                    raise SystemExit(f"{path}: {r['gene_id']} piece {r['piece']} replicate {rp} twice "
                                     "(overlapping shards?)")
                if r["k562_value"] != "":
                    p["vals"][rp] = (float(r["k562_value"]), float(r["astro_value"]))
                p["span"] = (r["k562_span"], r["astro_span"])
    mans = []
    for path in sorted(glob.glob(os.path.join(cache_dir, "*.manifest.json"))):
        with open(path) as fh:
            mans.append(json.load(fh))
    return out, mans


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, choices=("predicted", "measured"))
    ap.add_argument("--cache-dir", required=True, help="the cache shards and their manifests (tss_piece_cache.py)")
    ap.add_argument("--measured", help="the measured table (tss_piece_measured.py; with --source measured)")
    ap.add_argument("--k562-config", required=True)
    ap.add_argument("--nha-config", required=True)
    ap.add_argument("--out-dir", help="where to write the tables (with --check: the tables to compare with)")
    ap.add_argument("--check", action="store_true", help="compare with data/anchors/ (or --out-dir); write nothing")
    a = ap.parse_args(argv)
    if (a.source == "measured") != bool(a.measured):
        ap.error("--measured goes with --source measured, and only with it")
    if not (a.check or a.out_dir):
        ap.error("give --out-dir or --check")
    cfg = {"gschwind": a.k562_config, "green": a.nha_config}
    screens = {}
    for tag, c in cfg.items():
        th = S.fill_defaults(S.load_config(c))
        S.validate(th)
        screens[tag] = (th, {g.gid: g for _e, g in S.load_screen(th)})
    th0 = screens["gschwind"][0]
    model, R = th0["model"], int(th0["replicates"])
    if screens["green"][0]["model"] != model:
        raise SystemExit(f"the two configs name different models: {model}, {screens['green'][0]['model']}")
    if model == "borzoi" and (R != 4 or not th0["inverse_transform"]):
        raise SystemExit("Borzoi's rule is the mean of its 4 replicates in coverage space: needs replicates 4 and "
                         "inverse_transform")
    cache, mans = load_cache(a.cache_dir)
    if not mans:
        raise SystemExit(f"no cache manifests in {a.cache_dir}")
    for m in mans:
        if m["model"] != model or m["gencode"] != th0["gencode"]:
            raise SystemExit(f"a cache manifest disagrees with the config: {m['model']} {m['gencode']}")
    ns = {int(m["shard"].split("/")[1]) for m in mans}
    ids = sorted(int(m["shard"].split("/")[0]) for m in mans)
    if len(ns) != 1 or ids != list(range(next(iter(ns)))):
        raise SystemExit(f"shard manifests: counts {sorted(ns)}, ids {ids}")
    if sum(m["pieces"] for m in mans) != sum(len(e["pieces"]) for e in cache.values()) or \
            sum(m["genes"] for m in mans) != mans[0]["genes_total"] or any(m["replicates"] != R for m in mans):
        raise SystemExit("shard manifests do not add up to the cache (pieces, genes, replicates)")
    meas = {}
    if a.source == "predicted":
        bad = [m["shard"] for m in mans if m.get("spans_only") or any(
            (m.get("tf32_after_backends") or {}).get(k) is not False
            for k in ("cudnn.allow_tf32", "cuda.matmul.allow_tf32"))]
        if bad:
            raise SystemExit(f"predicted source: shards {bad} are spans-only or do not record TF32 off")
        for e in cache.values():
            for p in e["pieces"].values():
                if set(p["vals"]) != set(range(1, R + 1)):
                    raise SystemExit("a piece lacks a replicate's value")
    else:
        with gzip.open(a.measured, "rt") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                meas[(r["gene_id"], int(r["mane"]), int(r["piece"]), r["cell"])] = (float(r["value"]), r["span"])
    ab = "pred" if a.source == "predicted" else "meas"
    differ = 0
    for tag, cell in TAGS:
        th, genes = screens[tag]
        ci = 0 if cell == "k562" else 1
        name = f"{model}.{ab}.major_tss.{tag}.{cell}.tsv.gz"
        st = defaultdict(int)
        rows = []
        for gid, g in sorted(genes.items()):
            e = cache.get((gid, g.provided_tss))
            if e is None or tag not in e["screens"]:
                raise SystemExit(f"{tag}: gene {gid} (MANE {g.provided_tss}) is not in the cache")
            idx = sorted(e["pieces"])
            pcs = [e["pieces"][i]["members"] for i in idx]
            reps = [e["pieces"][i]["rep"] for i in idx]
            if a.source == "predicted":
                vals = [float(np.mean([e["pieces"][i]["vals"][r][ci] for r in range(1, R + 1)])) for i in idx]
            else:
                vals = []
                for i in idx:
                    v, spn = meas[(gid, g.provided_tss, i, cell)]
                    if spn != e["pieces"][i]["span"][ci]:
                        raise SystemExit(f"{gid} piece {i}: the measured span {spn} is not the cache's "
                                         f"{e['pieces'][i]['span'][ci]}")
                    vals.append(v)
            win, fl = P.choose(vals, reps, pcs, g.provided_tss)
            anchor = reps[win]
            st["genes"] += 1
            st["pieces"] += len(pcs)
            st["fallback_all_zero"] += fl["fallback"]
            st["exact_ties"] += fl["exact_tie"]
            st["near_ties"] += fl["near_tie"]
            dist = abs(anchor - g.provided_tss)
            st["same_as_mane" if dist == 0 else "within_50bp" if dist <= 50 else "over_1kb" if dist > 1000
               else "50bp_to_1kb"] += 1
            ts = sorted(t for m in pcs for t in m)
            rows.append({"gene_key": gid, "chrom": e["chrom"], "major_tss": anchor, "value": f"{vals[win]:.6g}",
                         "n_candidate_tss": len(pcs), "tss_span_bp": ts[-1] - ts[0],
                         "offset_from_5p_bp": abs(anchor - (ts[0] if e["strand"] == "+" else ts[-1]))})
        # use_tf_gamma: only an Enformer run compares it with its own (score_eg.validate_anchors), and Enformer always
        # runs with it on (score_eg.FROZEN_USE_TF_GAMMA); every table records true, so --check rebuilds shipped ones.
        fields = {"model": f"{model}:{CHECKPOINT.get(model, model)}", "gencode": th["gencode"],
                  "tss_major_assay": "cage", "cell_type": cell, "screen": tag, "track_agg": th["track_agg"],
                  "use_tf_gamma": "true", "source": a.source, "rule": "piece384-merge-argmax-mane-tiebreak",
                  "build": "hg38"}
        what = "the mean predicted piece value" if a.source == "predicted" else "the pooled FANTOM5 CPM of the piece"
        buf = io.StringIO()
        buf.write("#! " + "  ".join(f"{k}={v}" for k, v in fields.items()) + "\n")
        buf.write(f"# MAJOR-TSS ({model}, {cell} CAGE, {a.source}; `value` = {what}); anchor = the winning TSS piece's "
                  f"representative; pieces = GENCODE {th['gencode']} transcript 5' ends chained at <= 384 bp "
                  "(scripts/tss_piece_lib.py).\n")
        w = csv.DictWriter(buf, fieldnames=list(rows[0]), delimiter="\t")      # csv's CRLF rows, as data/anchors/ holds
        w.writeheader()
        w.writerows(rows)
        text = buf.getvalue().encode()
        print(f"{model} {cell} {a.source}: {dict(st)}")
        out = os.path.join(a.out_dir, name) if a.out_dir else None
        differ += B.check_or_write(text, out, a.check, os.path.join(ROOT, "data", "anchors", name))
        if a.check:
            continue
        side = {"file": name, "sha256": sha(out), "rule": fields["rule"], "source": a.source, "model": model,
                "cell": cell, "screen": tag, "stats": dict(st), "near_tie_rel": P.NEAR_TIE,
                "cache_dir": os.path.basename(os.path.abspath(a.cache_dir)), "cache_shards": len(mans),
                "cache_sha256": {os.path.basename(p): sha(p)
                                 for p in sorted(glob.glob(os.path.join(a.cache_dir, "*.tsv")))},
                "measured_sha256": sha(a.measured) if a.measured else None}
        with open(out + ".json", "w") as fh:
            json.dump(side, fh, indent=1)
    return 1 if differ else 0


if __name__ == "__main__":
    raise SystemExit(main())
