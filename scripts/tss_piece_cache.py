#!/usr/bin/env python3
"""tss_piece_cache.py -- each TSS piece of the screen genes (rule: tss_piece_lib.py) with its readout spans and, unless
--spans-only, its predicted CAGE in both cell types: one forward per piece and replicate.

    python3 scripts/tss_piece_cache.py --k562-config configs/preprint/gschwind-t1-ag-cage-mane.yaml \
        --nha-config configs/preprint/green-t1-ag-cage-mane.yaml --fasta hg38.fa --shard 0/8 --out cache/shard0.tsv
    python3 scripts/tss_piece_cache.py --k562-config configs/preprint/gschwind-t1-enf-cage-mane.yaml \
        --nha-config configs/preprint/green-t1-enf-cage-mane.yaml --spans-only --out cache/shard0.tsv

The predicted route runs in the model's environment (requirements-<model>.txt) with its weights and, for whole
screens, a GPU. --spans-only runs in the base environment and needs no FASTA: it writes the spans the measured route
counts FANTOM5 tags over (tss_piece_measured.py), with blank values.
Writes the cache shard (one row per gene, piece and replicate) and its manifest, which tss_piece_anchors.py requires
(--manifest; default: --out with .tsv replaced by .manifest.json).

Genes are the union of both configs' screens, one computation per (gene id, MANE TSS). A piece's value in a cell type is
score_eg.gene_scalar_fn of the gene with gencode_tss = the piece's members (tss_piece_lib.arm_theta) on the forward at
window_at(representative, L); k562_span / astro_span are the genomic spans of the bins read, *_strands the strand the
used tracks carry. Both cell types come from one forward. Gates, which stop the run on failure: the first piece of each
AlphaGenome shard and every piece of the first --gate-genes genes are re-read through the engine's own forward
(AlphaGenome: bit for bit, through each cell type's own backend; other models: the direct union sum, to 1e-9).
Non-finite values stop the run; TF32 stays off.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tss_piece_lib as P  # noqa: E402
S = P.S

FIELDS = ["gene_id", "chrom", "strand", "mane", "piece", "n_pieces", "members", "rep", "rep_is_mane", "model",
          "replicate", "window_start", "k562_value", "astro_value", "k562_span", "astro_span", "k562_strands",
          "astro_strands", "screens"]


def track_list(rho, gene_strand):
    return [t for t, st in zip(rho.tracks, rho.track_strands) if (not rho.strand_mask_on) or st in (None, gene_strand)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k562-config", required=True, help="the K562 parent config (screen genes tagged gschwind)")
    ap.add_argument("--nha-config", required=True, help="the NHA parent config of the same model (tagged green)")
    ap.add_argument("--fasta", help="hg38 FASTA (not with --spans-only)")
    ap.add_argument("--shard", default="0/1", help="i/n: the i-th of n interleaved gene shards")
    ap.add_argument("--out", required=True, help="the cache shard to write (.tsv)")
    ap.add_argument("--manifest", help="default: <out> with .tsv replaced by .manifest.json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gate-genes", type=int, default=0, help="check every piece of the first N genes")
    ap.add_argument("--spans-only", action="store_true", help="no model: spans only, values blank")
    a = ap.parse_args(argv)
    real = not a.spans_only
    if real and not a.fasta:
        ap.error("--fasta is required unless --spans-only")
    if not a.out.endswith(".tsv"):
        ap.error("--out must end in .tsv: tss_piece_anchors.py reads <cache-dir>/*.tsv")
    manifest = a.manifest or a.out[:-4] + ".manifest.json"
    for path in (a.out, manifest):      # made now, so an unwritable folder stops the run before its forwards
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    t0 = time.time()
    prec = P.pin_fp32() if real else {"tf32_pinned_off": None}
    if real:
        S.set_reference(a.fasta)
    th_k, genes_k = P.screen_genes(a.k562_config)
    th_n, genes_n = P.screen_genes(a.nha_config)
    for k in ("model", "gencode", "track_agg", "replicates", "inverse_transform", "tss_width", "strand_mask"):
        if th_k[k] != th_n[k]:
            raise SystemExit(f"the two configs differ in {k}: {th_k[k]!r} vs {th_n[k]!r}")
    model, R = th_k["model"], int(th_k["replicates"])
    genes, screens = {}, {}
    for tag, gs in (("gschwind", genes_k), ("green", genes_n)):
        for gid, g in gs.items():
            # a gene whose two screens carry different MANE TSSs is computed once per MANE TSS
            key = (gid, g.provided_tss)
            h = genes.setdefault(key, g)
            if (h.chrom, h.strand, tuple(h.gencode_tss)) != (g.chrom, g.strand, tuple(g.gencode_tss)):
                raise SystemExit(f"{gid}: the two screens resolve its strand or TSSs differently")
            screens.setdefault(key, []).append(tag)
    i, n = (int(x) for x in a.shard.split("/"))
    mine = [key for j, key in enumerate(sorted(genes)) if j % n == i]
    meta = S.MODEL_META[model]
    backend = bn = None
    is_ag = model == "alphagenome"
    if real:
        # tss_major adds the astrocyte CAGE tracks to Borzoi's narrow forward, so one forward serves both cell types
        # (checked below); the other models compute every track anyway.
        theta = dict(th_k, tss_major=True, tss_major_assay="cage", tss_major_cell_type="astrocytes")
        S.validate(theta)
        backend = S.make_backend(theta, "real", device=a.device, fasta=a.fasta)
        meta = backend.meta
        if model == "borzoi":
            narrow = set(backend.provenance()["narrow_tracks"])
            for cell in P.CELLS:
                need = set(meta.tracks[("cage", cell)])
                if not need <= narrow:
                    raise SystemExit(f"Borzoi backend's narrow_tracks lack {cell} CAGE tracks {sorted(need - narrow)}")
        if is_ag:
            import torch
            from backend_alphagenome import ABSOLUTE_TRACKS
            cols = {c: torch.as_tensor(ABSOLUTE_TRACKS[("cage", c)], dtype=torch.long, device=backend._cols.device)
                    for c in P.CELLS}
            # the astrocyte parent's own backend: the reference the AlphaGenome gate compares the gathered columns with
            bn = S.make_backend(dict(th_n, tss_major=True, tss_major_assay="cage", tss_major_cell_type="astrocytes"),
                                "real", device=a.device, fasta=a.fasta)
    base = {"k562": th_k, "astrocytes": th_n}

    def forward_cells(x, r):
        """{cell: y} for one replicate, as arrays gene_scalar_fn can read with that cell's rho."""
        if not is_ag:
            y = backend.forward(x, replicate=r)
            return {c: y for c in P.CELLS}
        # AlphaGenome: one predict at 1 bp, the columns of both cell types gathered from it
        with torch.no_grad():
            backend._check_replicate(r)
            out = backend.model.predict(backend._put(x), organism_index=0, heads=[backend.head_name], resolutions=[1])
            full = out[backend.head_name][1][0]
            ys = {c: full.index_select(1, cols[c]).float().cpu().numpy() for c in P.CELLS}
        del out, full
        backend.n_forward += 1
        return ys

    rows, n_fwd, gate_fwd, gate_s, n_pieces, checked = [], 0, 0, 0.0, 0, False
    for gi, key in enumerate(mine):
        g = genes[key]
        gid = g.gid
        pcs = P.make_pieces(g.gencode_tss)
        reps = [P.representative(m, g.provided_tss) for m in pcs]
        gate_gene = gi < a.gate_genes
        for pi, (members, rep) in enumerate(zip(pcs, reps)):
            n_pieces += 1
            sp = {c: P.piece_spans(g, members, rep, base[c], c, meta) for c in P.CELLS}
            w = sp["k562"][0]
            if real:
                x = S.one_hot(w, g, backend)
            for r in range(1, (R if real else 1) + 1):
                vals = {c: "" for c in P.CELLS}
                if real:
                    ys = forward_cells(x, r)
                    n_fwd += 1
                    for c in P.CELLS:
                        _w, bins, _ivs, _st, th_c, rho_c, gp = sp[c]
                        if is_ag and tuple(rho_c.tracks) != tuple(range(len(cols[c]))):
                            raise SystemExit(f"AlphaGenome {c}: resolved tracks {rho_c.tracks} are not the gathered "
                                             "columns")
                        v = float(S.gene_scalar_fn(gp, w, th_c, rho_c)(ys[c]))
                        if not np.isfinite(v):
                            raise SystemExit(f"non-finite piece value ({c}) {gid} piece {pi} replicate {r}: {v}")
                        vals[c] = repr(v)
                        if gate_gene or (is_ag and not checked):
                            tg = time.time()
                            if is_ag:
                                be = backend if c == "k562" else bn
                                y_ref = be.forward(x, replicate=r)
                                ref = float(S.gene_scalar_fn(gp, w, th_c, S.resolve(th_c, be.meta))(y_ref))
                                if ref != v:
                                    raise SystemExit(f"AlphaGenome {c} piece value {v!r} differs from "
                                                     f"backend.forward's {ref!r} ({gid} piece {pi})")
                            else:
                                z = backend.forward(x, replicate=r)[:, track_list(rho_c, g.strand)]
                                if th_c["inverse_transform"]:
                                    z = S.unsquash(z, rho_c)
                                man = float(sum(float(z[b].mean()) for b in bins))
                                if not np.isclose(man, v, rtol=1e-9, atol=0.0):
                                    raise SystemExit(f"cache value {v!r} != the direct union sum {man!r} "
                                                     f"({gid} piece {pi} {c})")
                            gate_fwd += 1
                            gate_s += time.time() - tg
                    checked = checked or is_ag
                rows.append({"gene_id": gid, "chrom": g.chrom, "strand": g.strand, "mane": g.provided_tss, "piece": pi,
                             "n_pieces": len(pcs), "members": ",".join(map(str, members)), "rep": rep,
                             "rep_is_mane": int(rep == g.provided_tss), "model": model, "replicate": r,
                             "window_start": w.start, "k562_value": vals["k562"], "astro_value": vals["astrocytes"],
                             "k562_span": P.ivs_text(sp["k562"][2]), "astro_span": P.ivs_text(sp["astrocytes"][2]),
                             "k562_strands": sp["k562"][3], "astro_strands": sp["astrocytes"][3],
                             "screens": "+".join(screens[key])})
        if gi % 25 == 0:
            print(f"[piece-cache] {model} shard {a.shard}: gene {gi + 1}/{len(mine)} ({gid}), {n_fwd} forwards, "
                  f"{time.time() - t0:.0f} s", flush=True)
    with open(a.out + ".part", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS, delimiter="\t")
        wr.writeheader()
        wr.writerows(rows)
    os.replace(a.out + ".part", a.out)
    man = {"what": "per-piece predicted CAGE cache (scripts/tss_piece_cache.py; rule scripts/tss_piece_lib.py)",
           "model": model, "configs": [a.k562_config, a.nha_config], "gencode": th_k["gencode"],
           "track_agg": th_k["track_agg"], "replicates": R, "inverse_transform": th_k["inverse_transform"],
           "shard": a.shard, "genes": len(mine), "genes_total": len(genes), "pieces": n_pieces, "forwards": n_fwd,
           "rows": len(rows), "gate_forwards": gate_fwd, "gate_seconds": round(gate_s, 1),
           "seconds": round(time.time() - t0, 1), "spans_only": bool(a.spans_only),
           "fasta": os.path.basename(a.fasta) if a.fasta else None, "precision": prec,
           "tf32_after_backends": P.tf32_flags() if real else None,
           "provenance": backend.provenance() if real and hasattr(backend, "provenance") else {}}
    with open(manifest, "w") as fh:
        json.dump(man, fh, indent=1, default=str)
    print(f"[piece-cache] done: {len(mine)} genes, {n_pieces} pieces, {n_fwd} forwards, {time.time() - t0:.0f} s",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
