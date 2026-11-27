#!/usr/bin/env python3
"""
check_map_mode.py -- a real-model check of map mode against the engine, on the CPU or a GPU.

    python tests/weights/check_map_mode.py --fasta hg38.fa --out-dir DIR [--gene ENSG...] [--device cuda]

The environment of e2gmap/requirements.txt, with ALPHAGENOME_PT_WEIGHTS. Per gene, four readouts (the K562 default
RNA-seq and CAGE readouts and the first other readout of each assay); activation checkpoints on unless
--no-checkpoints. It runs map mode's gene_registry and write_gene, then checks:
  1. the gradients and the scores of the two K562 readouts against the engine's screen-mode path
     (scalar_gradient + GRADIENT-MAP + reduce_pair, one forward pass per readout) in the same process: maximum
     relative difference and Spearman of the gradients, maximum relative difference of the scores;
  2. u from the piece signals equals readout/u;
  3. the field at the grid centres agrees with reduce_pair at those positions;
  4. the file has the datasets, shapes and types of a gene file (map_mode.gene_registry);
  5. the element activity: the seam's 128 bp heads (engine_seams._head128_at) against the model's own heads on the
     same embeddings (float32 round-off).
The last line is 'SMOKE PASS' or 'SMOKE FAIL'.
"""
import argparse
import dataclasses
import os
import sys
import time
import types

import numpy as np

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "e2gmap")
sys.path.insert(0, HERE)
import map_mode as MM                                    # noqa: E402
import score_eg as S                                     # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--gene", default=None, help="comma-separated genes; default: the smallest decoder crop on chr1")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-checkpoints", action="store_true")
    ap.add_argument("--limit", type=float, default=1e-4, help="limit on the relative differences of check 1")
    ap.add_argument("--out", help="summary JSON, written when every check passes")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    cfg = MM.load_cfg(MM.DEFAULT_CONFIG)
    cat = MM.readout_catalog(cfg, MM.track_metadata())
    plan = MM.Plan(cfg, "12:00:00", cat)
    mc = MM.Machine(types.SimpleNamespace(fasta=a.fasta, device=a.device), plan.th["rnaseq"], 4)
    ok = True
    for gene in (a.gene.split(",") if a.gene else [None]):
        ok &= one_gene(a, gene, cfg, cat, plan, mc)
    print("SMOKE", "PASS" if ok else "FAIL")
    if ok and a.out:
        import json
        json.dump(dict(passed=True, genes=a.gene, device=a.device, limit=a.limit), open(a.out, "w"))
    return 0 if ok else 1


def one_gene(a, gene, cfg, cat, plan, mc):
    import torch
    gi = (next(i for i, g in enumerate(plan.genes) if g.gid == gene) if gene else
          min((i for i, g in enumerate(plan.genes) if g.chrom == "chr1"), key=lambda i: plan.crop[i]))
    plan.ckpt[gi] = not a.no_checkpoints
    k562 = [j for j, r in enumerate(cat) if r["ontology"] == "EFO:0002067" and r.get("default", True)]   # one per assay
    other = [next(j for j, r in enumerate(cat) if r["assay"] == s and r["ontology"] != "EFO:0002067")
             for s in ("rnaseq", "cage")]
    small = [cat[j] for j in sorted(k562 + other)]
    g, w = plan.genes[gi], plan.windows[gi]
    print(f"gene {g.gid} {plan.symbol[g.gid]} {g.chrom}:{w.start} strand {g.strand} crop {plan.crop[gi]:,}; "
          f"readouts {[r['id'] for r in small]}", flush=True)
    rho = {k: S.resolve(t, plan.meta) for k, t in plan.th.items()}
    df = MM.track_metadata()
    t2 = {h: torch.as_tensor(sorted(int(t) for t in df[(df.output_type == h) & df.ontology_curie.notna()].track_index),
                             device=mc.be.device) for h in cfg["map"]["tier2_heads"]}
    thk = (dict(plan.th["rnaseq"], abs_map=True, normalise="none"), dict(plan.th["rnaseq"], abs_map=False, normalise="none"))
    seam, head_at = {}, mc.be.head_at

    def head_at_compared(emb, name, cols, resolution=1):             # check 5, on the forward gene_registry runs
        y = head_at(emb, name, cols, resolution)
        if resolution == 128:
            ref = mc.be.model.heads[name]({128: emb}, torch.tensor([0], device=emb.device))[128][0][:, cols]
            seam[name] = float((y - ref).abs().max() / ref.abs().max())
        return y
    mc.be.head_at = head_at_compared
    t0 = time.time()
    try:
        out, attrs, truth, _ = MM.gene_registry(mc, plan, gi, rho, t2, thk, small, {0, 1, 2, 3})
    finally:
        del mc.be.head_at
    print(f"gene_registry {time.time() - t0:.0f} s: {attrs}", flush=True)
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, f"{g.gid}.h5")
    MM.write_gene(path, out, dict(attrs, gene_id=g.gid))
    ok = True

    # 1. K562 gradients and scores against the engine's screen-mode path
    rows = out["pairs/element"]
    enhs = [plan.E.enhancer(i) for i in rows]
    x = S.one_hot(w, g, mc.be)
    ref = np.argmax(x, axis=1)
    for assay in ("rnaseq", "cage"):
        j = next(k for k, r in enumerate(small) if r["ontology"] == "EFO:0002067" and r["assay"] == assay)
        if small[j]["id"] not in truth:                   # the readout is outside the window
            nan_ok = bool(np.isnan(out["readout/u"][j]) and np.isnan(out["pairs/score"][:, j, :]).all())
            print(f"1. {assay} K562: readout outside the window; u and scores NaN: {nan_ok}", flush=True)
            ok &= nan_ok
            continue
        th = plan.th[assay]
        mc.be.set_checkpointing(True)
        mc.be.key, mc.be.head_name = (assay, "k562"), {"rnaseq": "rna_seq", "cage": "cage"}[assay]
        import backend_alphagenome as BA
        absolute = list(BA.ABSOLUTE_TRACKS[mc.be.key])
        if tuple(rho[assay].tracks) != tuple(range(len(absolute))):
            raise SystemExit(f"{mc.be.key}: the engine's track positions are not 0..{len(absolute) - 1}")
        mc.be._cols = torch.as_tensor(absolute, dtype=torch.long, device=mc.be.device)
        tp, tm = small[j]["tracks"]["+"][0], small[j]["tracks"]["-"][0]       # the engine reads the readout's track
        one = dataclasses.replace(rho[assay], **(dict(tracks=(absolute.index(tp),), track_strands=(None,)) if tp == tm else
                                                 dict(tracks=(absolute.index(tp), absolute.index(tm)),
                                                      track_strands=("+", "-"))))
        sf = S.gene_scalar_fn(g, w, th, one)
        G = mc.be.scalar_gradient(x, 1, sf)
        Gm = truth[small[j]["id"]]
        g_rel = float(np.abs(Gm - G).max() / np.abs(G).max())
        a1, b1 = Gm.ravel()[::7], G.ravel()[::7]
        r1, r2 = np.argsort(np.argsort(a1)), np.argsort(np.argsort(b1))
        g_sp = float(np.corrcoef(r1, r2)[0, 1])
        print(f"1. {assay} K562 gradient: max-rel {g_rel:.2e}, Spearman {g_sp:.7f}", flush=True)
        ok &= g_rel <= a.limit and g_sp >= 0.99999
        C = mc.signed_map(G, ref, th)
        pm = S.PostMapCache()
        eng = np.array([S.reduce_pair(C, e, w, thk[0], 1, cache=pm) for e in enhs])
        got = out["pairs/score"][:, j, 0]
        rel = float(np.abs(got - eng).max() / np.abs(eng).max())
        du = abs(float(mc.be._last_u) - float(out["readout/u"][j]))
        print(f"1. {assay} K562: scores max-rel {rel:.2e}; u engine {mc.be._last_u:.6f} map {out['readout/u'][j]:.6f} "
              f"(diff {du:.1e})", flush=True)
        ok &= rel <= a.limit and du < 1e-4

    # 2. u from the piece signals
    for assay, ds in (("rnaseq", "readout/exon_track_signal"), ("cage", "readout/tss_track_signal")):
        want = sorted({t for r in small if r["assay"] == assay for t in r["tracks"][g.strand]})
        s = out[ds].astype(np.float64)
        for j, r in enumerate(small):
            if r["assay"] != assay or not np.isfinite(out["readout/u"][j]):
                continue
            cols = [want.index(t) for t in r["tracks"][g.strand]]
            u2 = np.log2(s[:, cols].mean(axis=1).sum() + S.FROZEN_PSEUDOCOUNT + S.LOG_EPS)
            rel = abs(2 ** u2 - 2 ** float(out["readout/u"][j])) / 2 ** float(out["readout/u"][j])
            print(f"2. {r['id']}: 2^u from pieces vs readout/u rel {rel:.1e}", flush=True)
            ok &= rel < 1e-5

    # 3. the field against reduce_pair at the grid centres nearest some element midpoints
    j = 0
    G = truth[small[j]["id"]]
    C = mc.signed_map(G, ref, thk[0])
    pm = S.PostMapCache()
    worst = 0.0
    for b in np.linspace(20, len(mc.field.c) - 21, 50).astype(int):
        e = S.Enhancer(chrom=g.chrom, start=int(w.start + mc.field.c[b]), end=int(w.start + mc.field.c[b] + 1), eid="c")
        for k in (0, 1):
            ref_s = S.reduce_pair(C, e, w, thk[k], 1, cache=pm)
            worst = max(worst, abs(float(out["grad/field"][j, k, b]) - ref_s) / max(abs(ref_s), 1e-30))
    print(f"3. field vs reduce_pair at 50 grid centres: max rel {worst:.1e}", flush=True)
    ok &= worst < 1e-6

    # 4. the gene file's datasets
    import h5py
    with h5py.File(path) as f:
        R = len(small)
        need = {"readout/u": (R,), "grad/divisors": (R, 10), "grad/field": (R, 2, plan.L // MM.GRID),
                "pairs/score": (len(rows), R, 2), "pairs/element": (len(rows),), "pairs/mid": (len(rows),)}
        for k, shp in need.items():
            good = k in f and f[k].shape == shp and f[k].dtype in (np.float32, np.int32)
            print(f"4. {k}: {'ok' if good else 'BAD'} {f[k].shape if k in f else None} {f[k].dtype if k in f else ''}")
            ok &= good
        print(f"4. datasets: {sorted(f.keys())}; groups: {[(k, sorted(f[k].keys())) for k in f]}")

    # 5. the element activity's heads
    print(f"5. element activity, seam vs the model's 128 bp heads: max rel {seam}", flush=True)
    ok &= sorted(seam) == sorted(cfg["map"]["tier2_heads"]) and max(seam.values()) < 1e-5
    return ok


if __name__ == "__main__":
    sys.exit(main())
