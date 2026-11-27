#!/usr/bin/env python3
"""
tests/test_lean_alphagenome.py -- the lean AlphaGenome gradient (addons/backend_alphagenome_lean.py) is the full one.

    python3 tests/test_lean_alphagenome.py        # AlphaGenome environment (torch); CPU, no weights file, a few minutes

LeanAlphaGenomeBackend is built through its own __init__, on the port's architecture with random weights over a 16 kb
window, and run with small tiles so that every phase works in pieces: two no-grad encoder tiles, two gradient tiles,
four attention query chunks, and a readout of two TSS windows 8 kb apart, decoded as two regions. Checks:
  - plan_regions (addons/regions.py) equals the per-position specification (plan_by_loop) on random sorted position
    sets, and refuses a region length below 1 bp;
  - the lean gradient equals the parent's full autograd gradient on the same backend, through the engine's own gene
    scalar (both pass the scalar gate);
  - the check has teeth: without the encoder halo the lean gradient is wrong, and the comparison says so.
"""
import dataclasses
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(ROOT, "addons"), ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import numpy as np                                      # noqa: E402

import regions                                          # noqa: E402

FAILED = []
RTOL = 1e-4        # of the largest gradient entry; fp32 summation order alone stays below 1e-5 here


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        FAILED.append(name)


def plan_by_loop(pos, L, dec_halo, max_region):
    """The specification: extend a region position by position while the next one is within two halos of the last
    and within max_region of the first."""
    out, i = [], 0
    while i < len(pos):
        j = i
        while j + 1 < len(pos) and pos[j + 1] - pos[j] <= 2 * dec_halo and pos[j + 1] - pos[i] < max_region:
            j += 1
        lo, hi = int(pos[i]) // 128 * 128, -(-(int(pos[j]) + 1) // 128) * 128
        out.append((max(0, lo - dec_halo), min(L, hi + dec_halo), lo, hi, pos[i:j + 1]))
        i = j + 1
    return out


def check_plan_regions():
    rng, L, bad = np.random.RandomState(0), 1 << 20, 0
    for t in range(600):
        if t % 2:          # clusters of 384 bp readout windows, as a TSS-set readout makes
            c = rng.randint(0, L - 384, size=rng.randint(1, 12))
            pos = np.unique(np.concatenate([cc + np.arange(384) for cc in c]))
        else:
            pos = np.sort(rng.randint(0, L, size=rng.randint(0, 300)))
        for dh, mr in ((regions.DEC_HALO, regions.MAX_REGION), (64, 1000)):
            fast, spec = regions.plan_regions(pos, L, dh, mr), plan_by_loop(pos, L, dh, mr)
            bad += not (len(fast) == len(spec) and all(a[:4] == b[:4] and np.array_equal(a[4], b[4])
                                                       for a, b in zip(fast, spec)))
    check("plan_regions equals the per-position specification on 1,200 plans", bad == 0, f"{bad} differ")
    try:
        regions.plan_regions([0, 5], L, 64, 0)
        refused = False
    except ValueError:
        refused = True
    check("plan_regions refuses max_region 0", refused)


def random_port(cls, path, dtype_policy=None, device=None, **kw):
    """AlphaGenome.from_pretrained without a weights file: the same modules, random weights."""
    import torch
    torch.manual_seed(0)
    m = cls(dtype_policy=dtype_policy, **kw)
    for h in m.heads.values():
        if hasattr(h, "track_means"):            # zeros until weights load, which would zero every prediction
            h.track_means.uniform_(0.5, 2.0)
    return m.to(device or "cpu")


def main():
    check_plan_regions()
    import torch
    import alphagenome_pytorch
    import score                                            # noqa: F401  the add-ons, as a score.py run has them
    import score_eg as S
    import backend_alphagenome_lean as BL

    torch.set_num_threads(min(8, torch.get_num_threads()))
    alphagenome_pytorch.AlphaGenome.from_pretrained = classmethod(random_port)
    L = 1 << 14
    meta = dataclasses.replace(S.MODEL_META["alphagenome"], seq_len=L, n_bins=L)
    arm = os.path.join(ROOT, "configs", "preprint", "gschwind-t1-ag-gm-alltss-all.yaml")      # AlphaGenome, every TSS
    theta = S.fill_defaults(S.load_config(arm))
    S.validate(theta)
    rho = S.resolve(theta, meta)
    c = 1_000_000
    gene = S.Gene(gid="GLEAN", chrom="chrS", strand="+", provided_tss=c, gencode_tss=(c - 4000, c + 4000),
                  exons=((c - 4000, c - 3000), (c + 3000, c + 4000)))
    w = S.window_at(c, L)
    scalar = S.gene_scalar_fn(gene, w, theta, rho)
    x = np.eye(4)[np.random.RandomState(1).randint(0, 4, size=L)]
    BL.TILE_A, BL.TILE_C, BL.Q_CHUNK = 1 << 13, 1 << 13, 32

    b = BL.LeanAlphaGenomeBackend(meta, theta, device="cpu", weights=os.path.abspath(__file__))
    runs = {}
    for mode in ("full", "lean"):
        b.grad_mode = mode
        t = time.time()
        runs[mode] = b.scalar_gradient(x, 1, scalar)
        print(f"       {mode}: {time.time() - t:.0f} s", flush=True)
    g_full, g_lean = runs["full"], runs["lean"]
    scale = float(np.abs(g_full).max())
    rel = float(np.abs(g_lean - g_full).max()) / max(scale, 1e-30)
    st = b._lean_stats
    check("the lean path ran in pieces", st["lean_genes"] == 1 and st["full_genes"] == 1 and st["lean_regions"] == 2,
          f"{st}")
    check("the gradient is not trivially zero", scale > 0 and np.count_nonzero(g_full) > L, f"max |g| {scale:.3e}")
    check(f"lean gradient == full gradient to {RTOL:g} of the largest entry", rel <= RTOL, f"{rel:.2e}")

    halo, BL.ENC_HALO = BL.ENC_HALO, 0
    try:
        rel_bad = float(np.abs(b.scalar_gradient(x, 1, scalar) - g_full).max()) / max(scale, 1e-30)
    finally:
        BL.ENC_HALO = halo
    check("without the encoder halo the lean gradient differs", rel_bad > 10 * RTOL, f"{rel_bad:.2e}")
    print(f"\n{'ALL PASS' if not FAILED else 'FAILED: ' + '; '.join(FAILED)}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
