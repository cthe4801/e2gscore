#!/usr/bin/env python3
"""check_ism_fast_ntv3.py -- the gate for ism_fast_ntv3: cached NTv3 ISM against the original loop, on real genes.

    NTV3_WEIGHTS=<root> python tests/weights/check_ism_fast_ntv3.py --fasta <soft-masked hg38> [--device cuda]

For each of the four NTv3 ISM configs of the preprint (K562 / NHA x CAGE@TSS / RNA-seq@exons; K562 CAGE@TSS also at
seed 1, the second five of its ten draws) it takes real genes and pairs from the screen table, including, per screen,
the pair whose lesion lies closest to an encoder tile boundary (so the edit changes two tiles' inputs), and runs
`score_eg.ism_map` twice in one process on one backend: once through the original loop (`ism_fast._ORIG`, which calls
backend_ntv3.forward for every shuffle) and once through NTv3ISMSession. PASS = the wild-type scalar and every draw
equal (==). The original loop is also run twice on one gene, to show whether the original reproduces itself. Prints
seconds per model call for both paths.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (os.path.join(HERE, "addons"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import score  # noqa: E402,F401  registers every add-on, as a score.py run does
import score_eg as S  # noqa: E402
import ism_fast  # noqa: E402
import ism_fast_ntv3  # noqa: E402,F401

CONFIGS = [("gschwind-ism-ntv3-st-cage-mane", {}), ("gschwind-ism-ntv3-st-cage-mane", {"seed": 1}),
           ("gschwind-ism-ntv3-gm-rna", {}), ("green-ism-ntv3-st-cage-mane", {}), ("green-ism-ntv3-gm-rna", {})]
#: --alltss: the CAGE@every TSS arms (readout = the union of 384-bp windows at every transcript start, so the kept
#: decoder regions are several per gene), through the readout score.py registers (addons/readout_tss_set.py)
CONFIGS_ALLTSS = [("gschwind-ism-ntv3-gm-alltss-all", {}), ("green-ism-ntv3-gm-alltss-all", {})]
N_GENES, MAX_PAIRS = 2, 3          # per config: the first N_GENES genes (sorted ids) with >= 2 pairs inside the window
FAILED = []


def in_window(gene, enhs, w):
    return [e for e in enhs if 0 <= e.mid() - w.start < w.length]


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        FAILED.append(name)


def run(fn, gene, enhs, w, theta, rho, backend):
    torch = backend._torch
    sync = torch.cuda.synchronize if str(backend.device).startswith("cuda") else (lambda: None)   # timings
    a = S.augmentations(theta, gene.gid)[0]
    n0 = backend.n_forward
    sync()
    t = time.time()
    with S.augmented_frame(a):
        D, u = fn(gene, enhs, w, 1, a, theta, rho, backend)
    sync()
    return D, u, time.time() - t, backend.n_forward - n0


def boundary_pair(by_gene, theta, rho, backend, tile, halo):
    """(gene id, enhancer) whose 2 kb lesion meets two encoder tiles' inputs, nearest a tile boundary."""
    best = None
    for gid, (g, enhs) in by_gene.items():
        w = S.anchor_windows(None, g, theta, rho, backend)[0]
        for e in enhs:
            m0 = e.mid() - w.start
            if not 0 <= m0 < w.length:
                continue
            p, q = max(0, m0 - theta["ism_window"] // 2), min(w.length, m0 + theta["ism_window"] // 2)
            if p < tile or q > w.length - tile:
                continue
            d = min(abs(p - round(p / tile) * tile), abs(q - round(q / tile) * tile))
            n_tiles = sum(1 for s in range(0, w.length, tile) if max(0, s - halo) < q and p < min(w.length, s + tile + halo))
            if n_tiles >= 2 and (best is None or d < best[0]):
                best = (d, gid, e)
    return best


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--configs", default="", help="only configs whose name starts with this (e.g. gschwind)")
    ap.add_argument("--alltss", action="store_true", help="the CAGE@every TSS configs (CONFIGS_ALLTSS) instead")
    a = ap.parse_args()
    S.set_reference(a.fasta)
    t_orig = t_fast = n_orig = n_fast = 0.0
    repro_done = False
    for name, ov in (CONFIGS_ALLTSS if a.alltss else CONFIGS):
        if not name.startswith(a.configs):
            continue
        theta = S.fill_defaults(S.load_config(os.path.join(HERE, "configs", "preprint", name + ".yaml")))
        theta.update(ov)
        S.validate(theta)
        rho = S.resolve(theta)
        table = S.build_pair_table(S.load_screen(theta), theta)
        by_gene = {}
        for e, g in table:
            by_gene.setdefault(g.gid, (g, []))[1].append(e)
        backend = S.make_backend(theta, "real", device=a.device, fasta=a.fasta)
        S.check_backend(theta, backend)
        eng = backend.engine
        todo = []
        for gid in sorted(by_gene):
            g, enhs = by_gene[gid]
            inw = in_window(g, enhs, S.anchor_windows(None, g, theta, rho, backend)[0])
            if len(inw) >= 2:
                todo.append((gid, inw[:MAX_PAIRS]))
            if len(todo) == N_GENES:
                break
        bp = boundary_pair(by_gene, theta, rho, backend, eng.tile_a, eng.enc_halo)
        if bp:
            todo.append((bp[1], [bp[2]]))
        # the pair nearest its TSS: its lesion lies in the encoder tile (and usually the decoder region) that feeds the
        # readout, so the cached U-Net skips of a kept region are rewritten, not reused
        near = min(((abs(e.mid() - g.provided_tss), gid, e) for gid, (g, enhs) in by_gene.items() for e in enhs),
                   key=lambda t: t[0])
        todo.append((near[1], [near[2]]))
        label = name + (f" seed={ov['seed']}" if ov else "")
        for gid, enhs in todo:
            gene = by_gene[gid][0]
            w = S.anchor_windows(None, gene, theta, rho, backend)[0]
            D0, u0, s0, c0 = run(ism_fast._ORIG, gene, enhs, w, theta, rho, backend)
            D1, u1, s1, c1 = run(ism_fast._ism_map_in_frame_fast, gene, enhs, w, theta, rho, backend)
            t_orig, t_fast, n_orig, n_fast = t_orig + s0, t_fast + s1, n_orig + c0, n_fast + c1
            same = (np.array_equal(np.asarray(u0), np.asarray(u1)) and set(D0) == set(D1)
                    and all(np.array_equal(D0[k], D1[k]) for k in D0))
            worst = max([float(np.max(np.abs(D0[k] - D1[k]))) for k in D0 if k in D1] + [0.0])
            scale = max([float(np.max(np.abs(D0[k]))) for k in D0] + [1e-300])
            tag = " (tile-boundary pair)" if bp and gid == bp[1] and enhs == [bp[2]] else ""
            tag = " (nearest pair)" if gid == near[1] and enhs == [near[2]] else tag
            check(f"{label} {gid}{tag}: {len(D0)} pairs, wild type and every draw identical", same,
                  f"max |draw diff| {worst:.3e} = {worst / scale:.2e} of the largest draw; "
                  f"original {s0 / max(c0, 1):.2f} s/call, cached {s1 / max(c1, 1):.2f} s/call")
            if not repro_done:
                D2, u2, _s2, _c2 = run(ism_fast._ORIG, gene, enhs, w, theta, rho, backend)
                rep = np.array_equal(np.asarray(u0), np.asarray(u2)) and all(np.array_equal(D0[k], D2[k]) for k in D0)
                print(f"       original loop against itself on {gid}: {'identical' if rep else 'DIFFERS'}", flush=True)
                repro_done = True
        del backend, eng
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(f"\nspeed: original {t_orig / max(n_orig, 1):.2f} s per model call, cached {t_fast / max(n_fast, 1):.2f} s "
          f"({t_orig / max(t_fast, 1e-9):.2f}x faster over the same {int(n_orig)} calls)", flush=True)
    st = ism_fast.STATS
    print(f"cached path: {st['batches']} shuffles, {st.get('ntv3_tiles_reencoded', 0)} encoder tiles re-encoded, "
          f"{st.get('ntv3_skips_rewritten', 0)} shuffles whose decoder-region skips were rewritten", flush=True)
    if not st.get("ntv3_skips_rewritten"):
        check("the skip-rewriting path was exercised", False, "no shuffle touched a kept decoder region")
    print("ALL PASS" if not FAILED else "FAILED: " + "; ".join(FAILED), flush=True)
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
