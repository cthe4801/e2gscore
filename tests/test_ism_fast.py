#!/usr/bin/env python3
"""ism_fast's loop is score_eg._ism_map_in_frame: same perturbed inputs, same draws, bit for bit.

    python3 tests/test_ism_fast.py

No weights, no GPU. A reference session that answers each variant with the backend's own full forward is
registered for the synthetic backend, so any difference between the two runs can only come from the loop
(lesion placement, clipping, skipping, RNG keying and consumption order, the draws' bookkeeping):
  1. every perturbed input, in order, is byte-identical between the original loop and the mirror;
  2. D (every signed draw) and u_wt are identical (==, not allclose);
  3. in all 96 cases: three model geometries, track_abs_order before and after, 2 and 10 shuffles, both
     shuffle modes, four augmentations (none, rc, shifts), enhancers inside, near and beyond the window edges.
A case that fails to run fails the test. Also checks that the gene scalar reads the same value from a session's
Readout, which keeps only the rows it reads, as from a whole prediction; and patch_spans' geometry over every lesion
position of a small window.
"""
import hashlib
import itertools
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(HERE, "addons"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import numpy as np
import score_eg as S
import ism_fast as F
import astrocytes  # noqa: F401  (screen green and the astrocyte track sets of the config below)

FAILED = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILED.append(name)


class RefSession:
    """Each variant answered by the backend's full forward: the mirror's only freedom is the loop."""

    def __init__(self, backend, x, r, scalar):
        self.b, self.r, self.x = backend, r, x

    def wt(self):
        return self.b.forward(self.x, self.r)

    def variants(self, xs, p, q):
        F._check_edit(self.x, xs, p, q)
        return [self.b.forward(xj, self.r) for xj in xs]

    def close(self):
        pass


def run(loop, theta, gene, enhancers, w, r, a, rho, backend, log):
    real = S.perturb

    def rec(x, p, q, mode, rng):
        y = real(x, p, q, mode, rng)
        log.append(hashlib.sha256(np.ascontiguousarray(y).tobytes()).hexdigest())
        return y
    S.perturb = rec
    try:
        return loop(gene, enhancers, w, r, a, theta, rho, backend)
    finally:
        S.perturb = real


def main():
    F.SESSIONS["SyntheticBackend"] = RefSession
    base = S.fill_defaults(S.load_config(os.path.join(HERE, "configs", "preprint", "green-ism-ag-gm-rna.yaml")))
    axes = (("enformer", "borzoi", "alphagenome"), ("before", "after"), (2, 10),
            ("dinuc-shuffle", "eulerian-dinuc-shuffle"))
    augs = (S.Aug(0, False), S.Aug(0, True), S.Aug(1, False), S.Aug(-2, True))
    n_cases = n_readouts = bad_readouts = 0
    for model, track_order, P, ism_mode in itertools.product(*axes):
        theta = dict(base, model=model, track_abs_order=track_order, ism_shuffles=P,
                     ism_mode=ism_mode, replicates=4 if model == "borzoi" else 1)
        if model == "enformer":            # no astrocyte RNA head: CAGE at the TSS, as the Enformer ISM arms read
            theta.update(assay="cage", region="tss", tss_width=384, anchor="single-tss")
        theta = S.fill_defaults(theta)
        try:
            S.validate(theta)
        except S.ConfigError as e:
            print(f"[SKIP] {model}/{track_order}/{ism_mode}: {str(e).splitlines()[0][:80]}")
            continue
        meta = S.MODEL_META[model]
        backend = S.make_backend(theta, "synthetic")
        rho = S.resolve(theta, backend.meta if hasattr(backend, "meta") else meta)
        m = backend.meta
        L = m.seq_len
        g = S.Gene(gid="GSYN", chrom="chrS", strand="+", provided_tss=5_000_000,
                   gencode_tss=(5_000_000,), exons=((5_000_000 - 300, 5_000_000 + 700),))
        w = S.Window(start=5_000_000 - L // 2, length=L)
        # enhancers: interior, one 300 bp inside each edge (clipped lesion), one outside (skipped)
        mids = [L // 4, L // 2 + 777, 300, L - 300, L + 5000]
        enhancers = [S.Enhancer(chrom="chrS", start=w.start + mm - 150, end=w.start + mm + 150, eid=f"E{i}")
                     for i, mm in enumerate(mids)]
        for a in augs:
            with S.augmented_frame(a):
                scalar = S.gene_scalar_fn(g, w, theta, rho, per_track=track_order == "before", aug=a)
                cols = {t: np.random.RandomState(t).rand(m.n_bins) for t in scalar.tracks}
                bins = np.asarray(sorted(set(scalar.bins)))
                y = F.Readout(bins, m.n_bins, scalar.tracks)
                for t in scalar.tracks:
                    y.put(t, bins, cols[t][bins])
                bad_readouts += not np.array_equal(scalar(y), scalar(S._ProbeOutput(cols, m.n_bins)))
                n_readouts += 1
                la, lb = [], []
                Da, ua = run(F._ORIG, theta, g, enhancers, w, 1, a, rho, backend, la)
                Db, ub = run(F._ism_map_in_frame_fast, theta, g, enhancers, w, 1, a, rho, backend, lb)
            same_in = la == lb and len(la) > 0
            same_out = (set(Da) == set(Db) and all(np.array_equal(Da[k], Db[k]) for k in Da)
                        and np.array_equal(np.asarray(ua), np.asarray(ub)))
            n_cases += 1
            if not (same_in and same_out):
                check(f"{model} order={track_order} P={P} {ism_mode} aug={a}: inputs and draws identical",
                      False, f"inputs {same_in} ({len(la)} vs {len(lb)}), draws {same_out}")
    want = len(augs) * int(np.prod([len(v) for v in axes]))
    check(f"the gene scalar reads a Readout as it reads a whole prediction ({n_readouts} cases)",
          n_readouts == want and not bad_readouts, f"{bad_readouts} differ")
    check(f"loop mirror == original over {n_cases} cases (perturbed inputs byte-identical, D and u_wt ==)",
          n_cases == want and not FAILED, "" if n_cases == want else f"{want - n_cases} of {want} cases skipped")

    # patch geometry over every lesion start of a small window
    L, bad = 1 << 16, 0
    for p in range(0, L - 2000, 37):
        q = p + 2000
        (u, v), (a, b) = F.patch_spans(p, q, L)
        ok = (u % 128 == 0 and v % 128 == 0 and a % 128 == 0 and b % 128 == 0 and 0 <= u <= a <= p
              and q <= b <= v <= L and (a <= p - F.RF_BP or a == 0) and (b >= q + F.RF_BP or b == L))
        bad += not ok
    check("patch_spans: aligned, nested, splice covers [p - RF, q + RF) clipped to the window", bad == 0, f"{bad} bad")
    # a size the cache cannot be exact with is refused when the cached loop reads it, not when the module is imported
    os.environ["SCORE_EG_ISM_RF_BP"] = "500"
    try:
        F.check_sizes()
        refused = ""
    except S.ConfigError as exc:
        refused = str(exc)
    finally:
        del os.environ["SCORE_EG_ISM_RF_BP"]
        F.check_sizes()
    check("SCORE_EG_ISM_RF_BP below the receptive field is refused", "SCORE_EG_ISM_RF_BP=500" in refused, refused)
    print(f"\n{'ALL PASS' if not FAILED else 'FAILED: ' + ', '.join(FAILED)}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
