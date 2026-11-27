#!/usr/bin/env python3
"""Enformer's dU/dy and its derivative audit on the real gene scalar, without weights or torch.

    python3 tests/test_enformer_dudy.py

1. The audit passes at every readout level, from a summed readout of 0.02 to 1e8: one bin (bin_abs_order=before),
   the 638 tracks of cell_type=all, a linear scalar, and inverse_transform=true with mostly tiny entries (the step
   must not cross -1, where un-squashing clamps). dU/dy is the closed form at every readout entry.
2. The audit has power: a scalar whose derivative is off by 1e-5 relative, with its value unchanged, is refused.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

import backend_enformer as BE
import score_eg as S

FAILED = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILED.append(name)


META = S.MODEL_META["enformer"]
BASE = S.fill_defaults(S.load_config(os.path.join(ROOT, "configs/preprint/gschwind-t1-enf-cage.yaml")))
TSS = 10_000_000
GENE = S.Gene(gid="G", chrom="chr1", strand="+", provided_tss=TSS, gencode_tss=(TSS,), exons=((TSS, TSS + 1000),))
WIN = S.window_at(TSS, META.seq_len)


def scalar(theta, only_bin=None):
    S.validate(theta)
    return S.gene_scalar_fn(GENE, WIN, theta, S.resolve(theta, META), only_bin=only_bin)


def predictions(fn, total, seed=0):
    """Enformer-shaped float32 predictions whose readout entries are skewed (many tiny, a few large) and sum to
    `total`."""
    y = np.zeros((META.n_bins, 5313), dtype=np.float32)
    bins, tracks = list(fn.bins), list(fn.tracks)
    v = np.random.RandomState(seed).exponential(size=len(bins) * len(tracks)) ** 3
    y[np.ix_(bins, tracks)] = (v / v.sum() * total).reshape(len(bins), len(tracks))
    return y


def audit(fn, y):
    """(dU/dy, None) or (None, the audit's message)."""
    be = object.__new__(BE.EnformerBackend)      # the audit needs no model
    be._dudy_analytic = be._dudy_numeric = 0
    be._dudy_gate_worst = 0.0
    be._dudy_rng = np.random.RandomState(0)
    try:
        return be._dUdy_exact(y, list(fn.bins), list(fn.tracks), fn), None
    except AssertionError as exc:
        return None, str(exc)[:120]


def main():
    k562 = scalar(dict(BASE))
    before = dict(BASE, bin_abs_order="before")
    cases = [("K562 CAGE mean, log", k562),
             ("bin_abs_order=before, one bin", scalar(before, only_bin=S.readout_bins(GENE, WIN, before, META)[0])),
             ("cell_type=all, sum, log", scalar(dict(BASE, cell_type="all", track_agg="sum"))),
             ("cell_type=all, sum, log, inverse_transform", scalar(dict(BASE, cell_type="all", track_agg="sum",
                                                                       inverse_transform=True))),
             ("K562 CAGE mean, linear", scalar(dict(BASE, log_scalar=False)))]
    for name, fn in cases:
        bad = []
        for total in (0.02, 0.05, 1.0, 1e3, 1e5, 1e7, 1e8):
            y = predictions(fn, total)
            d, err = audit(fn, y)
            if err or not np.all(d[np.ix_(list(fn.bins), list(fn.tracks))] == d[fn.bins[0], fn.tracks[0]]):
                bad.append(f"{total:g}: {err or 'not the closed form'}")
        check(f"{name}: the audit passes from 0.02 to 1e8", not bad, "; ".join(bad))

    # A derivative off by 1e-5 relative everywhere, the value at y0 unchanged.
    for total in (0.02, 1.0, 1e7):
        y0 = predictions(k562, total)
        ref = np.asarray(y0, np.float64)[np.ix_(list(k562.bins), list(k562.tracks))]
        w_t = 1.0 / len(k562.tracks)                      # track_agg: mean, log base e
        slope = w_t / (w_t * ref.sum() + k562.ops["pseudocount"] + k562.ops["eps"])

        def wrong(y, fn=k562, ref=ref, slope=slope):
            return fn(y) + 1e-5 * slope * float((np.asarray(y, np.float64)[np.ix_(list(fn.bins),
                                                                                     list(fn.tracks))] - ref).sum())
        for k in ("bins", "tracks", "ops"):
            setattr(wrong, k, getattr(k562, k))
        _, err = audit(wrong, y0)
        check(f"a derivative off by 1e-5 is refused (readout {total:g})", err is not None and "GATE-DERIV" in err)

    print("ALL PASS" if not FAILED else f"FAILED: {FAILED}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
