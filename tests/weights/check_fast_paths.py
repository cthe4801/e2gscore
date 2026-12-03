#!/usr/bin/env python3
"""check_fast_paths.py -- a fast path against the computation it replaces, on real weights, for one gene.

    python tests/weights/check_fast_paths.py --config configs/preprint/<arm>.yaml --gene <gene id> --fasta <hg38.fa> \
        [--anchors <table>] [--set key=value ...] [--max-pairs N] [--device cuda] [--rtol 1e-4] [--ism-rtol 3e-5]

One backend scores the gene's pairs twice in one process, through score_eg.run_experiment as a run does:
  method ism       the full loop (a whole forward per shuffle; score.py --full-ism), then the cached loop of
                   addons/ism_fast.py (score.py's default);
  method gradient  on AlphaGenome, the parent's full-window gradient, then the lean one of
                   addons/backend_alphagenome_lean.py (score.py --lean-alphagenome).
It prints seconds per model call for each path, each pair's two scores and how many pairs change rank, and judges what
the fast path computes:
  ism       every draw and the wild-type readout, to --ism-rtol of max(1, |wild-type readout|), track by track. A draw
            is a difference of two readouts, so its round-off scales with the readout, not with the draw. fp32
            round-off, with the run-to-run variation of a full forward, can move a draw by up to about 1e-5 of the
            readout; the default sits above that and far below the error of a splice that leaves encoder outputs
            stale (about 1e-3). A pair is judged on a track when its largest draw there is at least twice the
            tolerance, so that an error of half of it fails; the check fails when no pair is judged on any track. A
            model with less round-off can be held tighter with a lower --ism-rtol. The floor of 1, as in the
            engine's scalar gate, serves log readouts near 0. Scores and ranks are shown, not judged: the same code
            derives them from the draws, and near-tied pairs may swap on round-off.
  gradient  every input gradient to --rtol of its largest entry, and the scores to --rtol of the gene's largest
            |score| with no pair changing rank.
FAIL also when the two paths make different calls or score different pairs and when no pair is scored. An ISM arm the
cached loop would run as the full one (a backend with no session, a multi-assay readout) stops before any model call,
since it would compare the full loop with itself.
A gene with readout positions far apart (an every-TSS arm) exercises the most of each path: several decoder regions,
several re-encoded tiles.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (os.path.join(ROOT, "addons"), ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import score  # noqa: E402,F401  registers every add-on, as a score.py run does
import score_eg as S  # noqa: E402


def recorder(fn, calls):
    """fn, appending each call's result to calls[-1] (the current path's record)."""
    def recorded(*args, **kw):
        out = fn(*args, **kw)
        calls[-1].append(out)
        return out
    return recorded


def paths(theta, calls):
    """(name, switch) per path, full first: switch(backend) makes the next run take that path. An ISM path records
    (draws, wild-type readout) per call of the loop; main records a gradient arm's input gradients."""
    if theta["method"] == "ism":
        import ism_fast
        import ism_fast_cerberus, ism_fast_ntv3  # noqa: F401,E401  Cerberus's and NTv3's sessions
        ism_fast.install()

        def loop(fn):
            return lambda backend: setattr(S, "_ism_map_in_frame", recorder(fn, calls))
        return [("full", loop(ism_fast._ORIG)), ("cached", loop(ism_fast._ism_map_in_frame_fast))]
    if theta["method"] == "gradient" and theta["model"] == "alphagenome":
        import backend_alphagenome_lean
        backend_alphagenome_lean.install()

        def mode(m):
            return lambda backend: setattr(backend, "grad_mode", m)
        return [("full", mode("full")), ("lean", mode("lean"))]
    raise SystemExit(f"no fast path for method={theta['method']} on {theta['model']}: cached ISM serves ISM arms, the "
                     "lean path AlphaGenome gradient arms")


def rel_max(a, b):
    """max |a - b| over max |a|, NaN-aware; None if the NaNs differ."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
        return None
    ok = ~np.isnan(a)
    if not ok.any():
        return 0.0
    return float(np.abs(a[ok] - b[ok]).max() / max(np.abs(a[ok]).max(), 1e-300))


def draw_diffs(full, fast):
    """Over max(1, |wild-type readout|) of each track: the largest draw difference, the largest wild-type difference,
    and the largest draw of each (pair, track); None if a call drew for other pairs or tracks. A non-finite value
    makes a difference NaN, which fails."""
    dd, du, size = [0.0], [0.0], {}
    for (D0, u0), (D1, u1) in zip(full, fast):
        u0, u1 = np.asarray(u0, dtype=np.float64), np.asarray(u1, dtype=np.float64)
        if set(D0) != set(D1) or u0.shape != u1.shape or any(np.shape(D0[k]) != np.shape(D1[k]) for k in D0):
            return None
        scale = np.maximum(1.0, np.abs(u0)).reshape(-1)
        du.append(np.max(np.abs(u1 - u0).reshape(-1) / scale))
        for k in D0:
            d0 = np.asarray(D0[k], dtype=np.float64).reshape(len(D0[k]), -1)          # (shuffles, tracks)
            dd.append(np.max(np.abs(np.asarray(D1[k], dtype=np.float64).reshape(d0.shape) - d0) / scale))
            for t, v in enumerate(np.max(np.abs(d0) / scale, axis=0)):
                size[k, t] = max(size.get((k, t), 0.0), float(v))
    return float(np.max(dd)), float(np.max(du)), size


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--gene", required=True, help="gene id as the screen table writes it (the version may be left off)")
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--anchors", help="the --anchors table of the arm's ledger row, if it has one")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="as score.py --set")
    ap.add_argument("--max-pairs", type=int, default=0, help="score only the gene's first N pairs (0: all)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rtol", type=float, default=1e-4, help="gradient arms: gradients and scores")
    ap.add_argument("--ism-rtol", type=float, default=3e-5, help="ISM arms: draws, of max(1, |wild-type readout|)")
    a = ap.parse_args()

    theta = S.fill_defaults(S.apply_overrides(S.load_config(a.config), a.set))
    S.validate(theta)
    calls = []
    todo = paths(theta, calls)
    S.set_reference(a.fasta)
    gid = a.gene.split(".")[0]
    pairs = [(e, g) for e, g in S.load_screen(theta, anchors_path=a.anchors) if g.gid.split(".")[0] == gid]
    if not pairs:
        raise SystemExit(f"{a.gene}: no pair in the screen of {a.config}")
    pairs = pairs[:a.max_pairs or None]
    backend = S.make_backend(theta, "real", device=a.device, fasta=a.fasta)
    S.check_backend(theta, backend)
    ism = theta["method"] == "ism"
    if ism:
        import ism_fast
        if type(backend).__name__ not in ism_fast.SESSIONS or theta["assay"] == "multi":
            raise SystemExit(f"no cached ISM for {type(backend).__name__} with assay {theta['assay']}: the cached loop "
                             "would run the full one")
    else:
        backend.scalar_gradient = recorder(backend.scalar_gradient, calls)

    out = {}
    for name, switch in todo:
        switch(backend)
        calls.append([])
        t = time.time()
        rows, stats = S.run_experiment(pairs, theta, backend)
        sec = time.time() - t
        out[name] = np.array([np.nan if r["score"] is None else float(r["score"]) for r in rows])
        print(f"{name:7s} {stats.pairs_scored} pairs, {stats.gpu_calls} model calls, "
              f"{sec / max(stats.gpu_calls, 1):.2f} s per call ({sec:.0f} s)", flush=True)

    (full, s0), (fast, s1) = [(n, out[n]) for n, _ in todo]
    for i, (x, y) in enumerate(zip(s0, s1)):
        print(f"  pair {i}: {full} {x:.7g}, {fast} {y:.7g}", flush=True)
    r = rel_max(s0, s1)
    keep = ~np.isnan(s0)
    bad, moved = [], 0
    if r is None:
        bad.append("the two paths scored different pairs")
    elif not keep.any():
        bad.append("no pair scored")
    else:
        moved = int((np.argsort(np.argsort(-s0[keep], kind="stable"), kind="stable")
                     != np.argsort(np.argsort(-s1[keep], kind="stable"), kind="stable")).sum())
        print(f"pair scores: {int(keep.sum())} scored, largest difference {r:.2e} of the gene's largest |score|, "
              f"{moved} pairs change rank ({fast} vs {full}{'; shown, not judged' if ism else ''})", flush=True)
    c0, c1 = calls
    if len(c0) != len(c1) or not c0:
        bad.append(f"{len(c0)} {full} calls against {len(c1)} {fast} calls")
    elif ism:
        d = draw_diffs(c0, c1)
        if d is None:
            bad.append("the two loops drew for different pairs or tracks")
        else:
            judged = sum(v >= 2 * a.ism_rtol for v in d[2].values())
            print(f"draws: {len(c0)} calls, largest difference {d[0]:.2e} of max(1, |wild-type readout|) "
                  f"(the wild-type readout itself: {d[1]:.2e}); judged on {judged} of {len(d[2])} (pair, track) "
                  f"(a draw of at least {2 * a.ism_rtol:g} of the readout)", flush=True)
            if not (d[0] <= a.ism_rtol and d[1] <= a.ism_rtol):
                bad.append(f"draws differ by more than {a.ism_rtol:g} of the readout")
            if not judged:
                bad.append("no pair judged on any track: take a gene with larger draws, or a lower --ism-rtol")
        import ism_fast
        if ism_fast.STATS["fallback"]:
            bad.append(f"the cached loop ran the full one on {ism_fast.STATS['fallback']} calls (no session)")
    else:
        g = [rel_max(x, y) for x, y in zip(c0, c1)]
        worst = None if None in g else float(np.max(g))
        print(f"input gradients: {len(c0)} calls, largest difference "
              f"{'n/a' if worst is None else f'{worst:.2e}'} of the largest entry", flush=True)
        if worst is None or not worst <= a.rtol:
            bad.append(f"input gradients differ by more than {a.rtol:g}")
        if r is not None and not r <= a.rtol:
            bad.append(f"scores differ by more than {a.rtol:g}")
        if moved > 0:
            bad.append(f"{moved} pairs change rank")
    print("PASS" if not bad else "FAIL: " + "; ".join(bad), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
