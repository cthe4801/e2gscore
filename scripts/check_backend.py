#!/usr/bin/env python3
"""
check_backend.py -- check a model adapter against the engine's contract on one gene, before scoring with it.

    python3 scripts/check_backend.py --config configs/<cfg>.yaml [--set model=<name> ...] [--addon <module> ...] \\
        --gene ENSG... [--fasta hg38.fa] [--anchors <file>] [--device cpu] [--reference scores/<table>.scores.tsv.gz]

The backend is built as score.py builds it (every registration, then each --addon module, then make_backend), and
checked on the gene's first window:

  metadata      a whole geometry (0 < n_bins <= seq_len / bin_size, the same crop on both sides), a transform and a log
                base the engine knows, a strand the strand mask reads ('+', '-' or unstranded) for every readout track
                of a stranded model, tracks left for a gene on either strand once the strand mask applies;
  capabilities  every method the engine credits the backend with exists (a class that neither subclasses
                score_eg.Backend nor declares IMPLEMENTS is credited with the methods it defines), and the config's
                method is served;
  forward       (n_bins, n_tracks) with a column for every readout track, finite on the readout, and the same twice
                to float32 round-off: the engine indexes rows without checking, so a wrong crop shows here and
                nowhere else;
  frames        the engine's frame probe on this geometry, and the readout of the reverse complement against the
                forward readout, gated as the run gates it when the config uses reverse-complement augmentation;
  strands       the readout on the gene's own strand and on the other strand (reported);
  cached ISM    for a backend with encode and decode: its cached ISM equals the full loop's on one enhancer. A split that
                does not hold is reported with the reason, since the model's ISM then runs the full loop;
  gradient      scalar_gradient is (L, 4) and finite, leaves _last_u and _last_T at the readout (the frame agreement
                gate reads them), and agrees with central differences of the readout through forward on 2 kb at the
                readout, 2 kb at an enhancer and the steepest 64 bp: along the signs of the gradient's centred rows,
                and along a random direction on rows where the gradient is the same for all four bases (zero
                included), which must then leave the readout where it is. The step starts at --eps and, while the
                two disagree, is quartered at most twice and only while the round-off of the smaller step stays under
                a tenth of the slope: a ReLU or max-pool kink inside a step moves the difference, which settles on
                the gradient as the step shrinks, and away from a wrong one. The comparison allows the readout's fp32
                round-off, and a span along which the readout moves less than that is reported, not compared;
  replicates    with replicates > 1, scalar_gradient on the last replicate leaves _last_u at that replicate's forward
                readout: every check above reads replicate 1, and the engine averages them all;
  reference     with --reference, the gene's pairs scored as score.py scores them, against that table by
                scripts/compare_scores.py's rule.

The gradient is compared in the one-hot plane (rows centred), the part mean_subtract: true reads; each row's mean,
which mean_subtract: false reads too, is not checked. A gradient wrong only where the readout barely depends on the
sequence can stay under the comparison's fp32 round-off floor. Each span is compared along the returned gradient's own
signs, so an error that keeps them and their weight, such as a gradient blurred along the sequence, can pass. Only the
gene's own strand is read: check a gene on each strand.

Without --fasta the window holds a seeded random sequence (a backend that reads the FASTA itself needs it). Every
line reads ok, FAIL or info; the exit status is 1 when a line reads FAIL. Nothing is written.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import io
import math
import os
import sys
import tempfile
import zlib

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(ROOT, "scripts"), os.path.join(ROOT, "addons"), ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import score  # noqa: E402  registers every add-on, as a score.py run does; loads --addon modules
import score_eg as S  # noqa: E402
import compare_scores  # noqa: E402  the one rule a re-run is compared by


class Report:
    """Prints one line per check and keeps the names of the failed ones."""

    def __init__(self, out=print):
        self.out, self.failed = out, []

    def __call__(self, name, ok, detail=""):
        self.out(f"{'ok  ' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
        if not ok:
            self.failed.append(name)

    def info(self, name, detail):
        self.out(f"info  {name}  ({detail})")


#: a direction's central-difference step is --eps, quartered at most STEPS - 1 times
STEPS = 3


def _rc_distance(t_rc, t_fwd):
    """|log(T_rc / T_fwd)| as FrameAgreementGate measures it."""
    eps = 1e-3 * (abs(t_rc) + abs(t_fwd)) / 2.0 + 1e-12
    return abs(math.log(abs(t_rc) + eps) - math.log(abs(t_fwd) + eps))


def _direction(g, lo, hi):
    """On rows [lo, hi): the signs of each row of g less its mean, centred again, so the step stays in the one-hot
    simplex's plane and <g, v> is the L1 norm of g's centred rows. Zero elsewhere, and on a row whose four entries
    are equal (zero included): it gives no direction, and centring alone can leave round-off there."""
    v = np.zeros_like(g, dtype=np.float64)
    lo, hi = max(0, lo), min(len(g), hi)
    d = g[lo:hi]
    v[lo:hi] = np.sign(d - d.mean(axis=1, keepdims=True)) * (d.max(axis=1) > d.min(axis=1))[:, None]
    v[lo:hi] -= v[lo:hi].mean(axis=1, keepdims=True)
    return v


def check_adapter(theta, backend, gene, w, enhancers, x, report, eps=1e-4, rtol=3e-2):
    """Every check but the reference comparison, on one window `w` of `gene` with input `x`."""
    meta = backend.meta
    rho = S.resolve(theta, meta)

    # ---- metadata
    n_in = meta.seq_len // meta.bin_size
    report("metadata: whole geometry", 0 < meta.n_bins <= n_in and (n_in - meta.n_bins) % 2 == 0,
           f"{meta.seq_len} bp, {meta.bin_size} bp bins, {meta.n_bins} bins, crop {meta.crop_bins} a side")
    report("metadata: transform_generation and log_base are values the engine knows",
           meta.transform_generation in ("old", "new", "none") and meta.log_base in ("e", "2", "none"),
           f"{meta.transform_generation!r}, {meta.log_base!r}")
    if meta.has_strand_column:
        unknown = [t for t, st in zip(rho.tracks, rho.track_strands) if st not in ("+", "-", None)]
        report("metadata: every readout track's strand is '+', '-' or unstranded", not unknown,
               f"not a strand: {unknown}" if unknown else "")
        if unknown:             # the strand mask and the frame probe read every track's strand
            return report.failed
    for strand in ("+", "-"):
        try:
            n = len(S.gene_scalar_fn(dataclasses.replace(gene, strand=strand), w, theta, rho).tracks)
            report(f"metadata: the strand mask leaves tracks for a '{strand}' gene", n > 0, f"{n} tracks")
        except S.ConfigError as e:
            report(f"metadata: the strand mask leaves tracks for a '{strand}' gene", False, str(e))

    # ---- capabilities
    caps = S.backend_capabilities(backend)
    missing = [n for n, on in caps.items() if on and not callable(getattr(backend, n, None))]
    report("capabilities: every method the engine credits exists", not missing,
           f"credited {sorted(n for n, on in caps.items() if on)}" + (f", missing {missing}" if missing else ""))
    try:
        S.check_backend(theta, backend)
        report(f"capabilities: method={theta['method']} is served", True)
    except S.ConfigError as e:
        report(f"capabilities: method={theta['method']} is served", False, str(e).splitlines()[0])

    # ---- forward
    U = S.gene_scalar_fn(gene, w, theta, rho)
    bins, tracks = list(U.bins), list(U.tracks)
    try:
        y = np.asarray(backend.forward(x, 1))
    except Exception as e:      # noqa: BLE001  a backend's own assertion or error is this check's verdict
        report("forward: runs", False, f"{type(e).__name__}: {e}")
        return report.failed
    shape_ok = y.ndim == 2 and y.shape[0] == meta.n_bins and y.shape[1] > max(rho.tracks)
    report("forward: (n_bins, n_tracks), a column for every readout track", shape_ok,
           f"{y.shape}; the metadata says {meta.n_bins} bins and tracks up to {max(rho.tracks)}")
    if not shape_ok:            # every later check reads rows by bin
        return report.failed
    sub = np.array(y[np.ix_(bins, tracks)], dtype=np.float64)      # a copy: some backends reuse their buffer
    u0, t0 = float(U(y)), float(U.linear(y))
    other = {"+": "-", "-": "+"}.get(gene.strand)
    t_other = None
    if rho.strand_mask_on and other:
        try:
            t_other = float(S.gene_scalar_fn(dataclasses.replace(gene, strand=other), w, theta, rho).linear(y))
        except S.ConfigError:
            pass
    report("forward: finite on the readout", bool(np.isfinite(sub).all()) and math.isfinite(u0))
    # Round-off only: a CPU BLAS may pick its kernel by buffer alignment and move a pass by up to about 1e-5 of the
    # readout (7e-6 measured on Enformer), while dropout left on or a shared output buffer moves it far more.
    again = np.asarray(backend.forward(x, 1), dtype=np.float64)[np.ix_(bins, tracks)]
    drift = float(np.max(np.abs(again - sub))) / max(float(np.max(np.abs(sub))), 1e-30)
    report("forward: the same twice", drift <= 1e-4, f"largest difference {drift:.1e} of the largest readout value")
    report.info("readout", f"U = {u0:.9g}, T = {t0:.9g} for {gene.gid} ({gene.strand}) at "
                           f"{gene.chrom}:{w.start}-{w.start + w.length}, {len(bins)} bins x {len(tracks)} tracks")

    # ---- frames
    try:
        fr = S.frame_selftest(meta, theta)
        report("frames: the engine's frame probe on this geometry", fr.get("status") == "passed",
               f"{fr.get('status')}, {fr.get('checks')} checks")
    except S.FrameError as e:
        report("frames: the engine's frame probe on this geometry", False, str(e).splitlines()[0])
    a = S.Aug(0, True)
    try:
        with S.augmented_frame(a):
            t_rc = float(S.gene_scalar_fn(gene, w, theta, rho, aug=a).linear(backend.forward(S.augment(x, a), 1)))
        d = _rc_distance(t_rc, t0)
        gate = S.FrameAgreementGate(theta)
        detail = f"|log(T_rc / T_fwd)| = {d:.3g} (T_rc {t_rc:.6g}); the run stops past a median of {gate.threshold}"
        if gate.enabled:
            report("frames: reverse-complement readout agrees with the forward readout", d <= gate.threshold, detail)
        else:
            report.info("frames: reverse-complement readout", detail + " under reverse-complement augmentation")
    except Exception as e:      # noqa: BLE001  a refusal of any kind
        if any(aug.rc for aug in S.augmentations(theta, gene.gid)):     # the run itself feeds reverse complements
            report("frames: the backend reads the reverse complements this config feeds it", False, str(e))
        else:
            report.info("frames: reverse-complement readout", f"not applicable, the backend refuses it: {e}")

    # ---- strands
    if t_other is not None:
        report.info("strands", f"T on the gene's strand ({gene.strand}) {t0:.6g}, on the other strand {t_other:.6g}")

    # ---- cached ISM
    if all(callable(getattr(backend, n, None)) for n in ("encode", "decode")):
        check_split(theta, backend, gene, w, enhancers, rho, report)

    # ---- gradient
    if not (caps["scalar_gradient"] and callable(getattr(backend, "scalar_gradient", None))):
        report.info("gradient", "scalar_gradient is not implemented: the backend serves method=ism")
        return report.failed
    if not theta["mean_subtract"]:
        report.info("gradient", "compared in the one-hot plane only: each row's mean, which mean_subtract: false "
                                "reads, is not checked")
    backend._last_u = backend._last_T = float("nan")
    try:
        g = np.asarray(backend.scalar_gradient(x, 1, U), dtype=np.float64)
    except Exception as e:      # noqa: BLE001  as for forward: the backend's own error is the verdict
        report("gradient: runs", False, f"{type(e).__name__}: {e}")
        return report.failed
    report("gradient: (L, 4) and finite", g.shape == x.shape and bool(np.isfinite(g).all()), f"{g.shape}")
    lu, lt = float(getattr(backend, "_last_u", math.nan)), float(getattr(backend, "_last_T", math.nan))
    report("gradient: _last_u and _last_T are the readout (the frame agreement gate reads them)",
           abs(lu - u0) <= 1e-4 * max(1.0, abs(u0)) and abs(lt - t0) <= 1e-4 * max(1.0, abs(t0)),
           f"_last_u {lu:.9g} vs U {u0:.9g}, _last_T {lt:.9g} vs T {t0:.9g}")
    first = (meta.crop_bins + min(bins)) * meta.bin_size
    spans = [("2 kb at the readout", first - 1000, first + 1000)]
    if enhancers:
        mid = enhancers[0].mid() - w.start
        spans.append((f"2 kb at an enhancer ({enhancers[0].eid})", mid - 1000, mid + 1000))
    top = int(np.argmax(np.abs(g).sum(axis=1)))
    spans.append((f"the steepest 64 bp (at {top})", top - 32, top + 32))
    # the round-off of U: about an fp32 eps of the readout T, which a log readout carries as an absolute eps
    roundoff = 2 * float(np.finfo(np.float32).eps) * (1.0 if theta["log_scalar"] else max(1.0, abs(u0)))
    rng = np.random.RandomState(0)
    for name, lo, hi in spans:
        v = _direction(g, lo, hi)
        flat = np.zeros(len(g), bool)
        flat[max(0, lo):max(0, hi)] = True
        flat &= ~v.any(axis=1)  # rows v leaves out: <g, step> = 0 there for any step in the plane, so U must not move
        dirs = [(name, v)]
        if flat.any():
            dirs.append((f"{name}, where the gradient is the same for all four bases ({int(flat.sum())} bp)",
                         _direction(np.where(flat[:, None], rng.standard_normal(g.shape), 0.0), lo, hi)))
        for what, step in dirs:
            if not step.any():
                continue
            an, h = float((g * step).sum()), eps
            try:
                while True:
                    fd = (float(U(backend.forward(x + h * step, 1)))
                          - float(U(backend.forward(x - h * step, 1)))) / (2 * h)
                    ok = abs(fd - an) <= rtol * max(abs(fd), abs(an)) + roundoff / h
                    # a kink inside the step moves the difference: quarter it while the round-off of a smaller one
                    # stays under a tenth of the slope
                    if ok or not an or h <= eps / 4 ** (STEPS - 1) or 4 * roundoff / h > 0.1 * max(abs(an), abs(fd)):
                        break
                    h /= 4
            except (RuntimeError, ValueError) as e:
                report.info(f"gradient along {what}", f"not applicable, the backend refuses the edited input: {e}")
                continue
            if an and h == eps and max(abs(an), abs(fd)) <= roundoff / h:
                report.info(f"gradient along {what}", f"<grad, v> {an:.3g}, difference {fd:.3g}: the readout moves "
                                                      "less than its round-off along this span; not compared")
                continue
            report(f"gradient: <grad, v> = central difference along {what}", ok,
                   f"<grad, v> {an:.6g}, difference {fd:.6g} at step {h:.1e}"
                   + (f", rel {abs(fd - an) / abs(an):.1e}" if an else ""))

    # ---- replicates: a backend that swaps weights in one method only scores a mixture of replicates
    last = int(theta["replicates"])
    if last > 1:
        name = f"replicates: scalar_gradient and forward read replicate {last}"
        try:
            u_last = float(U(np.asarray(backend.forward(x, last))))
            backend._last_u = float("nan")
            backend.scalar_gradient(x, last, U)
        except Exception as e:  # noqa: BLE001  as for replicate 1
            report(name, False, f"{type(e).__name__}: {e}")
        else:
            lu = float(getattr(backend, "_last_u", math.nan))
            report(name, abs(lu - u_last) <= 1e-4 * max(1.0, abs(u_last)),
                   f"_last_u {lu:.9g} vs U {u_last:.9g}; replicate 1: U {u0:.9g}")
    return report.failed


def check_split(theta, backend, gene, w, enhancers, rho, report):
    """Two shuffles at one enhancer, through the full loop and through the cached one that encode and decode allow, for
    the first and the last replicate."""
    import ism_fast as F
    name = "cached ISM: encode and decode hold, and the draws equal the full loop's"
    if not enhancers:
        report.info("cached ISM", "no enhancer lies in this window")
        return
    ism, a = S.fill_defaults(dict(theta, method="ism", ism_shuffles=2)), S.Aug(0, False)
    for r in sorted({1, int(theta["replicates"])}):
        with S.augmented_frame(a):
            full, u = F._ORIG(gene, enhancers[:1], w, r, a, ism, rho, backend)
            fast, _ = F._ism_map_in_frame_fast(gene, enhancers[:1], w, r, a, ism, rho, backend)
        why = getattr(backend, "_full_loop_because", None)
        if why:
            report(name, False, f"ISM runs the full loop: {why}")
            return
        tol = 1e-4 * max(0.1, float(np.max(np.abs(u))))
        err = max((float(np.max(np.abs(fast[k] - full[k]))) for k in full), default=0.0)
        size = max((float(np.max(np.abs(full[k]))) for k in full), default=0.0)
        if size < 2 * tol:                      # an error of that size could not show
            report.info(f"cached ISM (replicate {r})", f"a shuffle moves the readout by {size:.1e} at most: too little to "
                                                       "judge by")
        else:
            report(name + ("" if r == 1 else f" (replicate {r})"), err <= tol, f"largest difference {err:.1e}, largest "
                                                                                f"effect {size:.1e}")


def compare_reference(theta, backend, pairs, table, report, rtol=1e-3):
    """Score the gene's pairs as score.py does and compare them with the shipped table, by compare_scores.py's rule."""
    S.ONLY_GENES = frozenset({pairs[0][1].gid})
    rows, _ = S.run_experiment(pairs, theta, backend)
    rows = [{k: v for k, v in r.items() if k != "_gene_rank"} for r in rows]     # a shard's merge key only
    with tempfile.TemporaryDirectory() as tmp:
        new = os.path.join(tmp, "gene.scores.tsv")
        S._write_table(rows, S._output_fields(False), new)      # as score.py writes an unsharded run
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = compare_scores.main([new, table, "--rtol", str(rtol)])
    verdicts = [line for line in out.getvalue().splitlines() if line.startswith(("FAIL", "PASS"))]
    report(f"reference: the gene's pairs against {os.path.basename(table)} (scripts/compare_scores.py)", rc == 0,
           verdicts[0] if verdicts else out.getvalue().strip().splitlines()[-1])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--addon", action="append", default=[], metavar="MODULE", help="a registration to import first")
    ap.add_argument("--gene", required=True, help="a gene id of the config's screen")
    ap.add_argument("--fasta", help="the genome; without it the window holds a seeded random sequence")
    ap.add_argument("--anchors", help="the config's anchors file, as score.py --anchors takes it")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--reference", metavar="TABLE", help="a score table this config produced (needs --fasta)")
    ap.add_argument("--eps", type=float, default=1e-4, help="the first central-difference step along a direction")
    ap.add_argument("--rtol", type=float, default=3e-2, help="gradient against central differences")
    ap.add_argument("--reference-rtol", type=float, default=1e-3,
                    help="relative tolerance of `score` against --reference (default 1e-3; a CPU re-run of a GPU "
                         "table may need 2e-3)")
    a = ap.parse_args(argv)
    if a.reference and not a.fasta:
        ap.error("--reference needs --fasta: the shipped scores were computed on the genome")
    score.load_addons(a.addon)
    theta = S.fill_defaults(S.apply_overrides(S.load_config(a.config), a.set))
    S.validate(theta)
    rho = S.resolve(theta)
    if a.fasta:                 # before the window: a major-TSS pick reads the genome
        S.set_reference(a.fasta)
    pairs = [(e, g) for e, g in S.load_screen(theta, anchors_path=a.anchors) if g.gid == a.gene]
    table = S.build_pair_table(pairs, theta)
    if not table:
        raise S.ConfigError(f"{a.gene} has no pairs in screen {theta['screen']}")
    gene = table[0][1]
    if theta["tss_major"] and theta["anchor"] == "single-tss" and gene.anchor_tss is None and not a.fasta:
        raise S.ConfigError("tss_major picks the gene's TSS from the genome: pass --fasta, or --anchors <the config's "
                            "anchors file>")
    try:
        backend = S.make_backend(theta, "real", device=a.device, fasta=a.fasta)
    except ImportError as exc:  # name the requirements file, as score.py does
        raise S.ConfigError(S._packages_hint(theta["model"], exc)) from exc
    enh = table[0][0] if theta["anchor"] in ("enhancer", "enhancer-tss-midpoint") else None
    w = S.anchor_windows(enh, gene, theta, rho, backend)[0]
    inside = [e for e, _ in table if 0 <= e.mid() - w.start < w.length]
    if a.fasta:
        x = S.one_hot(w, gene, backend)
    else:
        idx = np.random.RandomState(zlib.crc32(gene.gid.encode())).randint(0, 4, size=w.length)
        x = np.eye(4)[idx]
    report = Report()
    check_adapter(theta, backend, gene, w, inside, x, report, eps=a.eps, rtol=a.rtol)
    if a.reference:
        compare_reference(theta, backend, pairs, a.reference, report, rtol=a.reference_rtol)
    print(f"check_backend: {theta['model']}, {'FAIL: ' + '; '.join(report.failed) if report.failed else 'all ok'}")
    return 1 if report.failed else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except S.ConfigError as exc:
        raise SystemExit(f"error: {exc}") from None
