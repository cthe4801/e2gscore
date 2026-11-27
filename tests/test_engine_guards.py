#!/usr/bin/env python3
"""
tests/test_engine_guards.py -- the engine's refusals and records around a run, without a model or weights.

    python3 tests/test_engine_guards.py        # numpy and PyYAML; a few seconds

Checks:
  - load_screen refuses the settings that read exons on an annotation that ships no exon spans, an anchor table that
    anchors no gene, and a symbol whose only record lies on another chromosome; it reports, to stderr and to the
    manifest's warnings, screen rows whose TSS is not their gene's;
  - main refuses a flag the configuration cannot honour, or an output into a folder that does not exist, before
    anything is written, writes the score table before the ISM draws, runs --self-test whatever the scope flags say,
    and records the shard, the column-shaping flags and the add-ons;
  - the driver keeps the maps of one gene at a time;
  - python3 score_eg.py reports a refused configuration as one line;
  - the gene scalar reads only its readout rows, and equals the reduction over the whole output bit for bit, out to
    the output's first and last bins, one readout row over many tracks included.
"""
import contextlib
import gc
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import weakref

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import score_eg as S  # noqa: E402

FAILS = []
CONFIG = os.path.join(ROOT, "configs", "unified-t1-backbone-enformer.yaml")
ISM_CONFIG = os.path.join(ROOT, "configs", "unified-t1-backbone-alphagenome-ism.yaml")


def check(name, cond, detail=""):
    print(("ok    " if cond else "FAIL  ") + name + ("" if cond or not detail else f"  ({detail})"))
    if not cond:
        FAILS.append(name)


def refused(f, *words):
    """f() raises a ConfigError whose message holds every word."""
    try:
        f()
    except S.ConfigError as exc:
        return all(w in str(exc) for w in words)
    return False


def screen(tmp, name, rows, key="gene_symbol"):
    """Register a screen table of `rows` (chrom, start, end, id, gene, tss) under `name`."""
    path = os.path.join(tmp, name + ".tsv")
    with open(path, "w") as fh:
        fh.write("chrom\tenhancer_start\tenhancer_end\tenhancer_id\tgene_symbol\tgene_id\ttss\n")
        for c, b, e, i, g, t in rows:
            fh.write(f"{c}\t{b}\t{e}\t{i}\t{g if key == 'gene_symbol' else ''}\t"
                     f"{g if key == 'gene_id' else ''}\t{t}\n")
    S.SCREEN_TABLES[name] = (path, key)
    return name


def theta(**kw):
    return S.fill_defaults(dict(dict(model="enformer", gencode="v32", assay="cage", cell_type="k562",
                                     region="tss", tss_width=384), **kw))


def test_load_screen(tmp):
    # JUNB is on chr19 in every release; BAX too, so a chr5 row has no record of its own.
    junb = screen(tmp, "t-junb", [("chr19", 12_780_000, 12_780_500, "E1", "JUNB", 12_791_496),
                                  ("chr19", 12_800_000, 12_800_500, "E2", "JUNB", 12_791_100)])
    for kw, what in ((dict(anchor="gene-midpoint"), "anchor=gene-midpoint"),
                     (dict(region="exons", tss_width=None), "region=exons"),
                     (dict(pair_filters={"require_gene_in_annotation": True}),
                      "pair_filters.require_gene_in_annotation")):
        check(f"no exon spans in v32: {what} is refused",
              refused(lambda: S.load_screen(theta(screen=junb, **kw)), what, "ships no exon spans"))
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        pairs = S.load_screen(theta(screen=junb))
    check("v32 at single-tss loads", len(pairs) == 2 and pairs[0][1].gencode == "v32")
    check("a row whose tss is not its gene's is reported, to stderr and to the manifest's warnings",
          "1 rows of 1 genes carry a tss other than" in err.getvalue()
          and any("1 rows of 1 genes" in w for w in S.LOAD_WARNINGS))
    check("...and the gene keeps its first row's tss", {g.provided_tss for _, g in pairs} == {12_791_496})

    bax = screen(tmp, "t-bax", [("chr5", 1_000_000, 1_000_500, "E1", "BAX", 1_010_000)])
    check("a symbol whose only record is on another chromosome is missing, not borrowed",
          refused(lambda: S.load_screen(theta(screen=bax)), "absent from GENCODE"))

    anchors = os.path.join(tmp, "empty.anchors.tsv")
    with open(anchors, "w") as fh:
        fh.write("#! model=enformer gencode=v32 tss_major_assay=cage cell_type=k562 use_tf_gamma=true\n"
                 "gene_key\tgene_id\tmajor_tss\n")
    with contextlib.redirect_stderr(io.StringIO()):
        check("an anchor table with no rows anchors no gene, and is refused",
              refused(lambda: S.load_screen(theta(screen=junb, tss_major=True, tss_major_assay="cage"),
                                            anchors_path=anchors), "no precomputed MAJOR-TSS"))
    for name in (junb, bax):
        del S.SCREEN_TABLES[name]


def run(args):
    """score_eg.main(args) with the scope flags restored after; returns (exit, error message)."""
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            return S.main(args), ""
    except S.ConfigError as exc:
        return None, str(exc)
    finally:
        S.SHARD, S.ONLY_GENES, S.ISM_DRAWS = (0, 1), None, None
        S.FREE_GRID, S.FREE_MEAN_SUBTRACT = (), False


def test_main(tmp):
    out = os.path.join(tmp, "t.tsv")
    built = []
    orig = S.make_backend
    S.make_backend = lambda *a, **k: built.append(1) or orig(*a, **k)
    try:
        code, msg = run(["--config", CONFIG, "--backend", "synthetic", "--ism-draws", out + ".npz", "--out", out])
    finally:
        S.make_backend = orig
    check("--ism-draws on a gradient arm is refused before a backend is built",
          code is None and "--ism-draws" in msg and not built and not os.path.exists(out))
    S.make_backend = lambda *a, **k: built.append(1) or orig(*a, **k)
    try:
        missing = [run(["--config", cfg, "--backend", "synthetic", flag, os.path.join(tmp, "no_such_folder", "x")])
                   for cfg, flag in ((CONFIG, "--out"), (CONFIG, "--manifest"), (ISM_CONFIG, "--ism-draws"))]
    finally:
        S.make_backend = orig
    check("--out, --manifest and --ism-draws into a folder that does not exist are refused before a backend is built",
          all(code is None and "no_such_folder" in msg for code, msg in missing) and not built)
    code, msg = run(["--config", ISM_CONFIG, "--free-grid", "--print-config"])
    check("--free-grid on an ISM arm is refused, --print-config included", code is None and "--free-grid" in msg)

    orig = S._write_ism_draws

    def failing(path, th):
        raise S.ConfigError("draws not written")
    S._write_ism_draws = failing
    try:
        code, msg = run(["--config", ISM_CONFIG, "--backend", "synthetic", "--set", "ism_shuffles=1",
                         "--ism-draws", out + ".npz", "--out", out])
    finally:
        S._write_ism_draws = orig
    check("the score table is written before the ISM draws", msg == "draws not written" and os.path.exists(out))

    orig = S.self_test
    S.self_test = lambda: 0 if S.SHARD == (0, 1) else 1
    try:
        code, _ = run(["--self-test", "--shard", "0/2"])
    finally:
        S.self_test = orig
    check("--self-test runs whole whatever --shard says", code == 0)

    man = os.path.join(tmp, "t.manifest.json")
    run(["--config", CONFIG, "--backend", "synthetic", "--shard", "1/2", "--free-grid", "--out", out,
         "--manifest", man])
    m = json.load(open(man))
    check("a shard's manifest names the shard and the flags that shaped its columns",
          m.get("_shard") == "1/2" and m["runtime"]["free_grid"] is True
          and m["runtime"]["free_mean_subtract"] is False and m["runtime"]["only_genes"] is None)
    run(["--config", CONFIG, "--backend", "synthetic", "--only-genes", "G1", "--out", out, "--manifest", man])
    m = json.load(open(man))
    check("a whole run's manifest names no shard, and records --only-genes",
          "_shard" not in m and m["runtime"]["only_genes"] == ["G1"] and "addons" not in m["runtime"])
    S.ADDONS.append("my_addon")     # as score.py --addon does: in place, since score.py holds the same list
    try:
        run(["--config", CONFIG, "--backend", "synthetic", "--out", out, "--manifest", man])
    finally:
        del S.ADDONS[:]
    m = json.load(open(man))
    check("the manifest lists the add-ons a launcher imported", m["runtime"].get("addons") == ["my_addon"])


def maps_of_earlier_genes(anchor):
    """Score five toy genes; at each map of gene k, count the maps of earlier genes still alive."""
    th = S.fill_defaults(dict(S.load_config(CONFIG), anchor=anchor))
    backend = S.make_backend(th, "synthetic")
    rank, maps, alive = {}, [], []
    orig = S.attribution_map

    def tracked(w, gene, r, a, th_, rho, be):
        m = orig(w, gene, r, a, th_, rho, be)
        if be is backend:                   # not the frame probe's maps
            k = rank.setdefault(gene.gid, len(rank))
            gc.collect()
            alive.append(sum(ref() is not None for j, ref in maps if j < k))
            maps.append((k, weakref.ref(m)))
        return m
    S.attribution_map = tracked
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            S.run_experiment(S.toy_cohort(n_genes=5), th, backend)
    finally:
        S.attribution_map = orig
    return len(maps), len(rank), max(alive, default=0)


def test_one_gene_of_maps():
    """The driver holds one gene's maps: none of an earlier gene's is alive while gene k's are computed. A run-wide
    cache would hold every map to the end of the run, and a group's maps kept until the next group's are gathered
    would hold two genes' at the peak."""
    for anchor in ("single-tss", "enhancer"):
        n_maps, n_genes, worst = maps_of_earlier_genes(anchor)
        check(f"the maps of one gene at a time, anchor={anchor} ({n_maps} maps of {n_genes} genes)",
              n_genes == 5 and worst == 0, f"{worst} of the earlier genes' maps alive")


def test_one_line_error():
    p = subprocess.run([sys.executable, "-I", "-B", os.path.join(ROOT, "score_eg.py"), "--config", CONFIG,
                        "--set", "model=enformerr", "--print-config"], capture_output=True, text=True, cwd=ROOT)
    check("python3 score_eg.py reports a refused configuration as one line",
          p.returncode == 1 and p.stderr.strip().count("\n") == 0 and "is not one of" in p.stderr, p.stderr[-300:])


def full_array_scalar(y, f, rho):
    """The plain gene scalar computed over the whole output, as the definition reads it."""
    z = y[:, list(f.tracks)]
    if f.ops["inverse_transform"]:
        z = S.unsquash(z, rho)
    per_bin = S._reduce_axis(z, axis=1, op=f.ops["track_agg"])
    total = S.reduce_over([per_bin[b] for b in f.bins], S.FROZEN_BIN_AGG)
    if not f.ops["log_scalar"]:
        return float(total)
    arg = total + S.FROZEN_PSEUDOCOUNT + S.LOG_EPS
    if arg <= 0.0:
        return -math.inf
    return float(math.log(arg, 2) if f.ops["log_base"] == "2" else math.log(arg))


def test_rows_first_scalar():
    rng = np.random.default_rng(0)
    metas = (S.ENFORMER_META, S.BORZOI_META,
             S.ModelMeta(name="enformer", seq_len=6001, bin_size=1, n_bins=5001, has_attention=False,
                         scalar_is_squashed=True, transform_generation="new", log_base="2", has_strand_column=False,
                         tracks={("cage", "k562"): (0, 1, 2, 3, 4, 5, 6, 7, 8)},
                         transform_constants={("cage", "k562"): (1.0, 0.5, 300.0)}))
    n = bad = 0
    for meta in metas:
        base = rng.random((meta.n_bins, max(meta.tracks[("cage", "k562")]) + 1)) * 700.0
        layouts = {"C float32": base.astype(np.float32), "C float64": base, "F float64": np.asfortranarray(base)}
        w = S.window_at(50_000_000, meta.seq_len)
        first = w.start + meta.crop_bins * meta.bin_size
        last = first + meta.n_bins * meta.bin_size - 1
        for tss in (w.centre, first, last, first + 3 * meta.bin_size):
            for strand in "+-":
                g = S.Gene("G", "chr1", strand, tss, (tss,), ((tss + 10, tss + 300),))
                for region, width in (("tss", 128), ("tss", 384), ("exons", None)):
                    for agg, logs, inv in ((a, lg, iv) for a in ("sum", "mean", "max")
                                           for lg in (True, False) for iv in (True, False)):
                        th = dict(assay="cage", cell_type="k562", region=region, tss_width=width,
                                  bin_overlap="any", readout_anchor="gene-tss", track_agg=agg,
                                  log_scalar=logs, inverse_transform=inv, strand_mask="off")
                        if (width or 0) % meta.bin_size or not S.readout_bins(g, w, th, meta):
                            continue
                        rho = S.resolve(dict(th, model=meta.name), meta)
                        f = S.gene_scalar_fn(g, w, th, rho)
                        for name, y in layouts.items():
                            got, want = f(y), full_array_scalar(y, f, rho)
                            n += 1
                            if np.float64(got).tobytes() != np.float64(want).tobytes():
                                bad += 1
    check(f"the gene scalar equals the whole-output reduction bit for bit ({n} readouts)", n > 0 and bad == 0,
          f"{bad} differ")

    # One readout row (bin_abs_order=before) over many tracks: the case the two-row minimum exists for, with the
    # readout pinned to the TSS at the output's centre and at both of its ends. A lone row sums its tracks in another
    # order, which shows on about half of all outputs, so the last row, the one the minimum clamps, is read on 16.
    meta = S.ModelMeta(name="enformer", seq_len=6001, bin_size=1, n_bins=5001, has_attention=False,
                       scalar_is_squashed=False, transform_generation="none", log_base="e", has_strand_column=False,
                       tracks={("cage", "k562"): tuple(range(24))})
    outputs = [rng.random((meta.n_bins, 24)) * 700.0 for _ in range(16)]
    w = S.window_at(50_000_000, meta.seq_len)
    first = w.start + meta.crop_bins * meta.bin_size
    th = dict(assay="cage", cell_type="k562", region="tss", tss_width=128, bin_overlap="any",
              readout_anchor="gene-tss", track_agg="sum", log_scalar=False, inverse_transform=False,
              strand_mask="off")
    rho = S.resolve(dict(th, model=meta.name), meta)
    n = bad = 0
    for tss in (w.centre, first, first + meta.n_bins - 1):
        g = S.Gene("G", "chr1", "+", tss, (tss,), ())
        for b in S.readout_bins(g, w, th, meta):
            f = S.gene_scalar_fn(g, w, th, rho, only_bin=b)
            for y in outputs if b == meta.n_bins - 1 else outputs[:1]:
                n += 1
                bad += np.float64(f(y)).tobytes() != np.float64(full_array_scalar(y, f, rho)).tobytes()
    check(f"...and on one readout row over 24 tracks ({n} readouts)", n > 0 and bad == 0, f"{bad} differ")


def main():
    tmp = tempfile.mkdtemp(prefix="engine-guards-")
    try:
        test_load_screen(tmp)
        test_main(tmp)
        test_one_gene_of_maps()
        test_one_line_error()
        test_rows_first_scalar()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"{'FAILED: ' + str(len(FAILS)) if FAILS else 'OK'}: engine guards")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
