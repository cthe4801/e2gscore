#!/usr/bin/env python3
"""
tests/test_map_mode.py -- the map pipeline (e2gmap/) on a synthetic backend, without a GPU, a FASTA or model weights.

    python3 tests/test_map_mode.py        # environment of e2gmap/requirements.txt; about 8 minutes on 8 cores

A toy differentiable model stands in for AlphaGenome behind the interface map mode uses (scalar_gradients, head_at,
set_checkpointing) with a 131,072 bp window (the window length comes from the model metadata). Real genes, real
readout positions (gene_scalar_fn, the genome-wide TSS sets) and the real element registry. Checks:
  - the map config: what map mode would not apply is refused; gene ids; the element registry's BED forms;
  - --cutoffs-from: a source release of other score settings or another readout unit is refused (also by derive);
  - the per-track readout catalog against the model's track metadata;
  - element scores = reduce_pair on the same map (identical); field = reduce_pair at the grid centres;
  - u from the piece signals = readout/u; the datasets of a gene file;
  - map_mode.py run: complete genes skipped, stale .part removed; out of memory -> checkpoints, recorded; a second
    failure -> ledger, the job continues, exit 76; the time guard -> exit 75; three failures -> skipped, exit 0; three
    failures of one kind in a row -> exit 1; the canary; the test hooks; a gene file of other settings stops the job;
  - map_build.py part and derive: one campaign and two give the same values; a later campaign of other elements is
    refused; a release without a readable config takes one with a note; the derived products, link files and
    notices; the cutoffs from another release;
  - run_map.py: the configuration it plans with; a --cutoffs-from it cannot read, or of other settings.
Test files go to a temporary directory ($TMPDIR), removed when every check passes. The last line is 'OK: map mode'
or 'FAILED: N'.
"""
import contextlib
import csv
import dataclasses
import gzip
import io
import json
import math
import os
import sys
import tempfile
import types
import zlib

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # the repository
for _p in (ROOT, os.path.join(ROOT, "addons"), os.path.join(ROOT, "e2gmap")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import score_eg as S                                    # noqa: E402

L_TEST = 131072
S.MODEL_META["alphagenome"] = dataclasses.replace(S.MODEL_META["alphagenome"], seq_len=L_TEST, n_bins=L_TEST)
import map_mode as MM                                   # noqa: E402
import torch                                            # noqa: E402

torch.set_num_threads(1)                                # the toy model is small: threads only contend on a busy host
GENES = ["ENSG00000116198", "ENSG00000130764", "ENSG00000171735", "ENSG00000157873"]   # chr1, both strands
REAL_ELEMENTS, ELEMENTS = MM.Elements, {}


def cached_elements(cfg):
    """MM.Elements, built once per element set: the test plans about 40 times, each a parse of the whole registry."""
    key = json.dumps([cfg["map"]["registry"], cfg["map"].get("registry_label"), cfg["map"]["screen_elements"]])
    if key not in ELEMENTS:
        ELEMENTS[key] = REAL_ELEMENTS(cfg)
    return ELEMENTS[key]


MM.Elements = cached_elements


class ToyBackend:
    """y[t, i] = softplus(sum_k W[t, :, k] . x[i + k - 2] + b[t]) at 1 bp; 128 bp heads = softplus of a window mean."""

    def __init__(self, meta):
        self.meta, self._torch, self.device = meta, torch, "cpu"
        self.crop_halo_bp, self.decoder_crop, self._last_crop = 2048, True, None
        self.weights = __file__
        g = torch.Generator().manual_seed(0)
        self.W = {h: torch.randn(n, 4, 5, generator=g) * 0.3 for h, n in (("rna_seq", 768), ("cage", 640),
                                                                         ("dnase", 384), ("atac", 256))}
        self.ckpt, self.oom_once, self.fail_always = False, set(), set()
        self.gid = None

    def set_checkpointing(self, on):
        self.ckpt = bool(on)

    def _y(self, xg, head, pos, cols):
        xp = torch.nn.functional.pad(xg[0].T, (2, 2))                       # (4, L + 4)
        win = torch.stack([xp[:, p:p + 5] for p in pos.tolist()])          # (n, 4, 5)
        return torch.nn.functional.softplus(torch.einsum("nck,tck->nt", win, self.W[head][cols]))

    def head_at(self, emb, head, cols, resolution=1):
        assert resolution == 128
        return torch.nn.functional.softplus(emb.mean(dim=1).T * self.W[head][cols].sum(dim=(1, 2)))

    def scalar_gradients(self, x, readouts, consume, after_forward=None):
        self.gid = CURRENT[0]
        if self.gid in self.fail_always or (self.gid in self.oom_once and not self.ckpt):
            if self.gid in self.oom_once:
                self.oom_once.discard(self.gid)
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (synthetic)")
        xg = torch.as_tensor(x, dtype=torch.float32)[None].requires_grad_(True)
        allpos = np.unique(np.concatenate([b for b, _, _ in readouts]))
        self._last_crop = (0, self.meta.seq_len)
        if after_forward is not None:
            with torch.no_grad():
                after_forward(xg.detach()[0].T.reshape(4, -1, 128).mean(dim=2)[None].repeat(1, 8, 1))
        pos, cols = {}, {}
        for b, h, c in readouts:
            pos.setdefault(h, set()).update(b.tolist())
            cols.setdefault(h, set()).update(np.asarray(c).tolist())
        pos = {h: np.array(sorted(v)) for h, v in pos.items()}
        cols = {h: np.array(sorted(v)) for h, v in cols.items()}
        ys = {h: self._y(xg, h, pos[h], torch.as_tensor(cols[h])) for h in pos}
        for j, (b, h, c) in enumerate(readouts):
            rows = torch.as_tensor(np.searchsorted(pos[h], b))
            cc = torch.as_tensor(np.searchsorted(cols[h], c))
            u = torch.log2(ys[h][rows][:, cc].mean(dim=1).sum() + S.FROZEN_PSEUDOCOUNT + S.LOG_EPS)
            g = torch.autograd.grad(u, xg, retain_graph=j < len(readouts) - 1)[0][0]
            consume(j, float(u), g)
        assert len(allpos)
        return {h: (pos[h], cols[h], ys[h].detach()) for h in pos}


def config_checks(cfg, tmp, check):
    """What map mode would not apply is refused before any work; gene ids; the element registry's BED forms."""
    def refused(change):
        c = json.loads(json.dumps(cfg))
        change(c)
        try:
            MM.readout_thetas(c)
            return ""
        except SystemExit as ex:
            return str(ex)
    msg = refused(lambda c: c.update(gencode="v46", bin_abs_order="before"))
    check("the map config passes; an engine setting map mode computes one way only is refused, naming it",
          refused(lambda c: None) == "" and "gencode='v46'" in msg and "bin_abs_order='before'" in msg)
    check("a key map mode sets itself (cell_type, abs_map) and a speed configuration other than reference are refused",
          "cell_type" in refused(lambda c: c.update(cell_type="nha"))
          and "abs_map" in refused(lambda c: c.update(abs_map=False))
          and "speed_configuration" in refused(lambda c: c["map"].update(speed_configuration="fast")))
    top = refused(lambda c: c.update(tss_width=640))
    check("a readout key at the top level, where each readout's own value would override it, is refused, naming it",
          "tss_width" in top and "readouts.<assay>" in top and "region" in refused(lambda c: c.update(region="exons")))
    check("readouts other than rnaseq and cage are refused (a third assay, a missing one)",
          refused(lambda c: c["readouts"].update(procap=dict(c["readouts"]["cage"], head="procap")))
          and refused(lambda c: c["readouts"].pop("cage")))
    check("an unknown readout or map key is refused (a misspelt readout_tss_set, a misspelt readout_ids)",
          "'readout_tss_sets'" in refused(lambda c: c["readouts"]["cage"].update(readout_tss_sets="canonical"))
          and "'readout_id'" in refused(lambda c: c["map"].update(readout_id=[])))
    check("a table of map.screen_elements without biosample terms in map.screen_truth is refused",
          "screen_truth" in refused(
              lambda c: c["map"]["screen_elements"].update(extra="inputs/gasperini2019.hg38.tsv.gz")))
    check("a readout's region and TSS set are map mode's; a stated exon set is accepted as the anchor exons only",
          "region" in refused(lambda c: c["readouts"]["rnaseq"].update(region="tss", tss_width=384))
          and "readout_tss_set" in refused(lambda c: c["readouts"]["cage"].update(readout_tss_set="protein-coding"))
          and refused(lambda c: c["readouts"]["rnaseq"].update(readout_exon_set="anchor-exons")) == ""
          and "readout_exon_set" in refused(lambda c: c["readouts"]["rnaseq"].update(readout_exon_set="gene-body")))
    gf = os.path.join(tmp, "genes_versioned.txt")
    open(gf, "w").write("# a comment line\nENSG00000171223.12\n")
    genes, _ = MM.load_genes(dict(cfg, map=dict(cfg["map"], genes=gf)))
    open(gf, "w").write("JUNB\n")
    try:
        MM.load_genes(dict(cfg, map=dict(cfg["map"], genes=gf)))
        sym = ""
    except SystemExit as ex:
        sym = str(ex)
    check("gene ids: a version suffix is ignored; a symbol is refused as no GENCODE v50 gene id",
          [g.gid for g in genes] == ["ENSG00000171223"] and "not a GENCODE v50 gene id" in sym)
    bed = os.path.join(tmp, "elements.bed")
    open(bed, "w").write("track name=mine\nchr1\t1000\t1400\nchrUn_x\t5\t9\nchr1\t500\t700\tid1\tEH1\tpELS\n")
    E = REAL_ELEMENTS(dict(cfg, map=dict(cfg["map"], registry=bed, registry_label="mine", screen_elements={})))

    def elements_refused(**mp):
        try:
            REAL_ELEMENTS(dict(cfg, map=dict(cfg["map"], **mp)))
            return ""
        except SystemExit as ex:
            return str(ex)
    open(os.path.join(tmp, "nochr.bed"), "w").write("1\t1000\t1400\n")
    open(os.path.join(tmp, "bed6.bed"), "w").write("chr1\t1000\t1400\tEH1\t0\t+\nchr1\t500\t700\tEH2\t0\t.\n")
    check("the registry: plain or gzipped BED3 to BED6, other contigs skipped, named by map.registry_label; a BED3 "
          "element is named chrom:start-end; a registry of no chr1-22, X or Y element, a standard BED6 file (column 6 "
          "a strand) or a label that names a screen is refused",
          E.accession == ["EH1", "chr1:1000-1400"] and E.cls == ["pELS", ""] and E.source == ["mine", "mine"]
          and E.registry.all() and "no element" in elements_refused(registry=os.path.join(tmp, "nochr.bed"))
          and "strands" in elements_refused(registry=os.path.join(tmp, "bed6.bed"), registry_label="mine")
          and "names a screen" in elements_refused(registry=bed, registry_label="k562-crispri-screen"))
    open(os.path.join(tmp, "bed4.bed"), "w").write("chr1\t1000\t1400\tmyname\n")
    open(os.path.join(tmp, "bed5.bed"), "w").write("chr1\t1000\t1400\tmyname\t500\nchr1\t500\t700\tother\t0\n")
    E4 = REAL_ELEMENTS(dict(cfg, map=dict(cfg["map"], registry=os.path.join(tmp, "bed4.bed"), registry_label="mine",
                                          screen_elements={})))
    check("a standard BED4 registry's names (column 4) are not read; a standard BED5 file (column 5 a score) is refused",
          E4.accession == ["chr1:1000-1400"]
          and "numbers" in elements_refused(registry=os.path.join(tmp, "bed5.bed"), registry_label="mine"))


def cutoffs_from_checks(cfg, tmp, check):
    """--cutoffs-from: the source release's settings, from the config its catalog records or, without one, from a
    bridge gene file's, against the config of the scores the cutoffs are to cut."""
    import h5py
    cut = {a: dict(undivided=0.1, normalised=1.0) for a in MD.ASSAYS}

    def copied(name, recorded=None, bridge=None):
        """(what copied_cutoffs did with a release recording these configs, what it printed)"""
        d = os.path.join(tmp, "cutoffs_from", name)
        os.makedirs(os.path.join(d, "bridge"))
        cat = dict(cutoffs=cut, **({} if recorded is None else dict(config=recorded)))
        if bridge is not None:
            cat["bridge"] = ["G"]
            with h5py.File(os.path.join(d, "bridge", "G.h5"), "w") as f:
                f.attrs["config"] = json.dumps(bridge)
        json.dump(cat, open(os.path.join(d, "catalog.json"), "w"))
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                got = MD.copied_cutoffs(os.path.join(d, "catalog.json"), cfg)
            return ("taken" if got["cage"] == cut["cage"] else "other cutoffs"), out.getvalue()
        except SystemExit as ex:
            return str(ex), out.getvalue()

    def variant(change):
        c = json.loads(json.dumps(cfg))
        change(c)
        return c
    kernel = variant(lambda c: c.update(gaussian_sigma=535))
    check("--cutoffs-from: a release of these settings is taken, also with other activity heads",
          copied("same", cfg) == ("taken", "")
          and copied("heads", variant(lambda c: c["map"].update(tier2_heads=["dnase"]))) == ("taken", ""))
    check("--cutoffs-from: a release of another kernel or readout unit is refused, naming the setting, whether its "
          "catalog or a bridge gene file records the config",
          "gaussian_sigma" in copied("kernel", kernel)[0]
          and "readout_unit" in copied("unit", variant(lambda c: c["map"].update(readout_unit="biosample")))[0]
          and "gaussian_sigma" in copied("bridge_kernel", bridge=kernel)[0]
          and copied("bridge_same", bridge=cfg) == ("taken", ""))
    taken, note = copied("none")
    check("--cutoffs-from: a release that records no config is taken with a note", taken == "taken" and "note" in note)


def catalog_checks(cfg, cat, check):
    """The map config's per-track catalog against the track metadata."""
    df = MM.track_metadata()
    n = {a: sum(r["assay"] == a for r in cat) for a in cfg["readouts"]}
    check("669 readouts, one per experiment (RNA-seq 396, CAGE 273: the config's expect)",
          len(cat) == 669 and n == {a: r["expect"] for a, r in cfg["readouts"].items()} and n == dict(rnaseq=396, cage=273))
    units = {}
    for r in cat:
        units.setdefault(r["unit"], []).append(r)
    check("563 units (the biosample readouts); exactly one default per unit, first in its unit",
          len(units) == 563 and all(sum(r["default"] for r in rs) == 1 and rs[0]["default"] for rs in units.values()))
    check("readout ids unique, unit|track", len({r["id"] for r in cat}) == len(cat)
          and all(r["id"] == f"{r['unit']}|{r['track']}" for r in cat))
    row = {(rr["output_type"], int(rr["track_index"])): rr for rr in df.to_dict("records")}

    def meta(rr):
        return {k: str(v) for k, v in rr.items() if k not in MM.TWIN_SKIP}
    ok, used = True, set()
    for r in cat:
        p, m = r["tracks"]["+"], r["tracks"]["-"]
        a, b = row[(r["head"], p[0])], row[(r["head"], m[0])]
        if r["strandedness"] == "stranded":
            ok &= (len(p) == len(m) == 1 and a["strand"] == "+" and b["strand"] == "-" and meta(a) == meta(b)
                   and r["track"] == p[0])
            used.add((r["head"], m[0]))
        else:
            ok &= p == m and len(p) == 1 and a["strand"] == "." and r["track"] == p[0]
    minus = {(rr["output_type"], int(rr["track_index"])) for rr in row.values()
             if rr["output_type"] in ("rna_seq", "cage") and rr["strand"] == "-" and isinstance(rr["ontology_curie"], str)}
    check("a stranded readout is a '+' track and its '-' twin (same name and metadata), every '-' track once; "
          "an unstranded readout is one '.' track for both strands", ok and used == minus)
    k = {r["assay"]: r for r in cat if r["ontology"] == "EFO:0002067" and r["default"]}
    check("defaults on K562: RNA-seq total, stranded (120/391) over polyA+ and unstranded; CAGE hCAGE (150/423)",
          k["rnaseq"]["tracks"] == {"+": [120], "-": [391]} and k["cage"]["tracks"] == {"+": [150], "-": [423]})
    try:
        MM.readout_catalog(cfg, df.drop(df[(df.output_type == "rna_seq") & (df.track_index == 391)].index))
        loud = False
    except SystemExit as ex:
        loud = "twin" in str(ex)
    check("a '+' track without its '-' twin stops the catalog", loud)
    old = dict(cfg, map=dict(cfg["map"], readout_unit="biosample"),
               readouts={a: dict(r, expect=r["units"]) for a, r in cfg["readouts"].items()})
    check("the biosample mode stays: one readout per unit (563), id = unit",
          sorted(r["id"] for r in MM.readout_catalog(old, df)) == sorted(units))


REAL_MACHINE = MM.Machine


def make_machine(meta):
    mc = REAL_MACHINE.__new__(REAL_MACHINE)
    mc.meta, mc.L, mc.be, mc.torch = meta, meta.seq_len, ToyBackend(meta), torch
    mc.ar = np.arange(mc.L)
    mc.pool = MM.ThreadPoolExecutor(max_workers=2)
    return mc


def main():
    tmp = tempfile.mkdtemp(prefix="map_mode_test_")
    gene_file = os.path.join(tmp, "genes.txt")
    open(gene_file, "w").write("\n".join(GENES) + "\n")
    cfg = MM.load_cfg(MM.DEFAULT_CONFIG)
    cfg["map"]["genes"] = gene_file
    cfg["map"]["time_model"] = dict(forward_s=1, backward_s=1, backward_s_per_kb=0, ckpt_factor=1.5, overhead_s=1)
    cat = MM.readout_catalog(cfg, MM.track_metadata())
    toy_units = ("rnaseq|CL:0000127|", "rnaseq|EFO:0002067|", "cage|EFO:0002067|")   # astrocyte and K562, every track
    small = [r for r in cat if r["unit"] in toy_units]
    plan = MM.Plan(cfg, "12:00:00", small)
    meta = S.MODEL_META["alphagenome"]
    mc = make_machine(meta)
    mc.field = MM.Field(plan.th["rnaseq"], plan.L)
    rho = {k: S.resolve(t, meta) for k, t in plan.th.items()}
    t2 = {"dnase": torch.arange(5), "atac": torch.arange(3)}
    thk = (dict(plan.th["rnaseq"], abs_map=True, normalise="none"), dict(plan.th["rnaseq"], abs_map=False, normalise="none"))
    fails = []

    def check(name, cond):
        print(("ok    " if cond else "FAIL  ") + name, flush=True)
        if not cond:
            fails.append(name)

    config_checks(cfg, tmp, check)
    cutoffs_from_checks(cfg, tmp, check)
    catalog_checks(cfg, cat, check)
    gi_of = {g.gid: i for i, g in enumerate(plan.genes)}
    with gzip.open(os.path.join(MM.ROOT, cfg["map"]["screen_elements"][MD.CUTOFF_SCREEN]), "rt") as fh:
        pos = [(int(r["enhancer_start"]) + int(r["enhancer_end"])) // 2 - plan.windows[gi_of[r["gene_id"]]].start
               for r in csv.DictReader(fh, delimiter="\t") if int(r["significant"]) == 1 and r["gene_id"] in gi_of]
    pc = MD.plan_cutoffs(plan)
    check("plan: the K562 screen's positives among the genes and in reach, and whether derive can set the cutoffs",
          pc["positives"] == len(pos) > 0 and pc["positives_in_window"] == sum(0 <= m < plan.L for m in pos)
          and pc["from_these_genes"] == (pc["positives_in_window"] >= math.ceil(MD.RECALL * len(pos)))
          and pc["default_readouts"])
    check("the toy catalog: astrocyte RNA-seq, K562's 3 RNA-seq tracks (one unstranded) and K562 CAGE",
          [r["id"] for r in small] == ["rnaseq|CL:0000127||5", "rnaseq|EFO:0002067||120", "rnaseq|EFO:0002067||119",
                                       "rnaseq|EFO:0002067||571", "cage|EFO:0002067||150"])
    per_assay, MM.CANARY_PER_ASSAY = MM.CANARY_PER_ASSAY, 2
    try:
        two = MM.canary_readouts(cat)
    except ZeroDivisionError:
        two = []
    finally:
        MM.CANARY_PER_ASSAY = per_assay
    check("2 readouts per assay (K562 + one) need no division by zero",
          len(two) == 4 and sum(r["ontology"] == "EFO:0002067" and r["default"] for r in two) == 2)
    sub = MM.canary_readouts(cat)                                           # on the real catalog
    check("canary readouts: 12 RNA-seq and 12 CAGE, the two K562 default readouts, evenly spaced, the same each time",
          [r["assay"] for r in sub].count("rnaseq") == 12 and [r["assay"] for r in sub].count("cage") == 12
          and sum(r["ontology"] == "EFO:0002067" and r["default"] for r in sub) == 2 and sub == MM.canary_readouts(cat))
    # one gene: arithmetic and schema
    gi = 0
    g, w = plan.genes[gi], plan.windows[gi]
    mc.be.gid = g.gid
    out, attrs, truth, _ = MM.gene_registry(mc, plan, gi, rho, t2, thk, small, set(range(len(small))))
    rows = out["pairs/element"]
    enhs = [plan.E.enhancer(i) for i in rows]
    ok_scores = ok_field = True
    for j, r in enumerate(small):
        if r["id"] not in truth:
            continue
        G = truth[r["id"]]
        ref = np.argmax(MM_onehot_cache[g.gid], axis=1)
        C = mc.signed_map(G, ref, thk[0])
        pm = S.PostMapCache()
        eng = np.array([[S.reduce_pair(C, e, w, thk[k], 1, cache=pm) for k in (0, 1)] for e in enhs], np.float32)
        ok_scores &= np.array_equal(eng, out["pairs/score"][:, j, :])
        for b in (0, 5, 100, len(mc.field.c) // 2, len(mc.field.c) - 1):
            e = S.Enhancer(chrom=g.chrom, start=int(w.start + mc.field.c[b]), end=int(w.start + mc.field.c[b] + 1), eid="c")
            for k in (0, 1):
                ref_s = S.reduce_pair(C, e, w, thk[k], 1, cache=pm)
                ok_field &= abs(float(out["grad/field"][j, k, b]) - ref_s) <= 1e-6 * max(abs(ref_s), 1e-30)
    check("element scores identical to reduce_pair (float32)", ok_scores)
    check("field equals reduce_pair at grid centres (1e-6)", ok_field)
    for assay, ds in (("rnaseq", "readout/exon_track_signal"), ("cage", "readout/tss_track_signal")):
        want = sorted({t for r in small if r["assay"] == assay for t in r["tracks"][g.strand]})
        s = out[ds].astype(np.float64)
        good = True
        for j, r in enumerate(small):
            if r["assay"] == assay and np.isfinite(out["readout/u"][j]):
                cols = [want.index(t) for t in r["tracks"][g.strand]]
                u2 = np.log2(s[:, cols].mean(axis=1).sum() + S.LOG_EPS)
                good &= abs(2 ** u2 / 2 ** float(out["readout/u"][j]) - 1) < 1e-5
        check(f"u from {ds} pieces", good)
    path = os.path.join(tmp, "genes", f"{g.gid}.h5")
    os.makedirs(os.path.dirname(path))
    MM.write_gene(path, out, dict(attrs, gene_id=g.gid))
    import h5py
    with h5py.File(path) as f:
        R = len(small)
        shapes = {"readout/u": (R,), "grad/divisors": (R, 10), "grad/field": (R, 2, plan.L // 128),
                  "pairs/score": (len(rows), R, 2), "activity/mean": (len(out["activity/element"]), 8)}
        check("datasets and shapes", all(f[k].shape == v for k, v in shapes.items()))
        check("float32 / int32 only", all(f[k].dtype in (np.float32, np.int32) for k in
                                                 ["readout/u", "grad/divisors", "grad/field", "pairs/score",
                                                  "pairs/element", "pairs/mid", "activity/mean", "readout/exons"]))
    recovery(tmp, cfg, small, plan, check)
    unit_derive(check)
    if fails or os.environ.get("KEEP_TEST_FILES"):
        print(f"(test files in {tmp})")
    else:                                            # ~100 MB a run
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"FAILED: {len(fails)}" if fails else "OK: map mode", flush=True)
    return 1 if fails else 0


def recovery(tmp, cfg, small, plan, check):
    """The failure handling of map_mode.py run, the canary, the test hooks, and map_build.py, with the toy machine."""
    import yaml
    cfg_path = os.path.join(tmp, "map.yaml")
    yaml.safe_dump(cfg, open(cfg_path, "w"), sort_keys=False)            # the readouts in the catalog's order
    Real = MM.Machine
    toy = {}

    def factory(a, th, *args):
        mc = make_machine(S.MODEL_META["alphagenome"])
        mc.field = MM.Field(th, mc.L)
        toy["mc"] = mc
        return mc
    MM.Machine, MM.readout_catalog = factory, lambda cfg, df: small
    gdir, out = os.path.join(tmp, "run", "genes"), os.path.join(tmp, "run", "shard0.json")
    argv = ["run", "--config", cfg_path, "--shard", "0/1", "--out", out, "--gene-dir", gdir, "--fasta", __file__,
            "--device", "cpu", "--time-limit", "12:00:00", "--reserve-s", "0"]
    gids = [g.gid for g in plan.genes]
    try:
        # 1. a gene that runs out of memory once and a gene that always fails
        factory_hooks = dict(oom=gids[1], bad=gids[2])
        orig = factory

        def factory2(a, th, *args):
            mc = orig(a, th)
            mc.be.oom_once, mc.be.fail_always = {factory_hooks["oom"]}, {factory_hooks["bad"]}
            return mc
        MM.Machine = factory2
        rc1 = MM.main(argv)
        import h5py
        with h5py.File(os.path.join(gdir, f"{gids[1]}.h5")) as f:
            fell = bool(f.attrs["fell_back_to_checkpoints"])
        check("out of memory -> the full gene again with checkpoints, recorded", fell)
        led = [ln.split("\t") for f in os.listdir(os.path.join(tmp, "run", "ledger"))
               for ln in open(os.path.join(tmp, "run", "ledger", f))]
        check("the failing gene is in the ledger, the job went on and exits 76 (genes left for a retry)",
              rc1 == MM.EXIT_RETRY and any(r[1] == gids[2] for r in led) and os.path.exists(os.path.join(gdir, f"{gids[3]}.h5")))
        check("shard summary not written while a gene is open", not os.path.exists(out))
        # 2. resume: a removed file and a stale .part; then two more failures -> skipped
        os.remove(os.path.join(gdir, f"{gids[0]}.h5"))
        open(os.path.join(gdir, f"{gids[0]}.h5.part"), "w").write("stale")
        rc2 = MM.main(argv)
        check("the removed gene is computed again and no .part remains",
              os.path.exists(os.path.join(gdir, f"{gids[0]}.h5")) and not os.path.exists(os.path.join(gdir, f"{gids[0]}.h5.part")))
        rc3 = MM.main(argv)
        check("a gene that always fails: exit 76 in jobs 1 and 2, skipped in job 3, and the shard exits 0",
              rc2 == MM.EXIT_RETRY and rc3 == 0 and os.path.exists(os.path.join(gdir, f"{gids[2]}.h5.skipped"))
              and os.path.exists(out))
        summ = json.load(open(out))
        check("shard summary counts the skipped gene", summ["status"]["skipped"] == 1)
        # 3. the time guard: a fresh gene dir and a time limit too short for any gene
        argv_t = list(argv)
        argv_t[argv_t.index(gdir)] = os.path.join(tmp, "run2", "genes")
        argv_t[argv_t.index(out)] = os.path.join(tmp, "run2", "shard0.json")
        argv_t[argv_t.index("--reserve-s") + 1] = str(12 * 3600 - 1)        # the deadline falls before the first gene
        MM.Machine = factory
        rc4 = MM.main(argv_t)
        check("the time guard stops before a gene that does not fit, exit 75",
              rc4 == MM.EXIT_INCOMPLETE and not os.listdir(os.path.join(tmp, "run2", "genes")))
        # 3b. a write error is a failed attempt, never a silent success; a non-CUDA gene error does not stop the shard
        argv_w = list(argv)
        argv_w[argv_w.index(gdir)] = os.path.join(tmp, "run3", "genes")
        argv_w[argv_w.index(out)] = os.path.join(tmp, "run3", "shard0.json")
        real_write, real_reg = MM.write_gene, MM.gene_registry

        def bad_write(path, out_, attrs):
            if attrs["gene_id"] == gids[0]:
                raise OSError(28, "No space left on device (synthetic)")
            return real_write(path, out_, attrs)

        def bad_reg(mc, plan_, gi, *rest):
            if plan_.genes[gi].gid == gids[3]:
                raise ValueError("a data problem (synthetic)")
            return real_reg(mc, plan_, gi, *rest)
        MM.write_gene, MM.gene_registry = bad_write, bad_reg
        try:
            rc5 = MM.main(argv_w)
        finally:
            MM.write_gene, MM.gene_registry = real_write, real_reg
        led3 = [ln.split("\t") for f in os.listdir(os.path.join(tmp, "run3", "ledger"))
                for ln in open(os.path.join(tmp, "run3", "ledger", f))]
        g3 = os.path.join(tmp, "run3", "genes")
        check("a write error goes to the ledger and the gene stays open",
              any(r[1] == gids[0] and r[3] == "write-error" for r in led3) and not os.path.exists(os.path.join(g3, f"{gids[0]}.h5")))
        check("a non-CUDA gene error is recorded, the shard goes on and exits 76",
              rc5 == MM.EXIT_RETRY and any(r[1] == gids[3] and r[3] == "ValueError" for r in led3)
              and os.path.exists(os.path.join(g3, f"{gids[1]}.h5")))
        check("no temp file is left behind", not [f for f in os.listdir(g3) if f.endswith(".part")])
        # 3c. a systematic error (every gene fails the same way) stops the job after three in a row
        argv_s = list(argv)
        argv_s[argv_s.index(gdir)] = os.path.join(tmp, "run4", "genes")
        argv_s[argv_s.index(out)] = os.path.join(tmp, "run4", "shard0.json")

        def all_bad(*args, **kw):
            raise KeyError("a systematic problem (synthetic)")
        MM.gene_registry = all_bad
        try:
            rc6 = MM.main(argv_s)
        finally:
            MM.gene_registry = real_reg
        led4 = [ln for f in os.listdir(os.path.join(tmp, "run4", "ledger"))
                for ln in open(os.path.join(tmp, "run4", "ledger", f))]
        check("a systematic error stops the job after 3 failures in a row, no gene skipped",
              rc6 == 1 and len(led4) == 3 and not [f for f in os.listdir(os.path.join(tmp, "run4", "genes"))
                                                   if f.endswith(".skipped")])
        # 3d. the last three genes of a shard failing the same way are systematic too: exit 1, not 76
        argv_e = list(argv)
        argv_e[argv_e.index(gdir)] = os.path.join(tmp, "run5", "genes")
        argv_e[argv_e.index(out)] = os.path.join(tmp, "run5", "shard0.json")

        def last_bad(mc, plan_, gi, *rest):                              # no success in between: deterministic
            if plan_.genes[gi].gid == gids[0]:
                raise ValueError("another kind first (synthetic)")
            raise KeyError("a systematic problem at the end of the shard (synthetic)")
        MM.gene_registry = last_bad
        try:
            rc7 = MM.main(argv_e)
        finally:
            MM.gene_registry = real_reg
        check("three failures of one kind at the end of the shard: exit 1, not 76", rc7 == 1)
        # 3e. the stop counts first attempts only: a retry and a skip never stop the job, a computed gene resets it

        def jobs_with(name, bad, oom=True):
            """Exit codes of three jobs on a fresh gene directory where the genes `bad` always fail."""
            argv_r = list(argv)
            argv_r[argv_r.index(gdir)] = os.path.join(tmp, name, "genes")
            argv_r[argv_r.index(out)] = os.path.join(tmp, name, "shard0.json")

            def factory_bad(a, th, *args):
                mc = factory(a, th)
                mc.be.fail_always = set(bad) if oom else set()
                return mc

            def reg_bad(mc, plan_, gi, *rest):
                if not oom and plan_.genes[gi].gid in bad:
                    raise KeyError("bad gene data (synthetic)")
                return real_reg(mc, plan_, gi, *rest)
            MM.Machine, MM.gene_registry = factory_bad, reg_bad
            try:
                return [MM.main(argv_r) for _ in range(3)], os.path.join(tmp, name, "genes")
            finally:
                MM.Machine, MM.gene_registry = factory, real_reg
        rcs, g6 = jobs_with("run6", gids[:3])
        check("three always-failing genes before a good one: exits 1, 76, 0, and the good gene is computed",
              rcs == [1, MM.EXIT_RETRY, 0] and os.path.exists(os.path.join(g6, f"{gids[3]}.h5")))
        rcs, _ = jobs_with("run7", gids[1:])
        check("three always-failing genes after a good one: exits 1, 76, 0 (no stop in a retry or on a skip)",
              rcs == [1, MM.EXIT_RETRY, 0])
        rcs, _ = jobs_with("run8", [gids[0], gids[2], gids[3]], oom=False)
        check("a gene computed between the failures resets the stop: exits 76, 76, 0", rcs == [MM.EXIT_RETRY, MM.EXIT_RETRY, 0])
        # 3f. outcomes are final when the write is collected, in gene order
        import errno
        import time

        def fresh(name):
            argv_f = list(argv)
            argv_f[argv_f.index(gdir)] = os.path.join(tmp, name, "genes")
            argv_f[argv_f.index(out)] = os.path.join(tmp, name, "shard0.json")
            return argv_f

        def no_write(path, out_, attrs):
            raise OSError(errno.EDQUOT, "Disk quota exceeded (synthetic)")

        def slow_first(path, out_, attrs):                                # collected after the later genes failed
            if attrs["gene_id"] == gids[0]:
                time.sleep(2)
            return real_write(path, out_, attrs)

        def later_bad(mc, plan_, gi, *rest):
            if plan_.genes[gi].gid != gids[0]:
                raise KeyError("bad gene data (synthetic)")
            return real_reg(mc, plan_, gi, *rest)
        MM.write_gene = no_write
        try:
            rc9 = MM.main(fresh("run9"))
        finally:
            MM.write_gene = real_write
        check("every write fails (a systematic write error): three write errors in a row stop the job, exit 1", rc9 == 1)
        MM.write_gene, MM.gene_registry = slow_first, later_bad
        try:
            rc10 = MM.main(fresh("run10"))
        finally:
            MM.write_gene, MM.gene_registry = real_write, real_reg
        check("an earlier gene's write collected after three later failures does not reset them: exit 1", rc10 == 1)
        # 3g. canary: a gene file of the run above is the reference
        import shutil
        cg = next(gid for i, gid in enumerate(gids)                          # a complete gene that shares its window
                  if os.path.exists(os.path.join(gdir, f"{gid}.h5")) and (plan.owner == i).any()
                  and (plan.owner[plan.E.in_window(plan.genes[i].chrom, plan.windows[i].start,
                                                   plan.windows[i].start + plan.L)] != i).any())
        one = os.path.join(tmp, "genes_canary.txt")
        open(one, "w").write(cg + "\n")
        rc_ref = MM.main(fresh("run_ref") + ["--genes", one, "--threads", "2"])   # the reference: a one-gene run
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        multi_ref = os.path.join(gdir, f"{cg}.h5")                          # the same gene in the 4-gene campaign
        ref, per_assay = os.path.join(tmp, "run_ref", "genes", f"{cg}.h5"), MM.CANARY_PER_ASSAY
        cp = MM.canary_plan(plan, cg)
        check("canary setup: a one-gene reference; in the campaign another gene owns part of the canary gene's window",
              rc_ref == 0 and os.path.exists(ref) and len(cp.genes) == 1 and cp.windows[0].start ==
              plan.windows[gids.index(cg)].start and int((plan.owner == gids.index(cg)).sum()) < int((cp.owner == 0).sum()))
        check("map_mode.py run --threads 2 runs the model on 2 threads", threads == 2)

        def canary_result(name):
            d = os.path.join(tmp, name, "canary")
            names = os.listdir(d) if os.path.isdir(d) else []
            return json.load(open(os.path.join(d, names[0]))) if len(names) == 1 else None

        def gene_files(name):
            return [f for f in os.listdir(os.path.join(tmp, name, "genes")) if f.endswith(".h5")]
        MM.CANARY_PER_ASSAY = 1                                              # a true subset: the two K562 readouts
        try:
            rc11 = MM.main(fresh("run11") + ["--canary-ref", ref])
        finally:
            MM.CANARY_PER_ASSAY = per_assay
        c11 = canary_result("run11")
        check("canary: a one-gene reference agrees on a readout subset in a campaign where the gene shares its window "
              "(own plan); result written, the shard runs",
              rc11 == 0 and c11 is not None and c11["passed"] and c11["gene_id"] == cg
              and len(c11["readouts"]) == 2 and all("EFO:0002067" in r for r in c11["readouts"])
              and sorted(c11["rel"]) == sorted(MM.CANARY_VALUES) and max(c11["rel"].values()) <= 2.1e-6)
        others = os.path.join(tmp, "genes_others.txt")
        open(others, "w").write("".join(g + "\n" for g in gids if g != cg))
        MM.CANARY_PER_ASSAY = 1
        try:
            rc11b = MM.main(fresh("run11b") + ["--genes", others, "--canary-ref", ref])
            rc11c = MM.main(fresh("run11c") + ["--canary-ref", multi_ref])
        finally:
            MM.CANARY_PER_ASSAY = per_assay
        c11b, c11c = canary_result("run11b"), canary_result("run11c")
        check("canary: a campaign without the canary gene runs it too, and passes",
              rc11b == 0 and c11b is not None and c11b["passed"] and c11b["gene_id"] == cg and gene_files("run11b"))
        check("canary: a reference made in a multi-gene campaign (other element owners) fails with that reason, exit 1",
              rc11c == 1 and c11c is not None and not c11c["passed"] and "one-gene run" in c11c["reason"]
              and not gene_files("run11c"))
        bad = os.path.join(tmp, "perturbed.h5")
        shutil.copy(ref, bad)
        with h5py.File(bad, "r+") as f:
            sc = f["pairs/score"][()]
            sc[np.unravel_index(np.nanargmax(np.abs(sc)), sc.shape)] *= 1.001
            f["pairs/score"][...] = sc
        rc12 = MM.main(fresh("run12") + ["--canary-ref", bad])
        c12 = canary_result("run12")
        check("canary: one score x 1.001 in the reference fails: exit 1, worst pairs/score, no gene file",
              rc12 == 1 and c12 is not None and not c12["passed"] and c12["worst"] == "pairs/score" and not gene_files("run12"))
        rc13 = MM.main(fresh("run13") + ["--canary-ref", os.path.join(tmp, "missing.h5")])
        check("canary: a missing reference exits 1 before any gene", rc13 == 1 and not gene_files("run13"))
        check("no --canary-ref, no canary", canary_result("run") is None and not os.path.exists(os.path.join(tmp, "run", "canary")))
        # 3h. the canary refuses degenerate, mis-shaped and perturbed references

        def run_main(argv_):
            try:
                return MM.main(argv_)
            except BaseException as ex:                                      # argparse's SystemExit, an uncaught error
                return repr(ex)

        def changed_ref(name, change):
            p = os.path.join(tmp, name + ".h5")
            shutil.copy(ref, p)
            with h5py.File(p, "r+") as f:
                change(f)
            return p

        def scale_max(key):
            def change(f):
                arr = f[key][()]
                arr[np.unravel_index(np.nanargmax(np.abs(arr)), arr.shape)] *= 1.001
                f[key][...] = arr
            return change

        def all_nan(f):
            for k in ("readout/u", "grad/divisors", "grad/field", "pairs/score"):
                f[k][...] = np.nan

        def nan_canary(mc, plan_, gi, rho_, t2_, thk_, cat_, *rest):           # the canary gene outside every window
            out_, attrs_, t_, m_ = real_reg(mc, plan_, gi, rho_, t2_, thk_, cat_, *rest)
            if cat_ is not small:
                for k in ("readout/u", "grad/divisors", "grad/field", "pairs/score"):
                    out_[k][...] = np.nan
            return out_, attrs_, t_, m_
        MM.gene_registry = nan_canary
        try:
            rc14 = run_main(fresh("run14") + ["--canary-ref", changed_ref("degenerate", all_nan)])
        finally:
            MM.gene_registry = real_reg
        check("a degenerate reference (no finite canary readout, all NaN in both) fails", rc14 == 1)

        def short_field(f):
            arr = f["grad/field"][()]
            del f["grad/field"]
            f.create_dataset("grad/field", data=arr[..., :-1])
        rc15 = run_main(fresh("run15") + ["--canary-ref", changed_ref("short", short_field)])
        c15 = canary_result("run15")
        check("a reference of another shape: exit 1 with the reason in the canary file, not an uncaught error",
              rc15 == 1 and c15 is not None and "shape" in c15["reason"] and not gene_files("run15"))
        rc16 = run_main(fresh("run16") + ["--canary-ref", changed_ref("activity", scale_max("activity/mean"))])
        c16 = canary_result("run16")
        check("the element activity is compared too", rc16 == 1 and c16 is not None and c16["worst"] == "activity/mean")
        rc17 = run_main(fresh("run17") + ["--canary-ref", changed_ref("pieces", scale_max("readout/exon_track_signal"))])
        c17 = canary_result("run17")
        check("canary: the piece signals are compared too; the canary file names the job and the GPU",
              rc17 == 1 and c17 is not None and c17["worst"] == "readout/exon_track_signal"
              and c17["job"] == MM.job_id() and c17["gpu"] == "cpu")
        os.makedirs(os.path.join(tmp, "run18", "canary"))
        os.chmod(os.path.join(tmp, "run18", "canary"), 0o555)
        try:
            rc18 = run_main(fresh("run18") + ["--canary-ref", ref])
        finally:
            os.chmod(os.path.join(tmp, "run18", "canary"), 0o755)
        check("a passing canary whose file cannot be written warns and the job goes on", rc18 == 0)
        # 3i. test hooks (MAP_MODE_TEST_FAIL): C0- campaigns only; oom -> the checkpoint fallback; error -> a ledger row
        import contextlib
        import io

        def hooked(name, extra, spec_):                                     # (exit, stdout) of one job with the hooks
            os.environ[MM.TEST_FAIL_ENV], buf = spec_, io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    rc_ = run_main(fresh(name) + extra)
            finally:
                del os.environ[MM.TEST_FAIL_ENV]
            return rc_, buf.getvalue()

        def datasets(path):
            d = {}
            with h5py.File(path, "r") as f:
                f.visititems(lambda k, v: d.__setitem__(k, v[()]) if isinstance(v, h5py.Dataset) else None)
                return d, dict(f.attrs)

        def normal_ckpt_off(i, gid):
            p = os.path.join(gdir, f"{gid}.h5")
            return os.path.exists(p) and not datasets(p)[1]["ckpt"] and bool((plan.owner == i).any())
        hg = next(gid for i, gid in enumerate(gids) if normal_ckpt_off(i, gid))  # computed normally, owns elements
        eg = next(gid for gid in gids if gid != hg)
        spec = f"{hg}:oom,{eg}:error"
        rc25, _ = hooked("run25", [], spec)
        rc25b, _ = hooked("run25b", ["--campaign", "C0-hooks"], "ENSG00000000000:oom")
        check("test hooks are refused in campaign C1 (the map's campaign) and for a gene not in the campaign; no job runs",
              "campaign is C1" in str(rc25) and "ENSG00000000000" in str(rc25b)
              and not os.path.exists(os.path.join(tmp, "run25")) and not os.path.exists(os.path.join(tmp, "run25b")))
        rc26, out26 = hooked("run26", ["--campaign", "C0-hooks"], spec)
        g26 = os.path.join(tmp, "run26", "genes")
        d26, at26 = datasets(os.path.join(g26, f"{hg}.h5")) if os.path.exists(os.path.join(g26, f"{hg}.h5")) else ({}, {})
        d0, _ = datasets(os.path.join(gdir, f"{hg}.h5"))
        same = sorted(d26) == sorted(d0) and all(np.array_equal(d26[k], d0[k], equal_nan=d0[k].dtype.kind == "f")
                                                 for k in d0)
        check("oom hook: out of memory after the forward, the checkpoint fallback runs, the gene completes with "
              "checkpoints on (test_hook recorded), values identical to the normal run (toy)",
              "TEST HOOK ACTIVE" in out26 and f"{hg}: out of memory with checkpoints off" in out26
              and at26.get("ckpt") and at26.get("fell_back_to_checkpoints") and at26.get("test_hook") == "oom" and same)
        led26 = [ln.rstrip("\n").split("\t") for f in os.listdir(os.path.join(tmp, "run26", "ledger"))
                 for ln in open(os.path.join(tmp, "run26", "ledger", f))]
        check("error hook: both paths fail (out of memory, then a RuntimeError with checkpoints on), the ledger "
              "records the gene with test_hook, the other genes complete, exit 76",
              rc26 == MM.EXIT_RETRY and out26.count(f"TEST HOOK: {eg} raises") == 2
              and [(r[1], r[3]) for r in led26] == [(eg, "RuntimeError")] and "test_hook" in led26[0][6]
              and sorted(f for f in os.listdir(g26) if f.endswith(".h5")) == sorted(f"{g}.h5" for g in gids if g != eg))
        # 3j. a complete gene file of another readout catalog stops the job, untouched (never "done")
        before = {f: os.stat(os.path.join(gdir, f)).st_mtime_ns for f in os.listdir(gdir)}
        led_n = sum(1 for f in os.listdir(os.path.join(tmp, "run", "ledger"))
                    for _ in open(os.path.join(tmp, "run", "ledger", f)))
        MM.readout_catalog = lambda cfg_, df_: small[:4]
        try:
            rc23 = run_main(argv)
        finally:
            MM.readout_catalog = lambda cfg_, df_: small
        check("a gene file made with another readout catalog stops the job; nothing overwritten or skipped",
              "another readout catalog" in str(rc23)
              and {f: os.stat(os.path.join(gdir, f)).st_mtime_ns for f in os.listdir(gdir)} == before
              and led_n == sum(1 for f in os.listdir(os.path.join(tmp, "run", "ledger"))
                               for _ in open(os.path.join(tmp, "run", "ledger", f))))
        # 3k. a gene file in the published map's format (absolute paths, a host, a job, the stated exon set, a parameter
        #     this engine does not define recorded as null) counts as done; one of another kernel or other elements
        #     stops the job, untouched
        old = os.path.join(tmp, "run_old")
        shutil.copytree(gdir, os.path.join(old, "genes"))
        argv_o = list(argv)
        argv_o[argv_o.index(gdir)] = os.path.join(old, "genes")
        argv_o[argv_o.index(out)] = os.path.join(old, "shard0.json")
        p0 = os.path.join(old, "genes", f"{gids[0]}.h5")
        old_cfg = json.loads(json.dumps(cfg))
        old_cfg["map"]["genes"] = os.path.abspath(cfg["map"]["genes"])
        old_cfg["readouts"]["rnaseq"]["readout_exon_set"] = "anchor-exons"
        old_cfg["co_readout"] = None
        with h5py.File(p0, "r+") as f:
            f.attrs.update(host="node", job="node-1", config=json.dumps(old_cfg))
            el0 = f["pairs/element"][()]
        rc_old = run_main(argv_o)
        check("a gene file in the published map's format (absolute paths, a host, a job, the stated exon set, an "
              "undefined parameter recorded as null) counts as done",
              rc_old == 0 and json.load(open(os.path.join(old, "shard0.json")))["status"]["done_before"] == 3)
        with h5py.File(p0, "r+") as f:
            f.attrs["config"] = json.dumps(dict(old_cfg, gaussian_sigma=535))
        stamp = os.stat(p0).st_mtime_ns
        rc_k = run_main(argv_o)
        untouched = os.stat(p0).st_mtime_ns == stamp
        with h5py.File(p0, "r+") as f:
            f.attrs["config"] = json.dumps(old_cfg)
            f["pairs/element"][...] = el0[::-1]
        rc_e = run_main(argv_o)
        with h5py.File(p0, "r+") as f:
            f["pairs/element"][...] = el0
        check("a gene file of another kernel or other elements stops the job (naming the setting), untouched",
              "other score settings (thetas.cage.gaussian_sigma" in str(rc_k) and "other elements" in str(rc_e)
              and untouched)
        # 4. the same gene files as one campaign and as two; base values identical
        import map_build as MB
        import zarr
        done = [g for g in gids if os.path.exists(os.path.join(gdir, f"{g}.h5"))]
        one, two = os.path.join(tmp, "rel1"), os.path.join(tmp, "rel2")
        files = {}
        for name, sel in (("all", gids), ("A", gids[0::2]), ("B", gids[1::2])):       # interleaved: no plan order
            files[name] = os.path.join(tmp, f"genes_{name}.txt")
            open(files[name], "w").write("\n".join(sel) + "\n")
        base = ["part", "--config", cfg_path, "--gene-dir", gdir, "--regroup"]
        MB.main(base + ["--genes", files["all"], "--campaign", "CX", "--release", one])
        MB.main(base + ["--genes", files["A"], "--campaign", "CA", "--release", two])
        MB.main(base + ["--genes", files["B"], "--campaign", "CB", "--release", two])
        real_cat = MM.readout_catalog
        MM.readout_catalog = lambda cfg_, df_: list(reversed(small))     # another order than the gene files
        try:
            MB.main(base + ["--genes", files["all"], "--campaign", "CR", "--release", os.path.join(tmp, "rel_CR")])
            r_ids = "built"
        except SystemExit as ex:
            r_ids = str(ex)
        finally:
            MM.readout_catalog = real_cat
        check("map_build part refuses gene files whose readout ids differ from its catalog (readouts.parquet), "
              "before writing anything", "another readout catalog" in r_ids and not os.path.exists(os.path.join(tmp, "rel_CR")))
        rel_old = os.path.join(tmp, "rel_old")
        MB.main(["part", "--config", cfg_path, "--gene-dir", os.path.join(old, "genes"), "--regroup", "--genes",
                 files["all"], "--campaign", "CX", "--release", rel_old])

        def seed_cutoffs(rel):                    # cutoffs of an earlier release: the toy screen is too small
            cp = os.path.join(rel, "catalog.json")
            cj = json.load(open(cp))
            cj["cutoffs"] = {a: dict(undivided=0.0, normalised=0.0, readout_id="", positives=0) for a in MD.ASSAYS}
            json.dump(cj, open(cp, "w"))
        seed_cutoffs(one)
        keep = os.path.join(tmp, "scratch_parent")
        os.makedirs(keep)
        open(os.path.join(keep, "other_project.csv"), "w").write("x\n")
        MB.main(["derive", "--release", one, "--config", cfg_path, "--comparators", "none", "--tmp", keep])
        sha_one = MB.sha256(os.path.join(one, "catalog.json"))                 # the cutoffs' source, as two reads it
        MB.main(["derive", "--release", two, "--config", cfg_path, "--comparators", "none", "--cutoffs-from",
                 os.path.join(one, "catalog.json")])
        check("--tmp: a private work dir inside it, removed; other files kept",
              os.listdir(keep) == ["other_project.csv"] and not [f for f in os.listdir(tmp) if f.startswith("map_derive_")])
        c1 = json.load(open(os.path.join(one, "catalog.json")))
        c2 = json.load(open(os.path.join(two, "catalog.json")))

        def per_gene(rel, camps):
            import pyarrow.parquet as pq
            out = {}
            for camp in camps:
                gp = pq.read_table(os.path.join(rel, f"genes/{camp}.parquet")).to_pydict()
                pr = pq.read_table(os.path.join(rel, f"tier1/pairs/{camp}.parquet")).to_pydict()
                sc = h5py.File(os.path.join(rel, f"tier1/scores/{camp}.h5"))["scores"][:]
                fd = zarr.open_array(os.path.join(rel, f"tier3/field/{camp}.zarr"), mode="r")[:]
                gi = np.array(pr["gene"])
                for k, (gid, idx) in enumerate(zip(gp["gene_id"], gp["gene_index"])):
                    out[gid] = (sc[gi == idx].tobytes(), fd[k].tobytes(), np.array(pr["element_id"])[gi == idx].tobytes())
            return out
        same = per_gene(one, ["CX"]) == per_gene(two, ["CA", "CB"])
        check("one campaign and two campaigns give identical base values", same and len(per_gene(one, ["CX"])) == len(done))
        check("a part of gene files that record absolute paths, a host and a job builds the same base values",
              per_gene(rel_old, ["CX"]) == per_gene(one, ["CX"]))
        pub = json.load(open(os.path.join(rel_old, "catalog.json")))       # the published release: no config in it
        pub = dict({k: v for k, v in pub.items() if k != "config"}, bridge=[gids[0]])
        check("a catalog without a config: the first campaign's score settings come from a bridge gene file in the "
              "published format", MB.release_settings(rel_old, pub) == MM.score_settings(cfg)
              and MB.release_settings(rel_old, dict(pub, bridge=[])) is None)
        check("the catalog lists the skipped gene once",
              sum(len(c["skipped"]) for c in c1["campaigns"].values()) == 1 == sum(len(c["skipped"]) for c in c2["campaigns"].values()))
        check("fixed keys equal across the two releases", c1["fixed"] == c2["fixed"])
        check("the second campaign makes a new minor version", c1["version"] == "1.0" and c2["version"] == "1.1")
        check("--cutoffs-from: the cutoffs of another release's catalog, with its name and sha256",
              {k: v for k, v in c2["cutoffs"].items() if k != "copied_from"} == c1["cutoffs"]
              and c2["cutoffs"]["copied_from"] == dict(file="catalog.json", sha256=sha_one))
        check("identical derived products, except the campaign identifiers",
              derived_view(one) == derived_view(two))
        check("the link files start with the ENCODE-rE2G header",
              all(open_gz_header(f) == list(MD.LINK_COLS) for f in glob_links(one, ".tsv.gz")))
        check("schema files, data dictionary and notice",
              all(os.path.exists(os.path.join(one, f)) for f in ("DATA_DICTIONARY.md", "NOTICE.txt", "links/interact.as",
                                                                 "schema/field.json"))
              and "quintic" in open(os.path.join(one, "schema", "field.json")).read())
        legend = open(MD.LEGEND_FILE).readline()
        check("the release carries the AlphaGenome Output Terms: their legend (line 1 of its legend file and of its "
              "notice) and a copy",
              open(os.path.join(one, "LEGALLY_BINDING_TERMS_OF_USE.txt")).readline() == legend
              == open(os.path.join(one, "NOTICE.txt")).readline() and "Output Terms" in legend
              and "LEGALLY_BINDING_TERMS_OF_USE.txt" in c1["derived"]["products"]
              and open(os.path.join(one, "AlphaGenome-Output-Terms-of-Use.pdf"), "rb").read()
              == open(MD.TERMS_FILE, "rb").read())
        with h5py.File(os.path.join(gdir, f"{done[0]}.h5"), "r") as f:
            at = dict(f.attrs)
        rec = json.loads(at["config"])
        check("a gene file records no host, job or local path: inputs inside the repository relative to it, others by "
              "name and md5", not {"host", "job"} & set(at) and rec["map"]["registry"] == cfg["map"]["registry"]
              and rec["map"]["genes"] == f"genes.txt md5:{MM.file_md5(cfg['map']['genes'])}"
              and str(tmp) not in at["config"])
        check("derived products listed with sha256 in the catalog",
              all(os.path.exists(os.path.join(one, p)) for p in c1["derived"]["products"]))
        import pyarrow.parquet as pq
        sp = pq.read_table(os.path.join(one, "summary/pairs.parquet")).column_names
        check("the pair summary has the CRISPRi code of each screen and the window",
              {"crispri_k562_crispri_screen", "crispri_astrocyte_crispri_screen", "window"} <= set(sp))
        before = {p: h for p, h in c1["derived"]["products"].items() if p != "CHANGES.json"}
        MB.main(["derive", "--release", one, "--config", cfg_path, "--comparators", "none"])
        again = json.load(open(os.path.join(one, "catalog.json")))["derived"]["products"]
        ch = json.load(open(os.path.join(one, "CHANGES.json")))
        check("a rebuild gives the same sha256 for every product and keeps the change list of the version",
              all(again[p] == h for p, h in before.items()) and ch["campaigns_new"] == ["CX"]
              and len(ch["products_changed"]) == len(before))
        # a campaign added after a build: the change list names only it, against version 1.0
        three = os.path.join(tmp, "rel3")
        MB.main(base + ["--genes", files["A"], "--campaign", "CA", "--release", three])
        seed_cutoffs(three)
        MB.main(["derive", "--release", three, "--config", cfg_path, "--comparators", "none"])
        MB.main(base + ["--genes", files["B"], "--campaign", "CB", "--release", three])
        MB.main(["derive", "--release", three, "--config", cfg_path, "--comparators", "none"])
        ch3 = json.load(open(os.path.join(three, "CHANGES.json")))
        check("after a new campaign the change list names it and the previous version",
              ch3["campaigns_new"] == ["CB"] and ch3["previous_version"] == "1.0" and ch3["version"] == "1.1")
        # a later campaign of another kernel, or of another element set, is refused before anything is written
        later = os.path.join(tmp, "rel_later")
        MB.main(base + ["--genes", files["A"], "--campaign", "CA", "--release", later])
        listing = sorted(os.path.relpath(os.path.join(d, f), later) for d, _, fs in os.walk(later) for f in fs)

        def later_part(name, change):
            c = json.loads(json.dumps(cfg))
            change(c)
            path = os.path.join(tmp, f"{name}.yaml")
            yaml.safe_dump(c, open(path, "w"), sort_keys=False)
            try:
                MB.main(["part", "--config", path, "--gene-dir", gdir, "--regroup", "--genes", files["B"],
                         "--campaign", "CB", "--release", later])
                return "built"
            except SystemExit as ex:
                return str(ex)
        reg_no_x = os.path.join(tmp, "registry_no_chrX.bed.gz")       # chrX comes after chr1: chr1's ids stay
        with gzip.open(os.path.join(MM.ROOT, cfg["map"]["registry"]), "rt") as fh, gzip.open(reg_no_x, "wt") as out_:
            out_.writelines(ln for ln in fh if not ln.startswith("chrX\t"))
        r_kernel = later_part("kernel", lambda c: c.update(gaussian_sigma=535))
        r_elements = later_part("elements", lambda c: c["map"].update(registry=reg_no_x))
        check("a later campaign of another kernel or another element set is refused, nothing written",
              "score settings differ" in r_kernel and "elements.parquet" in r_elements
              and sorted(os.path.relpath(os.path.join(d, f), later) for d, _, fs in os.walk(later) for f in fs)
              == listing)
        # a release with no config in its catalog and no bridge file takes a later campaign with a note, and its
        # catalog never records a later campaign's config as the first one's
        bare = os.path.join(tmp, "rel_bare")
        MB.main(base + ["--genes", files["A"], "--campaign", "CA", "--release", bare, "--bridge", "0"])
        bare_cat = os.path.join(bare, "catalog.json")
        json.dump({k: v for k, v in json.load(open(bare_cat)).items() if k != "config"}, open(bare_cat, "w"))
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            MB.main(base + ["--genes", files["B"], "--campaign", "CB", "--release", bare])
        cb = json.load(open(bare_cat))
        check("a release without a readable config takes a later campaign with a note and records no config from it",
              "records no readable configuration" in said.getvalue() and "CB" in cb["campaigns"] and "config" not in cb)
        # a comparator prediction that overlaps one element of one gene in K562 reaches only that pair
        k562_rna = next(r["id"] for r in small if r["unit"] == "rnaseq|EFO:0002067|" and r["default"])
        astro_rna = next(r["id"] for r in small if r["unit"] == "rnaseq|CL:0000127|")
        lk = os.path.join(one, "links", MD.readout_file_stem(k562_rna) + ".tsv.gz")      # one file per readout
        rows = [ln.rstrip("\n").split("\t") for ln in gzip.open(lk, "rt")]
        hdr, first = rows[0], rows[1]
        cdir = os.path.join(tmp, "comparators")
        os.makedirs(os.path.join(cdir, "encode_re2g"))
        with gzip.open(os.path.join(cdir, "encode_re2g", "EFO_0002067.tsv.gz"), "wt") as fh:
            fh.write("chrom\tstart\tend\tgene_id\tscore\n")
            fh.write(f"{first[0]}\t{int(first[1]) + 10}\t{int(first[1]) + 20}\t{first[6]}\t0.25\n")
            fh.write(f"{first[0]}\t{int(first[1]) + 10}\t{int(first[1]) + 20}\tENSG00000000000\t0.9\n")
        MB.main(["derive", "--release", one, "--config", cfg_path, "--comparators", cdir])
        rows = [ln.rstrip("\n").split("\t") for ln in gzip.open(lk, "rt")]
        check("the catalog records the comparator tables read by directory name and sha256, never a local path",
              json.load(open(os.path.join(one, "catalog.json")))["derived"]["comparators"]
              == dict(directory="comparators", tables={"encode_re2g/EFO_0002067.tsv.gz": MB.sha256(
                  os.path.join(cdir, "encode_re2g", "EFO_0002067.tsv.gz"))}))
        i, j = hdr.index("EncodeRE2G"), hdr.index("ABC")
        called = [r for r in rows[1:] if r[i] != "no call"]
        check("comparator score joined by element overlap, same gene and biosample; others 'no call'",
              len(called) == 1 and called[0][:7] == first[:7] and float(called[0][i]) == 0.25
              and all(r[j] == "no call" for r in rows[1:])
              and all(r[i] == "no call" for r in gzip.open(os.path.join(one, "links", MD.readout_file_stem(astro_rna)
                                                                          + ".tsv.gz"), "rt")
                      .read().splitlines()[1:] for r in [r.split("\t")]))
        # every link of a gene points at its canonical TSS, also where another TSS is nearer
        h = {c: hdr.index(c) for c in ("start", "end", "TargetGeneEnsemblID", "TargetGeneTSS", "isSelfPromoter")}
        canon, defs = MD.canonical_tss(), MD.gencode_defs()
        body = rows[1:]
        tss_of = {}
        for r in body:
            tss_of.setdefault(r[h["TargetGeneEnsemblID"]], set()).add(int(r[h["TargetGeneTSS"]]))

        def within(r):
            t = int(r[h["TargetGeneTSS"]])
            return int(r[h["start"]]) < t + MD.PROMOTER_BP + 1 and int(r[h["end"]]) > t - MD.PROMOTER_BP

        def nearer(r):                                  # a TSS of another transcript is nearer to the element midpoint
            m = (int(r[h["start"]]) + int(r[h["end"]])) // 2
            return (min(abs(m - (t - 1)) for t in defs[r[h["TargetGeneEnsemblID"]]]["all_tss"])
                    < abs(m - int(r[h["TargetGeneTSS"]])))
        check("TargetGeneTSS = the canonical TSS of the gene (0-based: +1 is in its 1-based TSS set), one "
              "for each gene, also where another TSS is nearer; isSelfPromoter = within 500 bp of it",
              len(body) > 0 and all(t == {canon[g]["tss"]} for g, t in tss_of.items())
              and all(t + 1 in defs[g]["all_tss"] for g, ts in tss_of.items() for t in ts)
              and all((r[h["isSelfPromoter"]] == "True") == within(r) for r in body) and any(nearer(r) for r in body))
        with gzip.open(lk.replace(".tsv.gz", ".bedpe.gz"), "rt") as fh:
            bp = [ln.rstrip("\n").split("\t") for ln in fh]
        hb = [bp[0][0].lstrip("#")] + bp[0][1:]                              # the '#' header of the BEDPE file
        sym_gid = dict(zip(*(pq.read_table(os.path.join(one, "genes/CX.parquet"), columns=["symbol", "gene_id"])
                              .to_pydict().values())))
        with gzip.open(lk.replace(".tsv.gz", ".interact.gz"), "rt") as fh:
            it = [ln.rstrip("\n").split("\t") for ln in fh]
        check("the BEDPE second anchor and the interact target are the canonical TSS base of the gene",
              len(bp) == len(rows) and all(int(r[hb.index("start2")]) == canon[r[hb.index("TargetGeneEnsemblID")]]["tss"]
                                           and int(r[hb.index("end2")]) == int(r[hb.index("start2")]) + 1 for r in bp[1:])
              and len(it) == len(body) and all(int(r[14]) == canon[sym_gid[r[16]]]["tss"] and int(r[15]) == int(r[14]) + 1
                                               for r in it))
        check("the catalog records the sha256 of the canonical TSS file",
              json.load(open(os.path.join(one, "catalog.json")))["derived"]["canonical_tss"]
              == MB.sha256(MD.CANONICAL_TSS_FILE))
        # 5. run_map.py: --plan-only plans for GPUs without asking torch for one; a CPU run in that --out is refused
        import run_map as RM
        rm = os.path.join(tmp, "run_map")
        rc_rm = RM.main(["--genes", cfg["map"]["genes"], "--fasta", __file__, "--out", rm, "--config", cfg_path,
                         "--plan-only"])
        rm_plan = json.load(open(os.path.join(rm, "plan.json")))
        try:
            RM.write_config(types.SimpleNamespace(config=cfg_path, genes=cfg["map"]["genes"], campaign=None,
                                                  checkpoints=False, readouts=None, out=rm), [(None, "cpu")])
            rm_cpu = "written"
        except SystemExit as ex:
            rm_cpu = str(ex)
        check("run_map --plan-only plans for GPUs (no activation checkpoints) and says whether derive can set the "
              "cutoffs; a CPU run in that --out is refused, naming the setting",
              rc_rm == 0 and yaml.safe_load(open(os.path.join(rm, "map-config.yaml")))["map"]["activation_checkpoints"]
              is False and rm_plan["cutoffs"] == MD.plan_cutoffs(plan) and "map.activation_checkpoints" in rm_cpu)
        rm_bad = os.path.join(tmp, "run_map_bad")
        try:
            RM.main(["--genes", cfg["map"]["genes"], "--fasta", __file__, "--out", rm_bad, "--config", cfg_path,
                     "--plan-only", "--cutoffs-from", os.path.join(tmp, "no_catalog.json")])
            bad_from = "planned"
        except SystemExit as ex:
            bad_from = str(ex)
        check("run_map: a --cutoffs-from that is no readable catalog.json stops it before the plan, nothing written",
              "not a readable catalog.json" in bad_from and not os.path.exists(rm_bad))
        rm_kernel = os.path.join(tmp, "run_map_kernel")
        try:
            RM.main(["--genes", cfg["map"]["genes"], "--fasta", __file__, "--out", rm_kernel, "--config",
                     os.path.join(tmp, "kernel.yaml"), "--plan-only", "--cutoffs-from", os.path.join(one, "catalog.json")])
            kernel_from = "planned"
        except SystemExit as ex:
            kernel_from = str(ex)
        check("run_map: the cutoffs of a release scored with another kernel stop it before the plan, naming the "
              "setting, nothing written", "gaussian_sigma" in kernel_from and not os.path.exists(rm_kernel))
        cat_two = MB.sha256(os.path.join(two, "catalog.json"))
        try:                                # --config of that kernel too: derive compares the settings two records
            MB.main(["derive", "--release", two, "--config", os.path.join(tmp, "kernel.yaml"), "--comparators", "none",
                     "--cutoffs-from", os.path.join(tmp, "cutoffs_from", "kernel", "catalog.json")])
            derive_kernel = "derived"
        except SystemExit as ex:
            derive_kernel = str(ex)
        check("derive: the cutoffs of a release scored with another kernel are refused before anything is written, "
              "against the settings the release records", "gaussian_sigma" in derive_kernel
              and MB.sha256(os.path.join(two, "catalog.json")) == cat_two)
    finally:
        MM.Machine = Real


import map_derive as MD                                 # noqa: E402


def unit_derive(check):
    """The cutoff and PR arithmetic of map_derive on fixed numbers."""
    v = np.array([0.9, 0.8, 0.8, 0.5, 0.3, np.nan])
    y = np.array([1, 0, 1, 0, 1, 1], np.int8)
    t, rec, prec, tp, n = MD.pr_points(v, y, 5)
    check("calibration: PR corners at each score of a positive",
          np.allclose(t, [0.9, 0.8, 0.3]) and np.allclose(rec, [0.2, 0.4, 0.6]) and np.allclose(prec, [1, 2 / 3, 3 / 5])
          and list(n) == [1, 3, 5])
    check("70 % recall cutoff counts unscored positives as misses",
          MD.cutoff_value(np.array([0.9, 0.7, 0.5, 0.2, np.nan]), 5) == 0.2)
    try:
        MD.cutoff_value(np.array([0.9, 0.7, np.nan]), 5)
        check("too few scored positives stop the build", False)
    except SystemExit:
        check("too few scored positives stop the build", True)
    try:
        MD.cutoffs(types.SimpleNamespace(), [])
        no_screen = ""
    except SystemExit as ex:
        no_screen = str(ex)
    check("no positive of the cutoff screen among the genes stops the build, naming the screen and --cutoffs-from",
          MD.CUTOFF_SCREEN in no_screen and "--cutoffs-from" in no_screen)
    rs = types.SimpleNamespace(assay=["rnaseq", "cage"], rid=["rnaseq|EFO:0002067||120", "cage|EFO:0002067||150"],
                               unit=["rnaseq|EFO:0002067|", "cage|EFO:0002067|"], default=np.array([True, True]), R=2,
                               nu0=np.array([[2.0, 4.0], [1.0, 1.0]]), gg=np.array([0, 1, 0, 1, 0]))   # the per-track readout fields
    scr = [dict(src=MD.CUTOFF_SCREEN, readouts=[0, 1], rows=np.array([0, 1, 2, 3, 4]),
                labels=np.array([1, 1, 0, 1, 1], np.int8), pos_total=4,
                scores=np.array([[8, 1], [3, 2], [9, 9], [6, 3], [np.nan, 4]], np.float32))]
    cut = MD.cutoffs(rs, scr)
    check("cutoffs() on fixed scores (undivided, normalised; NaN is a miss)",
          cut["rnaseq"]["undivided"] == 3.0 and cut["rnaseq"]["normalised"] == 3.0 and cut["cage"]["undivided"] == 2.0
          and cut["cage"]["normalised"] == 1.0 and cut["rnaseq"]["positives_in_window"] == 4)
    canon = MD.canonical_tss()
    c = canon["ENSG00000116198"]["tss"]                                     # CEP104, chr1, - strand
    gene = dict(gene_id=["ENSG00000116198"], gene_chrom=["chr1"], gene_strand=["-"], G=1)
    check("gene_tss gives the canonical TSS of the gene",
          list(MD.gene_tss(types.SimpleNamespace(**gene))) == [c])
    check("isSelfPromoter includes 500 bp on each side of the TSS and excludes 501 bp",
          list(MD.self_promoter(np.array([c + 500, c + 501, c - 900, c - 900]), np.array([c + 700, c + 800, c - 499, c - 500]),
                                np.full(4, c))) == [True, False, True, False])

    def stops(**kw):
        try:
            MD.gene_tss(types.SimpleNamespace(**dict(gene, **kw)))
            return False
        except SystemExit:
            return True
    saved = canon["ENSG00000116198"]
    canon["ENSG00000116198"] = dict(saved, tier="basic")                  # a 5'-most fallback of the v41 rule
    try:
        other_tier = stops()
    finally:
        canon["ENSG00000116198"] = saved
    check("a gene without a MANE Select or Ensembl canonical TSS on its chromosome and strand stops the build",
          stops(gene_id=["ENSG00000000000"]) and stops(gene_chrom=["chr2"]) and stops(gene_strand=["+"]) and other_tier)
    ms, me = MD.merged(np.array([10, 15, 40]), np.array([20, 30, 50]))
    check("element class: merged intervals and overlap",
          list(ms) == [10, 40] and list(me) == [30, 50]
          and list(MD.overlaps(ms, me, np.array([0, 29, 30, 45]), np.array([10, 31, 40, 46]))) == [False, True, False, True])


def glob_links(rel, suffix):
    d = os.path.join(rel, "links")
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(suffix))


def open_gz_header(path):
    with gzip.open(path, "rt") as fh:
        return fh.readline().rstrip("\n").split("\t")


def derived_view(rel):
    """The derived products without the campaign identifiers and pair rows, in a fixed order."""
    import pyarrow.parquet as pq
    out = {}
    sp = pq.read_table(os.path.join(rel, "summary/pairs.parquet")).to_pandas().drop(columns=["campaign", "row"])
    out["pairs"] = sp.sort_values(["gene_id", "element_id"]).reset_index(drop=True).to_csv()
    q = pq.read_table(os.path.join(rel, "summary/quantiles.parquet")).to_pandas().drop(columns=["campaign"])
    out["quantiles"] = q.to_csv()
    out["calibration"] = pq.read_table(os.path.join(rel, "summary/calibration.parquet")).to_pandas().to_csv()
    ei = pq.read_table(os.path.join(rel, "tier1/element_index.parquet")).to_pandas()
    out["element_index"] = ei.groupby("element_id").size().to_csv()
    for f in glob_links(rel, ".gz"):
        with gzip.open(f, "rt") as fh:
            rows = [ln.rstrip("\n").split("\t") for ln in fh]
        if f.endswith(".tsv.gz"):
            i = rows[0].index("Campaign")
            rows = [r[:i] + r[i + 1:] for r in rows]
        elif f.endswith(".bedpe.gz"):
            i = rows[0].index("Campaign")
            rows = [r[:i] + r[i + 1:] for r in rows]
        out[os.path.basename(f)] = rows
    return out


CURRENT = [None]
MM_onehot_cache = {}


def _one_hot(w, gene, backend):
    """Pseudo-sequence for the toy backend (no FASTA in the test), remembered for the reference base."""
    rng = np.random.RandomState(zlib.crc32(f"{gene.gid}:{w.start}".encode()))           # the same in every run
    x = np.zeros((w.length, 4))
    x[np.arange(w.length), rng.randint(0, 4, w.length)] = 1.0
    MM_onehot_cache[gene.gid] = x
    CURRENT[0] = gene.gid
    return x


S.one_hot = _one_hot

if __name__ == "__main__":
    sys.exit(main())
