#!/usr/bin/env python3
"""
test_package.py -- the Python package (e2gscore/), without model weights or an internet connection: names to genes and
tracks, lists of enhancers, score() from start to finish on the engine's stand-in models, and what the wheel holds.

    python3 tests/test_package.py          (needs pandas and pyfaidx; with torch, also a model of one's own)
"""
import contextlib
import csv
import gzip
import importlib.util
import io
import os
import re
import runpy
import sys
import tempfile
import types
from unittest import mock

import numpy as np
import pandas as pd
import pyfaidx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["E2GSCORE_HOME"] = tempfile.mkdtemp(prefix="e2gscore-test-")

import e2gscore  # noqa: E402
from e2gscore import catalog as models, celltypes, engine, explain, enhancers, environments, genes, genome, weights  # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAILED.append(name)


def refused(call, *words):
    """Whether call() is refused with a message that holds these words."""
    try:
        call()
    except (ValueError, RuntimeError) as exc:
        return all(w in str(exc) for w in words)
    return False


# ---- names ---------------------------------------------------------------------------------------------------------
check("genes: symbol, capitals, former symbol, everyday name, Ensembl ID with a version",
      [genes.find(g).name for g in ("MYC", "gata1", "C9orf142", "p53", "PD-L1", "ENSG00000136997.5")]
      == ["MYC", "GATA1", "PAXX", "TP53", "CD274", "MYC"])
check("genes: an unknown name suggests others, a shared one lists its genes",
      refused(lambda: genes.find("GATAA1"), "GATA1") and refused(lambda: genes.find("p21"), "CDKN1A"))
screen = {r["gene_id"]: int(r["tss"]) for r in csv.DictReader(
    gzip.open(os.path.join(ROOT, "inputs", "gschwind.maneTSS.hg38.tsv.gz"), "rt"), delimiter="\t")
    if r["tss_source"] != "screen"}
check("genes: the start sites are those of the CRISPRi table", all(genes.find(g).tss == t for g, t in screen.items()))
check("typing mistakes: the message says what was probably meant", refused(lambda: e2gscore.predict_links("MYC", "hepatocite"), "Did you mean hepatocyte")
      and refused(lambda: e2gscore.predict_links("MYC", "K562", model="borzio"), "Did you mean 'borzoi'") and refused(lambda: e2gscore.profile("MYC", "K562", signd=True), "'signed'"))
check("genes: IDs that a newer release replaced", genes.REPLACED == engine.load()[0].GENE_ID_ALIASES and genes.find("ENSG00000148362.9").name == "PAXX")

table = celltypes.table()
ids = {c.id for c in table}
check("cell types: IDs are unique, and every track's sample is in the table",
      len(ids) == len(table) and all(r["cell_type"] in ids | {""} for m in models.MODELS
                                     for r in celltypes.model_tracks(m)))
check("cell types: an official name means one sample, and so does an everyday name",
      not [n for _, names in celltypes._named()[:2] for n, cs in names.items() if len(cs) > 1])
S, R = engine.load()
with engine.inside():
    import backend_alphagenome, backend_borzoi, backend_cerberus, backend_enformer, backend_flashzoi  # noqa: E401
for m in ("enformer", "borzoi", "flashzoi", "cerberus", "alphagenome"):
    for (assay, name), tracks in S.MODEL_META[m].tracks.items():
        if name in ("k562", "astrocytes") and assay in ("cage", "rnaseq"):
            paper = backend_alphagenome.ABSOLUTE_TRACKS[assay, name] if m == "alphagenome" else tracks
            mine = celltypes.find(m, name, [assay]).tracks
            check(f"{m}: {name!r} is the papers' {assay} tracks", sorted(int(t["track"]) for t in mine) == sorted(paper))
liver = celltypes.find("borzoi", "liver", ["rnaseq"])
check("a fetal sample is read only when asked for, and then says so",
      {t["stage"] for t in liver.tracks} == {"postnatal"}
      and celltypes.find("borzoi", "fetal liver", ["rnaseq"]).name == "fetal liver")
same = [("HUVEC", "huvecs", "CL:0002618"), ("CD14+ monocytes", "CD14 monocyte"), ("islets", "pancreatic islet"),
        ("bronchial epithelium", "bronchial epithelial cells"), ("testis", "testes"), ("oesophagus", "esophagus")]
check("names: plurals, signs, spelling, everyday names, IDs",
      all(len({celltypes.find("borzoi", n, ["rnaseq", "cage"]).name for n in names}) == 1 for names in same))
check("names: a cell type that only single-cell data has",
      celltypes.find("alphagenome2", "microglia", ["rnaseq", "single-cell"]).readout == "single-cell"
      and refused(lambda: celltypes.find("borzoi", "microglia", ["rnaseq"]), "no RNA-seq track"))
check("an unknown cell type, an unclear one, and a mislabelled sample are refused with what to do",
      refused(lambda: celltypes.find("borzoi", "fibroblast", ["rnaseq"]), "fibroblast of")
      and refused(lambda: celltypes.find("alphagenome", "oligodendrocyte precursor cell", ["cage"]), "lung"))
both = ["rnaseq", "cage"]
picked = celltypes.pick("borzoi", [6437], both)
check("tracks picked by hand bring the other strand, and scales do not mix",
      sorted(t["track"] for t in picked.tracks) == ["6437", "6438"]
      and refused(lambda: celltypes.pick("borzoi", [6437, 22], both), "different"))
check("tracks of AlphaGenome, which numbers each readout from 0",
      [celltypes.pick("alphagenome", [119, 120], r).readout for r in (both, ["cage"])] == ["rnaseq", "cage"])
check("a search finds what it says", len(e2gscore.cell_types("T cell")) < 80 and len(e2gscore.cell_types("T cells")) < 80
      and e2gscore.tracks("Borzoi", "liver").equals(e2gscore.tracks("borzoi", "liver")))

# ---- enhancers -----------------------------------------------------------------------------------------------------
with tempfile.TemporaryDirectory() as tmp:
    def file(name, text):
        path = os.path.join(tmp, name)
        with open(path, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        return path

    same = [file("a.bed", "track name=x\nchr1\t100\t600\tp\n"), file("b.tsv", "chrom\tstart\tend\tname\nchr1\t100\t600\tp\n"),
            file("c.csv", "chr,start,stop,id\n1,100,600,p\n"), [("chr1", 100, 600, "p")],
            pd.DataFrame({"chrom": ["chr1"], "enhancer_start": [100], "enhancer_end": [600], "enhancer_id": ["p"], "start": [5], "end": [9]}),
            file("r.csv", '"","chrom","start","end","name"\n"1","chr1",1e+02,600,"p"\n'),                 # R's write.csv
            file("r.tsv", '"chrom"\t"start"\t"end"\t"name"\n"1"\t"chr1"\t100\t600\t"p"\n'),              # ... and write.table
            file("excel.csv", "\ufeffchrom;start;end;name\r\nChr1;100;600;p\r\n"),
            file("macs2_peaks.xls", "# This file is generated by MACS\n\nchr\tstart\tend\tlength\tname\nchr1\t100\t600\t500\tp\n"),
            file("comment.bed", "# my peaks\n#chrom start end name\nchr1.0 100 600 p\n")]
    check("enhancers: BED, tables from R, Excel and pandas, tuples and a DataFrame read alike",
          {tuple(enhancers.read(x).elements[0][1:5]) for x in same} == {("chr1", 100, 600, "p")},
          [enhancers.read(x).elements[0][1:5] for x in same])
    typed = enhancers.read(file("labels.tsv", "chrom\tstart\tend\tgene\tRegulated\nchr1\t1\t9\tMYC\tTRUE\nchr1\t2\t9\tNA\tFALSE\n"))
    check("enhancers: a file's TRUE and FALSE are that, and NA is no gene",
          list(typed.source.Regulated) == [True, False] and [e.genes for e in typed.elements] == [("MYC",), ()])
check("enhancers: a missing gene of any kind", [e.genes for e in enhancers.read(pd.DataFrame(
    {"chrom": ["chr1"] * 4, "start": 1, "end": 9, "gene": [pd.NA, None, float("nan"), "MYC"]})).elements] == [(), (), (), ("MYC",)])
check("enhancers: a region, and a wrong one", enhancers.read("chr1:1,000-2,000").elements[0].start == 1000
      and refused(lambda: enhancers.read("chr1 600"), "neither a file nor a region"))
check("finding: one summit in each run of tiles above the cutoff",
      [int(i) for i in enhancers.summits([0, 3, 5, 4, 0, 2, 3, 9, None, 7, 8, 1], 2)] == [2, 7, 10])


# ---- weights ---------------------------------------------------------------------------------------------------------
check("weights: a copy goes by its makers' number, and only its files are fetched",
      weights.choose("borzoi", "Borzoi", 3) == [3] and weights.choose("cerberus", "Cerberus", ["7", 0]) == [7, 0]
      and list(weights.missing("borzoi", [3])) == ["replicate-3/config.json", "replicate-3/model.safetensors"]
      and len(weights.missing("cerberus", weights.default("cerberus"))) == 9 and weights.default("alphagenome") == ["all"])
check("weights: a copy a model lacks is refused with what there is",
      refused(lambda: weights.choose("borzoi", "Borzoi", 4), "replicates 0 to 3")
      and refused(lambda: weights.choose("enformer", "Enformer", 0), "one set of weights"))
pinned = {**backend_enformer.REVISIONS, **backend_borzoi.REVISIONS, **backend_flashzoi.FLASHZOI_REVISIONS}
check("weights: the versions are the engine's",
      {(a.split("/resolve/")[0][23:], a.split("/resolve/")[1][:40]) for m in ("enformer", "borzoi", "flashzoi")
       for files in weights.FILES[m].values() for a, _ in files.values()} == set(pinned.items()))
check("weights: every file has a checksum, and Cerberus's are the engine's", all(
    re.fullmatch("[0-9a-f]{64}", sha) for copies in weights.FILES.values() for files in copies.values() for _, sha in files.values())
    and [weights.FILES["cerberus"][k][f"models/f{k}c0/model_best.pth"][1] for k in range(8)] == list(backend_cerberus.FOLD_SHA256.values()))
environments.ntv3_metadata()
check("weights: NTv3's folder is left for its own script to make, for its owner only", not os.path.exists(environments._ntv3_folder()))
made = environments._folder("enformer", False)
os.makedirs(os.path.join(made, "bin"), exist_ok=True)
open(os.path.join(made, "bin", "python"), "w").close()
check("the engine's files leave a person's own alone", "registry" not in sys.modules and "score_eg" not in sys.modules)
check("the engine's settings are all known by name, as docs/parameters.md has them", sorted(name for name, *_ in explain.settings()) == sorted(S.PARAMS)
      and runpy.run_path(os.path.join(ROOT, "scripts", "make_settings_table.py"))["table"]() == open(os.path.join(ROOT, "e2gscore", "data", "settings.tsv"), encoding="utf-8").read())
with contextlib.redirect_stdout(io.StringIO()) as shown:
    e2gscore.help("gaussian")
check("help(): a setting, its value, and what it does", "gaussian_sigma = 300" in shown.getvalue() and "kernel" in shown.getvalue() and "gencode" not in shown.getvalue())
check("the settings that only belong to the papers' benchmarks say so", refused(lambda: e2gscore.score("MYC", "K562", "chr8:1-900", gencode="v41"), "GENCODE 50")
      and refused(lambda: e2gscore.score("MYC", "K562", "chr8:1-900", screen="gschwind"), "your own pairs"))
if os.path.exists(os.path.join(ROOT, "inputs", "screen_ccres_v4.GRCh38.bed.gz")):
    build = runpy.run_path(os.path.join(ROOT, "scripts", "build_ccre_table.py"))
    with np.load(build["OUT"]) as shipped:
        check("the cCREs are ENCODE's registry", all((shipped[k] == v).all() for k, v in build["table"]().items()))
check("a setup that was stopped half-way starts again", not environments._installed("enformer", False))
for where in ("elsewhere", made):
    with open(os.path.join(made, "ready"), "w", encoding="utf-8") as fh:
        fh.write(where)
    check(f"... and so does one that was moved: {where == made}", bool(environments._installed("enformer", False)) == (where == made))
check("... and one without GPU support does not count where there is a GPU", not environments._installed("enformer", True))

# ---- saving ----------------------------------------------------------------------------------------------------------
table = pd.DataFrame({"gene": ["ALB", "HBE1"], "cell_type": ["liver", "K562"], "chrom": ["chr4", "chr11"], "start": [73378948, 5284471],
                      "end": [73379448, 5284971], "name": ["a", "b"], "distance": [1, 2], "score": [0.002, 0.004],
                      "predicted_link": [True, True]})
with tempfile.TemporaryDirectory() as tmp:
    lines = {}
    for kind in ("bedpe", "bed", "csv", "tsv"):
        path = os.path.join(tmp, "x." + kind)
        e2gscore.save(table, path)
        lines[kind] = open(path, encoding="utf-8").read().splitlines()
    check("save(): an arc to the gene's start, the enhancers, and the table",
          lines["bedpe"][0].split("\t")[:6] == ["chr4", "73378948", "73379448", "chr4", str(genes.find("ALB").tss - 1),
                                                str(genes.find("ALB").tss)]
          and lines["bed"][1].split("\t")[4] == "1000" and lines["csv"][0].startswith("gene,cell_type")
          and "\t" in lines["tsv"][0])

# ---- score(), with a stand-in for every model's weights ----------------------------------------------------------------
class StandIn(S.Backend):
    """The model's real geometry and tracks, with a made-up gradient."""
    SYNTHETIC_SEQUENCE = True                           # reads no genome

    def __init__(self, meta):
        self.meta = meta

    def forward(self, x, replicate):                    # the engine asks for one; scoring by gradients never calls it
        raise NotImplementedError

    def scalar_gradient(self, x, replicate, scalar_fn):
        assert scalar_fn.bins and scalar_fn.tracks      # the gene is read somewhere, on some track
        self._last_u = self._last_T = 1.0
        return np.random.RandomState(replicate).randn(*x.shape)


def quiet(**kw):
    with contextlib.redirect_stderr(io.StringIO()) as said:
        return e2gscore.score(**kw), said.getvalue()


def find(**kw):
    with contextlib.redirect_stderr(io.StringIO()) as said:
        return e2gscore.predict_links(**kw), said.getvalue()


make_backend = S.make_backend
os.environ.update({f"E2GSCORE_PYTHON_{m.upper()}": "here" for m in models.MODELS})
S.make_backend = lambda theta, which, device="cuda", fasta=None: StandIn(S.MODEL_META[theta["model"]])
sys.modules["e2gscore.cerberus"] = types.SimpleNamespace(install=lambda: None)          # which changes Cerberus's own code
try:
    for name, m in models.MODELS.items():
        if name in ("alphagenome2", "ntv3"):            # an API; tracks listed only with the weights
            continue
        for r in m.readouts:
            engine._loaded.clear()
            d, _ = quiet(gene="MYC", cell_type="K562", model=name, readout=r, device="cpu",
                         enhancers=["chr8:127700000-127700500", "chr8:1000-1500", "chr1:1000-1500"])
            check(f"score(): {name}, {r}: of a list, the enhancers in reach",
                  list(d.start) == [127700000] and d.score.notna().all() and list(d.columns) == e2gscore.scoring.COLUMNS)
    engine._loaded.clear()
    d, said = find(gene=["MYC", "GATA1"], cell_type=["liver", "K562"], model="flashzoi", device="cpu", cutoff=0.0)
    check("predict_links(): finds enhancers for two genes in two cell types, the strongest first, none in the gene itself",
          set(d.gene) == {"MYC", "GATA1"} and set(d.cell_type) == {"liver", "K562"}
          and all(x.is_monotonic_decreasing for _, x in d.groupby(["cell_type", "gene"]).score)
          and not any(enhancers.in_gene(genes.find(r.gene), r.start, r.end, enhancers.NEAR) for r in d.itertuples()) and "found" in said
          and d.name.str.startswith("EH38E").all() and (d.type != "").all()
          and np.allclose(d.groupby(["gene", "cell_type"]).share.sum(), 100) and d.confidence.isna().all() and (d.sort_values(["gene", "cell_type", "share"]).share > 0).all())
    pairs = pd.DataFrame({"gene": ["MYC", "GATA1", "MYC", None, "NOGENE", "MYC"], "chrom": ["chr8", "chrX", "chr8", "chr8", "chr8", "Chr8"],
                          "start": [127700000, 48700000, 9000, 127700000, 127700000, 127710000], "significant": [1, 0, 0, 1, 0, 1]},
                         index=["a", "b", "far", "no gene", "unknown", "c"]).assign(end=lambda x: x.start + 500)
    d, said = quiet(cell_type=["K562", "liver"], model="flashzoi", device="cpu", enhancers=pairs)
    check("score(): a table with a gene column comes back row by row, with its other columns",
          list(d.index) == 2 * list(pairs.index) and list(d.significant) == 2 * [1, 0, 0, 1, 0, 1] and list(d.cell_type[:6]) == 6 * ["K562"]
          and list(d.score.notna()) == 2 * [True, True, False, False, False, True] and "NOGENE" in said)
    d, _ = quiet(gene="MYC", cell_type="K562", model="flashzoi", device="cpu", enhancers=pairs[pairs.chrom == "chr8"])
    check("score(): with a gene given, a list's own gene column is only a column", len(d) == 3 and set(d.gene) == {"MYC"})
    d, _ = quiet(gene="MYC", cell_type="hippocampus", model="borzoi", device="cpu", enhancers="chr8:127700000-127700500")
    check("score(): the table has the name that was asked for, and the readout", d.cell_type[0] == "hippocampus" and d.readout[0] == "CAGE")
    engine._loaded.clear()
    (d, said), (one, _) = (quiet(gene="UBE2K", cell_type="K562", model="enformer", readout=r, device="cpu", enhancers="chr4:39740000-39740500")
                           for r in ("CAGE@every TSS", "CAGE@TSS"))
    check("score(): CAGE at every TSS gives no score where the model predicts none of them, and CAGE at the main one does",
          len(d) == 0 and "nothing at its start sites" in said and one.score.notna().all() and one.readout[0] == "CAGE")
    check("score(): every row has the gene's predicted expression in its cell type", (d.predicted_expr > 0).all() and one.predicted_expr.notna().all())
    d, _ = quiet(gene="MYC", cell_type="K562", model="flashzoi", device="cpu", enhancers="chr8:127700000-127700500")
    check("score(): the confidence is the score as a multiple of the cutoff", np.isclose(d.confidence[0], d.score[0] / 0.0009024))
    real = sys.modules.pop("transformers", None)
    sys.modules["transformers"] = types.ModuleType("transformers")                  # as NTv3's adapter leaves it
    engine._loaded.clear()
    quiet(gene="MYC", cell_type="K562", model="flashzoi", device="cpu", enhancers="chr8:127700000-127700500")
    check("a model can be built again after NTv3", importlib.util.find_spec("transformers") is not None)
    del sys.modules["transformers"]
    sys.modules.update({"transformers": real} if real else {})
    engine._loaded.clear()
    with contextlib.redirect_stderr(io.StringIO()) as said:
        slid, whole, signed = (f("MYC", "K562", "flashzoi", device="cpu", **more) for f, more in (
            (e2gscore.predict_links, {"cutoff": 0.0, "sliding": True}), (e2gscore.profile, {}), (e2gscore.profile, {"signed": True})))
        place = whole.sort_values("score").iloc[-1]
        one = e2gscore.score("MYC", "K562", place["name"], "flashzoi", device="cpu")
    middle = pd.Series(whole.score.to_numpy(), index=whole.start + 64)
    check("predict_links(sliding=True): the peaks of the profile", len(slid) and np.allclose(middle.loc[(slid.start + slid.end) // 2], slid.score))
    check("predict_links(): it finds the enhancers by itself, and score() needs a list of them", refused(lambda: e2gscore.predict_links("MYC", "K562", enhancers="chr8:1-9"), "by itself")
          and refused(lambda: e2gscore.score("MYC", "K562"), "predict_links()") and refused(lambda: e2gscore.predict_links("MYC", "K562", method="ism"), "gradients"))
    check("profile(): the whole window, and each stretch has the score of an enhancer there", len(whole) == 524_288 // 128 and (whole.start.diff()[1:] == 128).all()
          and np.isclose(one.score[0], place.score) and list(whole.columns) == e2gscore.scoring.COLUMNS and "524,288 bp" in said.getvalue())
    own = [bool(enhancers.in_gene(genes.find("MYC"), r.start, r.end, enhancers.NEAR)) for r in whole.itertuples()]
    check("... and the gene's own promoters and exons are no links, as in predict_links()", any(own) and not whole.predicted_link[own].any()
          and whole.predicted_link[whole.score >= 0.000902][~pd.Series(own)[whole.score >= 0.000902]].all())
    check("... with its direction, which is never larger", (signed.score.abs() <= whole.score * 1.0001).all() and (signed.score < 0).any()
          and signed.predicted_link.isna().all() and signed.confidence.isna().all() and refused(lambda: e2gscore.profile("MYC", "K562", method="ism"), "gradients"))
    gradients, runs = S.gradient_map, []
    S.gradient_map = lambda *a, **k: runs.append(isinstance(a[6], StandIn)) or gradients(*a, **k)
    ask = {"gene": "GATA1", "cell_type": "K562", "model": "flashzoi", "device": "cpu", "cutoff": 0.0}
    results = [find(**ask, **more)[0] for more in ({}, {"gaussian_sigma": 200}, {}, {"strand_mask": "off"}, {"mean_subtract": False})]
    once = sum(runs)
    engine._kept.clear()
    fresh = [find(**ask, **more)[0] for more in ({}, {"gaussian_sigma": 200})]
    S.gradient_map = gradients
    copies = len(weights.default("flashzoi"))
    check("the next question about a gene needs no model, and gets the same answer", once == 3 * copies and results[0].equals(results[2])
          and results[0].equals(fresh[0]) and results[1].equals(fresh[1]) and not results[0].equals(results[1]), (once, copies))
    path = os.path.join(os.environ["E2GSCORE_HOME"], "MYC.bedgraph")
    e2gscore.save(whole, path)
    check("save(): a track for a genome browser", pd.read_csv(path, sep="\t", header=None).shape == (len(whole), 4))
    check("score(): a changed setting has no cutoff, so finding asks for one",
          refused(lambda: find(gene="MYC", cell_type="K562", model="flashzoi", device="cpu", gaussian_sigma=200), "cutoff=")
          and refused(lambda: quiet(gene="MYC", cell_type="K562", model="flashzoi", device="cpu", enhancers="chr8:1-9",
                                    enhancer="peaks.bed"), "no argument 'enhancer'", "'enhancers'"))
finally:
    S.make_backend = make_backend
    del sys.modules["e2gscore.cerberus"]

# ---- the matched protocol ------------------------------------------------------------------------------------------------
import yaml  # noqa: E402

#: where each readout is read, the window's middle, and the settings that must be the same for every model
PROTOCOL = {"rnaseq": ("exons", "gene-midpoint"), "cage": ("tss", "single-tss"), "cage-every-tss": ("all-tss", "gene-midpoint")}
SAME = {"log_scalar": True, "normalise": "none", "enh_agg": "gaussian", "gaussian_sigma": 300, "gaussian_truncate": 4, "abs_map": True, "mean_subtract": True,
        "bin_abs_order": "after", "track_abs_order": "after", "track_agg": "mean", "bin_overlap": "any", "strand_mask": "auto", "tta": "none"}
wrong = []
for m in models.MODELS.values():
    for r in set(m.readouts) & set(PROTOCOL) if m.name != "alphagenome2" else ():
        with open(os.path.join(ROOT, models.config(m.code, r)["config"]), encoding="utf-8") as fh:
            theta = S.fill_defaults(yaml.safe_load(fh))
        want = dict(SAME, region=PROTOCOL[r][0], anchor=PROTOCOL[r][1], **({"tss_width": 384} if r != "rnaseq" else {}),
                    **({"readout_tss_set": "all-transcripts"} if r == "cage-every-tss" else {}))
        wrong += [(m.name, r, k, theta[k], v) for k, v in want.items() if theta[k] != v]
check("every model is scored by the preprint's matched protocol, which differs between readouts only in what is read and where the DNA is centred", not wrong, wrong)

# ---- testing against known links ------------------------------------------------------------------------------------------------
from e2gscore import evaluate  # noqa: E402

area = lambda y, s: evaluate._curve(np.array(y, bool), np.array(s, float))[2]                 # noqa: E731
check("pr_curve(): the area under the curve, and equal scores taken together", round(area([1, 0, 1, 0], [.9, .8, .7, .1]), 4) == .8333 and area([1, 0], [.5, .5]) == .5
      and area([1, 1, 0, 0], [4, 3, 2, 1]) == 1)
labelled = pd.DataFrame({"score": [.9, .8, .7, np.nan], "validated": [1, 0, 1, 0]})
check("pr_curve(): a table without that column, or with only one kind of pair", refused(lambda: e2gscore.pr_curve(labelled, "real"), "no column 'real'")
      and refused(lambda: e2gscore.pr_curve(labelled.assign(validated=1), "validated"), "both"))
if importlib.util.find_spec("matplotlib"):
    import matplotlib
    matplotlib.use("Agg")
    check("pr_curve(): it draws", round(e2gscore.pr_curve(labelled), 4) == .8333)

# ---- the genome, from a stand-in for the UCSC server ------------------------------------------------------------------
asked = []
genome._download = lambda chrom, a, b: asked.append((chrom, a, b)) or b"ACGT" * ((b - a) // 4) + b"A" * ((b - a) % 4)
genome.fetch("chr21", 46_000_000, 46_700_000)
genome.fetch("chr21", 46_100_000, 46_200_000)
fa = pyfaidx.Fasta(genome.fasta(), as_raw=True)
check("genome: each stretch is fetched once, to the chromosome's end, and reads as a FASTA",
      len(asked) == 1 and asked[0][2] == genome.SIZES["chr21"] and fa["chr21"][46_661_632:46_661_640] == "ACGTACGT"
      and len(fa["chr21"]) == genome.SIZES["chr21"])

# ---- a model of one's own ---------------------------------------------------------------------------------------------
try:
    import torch
except ImportError:
    torch = None
if torch:
    net = torch.nn.Sequential(torch.nn.Conv1d(4, 4, 15, padding=7), torch.nn.Softplus(), torch.nn.AvgPool1d(128),
                              torch.nn.Conv1d(4, 2, 25, padding=12), torch.nn.Softplus()).eval()
    mine = e2gscore.wrap(lambda x: net(x.T[None])[0].T, window=65_536, bin_size=128, tracks={"K562": [0], "liver": [1]},
                         readout="CAGE", framework="pytorch", name="toy")
    d, _ = quiet(gene="MYC", cell_type="liver", model=mine, enhancers=["chr8:127735000-127735500"])
    check("score(): a PyTorch network of one's own", d.score[0] > 0)
    plain = torch.nn.Sequential(torch.nn.Conv1d(4, 2, 15, padding=7), torch.nn.Softplus(), torch.nn.AvgPool1d(32)).eval()
    guide = open(os.path.join(ROOT, "docs", "quickstart.md"), encoding="utf-8").read()
    example = re.search(r"mine = e2g\.wrap\(.*?\}\)\n", guide, re.S).group()            # the guide's own lines
    scope = {"e2g": e2gscore, "net": plain}
    exec(example.replace("tracks={", 'framework="pytorch", tracks={'), scope)
    d, _ = quiet(gene="MYC", cell_type="K562", model=scope["mine"], enhancers=["chr8:127735000-127735500"])
    check("... as the guide shows it", d.score.notna().all() and d.readout[0] == "RNA-seq")
    odd = e2gscore.wrap(lambda x: torch.nn.functional.avg_pool1d(x.T[None], 200)[0].T, window=60_000, bin_size=200, tracks={"K562": [0]},
                        readout="CAGE", framework="pytorch", name="odd")
    d, _ = quiet(gene="MYC", cell_type="K562", model=odd, enhancers=["chr8:127735000-127735500"])
    check("... with bins of any size, and a setting the papers did not use", d.score.notna().all() and
          quiet(gene="MYC", cell_type="K562", model=odd, enhancers=["chr8:127735000-127735500"], gaussian_sigma=211)[0].score.notna().all())
    log = e2gscore.wrap(lambda x: x.T[None][0].T[::128] * 0 - 3, window=65_536, bin_size=128, tracks={"K562": [0]}, readout="CAGE",
                        framework="pytorch", name="log")
    check("... whose predictions are logarithms is refused with the reason", all(
        refused(lambda: quiet(gene="MYC", cell_type="K562", model=log, enhancers=["chr8:127735000-127735500"], method=how), "logarithm")
        for how in ("gradient", "ism")))
    check("... and a cell type it lacks", refused(lambda: find(gene="MYC", cell_type="brain", model=mine), "K562 and liver"))

# ---- every kind of computer ------------------------------------------------------------------------------------------
def fitting(system, machine, says="", libc=("", "")):
    """The build of Python and of PyTorch for a computer."""
    with mock.patch("sys.platform", system), mock.patch("platform.machine", lambda: machine), mock.patch("platform.libc_ver", lambda: libc), \
            mock.patch.object(environments, "_says", lambda *_: says):
        return environments._fitting("3.12")


check("Macs get a Python for their own chip, whichever one they were started from",
      fitting("darwin", "arm64") == fitting("darwin", "x86_64", "1") == ("cpython-3.12-macos-aarch64-none", False))
check("... Macs with an Intel chip, and old Linux, get the last PyTorch made for them",
      fitting("darwin", "x86_64", "") == fitting("linux", "x86_64", libc=("glibc", "2.17")) == ("3.12", True))
check("... newer Linux and Windows get the usual one", fitting("linux", "aarch64", libc=("glibc", "2.39")) == ("3.12", False)
      and fitting("linux", "x86_64") == ("3.12", False) and fitting("win32", "ARM64") == ("cpython-3.12-windows-x86_64-none", False))
for chips, want in (("7.0", "cu126"), ("8.0\n12.0", "auto"), ("", "cu126"), ("N/A", "cu126")):
    with mock.patch.object(environments, "_says", lambda *_: chips):
        check(f"PyTorch for a GPU that says {chips!r}", environments._build_of_torch(False, True) == want)
check("... for an old computer's GPU, and for none", environments._build_of_torch(True, True) == "cu121"
      and environments._build_of_torch(False, False) == environments._build_of_torch(True, False) == "cpu")
check("a setup that fails says why", refused(lambda: environments._run([sys.executable, "-c", "raise SystemExit('no such package')"], "it failed", dict(os.environ)),
                                             "it failed", "no such package"))
tried = []


def broken(job):
    """The engine on a computer whose GPU is too small."""
    tried.append(job["device"])
    if job["device"] != "cpu":
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
    return [{"score": [1.0]}]


with mock.patch.object(engine, "run", broken), contextlib.redirect_stderr(io.StringIO()) as said:
    check("a GPU that cannot run a model leaves it to the processor",
          environments.run_here([{"model": "flashzoi", "device": None}]) == [[{"score": [1.0]}]] and tried == [None, "cpu"] and "processor" in said.getvalue())
    check("... unless the person asked for the GPU", refused(lambda: environments.run_here([{"model": "flashzoi", "device": "cuda"}]), "out of memory", "device="))

if importlib.util.find_spec("torch"):
    import torch
    from e2gscore import cerberus

    chosen = []
    engine._use_freest_gpu.cache_clear()
    with mock.patch.object(torch.cuda, "is_available", lambda: True), mock.patch.object(torch.cuda, "device_count", lambda: 3), \
            mock.patch.object(torch.cuda, "mem_get_info", lambda i=0: ([2, 9, 4][i], 10)), mock.patch.object(torch.cuda, "set_device", chosen.append), \
            mock.patch.object(torch.cuda, "set_per_process_memory_fraction", lambda f: None):
        check("of several GPUs, the one with the most free memory, once", [engine._device(None), engine._device(None)] == ["cuda", "cuda"] and chosen == [1])
    engine._use_freest_gpu.cache_clear()

    def definition(x, dt, A, B, C):
        h, out = 0, []
        for s in range(x.shape[1]):
            h = torch.exp(A * dt[:, s])[..., None] * h + (dt[:, s] * B[:, s, 0])[..., None] * x[:, s]
            out.append(h * C[:, s])
        return torch.stack(out, 1)

    torch.manual_seed(0)
    given = [p.double().requires_grad_() for p in (torch.randn(2, 96, 3, 5), torch.rand(2, 96, 3), -torch.rand(3), torch.randn(2, 96, 1, 1), torch.randn(2, 96, 1, 1))]
    ours, theirs = cerberus.scan(*given), definition(*given)
    weight = torch.randn_like(ours)
    from e2gscore import oldtorch
    if hasattr(torch.nn, "RMSNorm"):
        check("the layer that older PyTorch lacks is the newer one's", all(
            torch.allclose(oldtorch.RMSNorm(5, eps=eps)(given[0]), torch.nn.RMSNorm(5, eps=eps, dtype=torch.float64)(given[0])) for eps in (None, 1e-3)))
    check("Cerberus's scan is its definition, and so are its gradients", torch.allclose(ours, theirs) and all(
        torch.allclose(a, b) for a, b in zip(torch.autograd.grad((ours * weight).sum(), given), torch.autograd.grad((theirs * weight).sum(), given))))

with mock.patch.object(environments, "prepare", lambda m, copies, for_later: refuse() if m.name == "ntv3" else tried.append(m.name)), \
        contextlib.redirect_stderr(io.StringIO()) as said:
    def refuse():
        raise RuntimeError("it needs an account")
    tried.clear()
    environments.install("all", accept_terms=True)
    check("every model can be set up at once, without stopping at one that cannot", set(tried) == set(models.MODELS) - {"ntv3"}
          and "NTv3 is not set up: it needs an account" in said.getvalue())

# ---- the guide ---------------------------------------------------------------------------------------------------------
def takes(minutes):
    return f"{minutes:.0f} min" if minutes >= 1 else f"{minutes * 60:.0f} s"


with open(os.path.join(ROOT, "docs", "quickstart.md"), encoding="utf-8") as fh:
    rows = {r[0].strip("*` "): r[1:] for r in (line.strip("| \n").split(" | ") for line in fh if line.startswith("| ")) if r[0].strip("*` ") in models.MODELS}
check("the guide's table has every model, as the catalog does", set(rows) == set(models.MODELS) and all(
    r[0] == "{0.k562:.2f} / {0.astrocytes:.2f}".format(next(iter(models.MODELS[m].readouts.values()))) and takes(models.MODELS[m].minutes[0]) in r[1]
    and takes(models.MODELS[m].minutes[1]) in r[1] for m, r in rows.items()), rows)

check("the reference page is what the functions say", runpy.run_path(os.path.join(ROOT, "scripts", "make_reference_doc.py"))["text"]() ==
      open(os.path.join(ROOT, "docs", "reference.md"), encoding="utf-8").read())

# ---- the wheel --------------------------------------------------------------------------------------------------------
with open(os.path.join(ROOT, "pyproject.toml"), encoding="utf-8") as fh:
    shipped = dict(re.findall(r'^"([^"]+)" = "e2gscore/_engine/([^"]+)"$', fh.read(), re.M))
need = {f for f in os.listdir(ROOT) if re.match(r"(score_eg|backend\w*)\.py$", f)} | {"addons"}
need |= {models.config(m.code, r, how)["config"] for m in models.MODELS.values() for r in m.readouts for how in models.CONFIGS} |\
        {s.requirements for s in environments.SETUPS.values()}
check("every model can be set up, and those that share an environment agree on it", set(environments.SETUPS) == set(models.MODELS)
      and environments._folder("flashzoi", True) == environments._folder("borzoi", True) != environments._folder("borzoi", False))
check("the wheel holds every file the package uses, each at its own path",
      need <= set(shipped) and all(k == v and os.path.exists(os.path.join(ROOT, k)) for k, v in shipped.items()),
      f"missing {sorted(need - set(shipped))}")

print(f"\n{len(FAILED)} failed" if FAILED else "\nall passed")
sys.exit(1 if FAILED else 0)
