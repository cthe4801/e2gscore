#!/usr/bin/env python3
"""
tests/test_map_seams.py -- the map's additions to the released engine (e2gmap/engine_seams.py, e2gmap/tssset_genome.py).

    python3 tests/test_map_seams.py          # base environment, or e2gmap/requirements.txt's; no GPU, no FASTA

Checks:
  - engine_seams only adds names: none of them is defined by score_eg.py, backend_alphagenome.py or the addons, and
    after import each one is there; the backend attributes the copied methods read are set by the released __init__;
  - gene_from_annotation builds, for every gene of inputs/gschwind.hg38.tsv.gz, the Gene that load_screen builds;
  - readout_tss_file: registered, `genome` reads data/gencode_v50_genome_tss_sets.json, `screen` (the default) the
    per-screen file as before, and a protein-coding set on the genome-wide file is refused;
  - the frame guard of the released engine passes for both map readouts (RNA-seq at exons, CAGE at the TSS set);
  - with torch and alphagenome_pytorch: the element-activity seam (_head128_at) equals the port's own 128 bp head
    (random weights, so the arithmetic is checked; tests/weights/check_map_mode.py checks the trained heads).
"""
import ast
import csv
import gzip
import inspect
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "addons"), os.path.join(ROOT, "e2gmap")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

FAILS = []


def check(name, cond):
    print(("ok    " if cond else "FAIL  ") + name)
    if not cond:
        FAILS.append(name)


def defined_names(path):
    """Top-level names and class attribute names defined in a source file."""
    tree = ast.parse(open(path).read())
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            out.add(node.name)
        elif isinstance(node, ast.Assign):
            out.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            out.add(node.target.id)
    return out


def main():
    import engine_seams as ES
    import score_eg as S
    import backend_alphagenome as BA

    engine = set()
    for f in ["score_eg.py", "backend_alphagenome.py"] + [os.path.join("addons", n) for n in
                                                          sorted(os.listdir(os.path.join(ROOT, "addons")))
                                                          if n.endswith(".py")]:
        engine |= defined_names(os.path.join(ROOT, f))
    added = set(ES.SCORE_EG_NAMES) | set(ES.BACKEND_NAMES)
    check(f"the {len(added)} added names are defined nowhere in the released engine or its addons",
          not (added & engine))
    check("after import, score_eg and AlphaGenomeBackend have them",
          all(getattr(S, n) is v for n, v in ES.SCORE_EG_NAMES.items())
          and all(getattr(BA.AlphaGenomeBackend, n) is v for n, v in ES.BACKEND_NAMES.items()))
    init = inspect.getsource(BA.AlphaGenomeBackend.__init__)
    check("the released __init__ sets every attribute the copied methods read: " + ", ".join(ES.BACKEND_USES),
          all(f"self.{a} =" in init or f"self.{a}," in init for a in ES.BACKEND_USES))
    ES.attach()
    check("a second attach is a no-op", getattr(S, "_E2GMAP_SEAMS", False))

    # gene_from_annotation against load_screen, every Gschwind gene
    th = S.fill_defaults(dict(model="alphagenome", screen="gschwind", gencode="v50", exon_source="all-transcripts"))
    pairs = S.load_screen(th)
    screen_genes = {}
    for _, g in pairs:
        screen_genes.setdefault(g.gid, g)
    by_id, _, spans = S._annotation_index("v50", "all-transcripts")
    rows = {}
    with gzip.open(os.path.join(ROOT, "inputs", "gschwind.hg38.tsv.gz"), "rt") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            rows.setdefault(r["gene_id"], r)
    same = 0
    bad = []
    for key, g in screen_genes.items():
        r = rows[key]
        d, _ = S._record_by_id(key.split(".")[0], by_id)
        g2 = S.gene_from_annotation(key, d, spans, "v50", chrom=r["chrom"], provided_tss=int(r["tss"]))
        if g2 == g:
            same += 1
        else:
            bad.append(key)
    print(f"      gene_from_annotation = load_screen's Gene for {same} of {len(screen_genes)} Gschwind genes "
          f"({len(rows)} gene ids in the table)")
    check("gene_from_annotation builds load_screen's Gene (every field) for every Gschwind gene",
          not bad and same == len(screen_genes) > 2000)

    # readout_tss_file
    import map_mode as MM
    T = MM.T
    cfg = MM.load_cfg(MM.DEFAULT_CONFIG)
    tht = MM.readout_thetas(cfg)
    check("readout_tss_file is a parameter (screen | genome, default screen)",
          S.PARAMS["readout_tss_file"].choices == ("screen", "genome") and S.fill_defaults({})["readout_tss_file"]
          == "screen")
    check("the map's CAGE readout reads data/gencode_v50_genome_tss_sets.json",
          T.sets_path(tht["cage"]) == os.path.join(ROOT, "data", "gencode_v50_genome_tss_sets.json"))
    check("a screen arm still reads its per-screen file",
          T.sets_path(dict(tht["cage"], readout_tss_file="screen")) == os.path.join(
              ROOT, "data", "gencode_v50_gschwind_tss_sets.json"))
    w = S.window_at(1_000_000, S.MODEL_META["alphagenome"].seq_len)
    genes, _ = MM.load_genes(dict(cfg, map=dict(cfg["map"], genes=os.path.join(ROOT, "inputs", "map_genes_c1.txt"))))
    g = genes[0]
    try:
        S.readout_bins(g, w, dict(tht["cage"], readout_tss_set="protein-coding"), S.MODEL_META["alphagenome"])
        refused = False
    except S.ConfigError as ex:
        refused = "no protein-coding sets" in str(ex)
    check("a protein-coding set on the genome-wide file is refused", refused)

    # the frame guard of the released engine on the map's two readouts
    fg = {k: S.frame_selftest(S.MODEL_META["alphagenome"], t) for k, t in tht.items()}
    check("frame guard passes for the map's RNA-seq and CAGE readouts",
          all(v.get("status") == "passed" for v in fg.values()))

    # the 128 bp head seam against the port's own head
    try:
        import torch
        from alphagenome_pytorch.heads import GenomeTracksHead
    except ImportError as ex:
        print(f"skip  the element-activity seam against the port's 128 bp head ({ex})")
    else:
        torch.manual_seed(0)
        heads = {name: GenomeTracksHead(in_channels=64, num_tracks=6, resolutions=(128,), apply_squashing=squash,
                                        track_means=torch.rand(2, 6) + 0.5)
                 for name, squash in (("dnase", False), ("rna_seq", True))}
        e, cols, worst = torch.randn(1, 64, 50) * 3, torch.tensor([0, 2, 5]), 0.0
        with torch.no_grad():
            for name, head in heads.items():
                head.convs["128"].bias.uniform_(-0.5, 0.5)
                head.residual_scales["128"].uniform_(0.5, 2.0)
                got = ES._head128_at(types.SimpleNamespace(_torch=torch, model=types.SimpleNamespace(heads=heads)),
                                     name, cols, e)
                ref = head({128: e}, torch.tensor([0]))[128][0][:, cols]
                worst = max(worst, float((got - ref).abs().max() / ref.abs().max()))
        check(f"the element-activity seam (_head128_at) equals the port's own 128 bp head (max rel {worst:.1e})",
              worst < 1e-6)
    print(f"{'FAILED: ' + str(len(FAILS)) if FAILS else 'OK'}: map seams")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
