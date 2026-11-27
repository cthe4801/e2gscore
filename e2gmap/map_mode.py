#!/usr/bin/env python3
"""
map_mode.py -- E2GScore map mode: the genome-wide enhancer-gene map (E2GMap), one gene window at a time.

    python e2gmap/map_mode.py plan [--config e2gmap/configs/map-ag-registry.yaml] [--genes FILE] [--write-catalog J]
    python e2gmap/map_mode.py run  --config ... --shard I/N --out SHARD.json --gene-dir DIR --fasta hg38.fa
                                   [--threads N] [--time-limit HH:MM:SS] [--canary-ref GENE.h5 [--canary-limit X]]

e2gmap/run_map.py runs plan, run, map_build.py part and derive in one command.

plan prints the campaign's genes, windows, readouts, pairs, element owners, shard plan, GPU-hours, disk, and whether
derive can set the link cutoffs from these genes; it writes no data. run scores the genes of shard I of N: one file
DIR/<gene_id>.h5 per gene window (the datasets are listed in gene_registry), written under a temporary name and renamed
when complete, the per-base gradients of the screen genes under DIR/../screen_truth/, and one failure ledger per job
under DIR/../ledger/. --out is written only when every gene of the shard is complete or skipped; with --time-limit, the
time guard exits 75 before a gene that would not finish; a shard that ran to its end with genes that failed in this job
and are left for a retry exits 76 (a gene is skipped after three failed attempts). A gene file already in DIR counts as
done only when it was made with this run's readouts, score settings and elements. With --canary-ref, each job first
computes the canary gene on 24 readouts and compares it with that gene file of an earlier one-gene run; a difference
above --canary-limit exits 1 before any gene.

For each gene: the gene object (gene_from_annotation); the readout positions (gene_scalar_fn, frame guarded, the
genome-wide TSS sets) and each readout's tracks from the model's track metadata; all readouts from one forward pass and
one backward pass each (scalar_gradients); and, on host threads while the model runs the next readout, the divisors
(map_divisors), the element scores (reduce_pair, float64) and the field. Map mode holds no model code and no score
formula: the field is reduce_pair's w0 kernel evaluated at the 8,192 grid centres, and the element activity is the
engine's enh_span_bins rule on the 128 bp heads.
"""
from __future__ import annotations

import argparse
import csv
import gc
import glob
import gzip
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))       # e2gmap/
ROOT = os.path.dirname(HERE)                            # the repository: the engine, addons/, data/, inputs/
for _p in (ROOT, os.path.join(ROOT, "addons"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import engine_seams                                     # noqa: E402,F401  the map's additions to the engine
import score_eg as S                                    # noqa: E402
import readout_tss_set as T                             # noqa: E402  the TSS sets and their fallbacks
import tssset_genome                                    # noqa: E402,F401  readout_tss_file: the genome-wide TSS sets

SCHEMA = "eg-map-gene/1"
GRID = 128                                              # field grid and 128 bp head resolution
CHROMS = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"]
CHROM_INDEX = {c: i for i, c in enumerate(CHROMS)}
EXIT_INCOMPLETE = 75                                    # the time guard stopped the job before a gene
EXIT_RETRY = 76                                         # genes failed in this job, left for a retry
DEFAULT_CONFIG = os.path.join(HERE, "configs", "map-ag-registry.yaml")
CROP_HALO_BP = 2048                                     # the backend's decoder-crop halo, which the plan's crops assume
REGISTRY_LABEL = "screen-ccre-v4"                       # the element set's name when map.registry_label is not given
CANARY_PER_ASSAY = 12                                   # the canary's readouts, 12 RNA-seq and 12 CAGE
REPLAY_FLOOR = 2.6e-7                                   # largest relative difference between two GPU runs of a gene
K562 = "EFO:0002067"                                    # the canary always reads K562's default readouts
CANARY_VALUES = ("readout/u", "grad/divisors", "pairs/score", "grad/field", "activity/mean",
                 "readout/exon_track_signal", "readout/tss_track_signal")
TEST_FAIL_ENV = "MAP_MODE_TEST_FAIL"                    # test hooks, "GENE:oom,GENE:error"
TEST_FAIL_KINDS = ("oom", "error")
TEST_CAMPAIGN = "C0-"                                   # campaign ids of test runs; only they accept the test hooks

#: What map mode computes whatever the config says: the engine settings it implements with one value only, and the
#: two readouts it reads (RNA-seq over the exons, CAGE over every annotated TSS). A config that differs is refused
#: at plan time rather than run with the setting ignored.
MAP_FIXED = dict(model="alphagenome", gencode="v50", exon_source="all-transcripts", anchor="gene-midpoint",
                 method="gradient", bin_abs_order="after", mean_subtract=True, log_scalar=True, track_agg="mean",
                 strand_mask="auto", enh_agg="gaussian", normalise="none", replicates=1, tta="none")
MAP_OWN_KEYS = ("assay", "cell_type", "screen", "abs_map", "pair_filters")  # set by _thetas, so a config may not set them
READOUTS = {"rnaseq": dict(head="rna_seq", region="exons"),
            "cage": dict(head="cage", region="all-tss", readout_tss_set="all-transcripts", readout_tss_file="genome")}
READOUT_THETA_KEYS = ("region", "tss_width", "readout_tss_set", "readout_tss_file")     # passed to the engine
READOUT_STATED = {"readout_exon_set": "anchor-exons"}   # may be stated with this value only: the exons map mode reads
READOUT_KEYS = READOUT_THETA_KEYS + ("head", "split_life_stage", "expect", "units") + tuple(READOUT_STATED)
MAP_OPTIONAL = ("registry_label", "readout_ids")         # map keys the shipped config leaves out


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def seconds(hms):
    h, m, s = (int(v) for v in hms.split(":"))
    return 3600 * h + 60 * m + s


def is_oom(ex):
    msg = str(ex).lower()
    return "out of memory" in msg or "alloc_failed" in msg


def runs(b):
    """Runs of consecutive positions of a sorted array: [n, 2] (start, end) -- the exon or TSS pieces."""
    b = np.asarray(b, np.int64)
    if not len(b):
        return np.zeros((0, 2), np.int64)
    cut = np.nonzero(np.diff(b) > 1)[0] + 1
    return np.stack([b[np.r_[0, cut]], b[np.r_[cut - 1, len(b) - 1]] + 1], axis=1)


def piece_sums(b, y):
    """Sum of y (positions x tracks) over each run of consecutive positions, float64 then float32."""
    cut = np.nonzero(np.diff(np.asarray(b, np.int64)) > 1)[0] + 1
    return np.add.reduceat(np.asarray(y, np.float64), np.r_[0, cut], axis=0).astype(np.float32)


# ---- configuration -------------------------------------------------------------------------------------------------
def load_cfg(path, genes=None, campaign=None):
    """The map config; --genes and --campaign replace map.genes and map.campaign (a later campaign, or a pilot or
    test gene set). Relative paths in map.* are relative to the repository."""
    import yaml
    cfg = yaml.safe_load(open(path))
    if genes:
        cfg["map"]["genes"] = os.path.abspath(genes)
    if campaign:
        cfg["map"]["campaign"] = campaign
    return cfg


def _thetas(cfg):
    """One engine theta per assay, unchecked: the engine settings and that assay's readout keys. `cell_type: k562`
    only lets resolve() and gene_scalar_fn run; map mode reads the readout positions from them, never the tracks
    (those come from the track metadata)."""
    base = {k: v for k, v in cfg.items() if not k.startswith("_") and k not in ("readouts", "map")}
    return {assay: S.fill_defaults(dict(base, assay=assay, cell_type="k562", screen="gschwind", abs_map=True,
                                        pair_filters={"require_gene_in_annotation": True},
                                        **{k: v for k, v in r.items() if k in READOUT_THETA_KEYS}))
            for assay, r in cfg["readouts"].items()}


def readout_thetas(cfg):
    """One engine theta per assay, once the config is known to ask for nothing map mode would ignore: no unknown map or
    readout key, none of MAP_OWN_KEYS, no readout key outside `readouts`, the reference speed configuration, the
    readouts of READOUTS, and the engine settings of MAP_FIXED."""
    known = set(load_cfg(DEFAULT_CONFIG)["map"]) | set(MAP_OPTIONAL)        # the shipped config's keys, and these
    unknown = sorted(set(cfg["map"]) - known)
    if unknown:
        raise SystemExit(f"map config: unknown map keys {unknown} (map mode reads {', '.join(sorted(known))})")
    own = sorted(set(MAP_OWN_KEYS) & set(cfg))
    if own:
        raise SystemExit(f"map config: remove {', '.join(own)}: map mode sets each readout's assay, reads every "
                         "biosample of the track metadata, computes both kernels and scores every element in the window")
    top = sorted(set(READOUT_THETA_KEYS) & set(cfg))
    if top:                                                          # _thetas takes each readout's own value
        raise SystemExit(f"map config: set {', '.join(top)} under readouts.<assay>: map mode reads each readout's own "
                         "value, so one at the top level would be ignored")
    screen_terms(cfg)
    if cfg["map"].get("speed_configuration") != "reference":
        raise SystemExit("map.speed_configuration: map mode runs the reference path only (fp32, no cuDNN autotuning), "
                         "which the key labels in each gene file: set it to reference")
    if set(cfg["readouts"]) != set(READOUTS):                         # their order is the catalog's
        raise SystemExit(f"map config: readouts {list(cfg['readouts'])}; map mode reads readouts.rnaseq (the exons) "
                         "and readouts.cage (every annotated TSS); a subset of their readouts goes in map.readout_ids")
    for assay, r in cfg["readouts"].items():
        why = [f"unknown keys {sorted(set(r) - set(READOUT_KEYS))}"] if set(r) - set(READOUT_KEYS) else []
        why += [f"{k}={r.get(k)!r}, but map mode reads {v!r}" for k, v in READOUTS[assay].items() if r.get(k) != v]
        why += [f"{k}={r[k]!r}, but map mode reads {v!r}" for k, v in READOUT_STATED.items() if k in r and r[k] != v]
        if why:
            raise SystemExit(f"map config, readouts.{assay}: " + "; ".join(why))
    try:
        out = _thetas(cfg)
        for assay, th in out.items():
            bad = {k: th[k] for k, v in MAP_FIXED.items() if th[k] != v}
            if bad:
                raise SystemExit("map config: map mode computes only "
                                 + ", ".join(f"{k}={v!r}" for k, v in MAP_FIXED.items())
                                 + "; this config sets " + ", ".join(f"{k}={v!r}" for k, v in bad.items()))
            msgs = S.validate(th)
            if msgs:
                raise SystemExit(f"map config, {assay}: {msgs}")
    except S.ConfigError as ex:
        raise SystemExit(f"map config: {ex}") from None
    return out


def screen_terms(cfg):
    """{table: biosample terms} of each table of map.screen_elements; derive reads a screen in the readouts of its
    terms, so a table without terms in map.screen_truth is refused."""
    mp = cfg["map"]
    no_terms = sorted(set(mp["screen_elements"].values()) - set(mp["screen_truth"]))
    if no_terms:
        raise SystemExit(f"map.screen_truth: no biosample terms for {', '.join(no_terms)}: derive reads each table of "
                         "map.screen_elements in the readouts of its screen's terms")
    return {p: set(mp["screen_truth"][p]) for p in mp["screen_elements"].values()}


def score_settings(cfg):
    """The settings a gene file's values depend on, in a form that survives JSON: each assay's engine theta (defaults
    filled in) and the activity heads. Readout ids and elements are compared on their own; paths, the campaign and
    the run's resources (checkpoints, threads, shard lengths) are no part of it."""
    return json.loads(json.dumps(dict(thetas=_thetas(cfg), tier2_heads=cfg["map"]["tier2_heads"]), default=str))


def recorded_settings(config):
    """score_settings of the config a gene file records (its `config` attribute), or None when it holds none this
    code can read."""
    try:
        cfg = json.loads(config.decode() if isinstance(config, bytes) else config)
        # a parameter this engine does not define, recorded as null, was unset: it changed no value
        return score_settings({k: v for k, v in cfg.items() if v is not None or k in S.PARAMS})
    except (TypeError, ValueError, KeyError, AttributeError, S.ConfigError):
        return None


def diff_keys(a, b, at=""):
    """The dotted keys at which two nested dicts differ."""
    if not (isinstance(a, dict) and isinstance(b, dict)):
        return [] if a == b else [at or "(the value)"]
    return [k for key in sorted(set(a) | set(b), key=str)
            for k in diff_keys(a.get(key), b.get(key), f"{at}.{key}" if at else str(key))]


def public_path(path):
    """A path as a gene file records it: relative to the repository for a file in it, else the file's name and md5,
    so no file records the directories of the machine that made it."""
    full = os.path.join(ROOT, path)
    rel = os.path.relpath(full, ROOT)
    if rel != os.pardir and not rel.startswith(os.pardir + os.sep):
        return rel
    return f"{os.path.basename(full)} md5:{file_md5(full)}"


def public_config(cfg):
    """The config as a gene file records it: every input path through public_path."""
    out = json.loads(json.dumps(cfg))
    mp = out["map"]
    mp["genes"], mp["registry"] = public_path(mp["genes"]), public_path(mp["registry"])
    mp["screen_elements"] = {s: public_path(p) for s, p in mp["screen_elements"].items()}
    mp["screen_truth"] = {public_path(p): t for p, t in mp["screen_truth"].items()}
    return out


def track_metadata():
    import pandas as pd
    import alphagenome_pytorch
    return pd.read_parquet(os.path.join(os.path.dirname(alphagenome_pytorch.__file__), "data",
                                        "track_metadata_human.parquet"))


def _stage(s):
    parts = set(str(s).split(","))
    if parts == {"embryonic"}:
        return "fetal"
    return "postnatal" if parts <= {"adult", "child", "newborn"} else "other"


TWIN_SKIP = ("track_index", "strand", "nonzero_mean")     # every other metadata column must match a strand twin
TITLE_RANK = {"rnaseq": ("total RNA-seq", "polyA plus RNA-seq"), "cage": ("hCAGE", "LQhCAGE")}


def _text(v):
    """A metadata value as text: '' for a missing one (NaN or None)."""
    return v if isinstance(v, str) else ""


def strand_twins(d, assay):
    """{'+' track: '-' track} of one head's tracks `d`: the '-' track with the same name and metadata (every column
    but TWIN_SKIP), never the index offset alone. Any '+' track without exactly one twin, or a '-' track that is
    nobody's twin, stops the catalog."""
    key = [c for c in d.columns if c not in TWIN_SKIP]
    odd = sorted({str(v) for v in d.strand} - {"+", "-", "."})
    if odd:
        raise SystemExit(f"{assay}: tracks with strand {odd}")
    sig = {}
    for row in d.itertuples(index=False):
        if row.strand in ("+", "-"):
            sig.setdefault((row.strand, tuple(str(getattr(row, c)) for c in key)), []).append(int(row.track_index))
    twins = {}
    for (st, k), plus in sig.items():
        if st != "+":
            continue
        minus = sig.get(("-", k), [])
        if len(plus) != 1 or len(minus) != 1:
            raise SystemExit(f"{assay}: '+' track(s) {plus} ({k[0]}) have {len(minus)} '-' twins by metadata, not one")
        twins[plus[0]] = minus[0]
    orphans = sorted(set(int(t) for t in d[d.strand == "-"].track_index) - set(twins.values()))
    if orphans:
        raise SystemExit(f"{assay}: '-' tracks {orphans[:5]} are no '+' track's twin")
    return twins


def default_rank(assay, row):
    """The default readout of a unit: RNA-seq total > polyA+ > other, stranded > unstranded, ENCODE > GTEx >
    other, paired > single; CAGE hCAGE > LQhCAGE > other; then the lowest track index."""
    titles = TITLE_RANK.get(assay, ())
    title = _text(row["assay_title"])
    rank = [titles.index(title) if title in titles else len(titles)]
    if assay == "rnaseq":
        src, ends = _text(row["data_source"]).lower(), _text(row["endedness"])
        rank += [row["strandedness"] != "stranded", ("encode", "gtex").index(src) if src in ("encode", "gtex") else 2,
                 ("paired", "single").index(ends) if ends in ("paired", "single") else 2]
    return tuple(rank) + (row["track"],)


def readout_catalog(cfg, df):
    """The readouts of the map from the model's track metadata, grouped in units: one unit per assay and
    biosample term, and for an RNA-seq term with fetal and postnatal tracks one unit per life-stage group. With
    map.readout_unit 'track' (the published map) every experiment is its own readout -- a stranded one is its '+'
    track and its '-' twin (strand_twins), an unstranded one its '.' track for both gene strands -- with one default
    per unit (default_rank); id = unit|track. With 'biosample' a unit is one readout whose tracks for each gene strand
    are that strand's and the unstranded tracks; id = unit. Order: by assay as in the config, then unit (term,
    life-stage group), then the default first and the track index. The readouts of each assay must match `expect`,
    and its units `units` when the config gives it. map.readout_ids, when given, keeps only those readouts (a test or
    a partial map); each is computed as in the full catalog, up to the rounding of the head's matrix product over
    fewer channels (see run_canary). A config that asks for what map mode would not apply is refused first
    (readout_thetas)."""
    readout_thetas(cfg)
    mode = cfg["map"].get("readout_unit")
    if mode not in ("track", "biosample"):
        raise SystemExit(f"map.readout_unit {mode!r}: track (one readout per experiment) or biosample (one per unit)")
    out = []
    for assay, r in cfg["readouts"].items():
        d = df[(df.output_type == r["head"]) & df.ontology_curie.notna()]
        twins = strand_twins(d, assay) if mode == "track" else {}
        n0, n_units = len(out), 0
        for term, g in d.groupby("ontology_curie", sort=True):
            groups = [(None, g)]
            if r.get("split_life_stage"):
                st = g.biosample_life_stage.map(_stage)
                if {"fetal", "postnatal"} <= set(st):
                    if (st == "other").any():
                        raise SystemExit(f"{assay} {term}: a split biosample has tracks of another life stage")
                    groups = [("fetal", g[st == "fetal"]), ("postnatal", g[st == "postnatal"])]
            for lab, gg in groups:
                unit, n_units = f"{assay}|{term}|{lab or ''}", n_units + 1
                stages = sorted({str(v) for v in gg.biosample_life_stage if isinstance(v, str)})
                titles = sorted({str(v) for v in gg.assay_title if isinstance(v, str)})
                if mode == "biosample":
                    tracks = {s: sorted(int(t) for t in gg[gg.strand.isin([s, "."])].track_index) for s in "+-"}
                    if not tracks["+"] or not tracks["-"]:
                        raise SystemExit(f"{assay} {term} {lab}: no track for one strand")
                    out.append(dict(id=unit, assay=assay, head=r["head"], ontology=term,
                                    biosample=gg.biosample_name.mode().iloc[0], biosample_type=gg.biosample_type.mode().iloc[0],
                                    life_stage=lab or ",".join(stages), tracks=tracks, assays=titles))
                    continue
                exps = []
                for row in gg[gg.strand.isin(["+", "."])].to_dict("records"):
                    t = int(row["track_index"])
                    exps.append(dict(row, track=t, strandedness="stranded" if row["strand"] == "+" else "unstranded",
                                     tracks={"+": [t], "-": [twins[t]]} if row["strand"] == "+" else {"+": [t], "-": [t]}))
                if not exps:
                    raise SystemExit(f"{assay} {term} {lab}: no track")
                best = min(exps, key=lambda e: default_rank(assay, e))["track"]
                for e in sorted(exps, key=lambda e: (e["track"] != best, e["track"])):
                    out.append(dict(id=f"{unit}|{e['track']}", assay=assay, head=r["head"], ontology=term,
                                    biosample=str(e["biosample_name"]), biosample_type=str(e["biosample_type"]),
                                    life_stage=lab or _text(e["biosample_life_stage"]), tracks=e["tracks"], assays=titles,
                                    unit=unit, default=e["track"] == best, assay_title=_text(e["assay_title"]),
                                    strandedness=e["strandedness"], data_source=_text(e["data_source"]),
                                    endedness=_text(e["endedness"]), track=e["track"]))
        if len(out) - n0 != r["expect"]:
            raise SystemExit(f"{assay}: {len(out) - n0} readouts from the metadata ({mode}), the config expects "
                             f"{r['expect']}")
        if r.get("units") is not None and n_units != r["units"]:
            raise SystemExit(f"{assay}: {n_units} units from the metadata, the config expects {r['units']}")
    keep = cfg["map"].get("readout_ids")
    if keep is not None:                   # a subset of the catalog (a test or a partial map), in catalog order
        unknown = sorted(set(keep) - {r["id"] for r in out})
        if unknown:
            raise SystemExit(f"map.readout_ids: {len(unknown)} ids are not in the catalog (e.g. {unknown[:3]})")
        out = [r for r in out if r["id"] in set(keep)]
    return out


# ---- genes, elements and the plan ----------------------------------------------------------------------------------
def load_genes(cfg):
    """The campaign's genes (a file of GENCODE v50 Ensembl gene ids; a version suffix is ignored), as gene objects
    (gene_from_annotation), in chromosome and exon-centroid order (the plan order)."""
    ids = [ln.split()[0].split(".")[0] for ln in open(os.path.join(ROOT, cfg["map"]["genes"]))
           if ln.strip() and ln[0] != "#"]
    if len(set(ids)) != len(ids):
        raise SystemExit("the gene file lists a gene twice")
    defs = {k.split(".")[0]: v for k, v in S._load_gencode_defs("v50").items()}
    spans = S._load_exon_spans("v50")
    genes = []
    for gid in ids:
        if gid not in defs:
            raise SystemExit(f"{gid}: not a GENCODE v50 gene id (the gene file lists Ensembl gene ids, e.g. "
                             "ENSG00000171223)")
        g = S.gene_from_annotation(gid, defs[gid], spans, "v50")
        if g.chrom not in CHROM_INDEX or not g.exons:
            raise SystemExit(f"{gid}: not on chr1-22, X or Y, or no exons")
        genes.append(g)
    genes.sort(key=lambda g: (CHROM_INDEX[g.chrom], S.exon_centroid(g), g.gid))
    return genes, {g.gid: defs[g.gid].get("name", g.gid) for g in genes}


def _number(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


class Elements:
    """The elements in one table sorted by chromosome and midpoint: the registry (map.registry, named by
    map.registry_label), then the tested elements of each screen (map.screen_elements). The row number is the element
    id (elements.parquet, pairs/element, activity/element).

    The registry is a tab-separated BED file, gzipped or not: chrom, start, end, then optionally an id (not read), a
    name and a class, the column layout of ENCODE SCREEN v4. Columns 5 and 6, the name and the class, label the element
    in the link files; an element without them is named chrom:start-end. So a standard BED4 file (name in column 4)
    loses its names: put the name in column 5. A standard BED5 file (column 5 a score) or BED6 file (column 6 a strand)
    is refused: its scores and strands would become names and classes. Rows on other contigs than chr1-22, X and Y are
    skipped."""

    def __init__(self, cfg):
        mp = cfg["map"]
        label = mp.get("registry_label", REGISTRY_LABEL)
        if label in mp["screen_elements"]:
            raise SystemExit(f"map.registry_label {label!r} names a screen of map.screen_elements")
        path = os.path.join(ROOT, mp["registry"])
        rows = []
        with (gzip.open if path.endswith(".gz") else open)(path, "rt") as fh:
            for ln in fh:
                f = ln.rstrip("\n").split("\t")
                if f[0] in CHROM_INDEX:
                    rows.append((f[0], int(f[1]), int(f[2]), f[4] if len(f) > 4 else f"{f[0]}:{f[1]}-{f[2]}",
                                 f[5] if len(f) > 5 else "", label))
        if not rows:
            raise SystemExit(f"{mp['registry']}: no element on chr1-22, X or Y (a tab-separated BED file, chromosomes "
                             "named chr1 ... chrY)")
        if {r[4] for r in rows} <= {"+", "-", "."}:
            raise SystemExit(f"{mp['registry']}: column 6 holds strands (a standard BED6 file), but map mode reads "
                             "columns 5 and 6 as each element's name and class, as in SCREEN v4: write chrom, start, "
                             "end, an id, the name and optionally a class")
        if all(_number(r[3]) for r in rows):
            raise SystemExit(f"{mp['registry']}: column 5 holds numbers (a standard BED5 file's scores), but map mode "
                             "reads it as each element's name, as in SCREEN v4: write chrom, start, end, an id, the name "
                             "and optionally a class")
        for src, rel in mp["screen_elements"].items():
            seen = set()
            with gzip.open(os.path.join(ROOT, rel), "rt") as fh:
                for r in csv.DictReader(fh, delimiter="\t"):
                    key = (r["chrom"], int(r["enhancer_start"]), int(r["enhancer_end"]))
                    if key[0] in CHROM_INDEX and key not in seen:
                        seen.add(key)
                        rows.append(key + (r["enhancer_id"], "screen", src))
        rows.sort(key=lambda r: (CHROM_INDEX[r[0]], (r[1] + r[2]) // 2, r[1], r[2], r[5], r[3]))
        self.label = label
        self.chrom = np.array([CHROM_INDEX[r[0]] for r in rows], np.int8)
        self.start = np.array([r[1] for r in rows], np.int64)
        self.end = np.array([r[2] for r in rows], np.int64)
        self.mid = (self.start + self.end) // 2                               # Enhancer.mid()
        self.accession = [r[3] for r in rows]
        self.cls = [r[4] for r in rows]
        self.source = [r[5] for r in rows]
        self.registry = np.array([src == label for src in self.source])
        self.bounds = {c: (int(np.searchsorted(self.chrom, i, "left")), int(np.searchsorted(self.chrom, i, "right")))
                       for i, c in enumerate(CHROMS)}

    def in_window(self, chrom, lo, hi):
        """Rows whose midpoint is in [lo, hi) on chrom."""
        a, b = self.bounds[chrom]
        m = self.mid[a:b]
        return np.arange(a + np.searchsorted(m, lo, "left"), a + np.searchsorted(m, hi, "left"))

    def enhancer(self, i):
        return S.Enhancer(chrom=CHROMS[self.chrom[i]], start=int(self.start[i]), end=int(self.end[i]), eid=str(i))


def owners(genes, windows, E, L):
    """Owner window of each element (its activity row is in that gene's file): of the centred windows that contain
    its midpoint, the one with the nearest centre; on a tie, the gene first in plan order. -1: no window contains it.
    Owners are those of one campaign's plan, so an element can have activity rows in two campaigns."""
    own = np.full(len(E.mid), -1, np.int32)
    for c in CHROMS:
        gi = np.array([i for i, g in enumerate(genes) if g.chrom == c], np.int64)
        a, b = E.bounds[c]
        if not len(gi) or b <= a:
            continue
        centre = np.array([windows[i].start + L // 2 for i in gi], np.int64)
        o = np.lexsort((gi, centre))                                         # by centre, then plan order
        centre, gi = centre[o], gi[o]
        m = E.mid[a:b]
        best, bestd = np.full(len(m), -1, np.int64), np.full(len(m), np.iinfo(np.int64).max, np.int64)
        j = np.searchsorted(centre, m, "left")
        for cand in (j - 1, j):                                              # the two nearest distinct centres
            ok = (cand >= 0) & (cand < len(centre))
            cc = np.where(ok, cand, 0)
            first = np.searchsorted(centre, centre[cc], "left")             # first gene at that centre
            d = m - centre[cc]
            inside = ok & (d >= -(L // 2)) & (d < L // 2)
            ad = np.abs(d)
            take = inside & ((ad < bestd) | ((ad == bestd) & (gi[first] < np.where(best >= 0, best, np.iinfo(np.int64).max))))
            best = np.where(take, gi[first], best)
            bestd = np.where(take, ad, bestd)
        own[a:b] = best
    return own


class Plan:
    """The campaign plan, the same in every job: genes, windows, readouts, elements, owners, the predicted decoder crop,
    peak memory and time of each gene (from map.checkpoint_plan and map.time_model, measured on the GPU that made the
    map) and the shards. Built in seconds from the inputs."""

    def __init__(self, cfg, walltime, catalog):
        mp = cfg["map"]
        self.cfg, self.catalog = cfg, catalog
        self.th = readout_thetas(cfg)                                        # refuses a config map mode would not apply
        self.meta = S.MODEL_META[MAP_FIXED["model"]]
        self.L = L = self.meta.seq_len                                       # the window: the model's whole input
        self.genes, self.symbol = load_genes(cfg)
        self.windows = [S.window_at(S.exon_centroid(g), L) for g in self.genes]
        self.E = Elements(cfg)
        self.owner = owners(self.genes, self.windows, self.E, L)
        cp, tm = mp["checkpoint_plan"], mp["time_model"]
        half = self.th["cage"]["tss_width"] // 2                            # a TSS window on either strand
        n_rna = sum(r["assay"] == "rnaseq" for r in catalog)
        n_cage = len(catalog) - n_rna
        self.crop, self.ckpt, self.est, self.n_pairs, self.n_pairs_registry = [], [], [], [], []
        for g, w in zip(self.genes, self.windows):
            lo, hi = w.start, w.start + L
            ex = [(max(b, lo), min(e, hi)) for b, e in g.exons if e > lo and b < hi]
            tss = [t for t in T.tss_sets(self.th["cage"]).get(g.gid, {}).get("all", []) if lo <= t < hi]
            iv = ex + [(max(t - half, lo), min(t + half + 1, hi)) for t in tss]
            p0, p1 = min(b for b, _ in iv) - lo, max(e for _, e in iv) - lo
            crop = min(L, -(-(p1 + CROP_HALO_BP) // GRID) * GRID) - max(0, p0 - CROP_HALO_BP) // GRID * GRID
            ck = bool(mp["activation_checkpoints"]) or cp["intercept_gib"] + cp["gib_per_kb"] * crop / 1e3 > cp["limit_gib"]
            nb = (n_rna if ex else 0) + (n_cage if tss else 0)
            t = tm["forward_s"] + nb * (tm["backward_s"] + tm["backward_s_per_kb"] * crop / 1e3)
            self.crop.append(int(crop))
            self.ckpt.append(ck)
            self.est.append(t * (tm["ckpt_factor"] if ck else 1.0) + tm["overhead_s"])
            rows = self.E.in_window(g.chrom, lo, hi)
            self.n_pairs.append(len(rows))
            self.n_pairs_registry.append(int(self.E.registry[rows].sum()))
        budget = mp["walltime_fraction"] * seconds(walltime)
        self.shards, cur, tot = [], [], 0.0
        for i, t in enumerate(self.est):
            if cur and tot + t > budget:
                self.shards.append(cur)
                cur, tot = [], 0.0
            cur.append(i)
            tot += t
        if cur:
            self.shards.append(cur)
        if max(self.est) > budget:
            raise SystemExit(f"a gene needs {max(self.est):.0f} s, more than the shard budget {budget:.0f} s")

    def summary(self):
        own = self.owner
        G, R, P = len(self.genes), len(self.catalog), int(sum(self.n_pairs))
        # float32 bytes: scores [P, R, 2], field [G, R, 2, bins], u and divisors [G, R, 1 + divisors],
        # activity [owned, tracks]
        arrays = 4 * (2 * P * R + 2 * G * R * (self.L // GRID) + (1 + len(S.DIVISOR_KINDS)) * G * R
                      + int((own >= 0).sum()) * self.cfg["map"]["tier2_tracks"])
        return dict(genes=G, windows=len(self.windows), readouts=R,
                    readouts_rnaseq=sum(r["assay"] == "rnaseq" for r in self.catalog),
                    readouts_cage=sum(r["assay"] == "cage" for r in self.catalog),
                    elements=len(own), elements_registry=int(self.E.registry.sum()),
                    elements_with_owner=int((own >= 0).sum()), elements_without_owner=int((own < 0).sum()),
                    registry_without_owner=int((self.E.registry & (own < 0)).sum()),
                    pairs=P, pairs_registry=int(sum(self.n_pairs_registry)),
                    genes_checkpoints_planned=int(sum(self.ckpt)),
                    gpu_hours=round(sum(self.est) / 3600, 1), shards=len(self.shards),
                    genes_per_shard_median=int(np.median([len(s) for s in self.shards])),
                    # before compression; genes/ and release/ each hold the arrays once, derive adds its scores copy
                    disk_gb_uncompressed=dict(genes=round(arrays / 1e9), release=round(arrays / 1e9),
                                              derive_scratch=round(8 * P * R / 1e9)))


# ---- the field -----------------------------------------------------------------------------------------------------
class Field:
    """F[b] = sum_j w0[j] X[c_b + j] / sum_j w0[j] 1[c_b + j in the window], c_b = 64 + 128 b: reduce_pair's w0 kernel
    (the engine's _gaussian_weights) at each grid centre, with float64 weights and sums. Equal to reduce_pair at c_b
    (measured: 7e-16)."""

    def __init__(self, theta, L):
        self.h = int(theta["gaussian_truncate"] * theta["gaussian_sigma"])
        self.w = S._gaussian_weights(float(theta["gaussian_sigma"]), self.h)
        self.L = L
        self.c = (GRID // 2 + GRID * np.arange(L // GRID)).astype(np.int64)
        self.den = self._num(np.ones(L))

    def _num(self, X):
        Xp = np.zeros(self.L + 2 * self.h, np.float64)
        Xp[self.h:self.h + self.L] = X
        V = np.lib.stride_tricks.sliding_window_view(Xp, 2 * self.h + 1)
        out = np.empty(len(self.c), np.float64)
        for s in range(0, len(self.c), 1024):                                # 1,024 x 2,401 x 8 B = 20 MB per block
            out[s:s + 1024] = V[self.c[s:s + 1024]] @ self.w
        return out

    def __call__(self, X):
        return (self._num(X) / self.den).astype(np.float32)

    @property
    def clipped(self):
        """Grid bins whose kernel reaches past a window edge."""
        return int(((self.c - self.h < 0) | (self.c + self.h >= self.L)).sum())


# ---- the GPU side --------------------------------------------------------------------------------------------------
class Machine:
    """The backend, and the host threads that turn each readout's gradient into its divisors, scores and field while
    the model runs the next readout."""

    def __init__(self, a, theta, host_threads):
        os.environ["SCORE_EG_AG_OFFLOAD"] = "none"                           # no host offload (activation checkpoints instead)
        if os.environ.get("SCORE_EG_AG_PRECISION") not in (None, "", "fp32"):
            raise SystemExit("SCORE_EG_AG_PRECISION is set: map mode runs in exact fp32 only")
        S.set_reference(a.fasta)
        self.meta = S.MODEL_META[MAP_FIXED["model"]]
        self.L = self.meta.seq_len
        self.be = S.make_backend(theta, "real", device=a.device, fasta=a.fasta)
        torch = self.torch = self.be._torch
        torch.set_float32_matmul_precision("highest")
        if torch.backends.cudnn.allow_tf32 or torch.backends.cuda.matmul.allow_tf32:
            raise SystemExit("TF32 is on after backend construction: map mode runs in exact fp32 only")
        torch.backends.cudnn.benchmark = False                               # no autotuning: map.speed_configuration
        self.ar = np.arange(self.L)
        self.field = Field(theta, self.L)
        self.pool = ThreadPoolExecutor(max_workers=host_threads)

    def signed_map(self, G, ref, theta):
        """GRADIENT-MAP: the gradient at the reference base minus the mean of the four bases, float32, in the engine's
        order of operations (with it, map mode reproduces the engine's screen scores exactly)."""
        if theta["mean_subtract"]:
            G = G - G.mean(axis=1, keepdims=True)
        return G[self.ar, ref]

    def gradients(self, x, readouts, ckpt, after_forward, sink):
        """scalar_gradients with activation checkpoints `ckpt`; each readout's value and gradient (L, 4) float32 go to
        sink(j, u, G) on the host as soon as its backward pass ends. Returns (predictions, stats)."""
        torch = self.torch
        cuda = str(self.be.device).startswith("cuda")
        self.be.set_checkpointing(ckpt)
        self.ckpt_now = bool(ckpt)                                           # the test hook reads it
        if cuda:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.time()
        preds = self.be.scalar_gradients(x, readouts, lambda j, u, g: sink(j, u, g.cpu().numpy()), after_forward)
        if cuda:
            torch.cuda.synchronize()
        st = dict(gpu_s=time.time() - t0, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else 0.0,
                  ckpt=bool(ckpt),
                  crop_bp=int(self.be._last_crop[1] - self.be._last_crop[0]) if self.be._last_crop else self.L)
        preds = {h: (p, c, y.cpu().numpy()) for h, (p, c, y) in preds.items()}
        return preds, st

    def attempt(self, x, readouts, ckpts, after_forward, make_sink, label):
        """On out of memory with checkpoints off, release the memory and calculate the full gene again with
        checkpoints on, into a fresh sink. A second out-of-memory error raises (the caller records it).
        Returns (sink, predictions, stats, fell back to checkpoints)."""
        torch = self.torch
        for n, ckpt in enumerate(ckpts):
            sink = make_sink()
            try:
                return (sink,) + self.gradients(x, readouts, ckpt, after_forward, sink) + (n > 0,)
            except (torch.cuda.OutOfMemoryError, RuntimeError) as ex:
                if not is_oom(ex) or n == len(ckpts) - 1:
                    raise
            gc.collect()                                                     # the failed frame is gone by now
            torch.cuda.empty_cache()
            print(f"  {label}: out of memory with checkpoints off; again with checkpoints on", flush=True)


def test_hooks(cfg, plan):
    """Test hooks, to check the failure handling in a real run: {gene_id: kind} from
    MAP_MODE_TEST_FAIL="GENE:oom,GENE:error", or {} without it. oom: out of memory with checkpoints off only, so the
    checkpoint fallback runs and the gene completes with checkpoints on. error: out of memory with checkpoints off, then
    a RuntimeError (not a CUDA error) with checkpoints on, in every job: the gene fails with both paths, the ledger
    records it and the job goes on. Refused (the job does not start) in a campaign whose id does not start with
    TEST_CAMPAIGN, so a map's campaign (C1) can never carry one; also for a gene not in the campaign, an unknown kind,
    and an oom gene planned with checkpoints on (it has no checkpoints-off path)."""
    spec = os.environ.get(TEST_FAIL_ENV, "").strip()
    if not spec:
        return {}
    camp = str(cfg["map"]["campaign"])
    if not camp.startswith(TEST_CAMPAIGN):
        raise SystemExit(f"{TEST_FAIL_ENV} is set, but the campaign is {camp}: test hooks run only in a test campaign "
                         f"(an id starting with {TEST_CAMPAIGN}); unset it")
    gi_of, hooks = {g.gid: i for i, g in enumerate(plan.genes)}, {}
    for item in spec.split(","):
        gid, _, kind = item.strip().partition(":")
        if kind not in TEST_FAIL_KINDS or gid not in gi_of:
            raise SystemExit(f"{TEST_FAIL_ENV}: {item.strip()!r}: want GENE_ID:oom or GENE_ID:error, with a gene of "
                             f"campaign {camp}")
        if kind == "oom" and plan.ckpt[gi_of[gid]]:
            raise SystemExit(f"{TEST_FAIL_ENV}: {gid} is planned with checkpoints on: oom needs a checkpoints-off path")
        hooks[gid] = kind
    for gid, kind in hooks.items():
        print(f"[{now()}] !!! TEST HOOK ACTIVE ({TEST_FAIL_ENV}): {gid} fails with '{kind}' -- a test run "
              f"only, campaign {camp} !!!", flush=True)
    return hooks


def raise_test_failure(mc, kind, gid):
    """The test failure of gene gid, raised inside its computation right after a forward pass (memory allocated
    and released as in a real failure): out of memory with checkpoints off (both kinds), a RuntimeError with
    checkpoints on (error). The messages carry 'test_hook', so the ledger row records it."""
    ex = None
    if not mc.ckpt_now:
        ex = mc.torch.cuda.OutOfMemoryError(f"out of memory: test_hook {kind} on {gid}, checkpoints off ({TEST_FAIL_ENV})")
    elif kind == "error":
        ex = RuntimeError(f"test_hook error on {gid}: a failure with checkpoints on ({TEST_FAIL_ENV})")
    if ex is not None:
        print(f"[{now()}] !!! TEST HOOK: {gid} raises {ex!r} !!!", flush=True)
        raise ex


def file_md5(path):
    stamp = path + ".md5"
    if os.path.exists(stamp):
        return open(stamp).read().split()[0]
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def engine_commit():
    """The version of the code that ran: `git describe --always --dirty` of the repository, or 'unknown' outside a git
    checkout."""
    try:
        return subprocess.check_output(["git", "-C", ROOT, "describe", "--always", "--dirty"], text=True,
                                       stderr=subprocess.DEVNULL).strip() or "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def job_id():
    """An id for this process, unique among concurrent jobs on shared storage: host-pid."""
    return f"{socket.gethostname()}-{os.getpid()}"


# ---- the run: failure ledger, the plan and run commands, one gene ---------------------------------------------------
class Ledger:
    """One failure ledger per job; the attempts of a gene window count over all ledgers of the run."""

    def __init__(self, gene_dir, shard):
        self.dir = os.path.join(os.path.dirname(os.path.abspath(gene_dir)), "ledger")
        os.makedirs(self.dir, exist_ok=True)
        self.path = os.path.join(self.dir, f"shard{shard}.{job_id()}.tsv")

    def attempts(self):
        n = {}
        for f in os.listdir(self.dir):
            for ln in open(os.path.join(self.dir, f)):
                p = ln.rstrip("\n").split("\t")
                if len(p) > 3 and p[3] != "skipped":
                    n[p[1]] = n.get(p[1], 0) + 1
        return n

    def add(self, gid, wstart, kind, attempt, config, msg=""):
        with open(self.path, "a") as fh:
            fh.write("\t".join([now(), gid, str(wstart), kind, str(attempt), config, msg.replace("\t", " ")[:300]]) + "\n")


def cmd_plan(a):
    import map_derive as MD
    cfg = load_cfg(a.config, a.genes, a.campaign)
    catalog = readout_catalog(cfg, track_metadata())
    p = Plan(cfg, cfg["map"]["shard_walltime"], catalog)
    s = p.summary()
    trunc = 0
    for g, w in zip(p.genes, p.windows):
        lo, hi = w.start, w.start + p.L
        tss = T.tss_sets(p.th["cage"]).get(g.gid, {}).get("all", [])
        trunc += (min(b for b, _ in g.exons) < lo or max(e for _, e in g.exons) > hi
                  or any(not (lo <= t < hi) for t in tss))
    s["genes_readout_truncated"] = trunc
    s["cutoffs"] = MD.plan_cutoffs(p)                                        # can derive set them from these genes?
    print(json.dumps(s, indent=1))
    if a.write_catalog:
        json.dump(dict(readouts=catalog, shards=p.shards, est_s=[round(t, 1) for t in p.est],
                       genes=[g.gid for g in p.genes], cutoffs=s["cutoffs"]), open(a.write_catalog, "w"))
        print(f"wrote {a.write_catalog}")
    return 0


def is_cuda_error(ex):
    """A CUDA, cuDNN or cuBLAS error other than out of memory (it stops the job)."""
    msg = str(ex).lower()
    return isinstance(ex, RuntimeError) and not is_oom(ex) and any(k in msg for k in ("cuda", "cudnn", "cublas"))


def cmd_run(a):
    i_shard, n_shard = (int(v) for v in a.shard.split("/"))
    t_start = time.time()
    cfg = load_cfg(a.config, a.genes, a.campaign)
    mp = cfg["map"]
    catalog = readout_catalog(cfg, track_metadata())
    plan = Plan(cfg, mp["shard_walltime"], catalog)                         # the shard plan: the config's shard length
    if n_shard != len(plan.shards):
        raise SystemExit(f"--shard {a.shard}: the plan has {len(plan.shards)} shards")
    mine = plan.shards[i_shard]
    hooks = test_hooks(cfg, plan)                                            # refused outside a test campaign
    if mp["host_threads"] < 1:
        raise SystemExit("map.host_threads must be at least 1: the host threads turn each gradient into its scores")
    os.makedirs(a.gene_dir, exist_ok=True)
    truth_dir = os.path.join(os.path.dirname(os.path.abspath(a.gene_dir)), "screen_truth")
    signed_dir = os.path.join(os.path.dirname(os.path.abspath(a.gene_dir)), "signed_maps")
    signed = set(mine[:a.signed_map_genes if a.signed_map_genes is not None else mp["signed_map_genes"]])
    ledger = Ledger(a.gene_dir, i_shard)
    gene_ids = {plan.genes[i].gid for i in mine}
    truth = screen_truth(cfg, catalog, gene_ids)
    th = plan.th
    fg = {k: S.frame_selftest(plan.meta, t) for k, t in th.items()}        # the frame guard, before the model
    gpu = a.device != "cpu"                                                  # the time model is the GPU's
    est = f"est {sum(plan.est[i] for i in mine) / 3600:.2f} h" if gpu else "no time estimate on a CPU"
    print(f"[{now()}] shard {i_shard}/{n_shard}: {len(mine)} genes, {est}; plan {round(time.time() - t_start)} s; "
          f"{len(truth)} screen-truth genes; frame guard {({k: v.get('status') for k, v in fg.items()})}", flush=True)
    if a.threads:
        import torch
        torch.set_num_threads(a.threads)
    mc = Machine(a, th["rnaseq"], min(mp["host_threads"], a.threads or mp["host_threads"]))
    if mc.be.crop_halo_bp != CROP_HALO_BP or not mc.be.decoder_crop:
        raise SystemExit(f"the plan assumes the decoder crop with a {CROP_HALO_BP:,} bp halo")
    if S.ENH_WIDTH != 3 * GRID or S.ENH_AGG != "mean":
        raise SystemExit("the element activity assumes the engine's 3-bin mean element rule")
    rho = {k: S.resolve(t, plan.meta) for k, t in th.items()}
    df = track_metadata()
    t2 = {h: sorted(int(t) for t in df[(df.output_type == h) & df.ontology_curie.notna()].track_index)
          for h in mp["tier2_heads"]}
    if sum(len(v) for v in t2.values()) != mp["tier2_tracks"]:
        raise SystemExit("the activity (DNase and ATAC) track count differs from the config's tier2_tracks")
    t2cols = {h: mc.torch.as_tensor(v, dtype=mc.torch.long, device=mc.be.device) for h, v in t2.items()}
    thk = (dict(th["rnaseq"], abs_map=True, normalise="none"), dict(th["rnaseq"], abs_map=False, normalise="none"))
    # what made each gene file; no host, job or local path (public_config), since gene files are copied into releases
    attrs0 = dict(schema=SCHEMA, campaign=mp["campaign"], window_label="centred", engine_commit=engine_commit(),
                  model=MAP_FIXED["model"], model_port_commit=_port_commit(), weights_md5=file_md5(mc.be.weights),
                  genome_md5=file_md5(a.fasta), precision="fp32", speed_configuration=mp["speed_configuration"],
                  bin_size=GRID, kernel_names=json.dumps(["w0_abs_map", "w0_signed_map"]),
                  divisor_names=json.dumps(list(S.DIVISOR_KINDS)), pseudocount=float(S.FROZEN_PSEUDOCOUNT),
                  clipped_bins=mc.field.clipped, readout_ids=json.dumps([r["id"] for r in catalog]),
                  tier2_tracks=json.dumps({h: v for h, v in t2.items()}), frame_guard=json.dumps(fg, default=str),
                  torch=mc.torch.__version__, cuda=str(mc.torch.version.cuda),
                  cudnn=str(mc.torch.backends.cudnn.version()),
                  gpu=mc.torch.cuda.get_device_name(0) if str(mc.be.device).startswith("cuda") else "cpu",
                  config=json.dumps(public_config(cfg)))
    settings = score_settings(cfg)
    if a.canary_ref and not run_canary(a, mc, plan, rho, t2cols, thk, catalog, attrs0):
        return 1                                                             # before any gene
    deadline = (t_start + seconds(a.time_limit) - a.reserve_s) if a.time_limit else float("inf")
    writer = ThreadPoolExecutor(max_workers=1)
    pending = {}
    tried = ledger.attempts()
    status = dict(complete=0, skipped=0, failed=0, done_before=0)
    seq = []                                            # this job's gene outcomes in gene order (systematic())

    def failed(gid, wstart, attempt, kind, config, ex, at=None):
        """Record the failure in the ledger; the third one marks the gene window skipped at once. Only a gene's first
        attempt counts toward the stop: a retry runs the genes that failed before, so its failures say nothing about
        this job, and a skipped gene lets the job continue. `at`: the gene's place in seq, for a
        write that failed after the gene computed."""
        print(f"[{now()}] {gid} FAILED ({kind}, attempt {attempt}): {ex!r}", flush=True)
        outcome = kind if attempt == 1 and attempt < mp["max_attempts"] else "neutral"
        if at is None:
            seq.append(outcome)
        else:
            seq[at] = outcome
        ledger.add(gid, wstart, kind, attempt, config, repr(ex))
        if attempt >= mp["max_attempts"]:
            ledger.add(gid, wstart, "skipped", attempt, "-", f"{attempt} failed attempts")
            with open(os.path.join(a.gene_dir, f"{gid}.h5.skipped"), "w") as fh:
                fh.write(f"{now()} skipped after {attempt} failed attempts\n")
            status["skipped"] += 1
        else:
            status["failed"] += 1

    def collect(wait):
        """Check finished writes: a write error is a failed attempt, never a silent success."""
        for f in [f for f in pending if wait or f.done()]:
            gid, wstart, attempt, msg, at = pending.pop(f)
            try:
                f.result()
                seq[at] = "ok"
                status["complete"] += 1
                print(msg, flush=True)
            except Exception as ex:
                failed(gid, wstart, attempt, "write-error", "-", ex, at)

    def systematic():
        """The kind of three first-attempt failures in a row in gene order (a systematic error, not bad genes), else
        None. A computed gene breaks a run whether its write is collected or pending: a pending write ends ok or as a
        write error, never as a compute failure, and three write errors in a row count once they are collected. Retries
        and skips neither count nor break."""
        kind, n = None, 0
        for st in seq:
            if st == "neutral":
                continue
            if st in ("ok", "pending"):
                kind, n = None, 0
                continue
            n, kind = (n + 1 if st == kind else 1), st
            if n >= 3:
                return kind
        return None

    def stop():
        print(f"[{now()}] 3 failures of kind {systematic()} in a row: stopping the job", flush=True)
        return 1

    for gi in mine:
        g, w = plan.genes[gi], plan.windows[gi]
        path = os.path.join(a.gene_dir, f"{g.gid}.h5")
        collect(False)
        if systematic():
            collect(True)
            return stop()
        if os.path.exists(path):                                             # complete in an earlier job
            same_run(path, attrs0["readout_ids"], settings, plan, gi)        # else the job stops, file untouched
            status["done_before"] += 1
            continue
        if os.path.exists(path + ".skipped"):
            status["skipped"] += 1
            continue
        if tried.get(g.gid, 0) >= mp["max_attempts"]:                        # failed in three earlier jobs
            failed(g.gid, w.start, tried[g.gid], "attempts", "-", "three failed attempts before this job")
            continue
        for stale in glob.glob(path + ".*part"):                             # a .part of an earlier job
            os.remove(stale)
        if time.time() + 1.25 * plan.est[gi] > deadline:                     # the time guard (--time-limit)
            print(f"[{now()}] time guard: {g.gid} needs ~{plan.est[gi]:.0f} s; stopping (exit {EXIT_INCOMPLETE})", flush=True)
            collect(True)
            return stop() if systematic() else EXIT_INCOMPLETE
        attempt = tried.get(g.gid, 0) + 1
        try:
            out, attrs, kept, maps = gene_registry(mc, plan, gi, rho, t2cols, thk, catalog, truth.get(g.gid, set()),
                                                   gi in signed, **({"hook": hooks[g.gid]} if g.gid in hooks else {}))
        except Exception as ex:
            if isinstance(ex, (mc.torch.cuda.OutOfMemoryError, RuntimeError)) and is_oom(ex):
                failed(g.gid, w.start, attempt, "out-of-memory", "ckpt-on", ex)
                gc.collect()
                mc.torch.cuda.empty_cache()
                continue
            if is_cuda_error(ex):                                            # stop; complete files stay valid
                failed(g.gid, w.start, attempt, "cuda-error", "-", ex)
                collect(True)
                raise
            failed(g.gid, w.start, attempt, "non-finite" if isinstance(ex, FloatingPointError) else type(ex).__name__,
                   "-", ex)                                                  # record, continue
            import traceback
            traceback.print_exc()
            continue
        attrs = dict(attrs0, **attrs, gene_id=g.gid, symbol=plan.symbol[g.gid], chrom=g.chrom, strand=g.strand,
                     window_start=int(w.start), attempt=attempt)
        msg = (f"[{now()}] {g.gid} ok: {attrs['gpu_s']:.0f} s on the {'GPU' if gpu else 'CPU'}, peak "
               f"{attrs['peak_gib']:.1f} GiB, crop {attrs['crop_bp']:,}{' ckpt' if attrs['ckpt'] else ''}"
               + (f"; est {plan.est[gi]:.0f} s" if gpu else ""))
        extra = []
        if kept:
            extra.append((os.path.join(truth_dir, f"{g.gid}.h5"), kept))
        if maps:
            extra.append((os.path.join(signed_dir, f"{g.gid}.h5"), maps))
        seq.append("pending")                                                # final when its write is collected
        pending[writer.submit(save_gene, path, out, attrs, extra)] = (g.gid, w.start, attempt, msg, len(seq) - 1)
    collect(True)
    open_genes = [plan.genes[i].gid for i in mine
                  if not (os.path.exists(os.path.join(a.gene_dir, f"{plan.genes[i].gid}.h5"))
                          or os.path.exists(os.path.join(a.gene_dir, f"{plan.genes[i].gid}.h5.skipped")))]
    if open_genes and systematic():                                          # the last genes: systematic too
        return stop()
    if open_genes:                                           # each failed in this job; the next one retries them
        print(f"[{now()}] shard {i_shard}: {len(open_genes)} genes not complete (failed: {status['failed']}); "
              f"exit {EXIT_RETRY}", flush=True)
        return EXIT_RETRY
    with open(a.out + ".part", "w") as fh:
        json.dump(dict(shard=i_shard, nshard=n_shard, genes=[plan.genes[i].gid for i in mine], status=status,
                       wall_s=round(time.time() - t_start), finished=now(), engine_commit=attrs0["engine_commit"]), fh)
    os.replace(a.out + ".part", a.out)
    return 0


def run_mismatch(attrs, elements, readout_ids, settings, want_elements):
    """Why a gene file (its attributes and pairs/element) was not made by this run, or None: another readout catalog,
    other score settings (score_settings of the config it records; a file that records no config is not checked for
    them) or other elements in its window."""
    got = attrs.get("readout_ids")
    got = json.loads(got.decode() if isinstance(got, bytes) else got) if got is not None else []
    want = json.loads(readout_ids)
    if got != want:
        return f"another readout catalog ({len(got)} readouts; this run has {len(want)})"
    rec = recorded_settings(attrs["config"]) if "config" in attrs else settings
    if rec != settings:
        return "other score settings (" + (", ".join(diff_keys(rec, settings)[:6]) if rec else "unreadable") + ")"
    if not np.array_equal(elements, want_elements):
        return "other elements in its window"
    return None


def same_run(path, readout_ids, settings, plan, gi):
    """A complete gene file counts as done only when this run would write the same one (run_mismatch). Any other
    stops the job with an error: it is neither overwritten nor skipped, so it cannot enter the release as a gene of
    this campaign."""
    import h5py
    g, w = plan.genes[gi], plan.windows[gi]
    with h5py.File(path, "r") as f:
        why = run_mismatch(dict(f.attrs), f["pairs/element"][()], readout_ids, settings,
                           plan.E.in_window(g.chrom, w.start, w.start + plan.L))
    if why:
        raise SystemExit(f"{path}: made with {why}, so it cannot count as done. Move it away or run into a new gene "
                         "directory; nothing was overwritten or skipped.")


def _port_commit():
    import alphagenome_pytorch
    return getattr(alphagenome_pytorch, "__version__", "?")


def screen_truth(cfg, catalog, gene_ids):
    """{gene_id: readout indices} for the screen genes of this shard -- each screen's genes in every readout of
    its biosample terms' units (the screen readouts; with one readout per track, every track of those biosamples)."""
    out = {}
    for rel, terms in cfg["map"]["screen_truth"].items():
        idx = {j for j, r in enumerate(catalog) if r["ontology"] in terms}
        with gzip.open(os.path.join(ROOT, rel), "rt") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                gid = S.GENE_ID_ALIASES.get(r["gene_id"].split(".")[0], r["gene_id"].split(".")[0])
                if gid in gene_ids:
                    out.setdefault(gid, set()).update(idx)
    return out


def readout_positions(plan, g, w, rho):
    """The positions of each assay's readout in window w (gene_scalar_fn, frame guarded), None where none lies in the
    window, and the coverage for readout_truncated (part of the gene's exons or TSSs outside the window). TSSs are
    GENCODE's 1-based 5' ends, compared with the 0-based window as the engine compares them."""
    L, th = plan.L, plan.th
    lo, hi = w.start, w.start + L
    ex_in = sum(min(e, hi) - max(b, lo) for b, e in g.exons if e > lo and b < hi)
    ex_all = sum(e - b for b, e in g.exons)
    tss = T.tss_sets(th["cage"]).get(g.gid, {}).get("all", [])
    tss_in = [t for t in tss if lo <= t < hi]
    pos = {}
    n0 = len(T.FALLBACKS)
    for assay, ok in (("rnaseq", ex_in > 0), ("cage", bool(tss_in))):
        pos[assay] = np.asarray(sorted(S.gene_scalar_fn(g, w, th[assay], rho[assay]).bins), np.int64) if ok else None
    if len(T.FALLBACKS) != n0:
        raise ValueError(f"{g.gid}: the TSS-set readout fell back: {sorted(T.FALLBACKS)[-1]}")
    if pos["rnaseq"] is not None and len(pos["rnaseq"]) != ex_in:
        raise ValueError(f"{g.gid}: {len(pos['rnaseq'])} RNA-seq positions for {ex_in} exon bases in the window")
    return pos, dict(exon_bp_in=ex_in, exon_bp=ex_all, tss_in=len(tss_in), tss=len(tss),
                     readout_truncated=bool(ex_in < ex_all or len(tss_in) < len(tss)),
                     tss_rel=np.asarray([t - lo for t in tss_in], np.int32))


def gene_registry(mc, plan, gi, rho, t2cols, thk, catalog, truth_idx, want_maps=False, hook=None):
    """One gene window, all readouts: the arrays of the gene file, their attributes, the screen-truth gradients
    and, with want_maps, the signed per-base map of each readout in the window (--signed-map-genes). hook: the test
    failure of this gene (test_hooks), raised after each forward pass like a real failure.

    The gene file (R readouts, P elements in the window, E of them owned by this gene's window):
      readout/u [R]                 log2 of the predicted readout (NaN: the readout is outside the window)
      grad/divisors [R, 10]         the map's divisors (DIVISOR_KINDS); column 0 is the window mean of |map|
      grad/field [R, 2, 8192]       the w0 kernel on |map| and on the signed map at the 128 bp grid centres
      pairs/score [P, R, 2]         element scores, unsigned and signed, undivided
      pairs/element, pairs/mid      element ids and midpoints relative to the window start
      activity/element, activity/mean [E, T]    owned elements and their activity in the T tracks of map.tier2_heads
      readout/exons, readout/tss_pieces, readout/exon_track_signal, readout/tss_track_signal
                                    the readout pieces and the predicted signal of each piece in each track
      readout/tss                   the TSSs in the window: GENCODE's 1-based 5' ends minus the 0-based window start"""
    g, w = plan.genes[gi], plan.windows[gi]
    L = plan.L
    t0 = time.time()
    pos, cov = readout_positions(plan, g, w, rho)
    readouts, ridx = [], []
    for j, r in enumerate(catalog):
        b = pos[r["assay"]]
        if b is not None:
            readouts.append((b, r["head"], r["tracks"][g.strand]))
            ridx.append(j)
    rows = plan.E.in_window(g.chrom, w.start, w.start + L)
    enhs = [plan.E.enhancer(i) for i in rows]
    owned = rows[plan.owner[rows] == gi]
    x = S.one_hot(w, g, mc.be)
    ref = np.argmax(x, axis=1)                                               # N (all-zero) -> A, as GRADIENT-MAP
    act = {}

    def after_forward(emb128):                                               # the activity, from the same forward
        if hook:
            raise_test_failure(mc, hook, g.gid)
        y = mc.torch.cat([mc.be.head_at(emb128, h, c, 128) for h, c in t2cols.items()], dim=1).cpu().numpy()
        spans = [(0, 0, int(plan.E.mid[i] - w.start)) for i in owned]       # the engine's element rule (enh_span_bins)
        act["mean"] = S.enh_aggregate(y, spans, L, GRID, 0, L // GRID, S.ENH_WIDTH, S.ENH_AGG).astype(np.float32)

    def post(G):
        C = mc.signed_map(G, ref, thk[0])
        pm = S.PostMapCache()
        nu = S.map_divisors(C)
        sc = np.array([[S.reduce_pair(C, e, w, thk[0], 1, cache=pm), S.reduce_pair(C, e, w, thk[1], 1, cache=pm)]
                       for e in enhs], np.float64).reshape(len(enhs), 2)
        return [nu[k] for k in S.DIVISOR_KINDS], mc.field(np.abs(C)), mc.field(C), sc, (C if want_maps else None)

    def make_sink():
        res = dict(u={}, fut={}, kept={})

        def sink(j, u, G):
            res["u"][j] = u
            res["fut"][j] = mc.pool.submit(post, G)
            if ridx[j] in truth_idx:
                res["kept"][j] = G
        sink.res = res
        return sink

    ckpts = (True,) if plan.ckpt[gi] else (False, True)
    sink, preds, st, fell_back = mc.attempt(x, readouts, ckpts, after_forward, make_sink, g.gid)
    us, futs, kept = sink.res["u"], sink.res["fut"], sink.res["kept"]
    R = len(catalog)
    u = np.full(R, np.nan, np.float32)
    div = np.full((R, len(S.DIVISOR_KINDS)), np.nan, np.float32)
    field = np.full((R, 2, L // GRID), np.nan, np.float32)
    score = np.full((len(enhs), R, 2), np.nan, np.float32)
    maps = {}
    for j, f in futs.items():
        r = ridx[j]
        nu, fa, fm, sc, C = f.result()
        u[r] = us[j]
        div[r] = nu
        field[r, 0], field[r, 1] = fa, fm
        score[:, r, :] = sc
        if C is not None:
            maps[catalog[r]["id"]] = C
    ok = np.zeros(R, bool)
    ok[ridx] = True
    if not (np.isfinite(u[ok]).all() and np.isfinite(div[ok]).all() and np.isfinite(field[ok]).all()
            and np.isfinite(score[:, ok, :]).all()):
        raise FloatingPointError(f"{g.gid}: a non-finite value where the readout is in the window")
    out = {"readout/u": u, "grad/divisors": div, "grad/field": field, "pairs/score": score,
           "pairs/element": rows.astype(np.int32), "pairs/mid": (plan.E.mid[rows] - w.start).astype(np.int32),
           "activity/element": owned.astype(np.int32), "activity/mean": act["mean"],
           "readout/tss": cov["tss_rel"]}
    for assay, key, ds in (("rnaseq", "exons", "readout/exon_track_signal"), ("cage", "tss_pieces", "readout/tss_track_signal")):
        b = pos[assay]
        head = plan.cfg["readouts"][assay]["head"]
        want = sorted({t for r in catalog if r["assay"] == assay for t in r["tracks"][g.strand]})
        out["readout/" + key] = (runs(b) if b is not None else np.zeros((0, 2), np.int64)).astype(np.int32)
        if b is None:
            out[ds] = np.zeros((0, len(want)), np.float32)
            continue
        p, c, y = preds[head]
        if list(c) != want:
            raise ValueError(f"{g.gid}: {head} columns differ from the strand's tracks")
        out[ds] = piece_sums(b, y[np.searchsorted(p, b)])
    attrs = dict(st, fell_back_to_checkpoints=bool(fell_back), planned_checkpoints=bool(plan.ckpt[gi]),
                 planned_crop_bp=plan.crop[gi], est_s=round(plan.est[gi], 1), wall_s=round(time.time() - t0, 1),
                 readout_truncated=cov["readout_truncated"], exon_bp_in=cov["exon_bp_in"], exon_bp=cov["exon_bp"],
                 tss_in=cov["tss_in"], tss=cov["tss"], n_readouts_in_window=len(ridx))
    if hook:
        attrs["test_hook"] = hook                                            # this gene file had a test hook
    truth = {catalog[ridx[j]]["id"]: G for j, G in kept.items()}
    return out, attrs, truth, maps


# ---- the canary ----------------------------------------------------------------------------------------------------
def canary_readouts(catalog, n=None):
    """A readout subset that is the same every time: for each assay the K562 default readout and readouts evenly
    spaced over the catalog's others of that assay, n in all (every one when there are fewer). The canary's readouts
    (n = CANARY_PER_ASSAY) and those of run_map.py --readouts N."""
    n = CANARY_PER_ASSAY if n is None else n
    pick = []
    for assay in dict.fromkeys(r["assay"] for r in catalog):
        idx = [j for j, r in enumerate(catalog) if r["assay"] == assay]
        k562 = [j for j in idx if catalog[j]["ontology"] == K562 and catalog[j].get("default", True)][:1]
        rest = [j for j in idx if j not in k562]
        m = n - len(k562)
        pick += k562 + (rest if len(rest) <= m else
                        [rest[round(i * (len(rest) - 1) / max(m - 1, 1))] for i in range(m)])
    return [catalog[j] for j in sorted(pick)]


def canary_compare(out, ref, cols, tcols):
    """({value type: max |a - b| / max |b|}, value problems, reference problems) over the canary's readouts (`cols`:
    their columns in the reference; `tcols`: each assay's track columns in the reference's piece signals) and the
    element activity. A value problem is NaN not exactly where the reference has it (a value mismatch, like a
    difference above the limit); a reference problem is a canary readout without a finite reference value, or a value
    type whose reference is all zero or NaN (a degenerate reference never passes). A shape mismatch raises."""
    view = {"readout/u": lambda b: b[cols], "grad/divisors": lambda b: b[cols], "grad/field": lambda b: b[cols],
            "pairs/score": lambda b: b[:, cols, :], "activity/mean": lambda b: b,
            "readout/exon_track_signal": lambda b: b[:, tcols["rnaseq"]],
            "readout/tss_track_signal": lambda b: b[:, tcols["cage"]]}
    rel, problems, bad_ref = {}, [], []
    if not np.isfinite(ref["readout/u"][cols]).all():
        bad_ref.append("a canary readout has no finite value in the reference")
    for k in CANARY_VALUES:
        a, b = out[k].astype(np.float64), view[k](ref[k].astype(np.float64))
        if a.shape != b.shape:
            raise ValueError(f"{k}: shape {a.shape}, the reference's {b.shape}")
        if not (np.isnan(a) == np.isnan(b)).all():
            problems.append(f"{k}: NaN differs from the reference")
        fin = np.isfinite(a) & np.isfinite(b)
        scale = float(np.abs(b[fin]).max()) if fin.any() else 0.0
        if scale == 0:
            bad_ref.append(f"{k}: the reference is all zero or NaN")
        rel[k] = float(np.abs(a[fin] - b[fin]).max()) / scale if scale > 0 else float("inf")
    return rel, problems, bad_ref


def gpu_identity(mc):
    """The job and the GPU the canary ran on (for the FAILED line and the canary file)."""
    t = mc.torch
    gpu = dict(job=job_id(), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), gpu="cpu")
    if str(mc.be.device).startswith("cuda"):
        i = t.cuda.current_device()
        p = t.cuda.get_device_properties(i)
        gpu.update(gpu=p.name, gpu_index=i, gpu_uuid=str(getattr(p, "uuid", "")))
    return gpu


def canary_plan(plan, gid):
    """The canary gene in a plan of its own, as in the one-gene run that made the reference: the same window, elements
    and element owners as the reference in every campaign. The job's plan would not do: the gene can be absent from
    the campaign, and in a campaign its window shares elements with other genes' windows, whose owners (owners()) give
    the activity rows of another element set. A gene that cannot be planned raises
    ValueError (a canary failure), not SystemExit."""
    import shutil
    import tempfile
    d = tempfile.mkdtemp(prefix="canary_plan_")
    try:
        path = os.path.join(d, "genes.txt")
        with open(path, "w") as fh:
            fh.write(f"{gid}\n")
        return Plan(dict(plan.cfg, map=dict(plan.cfg["map"], genes=path)), "12:00:00", plan.catalog)  # budget unused
    except SystemExit as ex:
        raise ValueError(f"the canary gene {gid} cannot be planned: {ex}")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def run_canary(a, mc, plan, rho, t2cols, thk, catalog, attrs0):
    """Before the first gene, the canary gene on canary_readouts(), computed as a normal gene (gene_registry: same
    window, same Machine, the gene's planned checkpoints) in a plan of its own (canary_plan, as the one-gene run that
    made the reference), compared with the reference gene file of that run (same weights, genome, precision, readout
    catalog, window, elements and element owners); no gene file and no ledger row. True when every value type agrees
    within --canary-limit. Any failure, of the reference or of the computation, prints 'canary <gene> FAILED: <reason>'
    with the job and the GPU, and the job exits 1. The result goes to <gene dir>/../canary/<job>.json when it can be
    written (a pass goes on without it).

    A subset of readouts leaves each readout's value unchanged: the forward pass is shared and runs to the union of the
    readout positions, which is the same with both assays present (every RNA-seq readout of a gene reads the same exon
    positions, every CAGE readout the same TSS positions), so the decoder crop and the embeddings are the same; each
    readout's scalar reads only its own tracks and has its own backward pass; and the head is per position and per
    output channel (backend `_sliced_head`), with no batch-like coupling between readouts. A subset only makes the head's
    matrix product compute fewer channels, which can change the rounding order of a sum, at the replay floor's level
    (about 1e-7; the toy backend shows 6e-8): the default limit is 10 x that floor."""
    import h5py
    res = dict(gene_id="?", reference=os.path.abspath(a.canary_ref), limit=a.canary_limit, passed=False,
               time=now(), **gpu_identity(mc))
    try:
        with h5py.File(a.canary_ref, "r") as f:
            ref = {k: f[k][()] for k in CANARY_VALUES + ("pairs/element", "activity/element")}
            at = {k: f.attrs[k] for k in ("gene_id", "window_start", "readout_ids", "weights_md5", "genome_md5",
                                          "precision")}
        at = {k: v.decode() if isinstance(v, bytes) else v for k, v in at.items()}
        res["gene_id"], ids, sub = str(at["gene_id"]), json.loads(at["readout_ids"]), canary_readouts(catalog)
        res["readouts"] = [r["id"] for r in sub]
        problems = [k for k in ("weights_md5", "genome_md5", "precision") if str(at[k]) != str(attrs0[k])]
        cplan = canary_plan(plan, res["gene_id"])                            # the reference's plan, not the job's
        if int(at["window_start"]) != cplan.windows[0].start:
            problems.append("the reference's window is not the gene's centred window")
        if ids != [r["id"] for r in catalog]:
            problems.append("another readout catalog")
        if problems:
            raise ValueError("the reference differs: " + ", ".join(problems))
        out, attrs, _, _ = gene_registry(mc, cplan, 0, rho, t2cols, thk, sub, set())
        res.update(gpu_s=round(attrs["gpu_s"], 1), peak_gib=round(attrs["peak_gib"], 1), ckpt=attrs["ckpt"],
                   crop_bp=attrs["crop_bp"])
        if not np.array_equal(out["pairs/element"], ref["pairs/element"]):
            raise ValueError("the reference has other elements in the window")
        if not np.array_equal(out["activity/element"], ref["activity/element"]):
            raise ValueError("the reference's gene owns other elements: the reference must come from a one-gene run")
        strand, tcols = cplan.genes[0].strand, {}
        for assay in ("rnaseq", "cage"):
            full = sorted({t for r in catalog if r["assay"] == assay for t in r["tracks"][strand]})
            tcols[assay] = [full.index(t) for t in sorted({t for r in sub if r["assay"] == assay
                                                           for t in r["tracks"][strand]})]
        rel, problems, bad_ref = canary_compare(out, ref, [ids.index(r["id"]) for r in sub], tcols)
        worst = max(rel, key=rel.get)
        mismatch = bool(problems) or rel[worst] > a.canary_limit
        res.update(rel=rel, worst=worst, problems=problems + bad_ref, passed=not (mismatch or bad_ref),
                   value_mismatch=mismatch and not bad_ref)
        res["reason"] = "; ".join(problems + bad_ref) or "worst %s %.2e (limit %.1e)" % (worst, rel[worst], a.canary_limit)
    except Exception as ex:                                                  # the reference, the gene, the comparison
        res["reason"] = repr(ex)
    cdir = os.path.join(os.path.dirname(os.path.abspath(a.gene_dir)), "canary")
    path = os.path.join(cdir, job_id() + ".json")
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".part", "w") as fh:
            json.dump(res, fh, indent=1)
        os.replace(path + ".part", path)
    except OSError as ex:
        print(f"[{now()}] canary: warning: the result file was not written ({ex!r})", flush=True)
    where = "job %s, GPU %s %s, CUDA_VISIBLE_DEVICES=%s" % (res["job"], res["gpu"], res.get("gpu_uuid", ""),
                                                            res["cuda_visible_devices"])
    if res["passed"]:
        print(f"[{now()}] canary {res['gene_id']} passed: {res['reason']}; {where}", flush=True)
        return True
    print(f"[{now()}] canary {res['gene_id']} FAILED: {res['reason']}; {where}; exit 1", flush=True)
    return False


def _tmp(path):
    return f"{path}.{job_id()}.part"


def write_gene(path, out, attrs):
    """One HDF5 file per gene window, chunked and compressed; a temp name unique to the job until the file is
    complete, then an atomic rename."""
    tmp = _tmp(path)
    try:
        _write_gene_file(tmp, out, attrs)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    os.replace(tmp, path)


def _write_gene_file(tmp, out, attrs):
    import h5py
    with h5py.File(tmp, "w") as f:
        for k, v in out.items():
            if v.size:
                f.create_dataset(k, data=v, compression="gzip", compression_opts=1, shuffle=True, chunks=True)
            else:
                f.create_dataset(k, data=v)
        for k, v in attrs.items():
            f.attrs[k] = f"{v}" if isinstance(v, str) else (v.item() if isinstance(v, np.generic) else v)


def write_arrays(path, arrays, attrs):
    """The screen-truth gradients or the signed maps (--signed-map-genes) of one gene: one dataset per readout."""
    import h5py
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = _tmp(path)
    try:
        with h5py.File(tmp, "w") as f:
            for rid, arr in arrays.items():
                name = rid.replace("|", "__").replace(":", "_")
                f.create_dataset(name, data=arr, compression="gzip", compression_opts=1, shuffle=True, chunks=True)
                f[name].attrs["readout_id"] = rid
            for k in ("gene_id", "window_start", "engine_commit", "weights_md5", "genome_md5", "precision", "campaign"):
                f.attrs[k] = f"{attrs[k]}" if isinstance(attrs[k], str) else attrs[k]
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    os.replace(tmp, path)


def save_gene(path, out, attrs, extra):
    """The extra files first, the gene file last: the gene file is the lock, so a complete gene always has its
    screen-truth and signed-map files."""
    for p, arrays in extra:
        write_arrays(p, arrays, attrs)
    write_gene(path, out, attrs)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--write-catalog", help="also write the readout catalog and the shard plan as JSON")
    r = sub.add_parser("run")
    r.add_argument("--shard", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--gene-dir", required=True)
    r.add_argument("--fasta", required=True)
    r.add_argument("--device", default="cuda")
    r.add_argument("--threads", type=int, help="CPU threads of the model and the host work (default: torch's)")
    r.add_argument("--time-limit", help="HH:MM:SS: stop (exit 75) before a gene that would not finish in this time, "
                                        "from the plan's time estimates; default: no limit")
    r.add_argument("--reserve-s", type=int, default=600, help="with --time-limit: time kept free at the end")
    r.add_argument("--signed-map-genes", type=int,
                   help="also write the signed per-base maps of the shard's first N genes into signed_maps/ beside "
                        "the gene dir (default: the config's count)")
    r.add_argument("--canary-ref", help="a gene file of an earlier one-gene run: before the first gene, the job computes "
                                        "that gene on 24 readouts and compares (off without this option)")
    r.add_argument("--canary-limit", type=float, default=10 * REPLAY_FLOOR,
                   help="largest max|a-b|/max|b| of each value type (default 10 x the replay floor)")
    for sp in (p, r):
        sp.add_argument("--config", default=DEFAULT_CONFIG)
        sp.add_argument("--genes", help="gene-id file instead of map.genes")
        sp.add_argument("--campaign", help="campaign id instead of map.campaign")
    a = ap.parse_args(argv)
    return cmd_plan(a) if a.mode == "plan" else cmd_run(a)


if __name__ == "__main__":
    raise SystemExit(main())
