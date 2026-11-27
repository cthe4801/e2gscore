#!/usr/bin/env python3
"""
map_derive.py -- the derived products of the map, CPU only. `map_build.py derive` calls it when the parts of every
campaign are in the catalog. It reads the parts (through the catalog's part paths) and fixed inputs only, so each
release builds the products again from all campaigns. The link cutoffs are set once, at 70% recall of the K562 CRISPRi
screen's positives among the release's genes, and kept by later builds; --recompute-cutoffs sets them again, and
--cutoffs-from CATALOG takes those of another release scored with the same settings (for a map whose genes hold too
few of that screen's positives).

Products, relative to the release:
  tier1/element_index.parquet   the pair rows of each element: element_id, campaign, row
  summary/pairs.parquet         for each pair and assay: max and mean of the undivided score, the readout with the max,
                                the number of readouts at or above the cutoff; the CRISPRi code of each screen
  summary/quantiles.parquet     quantile knots of the undivided and the normalised score, one row for each gene and
                                each readout (G + R rows)
  summary/calibration.parquet   precision and recall at each cutoff, each screen readout, both scores
  links/<readout>.tsv.gz        links at or above the cutoff (70% recall on the K562 screen), ENCODE-rE2G columns first
  links/<readout>.bedpe.gz      the same links as BEDPE ('#' header)
  links/<readout>.interact.gz   the same links in the UCSC interact format, the input of bigInteract (links/interact.as)
  schema/<product>.json, DATA_DICTIONARY.md   schema and data dictionary of each product
  NOTICE.txt                    the AlphaGenome notice, a copy of e2gmap/configs/NOTICE.txt
  LEGALLY_BINDING_TERMS_OF_USE.txt, AlphaGenome-Output-Terms-of-Use.pdf
                                the terms' legend (line 1 of the repository's file) and a copy of the terms
  CHANGES.json                  the change list of the release
catalog.json gains "cutoffs" (when set) and "derived" (checksums of this build, the comparator tables read, commit).

Comparators: --comparators DIR reads DIR/<method>/<ontology>.tsv.gz for method encode_re2g and abc: one gzipped,
tab-separated table per biosample ontology term (':' written '_'), header chrom, start, end, gene_id, score, with
0-based half-open GRCh38 coordinates and GENCODE gene ids (a version suffix is ignored). A pair takes the largest score
of the predictions for its gene that overlap its element in the biosample of the readout; else "no call".
--comparators none writes "no call" everywhere (tests only; the catalog records it).
"""
from __future__ import annotations

import csv
import gzip
import json
import math
import os
import shutil
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))       # e2gmap/
ROOT = os.path.dirname(HERE)                            # the repository
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import map_build as MB                                  # noqa: E402
import map_mode as MM                                   # noqa: E402

ASSAYS = ("rnaseq", "cage")
RECALL = 0.70                                           # the link cutoff: 70% recall ...
CUTOFF_SCREEN = "k562-crispri-screen"                   # ... on the K562 CRISPRi screen
PROMOTER_BP = 500                                       # ENCODE-rE2G / ABC promoter class and isSelfPromoter
CANONICAL_TSS_FILE = os.path.join(ROOT, "data", "gencode_v50_canonical_tss.json")  # scripts/build_v50_canonical_tss.py
LEGEND_FILE = os.path.join(ROOT, "LEGALLY_BINDING_TERMS_OF_USE.txt")    # line 1: the AlphaGenome Output Terms legend
TERMS_FILE = os.path.join(ROOT, "licenses", "AlphaGenome-Output-Terms-of-Use.pdf")
CANONICAL_TIERS = ("MANE_Select", "Ensembl_canonical")  # the transcript that gives TargetGeneTSS
CLASS_GENE_TYPES = ("protein_coding", "lncRNA")         # the genes that define promoter / genic / intergenic
OVERLAP_FRACTION = 0.5                                  # a registry element inside a tested element by this much
PROBS = np.unique(np.r_[np.linspace(0, 1, 101), np.arange(991, 1000) / 1000].round(6))    # 110 knots
BLOCK = 1 << 18                                         # pair rows per read
LINK_BYTES = 150                                        # gzip bytes per link over the three link files (measured: ~76-81)
WINDOW = "centred"                                      # the window label of every pair
E2G_CLASS = ["intergenic", "genic", "promoter"]
CRISPRI = ["not tested", "negative", "positive", "negative (overlapping tested element)",
           "positive (overlapping tested element)"]     # codes 0..4
COMPARATORS = ("encode_re2g", "abc")
LINK_COLS = ("chr", "start", "end", "name", "class", "TargetGene", "TargetGeneEnsemblID", "TargetGeneTSS",
             "isSelfPromoter", "CellType", "Score", "ScoreSigned", "PredictedReadout", "CRISPRi", "EncodeRE2G", "ABC",
             "Campaign", "Window", "cCREClass", "ReadoutID", "ModelVersion", "Cutoff", "Track", "DefaultTrack")
BEDPE_COLS = ("chrom1", "start1", "end1", "chrom2", "start2", "end2", "name", "score", "strand1", "strand2",
              "TargetGene", "TargetGeneEnsemblID", "ScoreSigned", "ReadoutID", "Campaign", "Window", "ModelVersion",
              "Cutoff")
INTERACT_AS = """table interact
"Interaction between two regions"
    (
    string chrom;      "Chromosome (or contig, scaffold, etc.). For interchromosomal, use 2 records"
    uint chromStart;   "Start position of lower region. For interchromosomal, set to chromStart of this region"
    uint chromEnd;     "End position of upper region. For interchromosomal, set to chromEnd of this region"
    string name;       "Name of item, for display.  Usually 'sourceName/targetName' or empty"
    uint score;        "Score from 0-1000."
    double value;      "Strength of interaction or other data value. Typically basis for score"
    string exp;        "Experiment name (metadata for filtering). Use . if not applicable"
    string color;      "Item color.  Specified as r,g,b or hexadecimal #RRGGBB or html color name, as in //www.w3.org/TR/css3-color/#html4."
    string sourceChrom;  "Chromosome of source region (directional) or lower region. For non-directional interchromosomal, chrom of this region."
    uint sourceStart;  "Start position in chromosome of source/lower/this region"
    uint sourceEnd;    "End position in chromosome of source/lower/this region"
    string sourceName;  "Identifier of source/lower/this region"
    string sourceStrand; "Orientation of source/lower/this region: + or -.  Use . if not applicable"
    string targetChrom; "Chromosome of target region (directional) or upper region. For non-directional interchromosomal, chrom of other region"
    uint targetStart;  "Start position in chromosome of target/upper/this region"
    uint targetEnd;    "End position in chromosome of target/upper/this region"
    string targetName; "Identifier of target/upper/this region"
    string targetStrand; "Orientation of target/upper/this region: + or -.  Use . if not applicable"
    )
"""


# ---- small helpers ---------------------------------------------------------------------------------------------------
def _pa():
    import pyarrow as pa
    import pyarrow.compute as pc
    return pa, pc


def write_table(path, cols, metadata=None):
    import pyarrow.parquet as pq
    pa, _ = _pa()
    t = pa.table(cols)
    if metadata:
        t = t.replace_schema_metadata({k: json.dumps(v) for k, v in metadata.items()})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pq.write_table(t, path + ".part")
    os.replace(path + ".part", path)


def write_file(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".part", "w") as fh:
        fh.write(text)
    os.replace(path + ".part", path)


def write_text(path, table, header):
    """A gzip text file (tab-separated, no quoting) from an arrow table, written atomically. header: True (column
    names), '#' (column names after '#'), or False. The gzip header holds no name and no time, so a rebuild with the
    same content gives the same sha256."""
    import pyarrow.csv as pcsv
    with open(path + ".part", "wb") as raw, gzip.GzipFile(filename="", mode="wb", compresslevel=6, mtime=0,
                                                         fileobj=raw) as fh:
        if header == "#":
            fh.write(("#" + "\t".join(table.column_names) + "\n").encode())
        pcsv.write_csv(table, fh, pcsv.WriteOptions(include_header=header is True, delimiter="\t",
                                                       quoting_style="none", quoting_header="none"))
    os.replace(path + ".part", path)


def merged(starts, ends):
    """Disjoint sorted intervals that cover the union of [starts, ends)."""
    if not len(starts):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    o = np.argsort(starts, kind="stable")
    s, e = starts[o], ends[o]
    new = np.r_[True, s[1:] > np.maximum.accumulate(e)[:-1]]
    idx = np.flatnonzero(new)
    return s[idx], np.maximum.reduceat(e, idx)


def overlaps(ms, me, qs, qe):
    """For each query [qs, qe): does it overlap the disjoint sorted intervals [ms, me)?"""
    i = np.searchsorted(ms, qe, "left") - 1
    return (i >= 0) & (me[np.clip(i, 0, None)] > qs) if len(ms) else np.zeros(len(qs), bool)


def interval_pairs(a_start, a_end, b_start, b_end):
    """All (i, j) with [a_start[i], a_end[i]) overlapping [b_start[j], b_end[j]); b sorted by start."""
    span = int((b_end - b_start).max()) if len(b_start) else 0
    lo = np.searchsorted(b_start, a_start - span, "left")
    hi = np.searchsorted(b_start, a_end, "left")
    n = hi - lo
    i = np.repeat(np.arange(len(a_start)), n)
    j = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) + np.repeat(lo, n)
    keep = b_end[j] > a_start[i]
    return i[keep], j[keep]


def readout_file_stem(rid):
    """assay|term|stage group[|track] -> a file name stem."""
    assay, term, lab, *track = rid.split("|")
    return f"{assay}_{term.replace(':', '_')}" + (f"_{lab}" if lab else "") + (f"_t{track[0]}" if track else "")


def cell_type(biosample, rid):
    lab = rid.split("|")[2]
    return f"{biosample} ({lab})" if lab else biosample


sha256 = MB.sha256


# ---- the release, as global arrays -----------------------------------------------------------------------------------
class Release:
    """Every campaign of the catalog as one pair axis (campaigns in name order, then row) and one gene axis."""

    PARTS = {"pairs": "tier1/pairs/{}.parquet", "scores": "tier1/scores/{}.h5", "genes": "genes/{}.parquet",
             "u": "genes/u/{}.npy", "divisors": "genes/divisors/{}.npy"}

    def part(self, camp, kind):
        """The path of a part from the catalog, relative to this release (a later version refers to parts in place)."""
        key = self.PARTS[kind].format(camp)
        rel = self.cat["campaigns"][camp].get("parts", {}).get(key, {}).get("path", key)
        return os.path.normpath(os.path.join(self.rel, rel))

    def __init__(self, rel):
        import pyarrow.parquet as pq
        self.rel = rel
        self.cat = json.load(open(os.path.join(rel, "catalog.json")))
        self.camps = sorted(self.cat["campaigns"])
        rd = pq.read_table(os.path.join(rel, "readouts.parquet")).to_pydict()
        self.rid, self.assay, self.ont, self.biosample = rd["readout_id"], rd["assay"], rd["ontology"], rd["biosample"]
        self.R = len(self.rid)
        self.default = np.array(rd["default"], bool)               # the default track of each biosample unit
        label = [rd[k] for k in ("assay_title", "strandedness", "data_source", "endedness")]
        self.track_label = [", ".join(v[j] for v in label if v[j]) for j in range(self.R)]
        el = pq.read_table(os.path.join(rel, "elements.parquet"),
                           columns=["source", "accession", "chrom", "start", "end", "cls"]).to_pydict()
        self.el_source = np.array(el["source"], dtype=object)
        self.el_acc = el["accession"]
        self.el_chrom = np.array([MM.CHROMS.index(c) for c in el["chrom"]], np.int8)
        self.el_start, self.el_end = np.array(el["start"], np.int64), np.array(el["end"], np.int64)
        self.ccre_names, self.el_ccre = np.unique(np.array(el["cls"], dtype=object), return_inverse=True)
        gid, sym, chrom, strand, ws, gcamp, u, nu0, pel, pgg, pmid, poff, goff = ([] for _ in range(13))
        for c, camp in enumerate(self.camps):
            g = pq.read_table(self.part(camp, "genes")).to_pydict()
            p = pq.read_table(self.part(camp, "pairs"), columns=["element_id", "gene", "mid"])
            lut = np.full(max(g["gene_index"], default=-1) + 1, -1, np.int64)
            lut[np.array(g["gene_index"], np.int64)] = np.arange(len(g["gene_index"]))
            k = lut[p.column("gene").to_numpy()]
            if (k < 0).any() or (np.diff(k) < 0).any():
                raise SystemExit(f"{camp}: the pair rows are not in the gene order of the gene table")
            goff.append(len(gid))
            poff.append(sum(len(x) for x in pel))
            pel.append(p.column("element_id").to_numpy().astype(np.int32))
            pgg.append((k + goff[-1]).astype(np.int32))
            pmid.append(p.column("mid").to_numpy().astype(np.int64))
            gid += g["gene_id"]
            sym += g["symbol"]
            chrom += g["chrom"]
            strand += g["strand"]
            ws += g["window_start"]
            gcamp += [c] * len(g["gene_id"])
            u.append(np.load(self.part(camp, "u")))
            nu0.append(np.load(self.part(camp, "divisors"))[:, :, 0])
        self.gene_id, self.symbol, self.gene_chrom, self.gene_strand = gid, sym, chrom, strand
        self.G = len(gid)
        self.gindex = {g: i for i, g in enumerate(gid)}
        if len(self.gindex) != self.G:
            raise SystemExit("a gene is in two campaigns")
        self.window_start = np.array(ws, np.int64)
        self.gene_camp = np.array(gcamp, np.int16)
        self.gene_rank = np.argsort(np.argsort(np.array(gid, dtype=object), kind="stable"), kind="stable")
        self.u = np.concatenate(u) if u else np.zeros((0, self.R), np.float32)
        self.nu0 = np.concatenate(nu0) if nu0 else np.zeros((0, self.R), np.float32)
        self.el = np.concatenate(pel) if pel else np.zeros(0, np.int32)
        self.gg = np.concatenate(pgg) if pgg else np.zeros(0, np.int32)
        self.mid = np.concatenate(pmid) if pmid else np.zeros(0, np.int64)
        self.P = len(self.el)
        self.pair_off = np.array(poff + [self.P], np.int64)
        self.gene_off = np.array(goff + [self.G], np.int64)
        self.gene_rows = np.r_[0, np.cumsum(np.bincount(self.gg, minlength=self.G))].astype(np.int64)
        self.camp_of_pair = self.gene_camp[self.gg]
        self.row_in_camp = np.arange(self.P, dtype=np.int64) - self.pair_off[self.camp_of_pair]
        self.catalog_genes = set().union(*(set(c["genes"]) | set(c["skipped"]) for c in self.cat["campaigns"].values())) \
            if self.cat["campaigns"] else set()


# ---- fixed annotation: element class, TSS of each pair, CRISPRi results ----------------------------------------------
_cache = {}


def gencode_defs():
    if "defs" not in _cache:
        _cache["defs"] = {k.split(".")[0]: v for k, v in MM.S._load_gencode_defs("v50").items()}
    return _cache["defs"]


def exon_spans():
    if "spans" not in _cache:
        _cache["spans"] = MM.S._load_exon_spans("v50")
    return _cache["spans"]


def element_classes(rs):
    """ENCODE-rE2G class of each element: promoter (within 500 bp of a TSS), genic (in a gene body), intergenic; from
    the protein-coding and lncRNA genes of GENCODE v50."""
    defs, spans = gencode_defs(), exon_spans()
    code = np.zeros(len(rs.el_start), np.int8)
    by_chrom = {}
    for g, d in defs.items():
        if d["type"] in CLASS_GENE_TYPES and g in spans:
            by_chrom.setdefault(d["chrom"], []).append(g)
    for ci, chrom in enumerate(MM.CHROMS):
        sel = np.flatnonzero(rs.el_chrom == ci)
        genes = by_chrom.get(chrom, [])
        if not len(sel) or not genes:
            continue
        tss = np.array([t - 1 for g in genes for t in defs[g]["all_tss"]], np.int64)           # 0-based TSS base
        bs = np.array([spans[g][0][0] for g in genes], np.int64)
        be = np.array([spans[g][-1][1] for g in genes], np.int64)
        qs, qe = rs.el_start[sel], rs.el_end[sel]
        code[sel[overlaps(*merged(bs, be), qs, qe)]] = 1
        code[sel[overlaps(*merged(tss - PROMOTER_BP, tss + PROMOTER_BP + 1), qs, qe)]] = 2
    return code


def canonical_tss():
    """gene id -> {chrom, tss (0-based), strand, name, tier}: the TSS of the MANE Select transcript, else of the
    Ensembl canonical transcript."""
    if "canonical" not in _cache:
        _cache["canonical"] = json.load(open(CANONICAL_TSS_FILE))
    return _cache["canonical"]


def gene_tss(rs):
    """TargetGeneTSS of each gene: its canonical TSS, one for each gene, as in ENCODE-rE2G and ABC."""
    canon = canonical_tss()
    tss = np.zeros(rs.G, np.int64)
    for g, gid in enumerate(rs.gene_id):
        c = canon.get(gid)
        if (c is None or (c["chrom"], c["strand"]) != (rs.gene_chrom[g], rs.gene_strand[g])
                or c["tier"] not in CANONICAL_TIERS):
            raise SystemExit(f"{gid} ({rs.gene_chrom[g]}, {rs.gene_strand[g]}): no MANE Select or Ensembl canonical TSS "
                             f"on its chromosome and strand in {CANONICAL_TSS_FILE}: {c}")
        tss[g] = c["tss"]
    return tss


def self_promoter(start, end, tss):
    """isSelfPromoter: the element [start, end) is within PROMOTER_BP of the TSS base."""
    return (start < tss + PROMOTER_BP + 1) & (end > tss - PROMOTER_BP)


def read_screen(path):
    """(chrom, start, end, gene id, significant) of each row of a screen table. Rows are matched to the map's genes by
    the gene id the table gives, without score_eg.GENE_ID_ALIASES: the published release counts its CRISPRi pairs
    this way, so a row whose gene id GENCODE v50 retired and reissued under another id (4 tested negative pairs of one
    gene across the two screens) is 'not tested' in the CRISPRi columns, while screen_truth (map_mode.py) follows the
    alias."""
    with gzip.open(os.path.join(ROOT, path), "rt") as fh:
        return [(r["chrom"], int(r["enhancer_start"]), int(r["enhancer_end"]), r["gene_id"].split(".")[0],
                 int(r["significant"])) for r in csv.DictReader(fh, delimiter="\t")]


def pair_keys(rs):
    """Sorted keys element * G + gene of all pairs, their pair rows and G (one window per gene: keys are unique)."""
    G = max(rs.G, 1)
    keys = rs.el.astype(np.int64) * G + rs.gg
    order = np.argsort(keys, kind="stable")
    return keys[order], order, G


def find_pairs(keys, e, g):
    """Pair rows of (element, gene); -1 where the map has no such pair."""
    ks, order, G = keys
    k = np.asarray(e, np.int64) * G + np.asarray(g, np.int64)
    if not len(ks):
        return np.full(len(k), -1, np.int64)
    i = np.clip(np.searchsorted(ks, k), 0, len(ks) - 1)
    return np.where(ks[i] == k, order[i], -1)


def screen_scores(rs, rows):
    """The unsigned scores [n, R] of the given pair rows, read from the parts (a chunk cache keeps each chunk read once)."""
    import h5py
    out = np.full((len(rows), rs.R), np.nan, np.float32)
    camp = rs.camp_of_pair[rows] if len(rows) else np.zeros(0, np.int16)
    for c, name in enumerate(rs.camps):
        m = np.flatnonzero(camp == c)
        if not len(m):
            continue
        loc, inv = np.unique(rs.row_in_camp[rows[m]], return_inverse=True)
        with h5py.File(rs.part(name, "scores"), "r", rdcc_nbytes=256 << 20, rdcc_nslots=100003) as f:
            out[m] = f["scores"][loc.tolist(), :, 0][inv]
    return out


def screens(cfg, rs, keys):
    """The two screens: their readouts (screen_truth), the labels and scores of their scored pairs, and the CRISPRi code
    of every pair (CRISPRI): a tested element has its own result; a registry element that lies inside a tested
    element by OVERLAP_FRACTION of its length takes that result for the same gene, marked (positive wins)."""
    out, terms = [], MM.screen_terms(cfg)
    reg = np.flatnonzero(~np.isin(rs.el_source, list(cfg["map"]["screen_elements"])))     # the registry's elements
    for src, path in cfg["map"]["screen_elements"].items():
        allrows = read_screen(path)
        rows = [r for r in allrows if r[3] in rs.gindex]
        exact = {(MM.CHROMS[rs.el_chrom[i]], int(rs.el_start[i]), int(rs.el_end[i])): int(i)
                 for i in np.flatnonzero(rs.el_source == src)}
        te = np.array([exact.get((r[0], r[1], r[2]), -1) for r in rows], np.int64)
        tg = np.array([rs.gindex[r[3]] for r in rows], np.int64)
        ty = np.array([r[4] for r in rows], np.int8)
        code = np.zeros(rs.P, np.int8)
        prow = find_pairs(keys, te, tg)
        scored = (te >= 0) & (prow >= 0)
        code[prow[scored]] = np.where(ty[scored] == 1, 2, 1)
        for ci, chrom in enumerate(MM.CHROMS):
            ri = np.array([i for i, r in enumerate(rows) if r[0] == chrom], np.int64)
            rg = reg[rs.el_chrom[reg] == ci]
            if not len(ri) or not len(rg):
                continue
            rg = rg[np.argsort(rs.el_start[rg], kind="stable")]
            ts, tend = np.array([rows[i][1] for i in ri]), np.array([rows[i][2] for i in ri])
            ti, tj = interval_pairs(ts, tend, rs.el_start[rg], rs.el_end[rg])
            e = rg[tj]
            inside = np.minimum(rs.el_end[e], tend[ti]) - np.maximum(rs.el_start[e], ts[ti])
            ok = inside >= OVERLAP_FRACTION * (rs.el_end[e] - rs.el_start[e])
            pr = find_pairs(keys, e[ok], tg[ri[ti[ok]]])
            hit = pr >= 0
            np.maximum.at(code, pr[hit], np.where(ty[ri[ti[ok]]][hit] == 1, 4, 3).astype(np.int8))
        rows_scored = prow[scored]
        out.append(dict(src=src, readouts=[j for j in range(rs.R) if rs.ont[j] in terms[path]],
                        rows=rows_scored, labels=ty[scored], scores=screen_scores(rs, rows_scored), code=code,
                        pos_total=sum(1 for r in allrows if r[4] == 1 and r[3] in rs.catalog_genes)))
    return out


# ---- cutoffs and calibration ---------------------------------------------------------------------------------------
def cutoff_value(v, pos_total, recall=RECALL):
    """The score of the positive at rank ceil(recall x pos_total), counting from the top; v = scores of the scored
    positives (NaN = outside the window). Raises when the scored positives cannot give the recall."""
    v = np.sort(v[np.isfinite(v)])[::-1]
    need = math.ceil(recall * pos_total)
    if need == 0 or len(v) < need:
        raise SystemExit(f"{len(v)} scored positives, {need} needed for {recall:.0%} recall")
    return float(v[need - 1])


def normalised(rs, s, rows, r):
    with np.errstate(divide="ignore", invalid="ignore"):
        return s / rs.nu0[rs.gg[rows], r]


def cutoffs(rs, scr):
    """For each assay, the score that gives 70 % recall on the K562 screen, undivided and normalised. Recall
    counts every positive of a gene in the catalog; a positive outside the window is a miss."""
    k562 = [s for s in scr if s["src"] == CUTOFF_SCREEN]
    if not k562 or not k562[0]["pos_total"]:
        raise SystemExit(f"the link cutoffs are set at {RECALL:.0%} recall of {CUTOFF_SCREEN}, which has no positive "
                         "among this release's genes: map genes of that screen too, or pass --cutoffs-from the "
                         "catalog.json of a release scored with the same settings")
    k562 = k562[0]
    pos = k562["labels"] == 1
    out = {}
    try:
        for a in ASSAYS:
            rr = [r for r in k562["readouts"] if rs.assay[r] == a and rs.default[r]]
            if len(rr) != 1:
                raise SystemExit(f"{a}: {len(rr)} default readouts of the cutoff screen's biosample, expected 1")
            r = rr[0]
            v = k562["scores"][pos, r].astype(np.float64)
            out[a] = dict(readout_id=rs.rid[r], positives=k562["pos_total"], positives_in_window=int(pos.sum()),
                          recall=RECALL, undivided=cutoff_value(v, k562["pos_total"]),
                          normalised=cutoff_value(normalised(rs, v, k562["rows"][pos], r), k562["pos_total"]))
    except SystemExit as ex:
        raise SystemExit(f"{CUTOFF_SCREEN}: {ex}; pass --cutoffs-from the catalog.json of a release scored with the "
                         "same settings") from None
    return out


def plan_cutoffs(plan):
    """Whether derive can set the link cutoffs from a planned map's own genes (cutoffs): the cutoff screen's
    positives among them, those whose element midpoint lies in its gene's window (only they get a score), and
    each assay's K562 default readout among the readouts."""
    path = plan.cfg["map"]["screen_elements"].get(CUTOFF_SCREEN)
    terms = set(plan.cfg["map"]["screen_truth"].get(path, ())) if path else set()
    gi = {g.gid: i for i, g in enumerate(plan.genes)}
    pos = [(r, gi[r[3]]) for r in (read_screen(path) if path else []) if r[4] == 1 and r[3] in gi]
    inside = sum(0 <= (r[1] + r[2]) // 2 - plan.windows[i].start < plan.L for r, i in pos)
    need = math.ceil(RECALL * len(pos))
    readouts = all(sum(r["assay"] == a and r["ontology"] in terms and r.get("default", True) for r in plan.catalog) == 1
                   for a in ASSAYS)
    return dict(screen=CUTOFF_SCREEN, recall=RECALL, positives=len(pos), positives_in_window=inside, needed=need,
                default_readouts=readouts, from_these_genes=bool(pos) and readouts and inside >= need)


def pr_points(v, y, pos_total):
    """Precision and recall at each distinct score that a positive pair has (the corners of the PR curve)."""
    m = np.isfinite(v)
    v, y = v[m], y[m]
    o = np.argsort(-v, kind="stable")
    v, y = v[o], y[o]
    if not len(v):
        z = np.zeros(0)
        return z, z, z, z.astype(np.int64), z.astype(np.int64)
    tp, n = np.cumsum(y == 1), np.arange(1, len(v) + 1)
    run = np.cumsum(np.r_[True, v[1:] != v[:-1]]) - 1                  # tie runs of equal scores
    has_pos = np.zeros(run[-1] + 1, bool)
    np.logical_or.at(has_pos, run, y == 1)
    sel = np.flatnonzero(np.r_[v[1:] != v[:-1], True] & has_pos[run])  # last row of each run with a positive
    return v[sel], tp[sel] / max(pos_total, 1), tp[sel] / n[sel], tp[sel], n[sel]


def calibration(rs, scr, cut):
    cols = ("screen", "readout_id", "assay", "score", "cutoff", "recall", "precision", "tp", "n_called", "positives")
    rows = {c: [] for c in cols}
    at_cut = {}
    for s in scr:
        y = s["labels"]
        for r in s["readouts"]:
            for var in ("undivided", "normalised"):
                v = s["scores"][:, r].astype(np.float64)
                if var == "normalised":
                    v = normalised(rs, v, s["rows"], r)
                t, rec, prec, tp, n = pr_points(v, y, s["pos_total"])
                for c, val in zip(cols, ([s["src"]] * len(t), [rs.rid[r]] * len(t), [rs.assay[r]] * len(t),
                                         [var] * len(t), t, rec, prec, tp, n, [s["pos_total"]] * len(t))):
                    rows[c] += list(val)
                m = np.isfinite(v) & (v >= cut[rs.assay[r]][var])
                tpc = int((y[m] == 1).sum())
                at_cut[f"{s['src']}|{rs.rid[r]}|{var}"] = dict(
                    cutoff=cut[rs.assay[r]][var], recall=tpc / max(s["pos_total"], 1),
                    precision=tpc / max(int(m.sum()), 1), tp=tpc, n_called=int(m.sum()), positives=s["pos_total"])
    return rows, at_cut


# ---- the score pass and the pair summary ---------------------------------------------------------------------------
def knots(v):
    v = v[np.isfinite(v)]
    return len(v), (np.quantile(v, PROBS).astype(np.float32) if len(v) else np.full(len(PROBS), np.nan, np.float32))


def score_pass(rs, work, cut=None):
    """Read each part once: the scores into two readout-major arrays on disk, the quantile knots of each gene and,
    with the cutoffs `cut`, the number of links of each readout (finite undivided scores at or above its assay's
    cutoff: what link_files writes, for every readout)."""
    import h5py
    mm = [np.lib.format.open_memmap(os.path.join(work, f"s{k}.npy"), "w+", np.float32, (rs.R, rs.P)) for k in (0, 1)]
    gq = {}
    thr = (np.array([cut[a]["undivided"] for a in rs.assay], np.float32) if cut else None)
    n_links = np.zeros(rs.R, np.int64)
    for c, camp in enumerate(rs.camps):
        o = rs.pair_off[c]
        with h5py.File(rs.part(camp, "scores"), "r") as f:
            ds = f["scores"]
            g, g1 = rs.gene_off[c], rs.gene_off[c + 1]
            while g < g1:
                h = min(g1, max(g + 1, int(np.searchsorted(rs.gene_rows, rs.gene_rows[g] + BLOCK, "right")) - 1))
                a, b = rs.gene_rows[g], rs.gene_rows[h]
                x = ds[a - o:b - o]
                for k in (0, 1):
                    mm[k][:, a:b] = x[:, :, k].T
                if thr is not None:
                    with np.errstate(invalid="ignore"):
                        n_links += (x[:, :, 0] >= thr[None, :]).sum(0)          # NaN compares False
                for gi in range(g, h):
                    s = x[rs.gene_rows[gi] - a:rs.gene_rows[gi + 1] - a, :, 0]
                    with np.errstate(divide="ignore", invalid="ignore"):
                        gq[gi] = knots(s.ravel()) + (knots((s / rs.nu0[gi][None, :]).ravel())[1],)
                g = h
    for m in mm:
        m.flush()
    return mm, gq, n_links


def pair_summary(rs, s0, cut):
    cols = {}
    for a in ASSAYS:                                  # the default track of each biosample: counts biosamples
        ra = np.array([r for r in range(rs.R) if rs.assay[r] == a and rs.default[r]], np.int64)
        mx = np.full(rs.P, np.nan, np.float32)
        mean = np.full(rs.P, np.nan, np.float32)
        best = np.full(rs.P, -1, np.int16)
        nab = np.zeros(rs.P, np.int16)
        for a0 in range(0, rs.P, BLOCK):
            a1 = min(rs.P, a0 + BLOCK)
            x = np.asarray(s0[ra, a0:a1], np.float32)                 # [R_a, n]
            fin = np.isfinite(x)
            cnt = fin.sum(0)
            xm = np.where(fin, x, -np.inf)
            bi = xm.argmax(0)
            ok = cnt > 0
            mx[a0:a1] = np.where(ok, xm[bi, np.arange(a1 - a0)], np.nan)
            mean[a0:a1] = np.where(ok, np.where(fin, x, 0).sum(0, dtype=np.float64) / np.maximum(cnt, 1), np.nan)
            best[a0:a1] = np.where(ok, ra[bi], -1)
            nab[a0:a1] = (fin & (x >= cut[a]["undivided"])).sum(0)
        cols.update({f"{a}_max": mx, f"{a}_mean": mean, f"{a}_best_readout": best, f"{a}_n_above": nab})
    return cols


# ---- comparators --------------------------------------------------------------------------------------------------
def comparator_path(cdir, method, ont):
    return os.path.join(cdir, method, ont.replace(":", "_") + ".tsv.gz")


def comparator_scores(rs, keys, cdir, method, ont):
    """For each pair: the largest score of the method's predictions for its gene that overlap its element in the
    biosample `ont`; NaN when there is none or no file."""
    out = np.full(rs.P, np.nan, np.float32)
    path = comparator_path(cdir, method, ont) if cdir else None
    if not path or not os.path.exists(path):
        return out
    import pandas as pd
    d = pd.read_csv(path, sep="\t", usecols=["chrom", "start", "end", "gene_id", "score"])
    d["g"] = d.gene_id.astype(str).str.split(".").str[0].map(rs.gindex)
    d = d[d.g.notna() & d.chrom.isin(MM.CHROMS)]
    for ci, chrom in enumerate(MM.CHROMS):
        dc = d[d.chrom == chrom]
        sel = np.flatnonzero(rs.el_chrom == ci)
        if dc.empty or not len(sel):
            continue
        sel = sel[np.argsort(rs.el_start[sel], kind="stable")]
        pi, ej = interval_pairs(dc.start.to_numpy(np.int64), dc.end.to_numpy(np.int64), rs.el_start[sel], rs.el_end[sel])
        rows = find_pairs(keys, sel[ej], dc.g.to_numpy(np.int64)[pi])
        ok = rows >= 0
        if ok.any():
            np.fmax.at(out, rows[ok], dc.score.to_numpy(np.float32)[pi[ok]])
    return out


# ---- link files ----------------------------------------------------------------------------------------------------
def link_files(rs, r, s0, s1, sel, ctx):
    """The three link files of readout r for the pair rows `sel`; returns the paths written."""
    pa, pc = _pa()
    e, g = rs.el[sel], rs.gg[sel]
    o = np.lexsort((rs.gene_rank[g], rs.el_end[e], rs.el_start[e], rs.el_chrom[e]))
    sel, e, g = sel[o], e[o], g[o]
    n = len(sel)
    idx = lambda a: pa.array(np.asarray(a, np.int64))                       # noqa: E731
    const = lambda v: pc.take(pa.array([v]), pa.array(np.zeros(n, np.int64)))   # noqa: E731
    chrom = pc.take(ctx["chroms"], idx(rs.el_chrom[e]))
    start, end = rs.el_start[e], rs.el_end[e]
    acc = pc.take(ctx["acc"], idx(e))
    sym, gid = pc.take(ctx["symbols"], idx(g)), pc.take(ctx["gene_ids"], idx(g))
    strand = pc.take(ctx["strands"], idx(g))
    tss = ctx["gene_tss"][g]
    score, signed = s0[r, sel], s1[r, sel]
    camp = pc.take(ctx["camps"], idx(rs.gene_camp[g]))
    version = pc.take(ctx["model_version"], idx(rs.gene_camp[g]))
    cutoff = ctx["cut"][rs.assay[r]]["undivided"]
    comp = {}
    for m in COMPARATORS:
        v = ctx["comparators"][m][sel]
        comp[m] = pc.if_else(pa.array(np.isfinite(v)), pc.cast(pa.array(v), pa.string()), "no call")
    stem = os.path.join(rs.rel, "links", readout_file_stem(rs.rid[r]))
    tsv = pa.table([chrom, start, end, acc, pc.take(pa.array(E2G_CLASS), idx(ctx["e2g_class"][e])), sym, gid, tss,
                    pc.take(pa.array(["False", "True"]), idx(self_promoter(start, end, tss))),
                    const(cell_type(rs.biosample[r], rs.rid[r])), score, signed, rs.u[g, r],
                    pc.take(pa.array(CRISPRI), idx(ctx["crispri"].get(r, ctx["zero"])[sel])),
                    comp["encode_re2g"], comp["abc"], camp, const(WINDOW),
                    pc.take(pa.array(rs.ccre_names.tolist()), idx(rs.el_ccre[e])), const(rs.rid[r]), version,
                    const(cutoff), const(rs.track_label[r]), const(str(bool(rs.default[r])))], names=list(LINK_COLS))
    write_text(stem + ".tsv.gz", tsv, True)
    bedpe = pa.table([chrom, start, end, chrom, tss, tss + 1, acc, score, const("."), strand, sym, gid, signed,
                      const(rs.rid[r]), camp, const(WINDOW), version, const(cutoff)], names=list(BEDPE_COLS))
    write_text(stem + ".bedpe.gz", bedpe, "#")
    lo, hi = np.minimum(start, tss), np.maximum(end, tss + 1)
    io = idx(np.lexsort((rs.gene_rank[g], hi, lo, rs.el_chrom[e])))
    rank = np.clip(np.interp(score, ctx["readout_knots"][r], PROBS) * 1000, 0, 1000).round().astype(np.int64)
    exp = pc.binary_join_element_wise(const(rs.rid[r]), version, const(f"cutoff={cutoff:.6g}"), ";")
    t = lambda a: pc.take(a, io)                                                # noqa: E731
    inter = pa.table([t(chrom), t(pa.array(lo)), t(pa.array(hi)), t(pc.binary_join_element_wise(acc, sym, "/")),
                      t(pa.array(rank)), t(pa.array(score)), t(exp), const("0"), t(chrom), t(pa.array(start)),
                      t(pa.array(end)), t(acc), const("."), t(chrom), t(pa.array(tss)), t(pa.array(tss + 1)), t(sym),
                      t(strand)],
                     names=["chrom", "chromStart", "chromEnd", "name", "score", "value", "exp", "color", "sourceChrom",
                            "sourceStart", "sourceEnd", "sourceName", "sourceStrand", "targetChrom", "targetStart",
                            "targetEnd", "targetName", "targetStrand"])
    write_text(stem + ".interact.gz", inter, False)
    return [stem + x for x in (".tsv.gz", ".bedpe.gz", ".interact.gz")]


# ---- schema and data dictionary ------------------------------------------------------------------------------------
def _cols(*rows):
    return list(rows)


SCHEMA = {
    "catalog": ("catalog.json", "JSON", "Release version, fixed keys, the configuration of the first campaign, "
                "campaigns (genes, skipped genes, engine commits, parts with path and sha256), bridge set, cutoffs and "
                "the derived products of the last build with sha256 (with the comparator tables it read).", []),
    "changes": ("CHANGES.json", "JSON", "The change list of the release: new campaigns, skipped genes, and the "
                "derived products that changed since the previous build.", []),
    "readouts": ("readouts.parquet", "parquet", "One row for each readout; the row number is the readout index r.", _cols(
        ("readout_id", "string", "assay, ontology term, life-stage group and track index, joined by vertical bars "
                                 "(unit|track); the life-stage group is empty when the biosample is not split "
                                 "(a release of biosample readouts: the unit alone)"),
        ("assay", "string", "rnaseq or cage"), ("ontology", "string", "ontology term of the biosample"),
        ("biosample", "string", "biosample name"), ("biosample_type", "string", "biosample type"),
        ("life_stage", "string", "fetal, postnatal, or the life stages of the tracks"),
        ("tracks_plus", "list<int>", "track index for a + strand gene (one track: each track is a readout)"),
        ("tracks_minus", "list<int>", "track index for a - strand gene"),
        ("unit", "string", "the biosample unit: assay, ontology term and life-stage group"),
        ("default", "bool", "the default track of the unit (total > polyA+, stranded > unstranded, ENCODE > GTEx, "
                            "paired > single; hCAGE > LQhCAGE; then the lowest track index)"),
        ("track", "int", "the + strand (or unstranded) track index; -1 for a readout of several tracks (a "
                         "release of biosample readouts)"),
        ("assay_title", "string", "library protocol"), ("strandedness", "string", "stranded or unstranded"),
        ("data_source", "string", "data source"), ("endedness", "string", "paired or single"))),
    "tracks": ("tracks.parquet", "parquet", "The RNA-seq, CAGE, DNase and ATAC tracks of the model with their technical "
               "axes.", _cols(
        ("output_type", "string", "rna_seq, cage, dnase or atac"), ("track_index", "int", "track index in the head"),
        ("assay", "string", "assay title"), ("strand", "string", "+, - or ."),
        ("strandedness", "string", "stranded or unstranded"), ("read_ends", "string", "paired or single"),
        ("ontology", "string", "ontology term"), ("biosample", "string", "biosample name"),
        ("life_stage", "string", "life stage"), ("data_source", "string", "data source of the track"))),
    "elements": ("elements.parquet", "parquet", "One row for each element; the row number is the element id.", _cols(
        ("element_id", "int32", "element id"),
        ("source", "string", "the registry's name (screen-ccre-v4 for ENCODE SCREEN v4) or the screen that tested it"),
        ("accession", "string", "cCRE accession, or the tested-element id of a screen"),
        ("chrom", "string", "chromosome"), ("start", "int64", "0-based start"), ("end", "int64", "end (exclusive)"),
        ("cls", "string", "cCRE class, or 'screen'"), ("owner_gene", "string", "gene of the owner window"),
        ("window", "string", "label of the owner window, centred; null when no window owns the element"))),
    "genes": ("genes/<campaign>.parquet", "parquet", "One row for each gene of the campaign, in plan order.", _cols(
        ("gene_index", "int32", "gene index in the campaign plan (the gene column of tier1/pairs)"),
        ("gene_id", "string", "GENCODE v50 gene id"), ("symbol", "string", "gene name"),
        ("chrom", "string", "chromosome"), ("strand", "string", "+ or -"),
        ("window_start", "int64", "0-based start of the centred window"), ("anchor", "string", "exon-centroid"))),
    "u": ("genes/u/<campaign>.npy", "npy float32 [G, R]", "Predicted readout u[g, r] = log2(signal + 1e-6).",
          []),
    "divisors": ("genes/divisors/<campaign>.npy", "npy float32 [G, R, 10]", "nu[g, r, d]; column 0 is the window mean "
                 "of A. Divide a score or a field value by nu[g, r, 0] to get the normalised value.", []),
    "pairs": ("tier1/pairs/<campaign>.parquet", "parquet", "One row for each pair; the row order is the first axis of "
              "tier1/scores.", _cols(
        ("element_id", "int32", "element id"), ("gene", "int32", "gene index (genes/<campaign>.parquet)"),
        ("window", "string", "centred"), ("window_start", "int64", "0-based window start"),
        ("mid", "int32", "element midpoint, relative to the window start"),
        ("distance_to_tss", "int32", "distance from the midpoint to the nearest TSS of the gene (bp; the TSSs as "
                                     "GENCODE's 1-based 5' ends, against the 0-based midpoint, as the scoring engine "
                                     "takes them)"))),
    "scores": ("tier1/scores/<campaign>.h5", "HDF5 float32 [P, R, 2]", "Element scores s[p, r, k]: k = 0 unsigned "
               "(w0 on A), k = 1 signed (w0 on M), undivided. NaN only where the readout is outside the window.", []),
    "activity": ("tier2/activity/<campaign>.h5", "HDF5 float32 [E, T]", "Element accessibility in each of the DNase "
                 "and ATAC tracks (experimental scale), rows in element_id order of the owned elements.", []),
    "field": ("tier3/field/<campaign>.zarr", "zarr float32 [G, R, 2, 8192]", "The w0 kernel on A and M at the centre "
              "of each 128 bp bin of the centred window, undivided. A score at any position comes from a quintic "
              "spline through the 8,192 values of one window and readout, with not-a-knot ends, in float64.", []),
    "readout_parts": ("readout_parts/<campaign>.h5", "HDF5", "For each gene: exon pieces, TSS list, TSS pieces and the "
                      "signal of each piece in each track. The track weights come from these values.", []),
    "bridge": ("bridge/<gene>.h5", "HDF5", "All base values of the bridge genes of the first campaign.", []),
    "element_index": ("tier1/element_index.parquet", "parquet", "The pair rows of each element.", _cols(
        ("element_id", "int32", "element id"), ("campaign", "string", "campaign"),
        ("row", "int64", "row in tier1/pairs/<campaign> and tier1/scores/<campaign>"))),
    "pair_summary": ("summary/pairs.parquet", "parquet", "For each pair and assay, over the default track of each "
                     "biosample unit: the max and the mean of the undivided score, the readout with the max, and the "
                     "number of biosamples at or above the cutoff of the assay; the CRISPRi code of each "
                     "screen.", _cols(
        ("campaign", "string", "campaign"), ("row", "int64", "pair row in the campaign"),
        ("element_id", "int32", "element id"), ("gene_id", "string", "gene id"),
        ("window", "string", "centred"),
        *[(f"{a}_{c}", t, d.format(a)) for a in ASSAYS for c, t, d in (
            ("max", "float32", "largest undivided score over the {} default-track readouts (one per biosample)"),
            ("mean", "float32", "mean undivided score over the {} default-track readouts with a value"),
            ("best_readout", "int16", "readout index of the max (-1: none)"),
            ("n_above", "int16", "number of {} default-track readouts at or above the cutoff"))],
        ("crispri_<screen>", "int8", "0 not tested, 1 negative, 2 positive, 3 negative (overlapping tested element), "
                                     "4 positive (overlapping tested element); in the biosamples of the screen. A "
                                     "screen row counts under its own gene id: a gene id GENCODE v50 retired and "
                                     "reissued is not tested"))),
    "quantiles": ("summary/quantiles.parquet", "parquet", "Quantile knots (linear interpolation of the sorted values) of "
                  "the unsigned score, one row for each gene (all its pairs and readouts) and for each readout (all "
                  "pairs). The probabilities are in the file metadata (110 knots).", _cols(
        ("kind", "string", "gene or readout"), ("id", "string", "gene id or readout id"),
        ("campaign", "string", "campaign of the gene; empty for a readout"),
        ("n", "int64", "number of finite undivided values"),
        ("undivided", "list<float32>", "knots of the undivided score"),
        ("normalised", "list<float32>", "knots of the score divided by nu[g, r, 0]"))),
    "calibration": ("summary/calibration.parquet", "parquet", "Precision and recall at each distinct score of a "
                    "positive pair, on each screen readout, for the undivided and the normalised score. "
                    "Recall counts every positive of a gene in the catalog; a positive outside the window is a miss.",
                    _cols(
        ("screen", "string", "screen"), ("readout_id", "string", "readout"), ("assay", "string", "assay"),
        ("score", "string", "undivided or normalised"), ("cutoff", "float64", "score cutoff"),
        ("recall", "float64", "recall at the cutoff"), ("precision", "float64", "precision at the cutoff"),
        ("tp", "int64", "positives at or above the cutoff"), ("n_called", "int64", "scored screen pairs at or above"),
        ("positives", "int64", "positives of the screen for the genes of the catalog"))),
    "links": ("links/<readout>.tsv.gz", "TSV (gzip), header", "Links at or above the undivided cutoff of the assay of "
              "the readout, sorted by position. The first ten columns repeat the ENCODE-rE2G header.", _cols(
        ("chr", "string", "chromosome"), ("start", "int64", "element start, 0-based"), ("end", "int64", "element end"),
        ("name", "string", "element accession"),
        ("class", "string", "promoter, genic or intergenic (ENCODE-rE2G sense; from the protein-coding and lncRNA genes "
                            "of GENCODE v50: 500 bp of a TSS, or a gene body)"),
        ("TargetGene", "string", "gene name"), ("TargetGeneEnsemblID", "string", "gene id"),
        ("TargetGeneTSS", "int64", "0-based canonical TSS of the gene: the TSS of its MANE Select transcript, else of "
                                   "its Ensembl canonical transcript; one for each gene"),
        ("isSelfPromoter", "string", "True if the element is within 500 bp of TargetGeneTSS"),
        ("CellType", "string", "biosample of the readout"), ("Score", "float32", "unsigned score, undivided"),
        ("ScoreSigned", "float32", "signed score, undivided"), ("PredictedReadout", "float32", "u[g, r]"),
        ("CRISPRi", "string", "the result in this biosample's screens: positive, negative, the same with "
                              "'(overlapping tested element)' for a registry element inside a tested element by half "
                              "its length, or not tested (as crispri_<screen> of summary/pairs)"),
        ("EncodeRE2G", "string", "ENCODE-rE2G score of the same gene and biosample, by element overlap; or no call"),
        ("ABC", "string", "ABC score, as EncodeRE2G"), ("Campaign", "string", "campaign"),
        ("Window", "string", "centred"), ("cCREClass", "string", "cCRE class, or 'screen'"),
        ("ReadoutID", "string", "readout id (readouts.parquet): assay|term|life-stage group|track"),
        ("ModelVersion", "string", "the model that made the score: weights md5 prefix + engine commit"),
        ("Cutoff", "float64", "the undivided cutoff of the assay (70% recall on the K562 screen)"),
        ("Track", "string", "protocol, strandedness, source and read ends of the readout's track"),
        ("DefaultTrack", "string", "True if the readout is the default track of its biosample"))),
    "links_bedpe": ("links/<readout>.bedpe.gz", "BEDPE (gzip), '#' header", "The same links: the element and the "
                    "TargetGeneTSS base.", _cols(
        ("chrom1", "string", "element chromosome"), ("start1", "int64", "element start"), ("end1", "int64", "element end"),
        ("chrom2", "string", "TSS chromosome"), ("start2", "int64", "TargetGeneTSS (0-based canonical TSS)"),
        ("end2", "int64", "TargetGeneTSS + 1"),
        ("name", "string", "element accession"), ("score", "float32", "unsigned score, undivided"),
        ("strand1", "string", "."), ("strand2", "string", "gene strand"), ("TargetGene", "string", "gene name"),
        ("TargetGeneEnsemblID", "string", "gene id"), ("ScoreSigned", "float32", "signed score"),
        ("ReadoutID", "string", "readout id, as in the TSV"), ("Campaign", "string", "campaign"),
        ("Window", "string", "centred"),
        ("ModelVersion", "string", "weights md5 prefix + engine commit"), ("Cutoff", "float64", "the cutoff, as in the TSV"))),
    "links_interact": ("links/<readout>.interact.gz", "interact bed5+13 (gzip)", "The same links in the UCSC interact "
                       "format (links/interact.as): source = the element, target = the TargetGeneTSS base. "
                       "score = 1000 x the quantile of Score in the readout; value = Score; "
                       "exp = readout id; model version; cutoff. Convert with bedToBigBed -as=interact.as "
                       "-type=bed5+13 for bigInteract.", []),
}


def write_schema(rel):
    out = []
    lines = ["# Data dictionary", ""]
    for key, (path, fmt, desc, cols) in SCHEMA.items():
        obj = dict(product=key, path=path, format=fmt, description=desc,
                   columns=[dict(name=n, type=t, description=d) for n, t, d in cols])
        p = os.path.join(rel, "schema", f"{key}.json")
        write_file(p, json.dumps(obj, indent=1))
        out.append(p)
        lines += [f"## {path}", "", f"Format: {fmt}. {desc}", ""]
        if cols:
            esc = lambda s: s.replace("|", "\\|")                          # noqa: E731
            lines += ["| column | type | meaning |", "|---|---|---|"] + [f"| {esc(n)} | {esc(t)} | {esc(d)} |"
                                                                       for n, t, d in cols] + [""]
    write_file(os.path.join(rel, "DATA_DICTIONARY.md"), "\n".join(lines))
    write_file(os.path.join(rel, "links", "interact.as"), INTERACT_AS)
    return out + [os.path.join(rel, "DATA_DICTIONARY.md"), os.path.join(rel, "links", "interact.as")]


# ---- the command ---------------------------------------------------------------------------------------------------
def element_index(rs):
    pa, pc = _pa()
    o = np.lexsort((np.arange(rs.P), rs.el))
    path = os.path.join(rs.rel, "tier1/element_index.parquet")
    write_table(path, dict(element_id=rs.el[o], campaign=pc.take(pa.array(rs.camps), pa.array(rs.camp_of_pair[o].astype(np.int64))),
                           row=rs.row_in_camp[o]))
    return path


def cutoff_basis(cfg):
    """What a link cutoff's value depends on: each assay's engine settings and the readout unit (not the activity
    heads). None for a config this code cannot read."""
    s = MM.recorded_settings(json.dumps(cfg, default=str)) if isinstance(cfg, dict) else None
    return None if s is None else dict(thetas=s["thetas"], readout_unit=cfg["map"].get("readout_unit"))


def copied_cutoffs(path, cfg=None):
    """The link cutoffs of another release's catalog.json (--cutoffs-from), with that file's name and sha256. A copied
    cutoff needs scores made with the same settings, so with `cfg`, the config of the scores it is to cut, a source
    release that records another cutoff_basis (every engine setting, and the readout unit) is refused."""
    try:
        src = json.load(open(path))
        cut = src.get("cutoffs") or {}
    except (OSError, ValueError, AttributeError) as ex:
        raise SystemExit(f"{path}: not a readable catalog.json ({ex})") from None
    if not all(isinstance(cut.get(a), dict) and {"undivided", "normalised"} <= set(cut[a]) for a in ASSAYS):
        raise SystemExit(f"{path}: no link cutoffs of {', '.join(ASSAYS)} (a release's catalog.json holds them)")
    if cfg is not None:
        have = cutoff_basis(MB.release_config(os.path.dirname(os.path.abspath(path)), src))
        want = cutoff_basis(cfg)
        if have is None or want is None:
            print(f"note: {path}: its release's settings cannot be compared with these (no configuration this code "
                  "can read); a copied cutoff holds only for scores made with the same engine settings and readout unit")
        elif have != want:
            raise SystemExit(f"{path}: its release scored with other settings than these "
                             f"({', '.join(MM.diff_keys(have, want)[:6])}): a copied cutoff needs scores made with the "
                             "same settings")
    return dict(cut, copied_from=dict(file=os.path.basename(path), sha256=sha256(path)))


def derive(rel, config, comparators, recompute_cutoffs=False, tmp=None, cutoffs_from=None):
    pa, pc = _pa()
    t0 = time.time()
    missing = [p for p in (LEGEND_FILE, TERMS_FILE) if not os.path.exists(p)]
    if missing:                                                       # copied into the release after the long pass
        raise SystemExit(f"derive copies {', '.join(missing)} into each release: not found")
    cfg = MM.load_cfg(config)
    rs = Release(rel)
    cdir = None if comparators == "none" else comparators
    if cdir:
        found = {m: [o for o in sorted(set(rs.ont)) if os.path.exists(comparator_path(cdir, m, o))] for m in COMPARATORS}
        if not any(found.values()):
            raise SystemExit(f"{cdir}: no comparator table for any readout biosample (expected "
                             f"{comparator_path(cdir, COMPARATORS[0], rs.ont[0])})")
        for m in COMPARATORS:
            if not found[m]:
                print(f"warning: {m}: no table for any readout biosample in {cdir}; its column is 'no call' everywhere")
    keys = pair_keys(rs)
    scr = screens(cfg, rs, keys)
    target_tss = gene_tss(rs)                                         # before the long pass: a failure costs nothing
    if cutoffs_from:                                                  # against the settings this release scored with
        cut = copied_cutoffs(cutoffs_from, MB.release_config(rel, rs.cat) or cfg)
    else:
        cut = None if recompute_cutoffs else rs.cat.get("cutoffs")
    if not cut:                                                       # before the long pass: a failure costs nothing
        cut = cutoffs(rs, scr)
        cut.update(version=rs.cat.get("version", "1.0"), engine_commit=MM.engine_commit())
    parent = os.path.abspath(tmp or os.path.dirname(os.path.abspath(rel)))
    need = 2 * rs.R * rs.P * 4
    free = shutil.disk_usage(parent).free
    if free < 1.05 * need + min(5 << 30, need):                     # margin: 5 GiB, or the need if smaller
        raise SystemExit(f"{parent}: {free / 2**30:.0f} GiB free, the score arrays need {need / 2**30:.0f} GiB")
    work = tempfile.mkdtemp(prefix="map_derive_", dir=parent)
    written = []
    try:
        cal, at_cut = calibration(rs, scr, cut)
        written.append(os.path.join(rel, "summary/calibration.parquet"))
        write_table(written[-1], cal)
        written.append(element_index(rs))
        (s0, s1), gq, n_links_r = score_pass(rs, work, cut)
        summ = pair_summary(rs, s0, cut)
        for s in scr:
            summ[f"crispri_{s['src'].replace('-', '_')}"] = s["code"]
        written.append(os.path.join(rel, "summary/pairs.parquet"))
        write_table(written[-1], dict(
            campaign=pc.take(pa.array(rs.camps), pa.array(rs.camp_of_pair.astype(np.int64))), row=rs.row_in_camp,
            element_id=rs.el, gene_id=pc.take(pa.array(rs.gene_id), pa.array(rs.gg.astype(np.int64))),
            window=pc.take(pa.array([WINDOW]), pa.array(np.zeros(rs.P, np.int64))), **summ))
        n_total = int(n_links_r.sum())                     # the links of every readout, not only default tracks
        free = shutil.disk_usage(rel).free
        if free < LINK_BYTES * n_total * 1.05 + min(5 << 30, LINK_BYTES * n_total):
            raise SystemExit(f"{rel}: {free / 2**30:.0f} GiB free, the link files of {n_total:,} links need about "
                             f"{LINK_BYTES * n_total / 2**30:.0f} GiB")
        del summ
        commit = {k: "/".join(c[:12] for c in rs.cat["campaigns"][k]["engine_commits"]) for k in rs.camps}
        crispri = {}                       # a biosample of several screens: each pair's own code, positive wins
        for s in scr:
            for r in s["readouts"]:
                crispri[r] = np.maximum(crispri[r], s["code"]) if r in crispri else s["code"]
        ctx = dict(chroms=pa.array(list(MM.CHROMS)), acc=pa.array(rs.el_acc), symbols=pa.array(rs.symbol),
                   gene_ids=pa.array(rs.gene_id), strands=pa.array(rs.gene_strand), camps=pa.array(rs.camps),
                   model_version=pa.array([f"alphagenome-{rs.cat['fixed']['weights_md5'][:8]}+e2gscore-{commit[k]}"
                                           for k in rs.camps]),
                   gene_tss=target_tss, e2g_class=element_classes(rs), cut=cut, readout_knots={},
                   crispri=crispri, zero=np.zeros(rs.P, np.int8))
        os.makedirs(os.path.join(rel, "links"), exist_ok=True)
        qr, n_links, coverage = {}, {}, {m: [] for m in COMPARATORS}
        term = None
        for r in sorted(range(rs.R), key=lambda j: (rs.ont[j], j)):  # one comparator read for each biosample term
            if rs.ont[r] != term:
                term = rs.ont[r]
                ctx["comparators"] = {m: comparator_scores(rs, keys, cdir, m, term) for m in COMPARATORS}
                for m in COMPARATORS:
                    if cdir and os.path.exists(comparator_path(cdir, m, term)):
                        coverage[m].append(term)
            v0 = np.asarray(s0[r])
            n, ku = knots(v0)
            _, kn = knots(normalised(rs, v0, np.arange(rs.P), r))
            qr[r] = (n, ku, kn)
            ctx["readout_knots"][r] = ku.astype(np.float64)
            sel = np.flatnonzero(np.isfinite(v0) & (v0 >= cut[rs.assay[r]]["undivided"]))
            written += link_files(rs, r, s0, s1, sel, ctx)
            n_links[rs.rid[r]] = int(len(sel))
        rows = [("gene", rs.gene_id[g], rs.camps[rs.gene_camp[g]]) + gq[g] for g in sorted(gq, key=lambda g: rs.gene_id[g])]
        rows += [("readout", rs.rid[r], "") + qr[r] for r in range(rs.R)]
        written.append(os.path.join(rel, "summary/quantiles.parquet"))
        write_table(written[-1], dict(
            kind=[x[0] for x in rows], id=[x[1] for x in rows], campaign=[x[2] for x in rows],
            n=np.array([x[3] for x in rows], np.int64),
            undivided=pa.array([x[4].tolist() for x in rows], pa.list_(pa.float32())),
            normalised=pa.array([x[5].tolist() for x in rows], pa.list_(pa.float32()))),
            metadata=dict(probabilities=PROBS.tolist()))
        written += write_schema(rel)
        written.append(os.path.join(rel, "NOTICE.txt"))
        write_file(written[-1], open(os.path.join(HERE, "configs", "NOTICE.txt")).read())
        written.append(os.path.join(rel, "LEGALLY_BINDING_TERMS_OF_USE.txt"))     # the terms' own way of giving notice
        write_file(written[-1], open(LEGEND_FILE).readline().rstrip("\n") + "\n\nNOTICE.txt says what the files of "
                   "this release hold and how they were made.\n")
        written.append(os.path.join(rel, os.path.basename(TERMS_FILE)))
        shutil.copyfile(TERMS_FILE, written[-1] + ".part")
        os.replace(written[-1] + ".part", written[-1])
        del s0, s1
    finally:
        shutil.rmtree(work, ignore_errors=True)
    stray = sorted(set(os.path.join(rel, "links", f) for f in os.listdir(os.path.join(rel, "links"))) - set(written))
    if stray:
        print(f"warning: {len(stray)} files in links/ are not from this build (not in the catalog): {stray[:5]}")
    products = {os.path.relpath(p, rel): sha256(p) for p in written}
    version = rs.cat.get("version", "1.0")
    prev = rs.cat.get("derived", {})
    if prev.get("version") == version:                              # a rebuild: keep the base of this version
        base = prev.get("base", {})
    else:                                                           # a new version: compare with the last release
        base = dict(version=prev.get("version"), campaigns=prev.get("campaigns", []), products=prev.get("products", {}))
    old = base.get("products", {})
    changes = dict(version=version, previous_version=base.get("version"),
                   campaigns_new=[c for c in rs.camps if c not in base.get("campaigns", [])],
                   skipped={c: rs.cat["campaigns"][c]["skipped"] for c in rs.camps},
                   products_changed=sorted(p for p in products if old.get(p) != products[p]),
                   products_removed=sorted(p for p in old if p not in products and p != "CHANGES.json"))
    write_file(os.path.join(rel, "CHANGES.json"), json.dumps(changes, indent=1))
    products["CHANGES.json"] = sha256(os.path.join(rel, "CHANGES.json"))
    cat = json.load(open(os.path.join(rel, "catalog.json")))
    if recompute_cutoffs or cutoffs_from or not cat.get("cutoffs"):
        cat["cutoffs"] = cut
    cat["derived"] = dict(version=version, base=base, built=time.strftime("%Y-%m-%d %H:%M:%S"),
                          engine_commit=MM.engine_commit(), campaigns=rs.camps,
                          comparators="none" if cdir is None else dict(      # the tables read, never a local path
                              directory=os.path.basename(os.path.normpath(cdir)),
                              tables={f"{m}/{t.replace(':', '_')}.tsv.gz": sha256(comparator_path(cdir, m, t))
                                      for m in COMPARATORS for t in coverage[m]}),
                          comparator_coverage={m: len(v) for m, v in coverage.items()},
                          canonical_tss=sha256(CANONICAL_TSS_FILE),
                          screens={s["src"]: dict(pairs_scored=int(len(s["rows"])), positives=s["pos_total"],
                                                  positives_in_window=int((s["labels"] == 1).sum())) for s in scr},
                          at_cutoff=at_cut, links=n_links,
                          bigInteract="not built: links/*.interact.gz is its input "
                                      "(bedToBigBed -as=links/interact.as -type=bed5+13)",
                          products=products)
    write_file(os.path.join(rel, "catalog.json"), json.dumps(cat, indent=1, default=str))
    print(f"derived: {rs.P:,} pairs, {rs.G:,} genes, {rs.R} readouts, {sum(n_links.values()):,} links; cutoffs "
          + ", ".join(f"{a} {cut[a]['undivided']:.4g} / {cut[a]['normalised']:.4g}" for a in ASSAYS)
          + f"; comparators {comparators}; {time.time() - t0:.0f} s")
    if cdir is None:
        print("note: comparators none -> EncodeRE2G and ABC are 'no call' everywhere; not a release build")
    return 0
