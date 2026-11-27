#!/usr/bin/env python3
"""tss_piece_lib.py -- the major-TSS rule of the data/anchors/ tables, shared by the predicted and the measured route so
the two cannot drift. Used by tss_piece_cache.py, tss_piece_measured.py and tss_piece_anchors.py.

  piece           a TSS cluster: a gene's sorted GENCODE v50 transcript 5' ends (data/gencode_v50_tssdefs.json.gz),
                  chained while consecutive ones are <= 384 bp apart, so their 384-bp windows [t-192, t+192) overlap or
                  touch. Genomic, so identical for every model and for both routes.
  representative  the MANE TSS if it lies in the piece's span [first-192, last+192), else the member nearest the piece's
                  midpoint (the lower one on a tie). Value-independent; the window of the piece's forward is centred on
                  it. A + strand member's even-width readout is [t-191, t+193), so a MANE exactly at last+192 lies
                  outside the span by this rule though one bp inside the readout.
  value           predicted: one forward at window_at(representative, L), read by score_eg.gene_scalar_fn on a gene
                  whose gencode_tss are the piece's members (region all-tss, log_scalar false, and the arm's own
                  tss_width, strand mask, inverse_transform and track_agg): the union of the members' 384-bp readout
                  bins, each bin counted once. Measured: FANTOM5 CTSS tags per million over the genomic span of exactly
                  those bins (bin_intervals), on the strand(s) the readout's tracks carry.
  choice          the argmax over pieces. All values <= 0 (all zero, or an all-negative Borzoi un-squash) -> the piece
                  holding MANE. Ties within 1e-3 of the top (relative) -> the tied piece holding MANE, else the tied
                  piece whose representative is nearest MANE (the lower one on a tie).
The anchor is the winning piece's representative; the attribution readout stays CAGE at that TSS (384 bp).

SCOPE. The tools serve the two benchmark screens in one pass: a K562 config (genes tagged gschwind, cell type k562) and
an NHA config (green, astrocytes), CAGE configs of the same model. Another cell type needs an entry in POOL and its
libraries in GROUPS; another screen, a tag in tss_piece_anchors.TAGS and its value and span columns in the cache.

FANTOM5. The measured route counts tags of ten FANTOM5 hg38 CTSS libraries (GROUPS), from the reprocessed
hg38_latest/basic files, each saved as <library>.hg38.ctss.bed.gz in one folder. The file names hold literal '%' signs,
written %25 in the URLs:
  https://fantom.gsc.riken.jp/5/datafiles/reprocessed/hg38_latest/basic/human.cell_line.hCAGE/
    CNhs11250  chronic%2520myelogenous%2520leukemia%2520cell%2520line%253aK562.CNhs11250.10454-106G4.hg38.nobarcode.ctss.bed.gz
    CNhs12334  chronic%2520myelogenous%2520leukemia%2520cell%2520line%253aK562%2520ENCODE%252c%2520biol_rep1.CNhs12334.10824-111C5.hg38.nobarcode.ctss.bed.gz
    CNhs12335  chronic%2520myelogenous%2520leukemia%2520cell%2520line%253aK562%2520ENCODE%252c%2520biol_rep2.CNhs12335.10825-111C6.hg38.nobarcode.ctss.bed.gz
    CNhs12336  chronic%2520myelogenous%2520leukemia%2520cell%2520line%253aK562%2520ENCODE%252c%2520biol_rep3.CNhs12336.10826-111C7.hg38.nobarcode.ctss.bed.gz
  https://fantom.gsc.riken.jp/5/datafiles/reprocessed/hg38_latest/basic/human.primary_cell.hCAGE/
    CNhs10864  Astrocyte%2520-%2520cerebral%2520cortex%252c%2520donor1.CNhs10864.11235-116D2.hg38.nobarcode.ctss.bed.gz
    CNhs11960  Astrocyte%2520-%2520cerebral%2520cortex%252c%2520donor2.CNhs11960.11316-117D2.hg38.nobarcode.ctss.bed.gz
    CNhs12005  Astrocyte%2520-%2520cerebral%2520cortex%252c%2520donor3.CNhs12005.11392-118C6.hg38.nobarcode.ctss.bed.gz
    CNhs11321  Astrocyte%2520-%2520cerebellum%252c%2520donor1.CNhs11321.11500-119F6.hg38.nobarcode.ctss.bed.gz
    CNhs12081  Astrocyte%2520-%2520cerebellum%252c%2520donor2.CNhs12081.11580-120F5.hg38.nobarcode.ctss.bed.gz
    CNhs12117  Astrocyte%2520-%2520cerebellum%252c%2520donor3.CNhs12117.11661-122F5.hg38.nobarcode.ctss.bed.gz
"""
import collections
import dataclasses
import gzip
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import score  # noqa: E402,F401  registers every add-on, as a score.py run does
import score_eg as S  # noqa: E402

BP, HALF = 384, 192
NEAR_TIE = 1e-3
CELLS = ("k562", "astrocytes")
#: library groups per cell type; a cell type's measured value is the mean of its groups' means
POOL = {"k562": ("k562_fantom", "k562_encode"), "astrocytes": ("astro_cortex", "astro_cerebellum")}
GROUPS = {"k562_fantom": ["CNhs11250"], "k562_encode": ["CNhs12334", "CNhs12335", "CNhs12336"],
          "astro_cortex": ["CNhs10864", "CNhs11960", "CNhs12005"],
          "astro_cerebellum": ["CNhs11321", "CNhs12081", "CNhs12117"]}


def make_pieces(tss) -> list:
    """Sorted unique TSSs -> list of member lists; consecutive TSSs <= 384 bp apart chain into one piece."""
    ts = sorted(set(int(t) for t in tss))
    out = [[ts[0]]]
    for t in ts[1:]:
        if t - out[-1][-1] <= BP:
            out[-1].append(t)
        else:
            out.append([t])
    return out


def representative(members, mane: int) -> int:
    if members[0] - HALF <= mane < members[-1] + HALF:
        return int(mane)
    mid = (members[0] + members[-1]) / 2
    return min(members, key=lambda t: (abs(t - mid), t))


def mane_piece(reps, pieces, mane: int) -> int:
    """The piece holding MANE; if none does, the one whose representative is nearest MANE (lower on a tie)."""
    for i, p in enumerate(pieces):
        if p[0] - HALF <= mane < p[-1] + HALF:
            return i
    return min(range(len(pieces)), key=lambda i: (abs(reps[i] - mane), reps[i]))


def choose(vals, reps, pieces, mane: int):
    """(winning piece index, flags). vals: one finite value per piece; flags: fallback (all <= 0), exact_tie,
    near_tie."""
    v = np.asarray(vals, dtype=np.float64)
    if not np.isfinite(v).all():
        raise SystemExit(f"non-finite piece value: {vals}")
    mp = mane_piece(reps, pieces, mane)
    top = float(v.max())
    if top <= 0.0:
        return mp, {"fallback": True, "exact_tie": False, "near_tie": False}
    exact = int((v == top).sum()) > 1
    tied = [i for i in range(len(v)) if v[i] >= top - NEAR_TIE * abs(top)]
    if len(tied) == 1:
        return tied[0], {"fallback": False, "exact_tie": False, "near_tie": False}
    win = mp if mp in tied else min(tied, key=lambda i: (abs(reps[i] - mane), reps[i]))
    return win, {"fallback": False, "exact_tie": exact, "near_tie": True}


def bin_intervals(bins, w, meta):
    """Genomic half-open spans of a set of output bins, adjacent bins merged."""
    out = []
    for b in sorted(bins):
        lo = w.start + (meta.crop_bins + b) * meta.bin_size
        hi = lo + meta.bin_size
        if out and out[-1][1] == lo:
            out[-1] = (out[-1][0], hi)
        else:
            out.append((lo, hi))
    return out


def arm_theta(base: dict, cell: str) -> dict:
    """The arm's own theta read as a piece readout for `cell`: region all-tss, un-logged."""
    th = dict(base, region="all-tss", log_scalar=False, assay="cage", cell_type=cell, anchor="single-tss",
              tss_major=False, tss_major_assay=None, tss_major_cell_type=None)
    S.validate(th)
    return th


def used_strands(rho, gene_strand: str):
    """The strand the readout's tracks carry for this gene, as gene_scalar_fn selects them: the gene's own strand
    when the strand mask keeps a track of it, else 'both' (mask off, or unstranded tracks only)."""
    return gene_strand if rho.strand_mask_on and gene_strand in rho.track_strands else "both"


def piece_gene(gene, members):
    return dataclasses.replace(gene, gencode_tss=tuple(members))


def piece_spans(gene, members, rep, base_theta, cell, meta):
    """(window, bins, intervals, strand, theta, rho, piece gene) of a piece for a cell type: the one span definition,
    read by the predicted cache's forward and counted by the measured route. No model is needed."""
    th = arm_theta(base_theta, cell)
    rho = S.resolve(th, meta)
    w = S.window_at(rep, meta.seq_len)
    gp = piece_gene(gene, members)
    bins = S.readout_bins(gp, w, th, meta)
    return w, bins, bin_intervals(bins, w, meta), used_strands(rho, gene.strand), th, rho, gp


def ivs_text(ivs) -> str:
    return ",".join(f"{lo}-{hi}" for lo, hi in ivs)


def ivs_parse(txt: str):
    return [tuple(int(x) for x in p.split("-")) for p in txt.split(",") if p]


def pin_fp32():
    if os.environ.get("SCORE_EG_AG_PRECISION"):
        raise SystemExit("SCORE_EG_AG_PRECISION is set: this cache is fp32 only")
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return {"tf32_pinned_off": True, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}


def tf32_flags():
    """The TF32 switches as they stand NOW (call after every backend is built: a backend may set them)."""
    import torch
    return {"cudnn.allow_tf32": torch.backends.cudnn.allow_tf32,
            "cuda.matmul.allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision()}


def screen_genes(config: str):
    """(theta, {gene id: Gene}) of a config's screen."""
    th = S.fill_defaults(S.load_config(config))
    S.validate(th)
    out = {}
    for _e, g in S.load_screen(th):
        out.setdefault(g.gid, g)
    return th, out


class Lib:
    """One FANTOM5 CTSS library: tag positions and cumulative counts per (chromosome, strand)."""

    def __init__(self, path):
        cols = collections.defaultdict(lambda: ([], []))
        with gzip.open(path, "rt") as fh:
            for line in fh:
                chrom, start, _end, _name, count, strand = line.split("\t")
                pos, cnt = cols[(chrom, strand.rstrip("\n"))]
                pos.append(int(start))
                cnt.append(float(count))
        self.total = 0.0
        self.idx = {}
        for key, (pos, cnt) in cols.items():
            pos, cnt = np.array(pos, dtype=np.int64), np.array(cnt, dtype=np.float64)
            o = np.argsort(pos, kind="stable")
            self.idx[key] = (pos[o], np.concatenate([[0.0], np.cumsum(cnt[o])]))
            self.total += float(cnt.sum())

    def tags(self, chrom, start, end, strand=None):
        """Tags per million of the library's total in [start, end) on one strand, or on both."""
        tot = 0.0
        for st in (["+", "-"] if strand is None else [strand]):
            if (chrom, st) not in self.idx:
                continue
            pos, cum = self.idx[(chrom, st)]
            i, j = np.searchsorted(pos, start, "left"), np.searchsorted(pos, end, "left")
            tot += cum[j] - cum[i]
        return tot * 1e6 / self.total


def load_libs(ctss_dir):
    return {lib: Lib(os.path.join(ctss_dir, f"{lib}.hg38.ctss.bed.gz")) for g in GROUPS.values() for lib in g}


def pool_libs(per_lib: dict, cell: str) -> float:
    """per_lib: library -> CPM. Mean within each group, then the mean of the cell's two groups."""
    return float(np.mean([np.mean([per_lib[lib] for lib in GROUPS[g]]) for g in POOL[cell]]))
