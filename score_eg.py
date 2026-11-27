#!/usr/bin/env python3
"""
Run one enhancer-gene scoring experiment.

An enhancer-gene score is not a number a trunk emits: it is an algorithm
with 42 parameters wrapped around a sequence-to-function model, and this
file is that algorithm. Every procedure carries the name it has in the
paper's pseudocode, and a `# A.<n>` comment marks the pseudocode line a
statement implements. It emits per-pair scores; `scripts/evaluate.py`
evaluates them.

    python3 score_eg.py --self-test
    python3 score_eg.py --config <cfg> --print-config
    python3 score_eg.py --config <cfg> --out scores.tsv

One process scores one (screen, model, method): a trunk occupies the
whole accelerator, so experiments are queued rather than interleaved.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import numbers
import os
import sys
import time
from dataclasses import dataclass, field, fields as _dc_fields
from types import SimpleNamespace
from functools import lru_cache
from typing import (Any, Callable, Dict, FrozenSet, Iterable, List, Optional,
                    Sequence, Tuple)

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))

ABSENT = None      # an enhancer that falls outside the input window
LOG_EPS = 1e-6     # guards log(0) in log(total + pseudocount + eps)

#: (shard_index, n_shards), set by `--shard i/n`. Deliberately not a
#: Param and not part of the cache key: which device computed a row is a
#: runtime fact, not a property of the score. (0, 1) is the unsharded run.
SHARD: Tuple[int, int] = (0, 1)

#: Gene IDs to score, set by `--only-genes A,B`; `None` scores the whole
#: cohort. A gene scored on its own gets the rows a full run gives it: a
#: score is a pure function of (gene, enhancer, theta), because
#: `normalise = global` divides by the mean of the gene's OWN map, never
#: by a cohort-wide statistic, and `distance_to_tss` reads the screen's
#: own TSS column. `i` stays the GLOBAL gene rank, so the rows keep the
#: full run's order.
ONLY_GENES: Optional[FrozenSet[str]] = None

#: With `--ism-draws PATH`, the raw per-shuffle signed differences
#: accumulate here and are written at the end of the run; `None` records
#: nothing. They let every `ism_statistic` and `ism_inner_mean` be
#: recomputed without another ISM run.
ISM_DRAWS: Optional[List[Dict[str, Any]]] = None

#: The add-ons a launcher imported beyond its own (`score.py --addon`), in
#: order. A fact about the run, like SHARD, not a Param: the manifest
#: records them as runtime.addons, so the run can be repeated with them.
ADDONS: List[str] = []

# Under a reverse-complement augmentation, output bin b is genomic bin (n_bins - 1 - b) and the '+' tracks
# carry the '-' strand: the gene's readout is read mirrored, on the opposite strand's tracks (calico's
# `gene_slice = target_length - gene_slice - 1` plus the swapped strand mask). `frame_for` is the only
# place an augmentation becomes a readout frame, and the frame guard enforces it.


# ============================================================================
# 1. The parameter schema
# ============================================================================

@dataclass(frozen=True)
class Param:
    """One parameter: its legal values, default and how it is read."""
    choices: Optional[Tuple[Any, ...]]  # None => free-form; see kind
    default: Any
    kind: str = "choice"                # choice int float bool set dict
    members: Tuple[str, ...] = ()       # kind set: members; kind dict: keys
    note: str = ""                      # prose for the reader


#: Quantities the algorithm admits but no reported run varied, pinned at
#: the value those runs used, which is not always the nominal default:
#: pinning `precision_policy` at `native` would fail the backend guards.
FROZEN_BIN_AGG = "sum"                       # every paper sums them
FROZEN_ATTENTION_AGGREGATION = "mean-heads-layers"  # Avsec 2021's mean
FROZEN_ATTENTION_QUERY_WIDTH = None          # follows tss_width
FROZEN_ISM_DRAW_SCOPE = "per-pair"           # every pair draws its own
FROZEN_PRECISION_POLICY = "port"             # never native weights
FROZEN_REPLICATE_AGGREGATION = "score-mean"  # scores, not predictions
FROZEN_USE_TF_GAMMA = True                   # the port's own default
FROZEN_PSEUDOCOUNT = 0.0                     # the Borzoi default
FROZEN_MAP_PRECISION = "float32"             # fp16 is a null
FROZEN_ISM_WINDOW_MODE = "center"            # Avsec 2021's reading


PARAMS: Dict[str, Param] = {
    # ---- model -------------------------------------------------------------
    "model": Param(("enformer", "borzoi", "alphagenome"), "enformer"),
    "replicates": Param((1, 4), 1, kind="int"),
    "screen": Param(("fulco2019", "flowfish-plus", "gasperini2019",
                     "gasperini2019-linder", "gschwind",
                     # the Linder et al. (2025) authors' own tables, loaded
                     # as shipped (inputs/linder2025-authors/README.md)
                     "flowfish-plus-authors", "gasperini2019-linder-authors"),
                    "gschwind"),
    # `linder2025` is not a GENCODE release: it is the gene annotation the
    # Linder et al. (2025) authors supplied with their tables, registered as
    # its own release because it is not a subset of v41. Only the *-authors
    # screens are meant to run under it.
    "gencode": Param(("v32", "v41", "v46", "v50", "linder2025"), "v50"),
    "anchor": Param(("single-tss", "each-tss", "gene-midpoint",
                     "enhancer", "enhancer-tss-midpoint"), "single-tss"),
    "tss_major": Param((True, False), False, kind="bool"),
    "tss_major_assay": Param(("cage", "procap"), None),
    "tss_major_cell_type": Param(
        ("k562", "all"), None,
        note="which cell type's predicted assay DEFINES the major TSS, "
             "as distinct from which one is READ OUT. Null follows "
             "`cell_type`, which is right whenever the two coincide. "
             "They do not coincide for the cell-type-agnostic arm: "
             "there the readout widens to all 638 CAGE tracks while "
             "the gene's TSS stays the argmax of predicted K562 CAGE. "
             "Conflating the two would move the anchor as well as the "
             "readout, and that arm measures the cost of widening the "
             "readout only if everything else is held fixed."),
    "exon_source": Param(
        ("all-transcripts", "basic-nort"), "all-transcripts",
        note="WHICH transcripts contribute exons to the merged union "
             "that `region = exons` reads and `EXON-CENTROID` anchors "
             "on. `all-transcripts` takes every `exon` line of the "
             "release; `basic-nort` takes only the basic / "
             "no-read-through subset that the Borzoi release fetches "
             "for gene scoring, which is about half the exon records "
             "of the release."),
    "pair_filters": Param(None, {}, kind="dict",
                          members=("require_gene_in_annotation",
                                   "max_tss_distance", "min_tss_distance",
                                   "min_elements_per_gene")),
    "out_of_window": Param(("zero", "drop"), "zero"),

    # ---- gene readout ------------------------------------------------------
    "inverse_transform": Param((True, False), False, kind="bool"),
    # `multi` is the four-assay K562 promoter readout: CAGE, DNase,
    # H3K4me3 and RNAPII (see ENFORMER_MULTI_GROUPS).
    "assay": Param(("cage", "rnaseq", "procap", "multi"), "cage"),
    "cell_type": Param(
        ("k562", "all", "not-k562",
         "k562-cnhs11250", "k562-encode",
         # The ten random-2-sample draws, for Enformer and Borzoi: the same
         # FANTOM samples on both (BORZOI_CAGE_RAND2_ORDINALS).
         *(f"rand2-s{i}" for i in range(10)),
         # The ten random-1-sample draws, AlphaGenome only; one sample for the
         # reason given at ALPHAGENOME_CAGE_RAND1_ORDINALS.
         *(f"rand1-s{i}" for i in range(10))), "k562",
        note="names a TRACK SET, not a biological sample: the resolver "
             "looks up (assay, cell_type) in ModelMeta.tracks. The two "
             "singleton K562 keys isolate one FANTOM library each, so "
             "that a single-track readout is a configuration rather "
             "than a separate script."),
    "strand_mask": Param(("auto", "on", "off"), "auto"),
    "region": Param(
        ("tss", "all-tss", "exons"), "tss",
        note="`tss` reads tss_width bp at ONE anchor bin. `all-tss` "
             "reads the same window at EVERY annotated TSS that the "
             "model predicts, de-duplicated: the readout half of what "
             "`anchor = each-tss` does, without re-anchoring the input "
             "window, so it costs one pass instead of one per TSS. "
             "`exons` reads the mature transcript body."),
    "tss_width": Param(
        (128, 256, 384, 640), None, kind="int",
        note="Avsec 2021 reads THREE adjacent bins, so 384 is the "
             "paper's value for Enformer. 128, a single bin, is "
             "included because the attention arm's query width is "
             "genuinely ambiguous in the text: 'CAGE at TSS' names a "
             "3-bin READOUT, and whether the attention query is "
             "correspondingly 3 tokens wide or 1 is never stated."),
    "readout_anchor": Param(
        ("window-centre", "gene-tss"), "window-centre",
        note="WHERE the `region = tss` readout is placed. READOUT-BINS "
             "defines it positionally, at BIN-OF(centre of w), so it "
             "follows the anchor. That is invisible while the anchor "
             "is gene-derived -- single-tss, each-tss and gene-midpoint "
             "all centre on a gene feature -- and it breaks for the "
             "two pair-derived anchors: at `anchor = enhancer` the "
             "readout lands on the enhancer and the score stops "
             "depending on the gene at all, and at "
             "`anchor = enhancer-tss-midpoint` it lands on neither "
             "feature. `gene-tss` pins the readout to the gene's own "
             "TSS, so the anchor moves the window alone. A no-op for "
             "`single-tss` without `tss_major`, where the window "
             "centre IS the gene's given TSS."),
    "bin_overlap": Param(
        ("any", "majority", "fractional", "fixed"), "any",
        note="how a bp interval maps onto a coarse grid. The first "
             "three follow the element and so vary with grid phase: a "
             "2 kb window on Enformer's 128 bp grid covers 16 or 17 "
             "tokens under `any` and 15 or 16 under `majority`, while "
             "`fractional` is phase-independent by interpolating "
             "15.625 tokens rather than by fixing a count. `fixed` is "
             "the fourth reading -- whole token values AND a constant "
             "count -- taking round(width / grid) tokens around the "
             "token that holds the element's midpoint."),
    "track_agg": Param(("sum", "mean", "max"), "mean"),
    "log_scalar": Param((True, False), True, kind="bool"),
    "method": Param(("gradient", "ism", "attention"), "gradient"),
    "mean_subtract": Param((True, False), True, kind="bool"),
    "bin_abs_order": Param(
        ("after", "before"), "after",
        note="where |.| falls relative to the readout-bin sum, for "
             "gradients only. Avsec 2021: \"'CAGE at TSS' always means "
             "summing the absolute gradient values from three adjacent "
             "bins\" -- word order says abs-then-sum (`before`), "
             "while \"as is also done in gene-focused model "
             "evaluation\", where the 3-bin sum is over PREDICTIONS, "
             "says sum-then-abs (`after`). `before` costs one backward "
             "pass per bin."),
    "track_abs_order": Param(
        ("after", "before"), "after",
        note="where |.| falls relative to the CROSS-TRACK reduction, "
             "the exact analogue of `bin_abs_order` one axis over. "
             "`after` scores |mean_P mean_T d_T|: the tracks are "
             "averaged into one gene scalar and the difference is "
             "taken once. `before` scores mean_T |mean_P d_T|, so each "
             "track gets its own signed difference and absolute value "
             "before the average, and tracks that respond in OPPOSITE "
             "directions reinforce instead of cancelling. The two "
             "coincide for a single track. Implemented for "
             "`method = ism` only: the per-track readout returns a "
             "vector, which the gradient arm cannot differentiate."),
    "tta_abs_order": Param(
        ("before", "after"), "before",
        note="where |.| falls relative to the TEST-TIME-AUGMENTATION "
             "mean, the third instance of the `bin_abs_order` question "
             "and the one the Linder 2025 Borzoi arm forces. `before` "
             "absolutises each augmentation's map inside REDUCE-PAIR "
             "and averages the resulting SCALARS in COMBINE, "
             "mean_a |M_a|; `after` averages the signed MAPS first and "
             "absolutises once, |mean_a M_a|. Linder 2025 ran the "
             "second: the released gradient runner accumulates the "
             "forward and reverse-complement gradients into one array, "
             "and the absolute value only arrives in the benchmark "
             "script. The two differ wherever an orientation flips the "
             "sign of a nucleotide's gradient, which is exactly where "
             "the signal is weak. Free: the maps are unchanged, so "
             "this is not in GPU-SUBSET."),
    "replicate_abs_order": Param(
        ("before", "after"), "after",
        note="where |.| falls relative to the REPLICATE mean, the "
             "fourth instance of the `bin_abs_order` question and the "
             "one Linder 2025's Fig 4c,d turns on. `before` scores "
             "each replicate and averages the scalars, which is "
             "`replicate_aggregation = score-mean`; `after` averages "
             "the signed MAPS across replicates and absolutises once. "
             "Linder ran `after`: the aggregation notebook sums the "
             "per-replicate gradient maps and divides by the replicate "
             "count, and |.| only arrives later in the benchmark "
             "script. Unlike the other three this one has a MECHANISM "
             "for its direction -- averaging signed maps cancels "
             "replicate-specific noise and leaves the shared signal, "
             "so the enhancer numerator sharpens against the whole-map "
             "normaliser. Inert at `replicates = 1`, where it warns "
             "rather than refusing. Free: the per-replicate maps are "
             "cached either way."),
    "abs_map": Param((True, False), True, kind="bool"),
    # `global`, the map mean, is the only divisor any published protocol
    # uses. The rest are the DIVISOR_KINDS ladder, legal so that an arm can
    # be run at one directly.
    "normalise": Param(("global", "none", "median", "trim99", "rms", "std",
                        "p90", "p95", "p99", "p999", "max"), "global"),
    "enh_agg": Param(("sum", "mean", "max", "gaussian", "point"), "sum"),
    # The gaussian and the flat-window families are matched on width, so
    # that `enh_agg` tests kernel SHAPE rather than width. A flat window of
    # full width W has standard deviation W/sqrt(12); a gaussian truncated
    # at t*sigma has sigma*c(t), with c(2) = 0.880. Equating the two at
    # t = 2 gives sigma = W/3.047, the sigmas paired with W = 500, 1000,
    # 2000 and 3000.
    "enh_span": Param((500, 1000, 2000, 3000), None, kind="int"),
    "gaussian_sigma": Param((147, 164, 250, 268, 293, 300, 329, 375, 535, 586,
                             657, 878, 985, 1070, 1605), None, kind="int"),
    "gaussian_truncate": Param((1, 2, 3, 4), None, kind="int"),

    # ---- in silico mutagenesis --------------------------------------------
    # 2048 is what Linder 2025 ran (its ISM runners pass
    # `--window_size 2048`); the paper says "a 2 kb window".
    "ism_window": Param((500, 1000, 2000, 2048, 3000, 4000), 2000, kind="int"),
    "ism_mode": Param(
        ("random-probs", "zero-replace", "random-replace",
         "genomic-replace", "mononuc-shuffle", "dinuc-shuffle",
         "eulerian-dinuc-shuffle"), "dinuc-shuffle",
        note="Avsec 2021 says `random-replace` -- \"the 2-kb enhancer "
             "sequence was replaced by a random sequence\" -- and that "
             "literal reading stands. `random-probs` replaces the "
             "channel VALUES rather than the sequence, which is "
             "off-manifold. The modes differ mainly in draw noise "
             "rather than in which one is right. See PERTURB."),
    # The draws NEST: `stable_seed` keys on (gene, enhancer) and not on
    # the draw index, so the first four draws of P = 10 are byte-identical
    # to P = 4, and a ladder measures lift against P without recomputing
    # anything; hence a ladder rather than a free value. Powers of two plus
    # the published 10 and its half, so that topping a five-draw run up by
    # five more lands on 10.
    "ism_shuffles": Param((1, 2, 4, 5, 8, 10, 16, 32, 64), 10, kind="int"),
    "ism_statistic": Param(("abs_mean_diff", "abs_diff", "abs_mean_rel_diff",
                            "rel_abs_diff"), "abs_mean_diff"),
    "ism_inner_mean": Param(
        None, (), kind="set", members=("tss", "strand", "replicate"),
        note="signed averaging BEFORE the absolute value"),

    # ---- combining ---------------------------------------------------------
    "anchor_agg": Param(("mean", "max", "sum"), None),
    "tta": Param(
        ("none", "rc", "shift", "rc+shift", "avsec8"), "none",
        note="the first four are DETERMINISTIC enumerations, identical "
             "for every input sequence: {rc?} x {-k, 0, +k}. `avsec8` "
             "is Avsec 2021's own test-time augmentation and the only "
             "value that is RANDOM: eight i.i.d. draws of "
             "(shift ~ U{-k..k}, rc ~ Bern(1/2)) per input sequence, "
             "seeded from (`seed`, gene) so that the draw is a pure "
             "function of the gene. See AVSEC8_N for the quotation and "
             "`avsec8_seed` for why the seed is derived rather than "
             "streamed."),
    "seed": Param(None, 0, kind="int"),

    # 43 = 128/3 samples Enformer's 128 bp bin at even thirds. Legal because
    # averaging over bin phase, the shifts' stated purpose, needs more than
    # Avsec's 3 bp (2.3% of a bin); an arm using it tests a proposal.
    "tta_shift_bp": Param(
        (1, 2, 3, 43), None, kind="int",
        note="1-3 are Avsec 2021's stated TTA range; 43 = 128/3 is the "
             "bin-thirds offset, unstated in Karollus 2023 and larger "
             "than Avsec allows."),
}

RELATIVE_STATISTICS = ("abs_mean_rel_diff", "rel_abs_diff")

#: Readout scheme: assay and region are ONE axis, not two independent
#: ones. Two of their four cells are biologically meaningless:
#: CAGE@exons measures 5'-cap initiation over a body that has no cap,
#: and RNA-seq@TSS measures steady-state abundance in a 384 bp window
#: that is mostly first exon by accident. All three reproduced papers
#: keep the pairing (Avsec 2021 cage@tss; Linder 2025 and Avsec 2026
#: rnaseq@exons).
#:
#: Enforced only under `_protocol: unified-t1`: a reproduction protocol
#: must stay free to mirror its paper, whatever that paper read.
READOUT_SCHEMES: Dict[str, str] = {
    "cage": "tss",       # 5' cap initiation -> the TSS window
    "procap": "tss",     # nascent 5' initiation -> the TSS window
    "rnaseq": "exons",   # steady-state abundance -> the transcript body
    "multi": "tss",      # four promoter-proximal assays -> TSS window
}

#: Regions that are a TSS readout, interchangeable under
#: `READOUT_SCHEMES`: `all-tss` is `tss` at every annotated TSS, which
#: changes HOW MUCH of the promoter is summed, not WHICH biology is read.
TSS_REGIONS = ("tss", "all-tss")


# ============================================================================
# 2. Model metadata
# ============================================================================

@dataclass(frozen=True)
class ModelMeta:
    """One trunk's fixed geometry and its track inventory: properties of
    the released model, not of a configuration. `resolve` reads them."""
    name: str
    seq_len: int
    bin_size: int
    n_bins: int
    has_attention: bool
    scalar_is_squashed: bool          # => inverse_transform is meaningful
    transform_generation: str         # "old" | "new" | "none"
    log_base: str                     # "e" | "2" | "none"
    has_strand_column: bool
    # (assay, cell_type) -> the tracks that readout reads
    tracks: Dict[Tuple[str, str], Tuple[int, ...]]
    #: Strand per track, keyed by the SAME integers that appear in
    #: `tracks`. Safe only while those are absolute head indices (Enformer,
    #: Borzoi); a backend that numbers each set's columns 0..n-1 needs
    #: `track_strand_by_set`.
    track_strand: Dict[int, str] = field(default_factory=dict)
    #: (assay, cell_type) -> {track -> strand}, taking precedence over
    #: `track_strand` for that set. AlphaGenome needs it: its sets are
    #: positional, so position 1 is '-' in its CAGE set and '+' in its
    #: RNA-seq set, and one flat map cannot hold both.
    track_strand_by_set: Dict[Tuple[str, str], Dict[int, str]] = field(
        default_factory=dict)
    # (assay, cell_type) -> (scale, exponent, clip_soft)
    transform_constants: Dict[
        Tuple[str, str], Tuple[float, float, Optional[float]]] = field(
            default_factory=dict)
    #: bp per attention token, where it is not the output bin (None).
    #: `attention_map` reads a token as an output bin, so `validate`
    #: refuses method=attention on any other grid.
    attention_bp: Optional[int] = None

    def __post_init__(self) -> None:
        # A wrong geometry or a misspelt formula name would otherwise
        # select another grid or the other un-squash formula, silently.
        n_in = self.seq_len // self.bin_size
        if not 0 < self.n_bins <= n_in or (n_in - self.n_bins) % 2:
            raise ValueError(
                f"{self.name}: {self.n_bins} output bins cannot sit centred "
                f"in {n_in} input bins of {self.bin_size} bp")
        if self.transform_generation not in ("old", "new", "none"):
            raise ValueError(f"{self.name}: transform_generation "
                             f"{self.transform_generation!r} is not old, new or none")
        if self.log_base not in ("e", "2", "none"):
            raise ValueError(f"{self.name}: log_base {self.log_base!r} is "
                             "not 'e', '2' or 'none'")
        # '.' marks an unstranded track; stored as None, which the strand
        # mask keeps for a gene on either strand (a '.' would keep it for none)
        for strands in (self.track_strand, *self.track_strand_by_set.values()):
            bad = {t: s for t, s in strands.items()
                   if s not in ("+", "-", ".", None)}
            if bad:
                raise ValueError(f"{self.name}: a track's strand is '+', '-' "
                                 f"or '.' (unstranded), got {bad}")
            strands.update({t: None for t, s in strands.items() if s == "."})

    @property
    def crop_bins(self) -> int:
        """Bins trimmed from each side of the prediction: the offset
        between the input-bin and the output-bin grid, because these
        models predict only the CENTRE of their input. Enformer discards
        (1536-896)/2 = 320 bins = 40,960 bp per side; Borzoi's crop
        depends on its parameter file (BORZOI_META); AlphaGenome
        discards nothing.

        Confusing the two grids reads the target signal a crop width
        away from where it belongs, silently, because the wrong index
        is still in range. See `bin_of`.
        """
        return (self.seq_len // self.bin_size - self.n_bins) // 2


# Enformer: 196,608 bp in, 896 x 128 bp bins out, 5,313 human tracks.
# CAGE:K562 is two unstranded outputs: 4828 is the library CNhs11250,
# and 5111 is the ENCODE replicate group CNhs12334 + 12335 + 12336
# collapsed into one output. Basenji2 targets carry no strand column.
ENFORMER_META = ModelMeta(
    name="enformer", seq_len=196_608, bin_size=128, n_bins=896,
    has_attention=True, scalar_is_squashed=True, transform_generation="none",
    log_base="e", has_strand_column=False,
    tracks={("cage", "k562"): (4828, 5111),
            ("cage", "all"): tuple(range(4675, 5313)),
            # The CAGE block minus K562's own two: every other cell
            # type, 636 tracks, the pool the rand2-s* draws come from.
            # Unlike `all`, it does not average K562 in with the rest.
            ("cage", "not-k562"): tuple(
                i for i in range(4675, 5313) if i not in (4828, 5111)),
            # ---- the multi-assay K562 promoter readout -----------------
            # Four assays, 26 tracks, declared as ONE set so `resolve`
            # hands the backend every index it must compute; the
            # per-assay split is ENFORMER_MULTI_GROUPS. No H3K27ac:
            # Enformer carries 229 H3K27ac tracks and none for K562, so
            # the canonical active-promoter mark is a gap in the
            # model's coverage, not a choice.
            ("multi", "k562"): (
                4828, 5111,                                    # CAGE     x2
                33, 34, 35, 121, 122, 123, 625,                # DNase    x7
                701, 1210, 1387, 3507,                         # H3K4me3  x4
                952, 979, 1341, 1364, 1367, 1427, 1428, 1429,  # RNAPII  x13
                1542, 2331, 2442, 2631, 2664),
            # The two K562 outputs read separately. Summing both is
            # the correct reading of Avsec 2021; these keys exist to
            # measure that choice. Named for what they are: one
            # library, and three libraries collapsed into a single
            # output, not two replicates of one thing.
            ("cage", "k562-cnhs11250"): (4828,),
            ("cage", "k562-encode"): (5111,),
            # The random-2-track cell-type-agnostic control.
            # `cell_type: all` moves two things at once: 2 K562-specific
            # tracks become 638 tracks of every cell type. These draws
            # hold the COUNT at 2 and vary only specificity. Ten draws
            # give a null BAND rather than a point, because one random
            # pair could land on a K562-like cell by luck.
            #
            # Drawn once with numpy default_rng(20260816) over
            # range(4675, 5313), excluding K562's own 4828 and 5111,
            # without replacement, all ten distinct. Literals rather
            # than a draw at import, because a future numpy may change
            # the generator's stream.
            ("cage", "rand2-s0"): (4711, 4762),
            ("cage", "rand2-s1"): (4745, 5185),
            ("cage", "rand2-s2"): (5144, 5251),
            ("cage", "rand2-s3"): (5018, 5112),
            ("cage", "rand2-s4"): (4927, 5073),
            ("cage", "rand2-s5"): (4800, 4948),
            ("cage", "rand2-s6"): (4875, 5198),
            ("cage", "rand2-s7"): (4820, 5245),
            ("cage", "rand2-s8"): (4709, 5129),
            ("cage", "rand2-s9"): (4975, 5032)},
)

# Borzoi: 524,288 bp in, 32 bp bins, 16,352 bins out, 7,611 human
# tracks. Manuscript weights, hence the OLD transform: y^0.75, residual
# sqrt above 384, then a scale factor.
#
# n_bins is 16,352, not the 6,144 usually quoted. Borzoi TRAINS with
# `Cropping1D(5120)`, giving 6,144 output bins, the number in the paper
# and the default of every PyTorch port; but both CRISPRi runners pass
# `params_pred.json`, whose trunk crops 16 bins, giving 16,384 - 32 =
# 16,352 bins = 523,264 bp. So the benchmark reads a gene's exon bins
# across nearly the whole input, and `crop_bins` is 16 (512 bp), not
# 5,120.
#
# ("rnaseq", "k562") is the 20 STRANDED RNA:K562 tracks, 10 +/- pairs,
# and not the 23 tracks whose description is `RNA:K562`: the runners'
# `--aggregate_tracks 10` cannot reshape the 3 unstranded + 10 sense =
# 13 targets baskerville's `targets_prep_strand()` makes of the 23,
# while the 20 collapse to exactly 10. A `+` gene therefore reads the 10
# sense tracks, and `track_agg = mean` over them is exactly
# `--aggregate_tracks 10`.

# ---- Borzoi's CAGE block: 1,276 tracks = 638 FANTOM samples x {+, -} ---
#
# The Borzoi twins of Enformer's three cell-type arms (two K562 CAGE
# samples, two random non-K562 samples, all 638), so splitting the
# cell-type effect into specificity and track count does not rest on
# one trunk. From the released targets table: CAGE is indices 0..1275,
# 638 stranded PAIRS laid out (2k, 2k+1) = (+, -), which the self-test
# asserts; all 1,276 share ONE transform (clip 768, clip_soft 384,
# scale 1.0, sum_stat sum), so ("cage", "k562")'s (1.0, 1.0, 384.0) is
# correct for EVERY CAGE set.
#
# Declaring the strands is load-bearing. GENE-SCALAR keeps a track
# whose strand is `None` for BOTH gene strands, so 1,276 tracks without
# their strands would silently make `strand_mask=auto` inert and average
# 1,276 tracks where the arm reads 638. With the mask on, k562 /
# rand2-s* / all read 2 / 2 / 638 tracks, exactly Enformer's counts.
BORZOI_CAGE_BLOCK: Tuple[int, ...] = tuple(range(1276))

#: Absolute track -> strand for the whole CAGE block, from the
#: (even, odd) = (+, -) rule. Merged UNDER the hand-written literals in
#: `track_strand`, so those stay the authority.
BORZOI_CAGE_STRAND: Dict[int, str] = {
    i: ("+" if i % 2 == 0 else "-") for i in BORZOI_CAGE_BLOCK}

#: K562's own two CAGE SAMPLES, as ordinals into the 638:
#: 153 = CNhs11250, 436 = CNhs12336.
BORZOI_CAGE_K562_ORDINALS: Tuple[int, int] = (153, 436)

#: The ten random-2-sample draws: the SAME ten samples Enformer uses, not
#: an independent redraw, so the two bands are paired by cell type and a
#: difference between them is a model difference.
#:
#: The two target files list the 638 samples in the same order by
#: `description` (not by `identifier`: 112 of those differ), so Enformer
#: index 4675 + k and Borzoi tracks (2k, 2k+1) are the same FANTOM
#: sample. The procedure and seed of ENFORMER_META's rand2-s*
#: (`default_rng(20260816)`, then ten times
#: `sorted(rng.choice(pool, 2, replace=False))` over the 636 non-K562
#: samples) therefore select these ordinals, and the self-test checks
#: that 4675 + k reproduces Enformer's ten literals.
BORZOI_CAGE_RAND2_ORDINALS: Dict[str, Tuple[int, int]] = {
    "rand2-s0": (36, 87), "rand2-s1": (70, 510), "rand2-s2": (469, 576),
    "rand2-s3": (343, 437), "rand2-s4": (252, 398), "rand2-s5": (125, 273),
    "rand2-s6": (200, 523), "rand2-s7": (145, 570), "rand2-s8": (34, 454),
    "rand2-s9": (300, 357),
}


def _borzoi_cage_tracks(ordinals: Sequence[int]) -> Tuple[int, ...]:
    """CAGE sample ordinals -> absolute tracks, both strands, ascending.

    Sample k is the pair (2k, 2k+1) = (+, -). BOTH strands are declared
    though `strand_mask=auto` reads one: a set holding only the sense
    strand would leave every '-' gene without its own strand's track.
    """
    out: List[int] = []
    for k in ordinals:
        if not 0 <= k < 638:
            raise ValueError(f"CAGE sample ordinal {k} is outside 0..637")
        out += [2 * k, 2 * k + 1]
    return tuple(sorted(out))


BORZOI_META = ModelMeta(
    name="borzoi", seq_len=524_288, bin_size=32, n_bins=16_352,
    has_attention=True, scalar_is_squashed=True, transform_generation="old",
    log_base="e", has_strand_column=True, attention_bp=128,
    tracks={("cage", "k562"): (306, 307, 872, 873),
            # 638 samples x 2 strands; `strand_mask=auto` reads the 638 that
            # Enformer's ("cage", "all") averages, one strand each.
            ("cage", "all"): BORZOI_CAGE_BLOCK,
            # The CAGE block minus K562's own two samples: 636 samples, 1,272
            # tracks, the pool the rand2-s* draws come from.
            ("cage", "not-k562"): _borzoi_cage_tracks(
                [k for k in range(638) if k not in BORZOI_CAGE_K562_ORDINALS]),
            # The ten random-2-sample draws: 4 tracks each, 2 read under the
            # strand mask; see BORZOI_CAGE_RAND2_ORDINALS.
            **{("cage", name): _borzoi_cage_tracks(ords)
               for name, ords in BORZOI_CAGE_RAND2_ORDINALS.items()},
            ("rnaseq", "k562"): (
                6122, 6123, 6124, 6125, 6126, 6127, 6128, 6129,
                6230, 6231, 6464, 6465, 7044, 7045, 7077, 7078,
                7263, 7264, 7390, 7391)},
    track_strand={
        **BORZOI_CAGE_STRAND,                 # by the (even, odd) rule
        306: "+", 307: "-", 872: "+", 873: "-",
        # RNA-seq, from the identifier suffix in the released targets table
        6122: "+", 6123: "-", 6124: "+", 6125: "-", 6126: "+",
        6127: "-", 6128: "+", 6129: "-", 6230: "+", 6231: "-",
        6464: "+", 6465: "-", 7044: "+", 7045: "-", 7077: "+",
        7078: "-", 7263: "+", 7264: "-", 7390: "+", 7391: "-"},
    transform_constants={("rnaseq", "k562"): (0.3, 0.75, 384.0),
                         # all 1,276 CAGE tracks share this transform
                         **{("cage", name): (1.0, 1.0, 384.0)
                            for name in ("k562", "all", "not-k562",
                                         *BORZOI_CAGE_RAND2_ORDINALS)}},
)

#: The per-assay split of ("multi", "k562"), in the order the manifest
#: records. The readout is u = sum_a log(E_a + eps) -- each assay logged
#: SEPARATELY, then summed -- so the grouping cannot be recovered from
#: the flat track tuple.
#:
#: The sum is over logs because the four assays sit on different
#: scales: CAGE is clip 384, scale 1, sum_stat sum, while DNase, H3K4me3
#: and RNAPII are clip 32, scale 2, sum_stat mean, and a raw sum or mean
#: over the 26 tracks follows whichever assay is numerically largest.
#: Summing logs makes the readout scale-free:
#:     du/dx = sum_a (dE_a/dx) / E_a
#: so each assay's gradient is normalised by its own level, and the score
#: measures whether the modalities AGREE about an enhancer. In linear
#: space it is the geometric mean of the four readouts; as one scalar it
#: costs one backward pass, not one per assay.
ENFORMER_MULTI_GROUPS: Tuple[Tuple[str, Tuple[int, ...]], ...] = (
    ("cage", (4828, 5111)),
    ("dnase", (33, 34, 35, 121, 122, 123, 625)),
    ("h3k4me3", (701, 1210, 1387, 3507)),
    ("rnapii", (952, 979, 1341, 1364, 1367, 1427, 1428, 1429,
                1542, 2331, 2442, 2631, 2664)),
)

#: (model, assay, cell_type) -> ((assay_name, n_tracks), ...), as
#: CONTIGUOUS SLICES of the declared track tuple, which is the
#: concatenation of the groups above in that order. Keyed on the model
#: as well, because the indices above are Enformer head positions.
#:
#: Sizes rather than absolute indices, because a backend may hand back
#: renumbered columns (`SyntheticBackend` maps every index to
#: `i % n_tracks`). Slicing is valid only while nothing removes tracks
#: between declaration and readout (Enformer has no strand column, and
#: `assay=multi` is refused on other trunks); the readout asserts the
#: sizes.
MULTI_GROUPS: Dict[Tuple[str, str, str], Tuple[Tuple[str, int], ...]] = {
    ("enformer", "multi", "k562"): tuple(
        (n, len(v)) for n, v in ENFORMER_MULTI_GROUPS),
}

# AlphaGenome: 1,048,576 bp in, RNA-seq at base resolution, targets not
# scaled.
#
# The indices here are POSITIONAL, not absolute, unlike Enformer's and
# Borzoi's: the RNA_SEQ head is 768 tracks at 1 bp over 1 Mb, 3.2 GB of
# output for a single forward pass, and ISM needs one pass per shuffled
# draw. So `backend_alphagenome.forward` returns ONLY the columns named
# here, in this order; the absolute head indices are the backend's
# ABSOLUTE_TRACKS, asserted to agree in length at construction.
#
# The five K562 RNA-seq tracks are the rows of AlphaGenome's own
# output metadata whose biosample_name is K562:
#
#   positional  absolute  assay               strand
#   0           119       polyA plus RNA-seq  +
#   1           120       total RNA-seq       +
#   2           390       polyA plus RNA-seq  -
#   3           391       total RNA-seq       -
#   4           571       polyA plus RNA-seq  .
#
# Position 4 is unstranded and absent from the strand map, so
# GENE-SCALAR keeps it for genes of either strand, as AlphaGenome's own
# `tidy_anndata(match_gene_strand=True)` does. A gene therefore reads
# THREE tracks, and `track_agg: mean` over them is what "the average
# predicted gene expression ... across K562 tracks" asks for.
#
# The other two K562 assays, from AlphaGenome's released metadata: CAGE
# 150 (+) / 423 (-) and PROCAP 2 (+) / 8 (-), each the only K562 rows of
# its head (640 CAGE, 128 PROCAP) and swapped by AlphaGenome's own
# `strand_reindexing` map. The +/- offset differs between heads (273
# for CAGE, 271 for RNA_SEQ), so strands are read, never inferred.

#: AlphaGenome's CAGE head is 640 channels of which 546 are real:
#: 273 (+) at 0-272 and their 273 (-) mirrors at 273-545. The other 94
#: are organism padding shared with the mouse head, so every set below
#: is built from ordinals, never from a raw slice. Sample k is the pair
#: (k, k+273), a CONSTANT OFFSET (checked over all 273 pairs of the
#: released metadata); Borzoi's (2k, 2k+1) would silently pair one
#: sample's '+' with another sample's '-'.
ALPHAGENOME_CAGE_N_SAMPLES: int = 273

#: K562's single CAGE sample as an ordinal: 150 (+), mirror 423 (-).
ALPHAGENOME_CAGE_K562_ORDINAL: int = 150

#: The ten random-1-sample draws, as ordinals into the 273. Size 1, not
#: 2, because AlphaGenome's K562 CAGE is one biological sample where
#: Enformer's and Borzoi's is two, and a draw must match the size of the
#: K562 anchor it is contrasted against.
#:
#: Same procedure and seed as the rand2-s* draws (size 1, over the 272
#: non-K562 ordinals), but NOT the same cell types: AlphaGenome's CAGE
#: panel is a different 273-sample FANTOM set, joinable to the other
#: panel only by name, and only 4 of the twenty samples Enformer and
#: Borzoi drew are in it. A gap between its band and theirs therefore
#: confounds "which cells were drawn" with "which trunk read them".
#:
#: Distinctness is checked in the self-test rather than guaranteed: ten
#: size-1 draws from 272 collide with about 15% probability.
ALPHAGENOME_CAGE_RAND1_ORDINALS: Dict[str, int] = {
    "rand1-s0": 15, "rand1-s1": 37, "rand1-s2": 41, "rand1-s3": 218,
    "rand1-s4": 30, "rand1-s5": 163, "rand1-s6": 247, "rand1-s7": 201,
    "rand1-s8": 136, "rand1-s9": 146,
}


def _alphagenome_cage_tracks(ordinals: Sequence[int]) -> Tuple[int, ...]:
    """CAGE ordinals -> absolute tracks: every k ascending, then every
    k + 273 (sample k is (k, k+273); both strands, as in
    `_borzoi_cage_tracks`). That is also plain ascending order, and
    `_alphagenome_cage_strands` depends on the '+'-then-'-' split.
    """
    ks = sorted(ordinals)
    for k in ks:
        if not 0 <= k < ALPHAGENOME_CAGE_N_SAMPLES:
            raise ValueError(
                f"CAGE sample ordinal {k} is outside "
                f"0..{ALPHAGENOME_CAGE_N_SAMPLES-1}")
    if len(set(ks)) != len(ks):
        raise ValueError(f"duplicate CAGE sample ordinals: {ks}")
    return tuple(ks) + tuple(k + ALPHAGENOME_CAGE_N_SAMPLES for k in ks)


def _alphagenome_cage_strands(n_samples: int) -> Dict[int, str]:
    """Position -> strand, matching `_alphagenome_cage_tracks`. Positions,
    because AlphaGenome's sets are positional and share their blocks."""
    return {**{i: "+" for i in range(n_samples)},
            **{n_samples + i: "-" for i in range(n_samples)}}


#: Every non-K562 CAGE sample: the pool the rand1-s* draws come from.
ALPHAGENOME_CAGE_NOT_K562_ORDINALS: Tuple[int, ...] = tuple(
    k for k in range(ALPHAGENOME_CAGE_N_SAMPLES)
    if k != ALPHAGENOME_CAGE_K562_ORDINAL)

ALPHAGENOME_META = ModelMeta(
    name="alphagenome", seq_len=1_048_576, bin_size=1, n_bins=1_048_576,
    has_attention=True, scalar_is_squashed=False, transform_generation="none",
    log_base="2", has_strand_column=True, attention_bp=128,
    # POSITIONAL blocks. backend_alphagenome refuses anything but
    # range(len(absolute_tracks)), so these say only HOW MANY columns
    # the backend returns; the head indices are its ABSOLUTE_TRACKS.
    tracks={("rnaseq", "k562"): (0, 1, 2, 3, 4),
            ("cage", "k562"): (0, 1),
            ("procap", "k562"): (0, 1),
            # 273 samples x 2 strands = 546; `strand_mask=auto` reads 273.
            ("cage", "all"): tuple(range(2 * ALPHAGENOME_CAGE_N_SAMPLES)),
            # 272 samples x 2 strands = 544: without K562's own sample.
            ("cage", "not-k562"): tuple(
                range(2 * len(ALPHAGENOME_CAGE_NOT_K562_ORDINALS))),
            # The ten random-1-SAMPLE draws: 2 tracks, 1 read under the mask.
            **{("cage", name): (0, 1)
               for name in ALPHAGENOME_CAGE_RAND1_ORDINALS}},
    # Empty: the sets share positional blocks, so strands are per set.
    track_strand={},
    track_strand_by_set={
        # Position 4, the '.' track, has no entry: both strands keep it.
        ("rnaseq", "k562"): {0: "+", 1: "+", 2: "-", 3: "-"},
        # cage: 150 + / 423 -
        ("cage", "k562"): {0: "+", 1: "-"},
        # procap: 2 + / 8 - (ENCSR740IPL)
        ("procap", "k562"): {0: "+", 1: "-"},
        # The CAGE cell-type sets, from the helper that orders their tracks.
        ("cage", "all"): _alphagenome_cage_strands(ALPHAGENOME_CAGE_N_SAMPLES),
        ("cage", "not-k562"): _alphagenome_cage_strands(
            len(ALPHAGENOME_CAGE_NOT_K562_ORDINALS)),
        **{("cage", name): _alphagenome_cage_strands(1)
           for name in ALPHAGENOME_CAGE_RAND1_ORDINALS},
    },
)

MODEL_META = {m.name: m
              for m in (ENFORMER_META, BORZOI_META, ALPHAGENOME_META)}


# ============================================================================
# 3. Validation and resolution
# ============================================================================

class ConfigError(ValueError):
    """The configuration is not legal. Raised before any GPU work."""


@dataclass
class Resolved:
    """What resolution derives from metadata, not from the user."""
    meta: ModelMeta
    tracks: Tuple[int, ...]
    #: Strand of each entry of `tracks`, same order, None where a track is
    #: unstranded. Resolved here, the only place that knows which track SET
    #: is in play; a lookup by index elsewhere can read a wrong strand.
    track_strands: Tuple[Optional[str], ...]
    scale: float
    exponent: float
    clip_soft: Optional[float]
    strand_mask_on: bool
    warnings: List[str] = field(default_factory=list)


def load_config(path: str) -> Dict[str, Any]:
    """Read a JSON or YAML config file into a raw mapping."""
    with open(path) as fh:
        text = fh.read()
    if path.endswith((".yaml", ".yml")):
        try:
            import yaml
        except ImportError as exc:
            raise ConfigError("PyYAML is needed for .yaml configs") from exc
        raw = yaml.safe_load(text)
    else:
        raw = json.loads(text)
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return raw


#: THE PROTOCOL TABLE. These parameters are a pure function of which
#: paper a config reproduces, hoisted out of the configs so that the ways
#: the protocols differ read as one table. A config that states one still
#: wins: precedence, lowest to highest, is Param.default ->
#: PROTOCOL_DEFAULTS[_protocol] -> the config.
#:
#: `ism_window` and `ism_inner_mean` are absent: Linder 2025 sets them on
#: its ISM arm only, so hoisted here they would fail its gradient configs.
PROTOCOL_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "avsec2021": dict(gencode="v32", exon_source="all-transcripts",
                      out_of_window="zero", mean_subtract=False),
    "linder2025": dict(gencode="v41", exon_source="basic-nort",
                       out_of_window="drop", mean_subtract=True),
    "avsec2026": dict(gencode="v46", exon_source="all-transcripts",
                      out_of_window="zero", mean_subtract=True),
    "unified-t1": dict(gencode="v50", exon_source="all-transcripts",
                       out_of_window="zero", mean_subtract=True),
    # Named protocols that hoist nothing: their configs state every value.
    "preprint": {},
    "map-registry": {},
}


def fill_defaults(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Reject unknown keys and protocols; fill unset parameters from the
    defaults. A null is the same as leaving the setting out."""
    unknown = sorted(set(raw) - set(PARAMS)
                     - {"_comment", "_name", "_protocol", "_overrides"})
    if unknown:
        raise ConfigError(f"unknown parameter(s): {', '.join(unknown)}")
    # A misspelt protocol would silently drop its defaults and checks.
    protocol = raw.get("_protocol")
    if protocol is not None and protocol not in PROTOCOL_DEFAULTS:
        raise ConfigError(
            f"_protocol={protocol!r} is unknown; known: "
            f"{sorted(PROTOCOL_DEFAULTS)}. Omit _protocol for an ad-hoc "
            "config, or add its defaults to PROTOCOL_DEFAULTS.")
    for name, p in PARAMS.items():
        # Where `none` is a value, a null could mean it or the default.
        refuse(name in raw and raw[name] is None and "none" in (p.choices or ()),
               f"{name}: null is ambiguous, since none is one of its values; "
               f"write none, or leave {name} out for its default {p.default!r}")
    proto = PROTOCOL_DEFAULTS.get(protocol, {})
    theta = {name: (proto.get(name, p.default) if raw.get(name) is None
                    else raw[name])
             for name, p in PARAMS.items()}
    for key in ("_name", "_protocol", "_comment", "_overrides"):
        if key in raw:
            theta[key] = raw[key]
    if isinstance(theta["ism_inner_mean"], list):
        theta["ism_inner_mean"] = tuple(theta["ism_inner_mean"])
    return theta


def coerce_value(key: str, val: str) -> Any:
    """Turn a `--set` string into the type a YAML config would produce.

    Exactly, not leniently: `validate` tests membership in the declared
    domain, and `ism_shuffles` given as the string "4" is not in
    `(1, 2, 4, ...)`.
    """
    p = PARAMS[key]
    if p.kind == "dict":
        if not val:
            return {}
        try:
            return json.loads(val)
        except ValueError:
            pass
        # The YAML flow form the configs write, {key: value}.
        try:
            import yaml
        except ImportError:
            raise ConfigError(f"--set {key}: {val!r} is not JSON, and PyYAML "
                              "is needed to read it as YAML") from None
        try:
            return yaml.safe_load(val)
        except yaml.YAMLError:
            raise ConfigError(f"--set {key}: {val!r} is neither JSON nor "
                              "YAML") from None
    if p.kind == "set":
        if val in ("null", "none", "None"):
            return None
        return tuple(x for x in (s.strip() for s in val.split(",")) if x)
    if val == "none" and p.choices and "none" in p.choices:
        # `none` is a value of its own for `normalise` and `tta`
        return "none"
    if val in ("", "null", "none", "None"):
        return None
    if p.kind in ("int", "float"):
        try:
            return int(val) if p.kind == "int" else float(val)
        except ValueError:
            want = "an integer" if p.kind == "int" else "a number"
            raise ConfigError(f"--set {key}: expected {want}, got {val!r}") from None
    if p.kind == "bool":
        low = val.lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
        raise ConfigError(f"--set {key}: expected a boolean, got {val!r}")
    return val


def apply_overrides(raw: Dict[str, Any],
                    settings: Sequence[str]) -> Dict[str, Any]:
    """Apply `--set KEY=VALUE` on top of a loaded config, in order.

    Before `fill_defaults`, so an override meets the same unknown-key
    rejection and validator as a value written into the YAML.
    """
    out = dict(raw)
    for item in settings:
        if "=" not in item:
            raise ConfigError(f"--set expects KEY=VALUE, got {item!r}")
        key, _, val = item.partition("=")
        key = key.strip()
        if key not in PARAMS:
            raise ConfigError(f"--set: unknown parameter {key!r}")
        out[key] = coerce_value(key, val.strip())
    if settings:
        # Recorded so a manifest says how the run was produced, not
        # merely what it resolved to.
        out["_overrides"] = list(settings)
    return out


def major_tss_cell_type(theta: Dict[str, Any]) -> Any:
    """Which cell type defines the MAJOR TSS: `tss_major_cell_type`, or
    by default the `cell_type` read out (see the parameter's note)."""
    return theta.get("tss_major_cell_type") or theta["cell_type"]


def refuse(cond: bool, msg: str) -> None:
    """Raise `ConfigError(msg)` when `cond` holds."""
    if cond:
        raise ConfigError(msg)


def check_readout_scheme(theta: Dict[str, Any]) -> None:
    """Refuse an incoherent assay/region pairing under `unified-t1`.

    The other checks ask whether a run is REPRESENTABLE, and CAGE@exons
    is: it is meaningless rather than illegal, a claim about biology
    (READOUT_SCHEMES) that has to be asserted rather than derived.
    """
    if theta.get("_protocol") != "unified-t1":
        return
    want = READOUT_SCHEMES.get(theta["assay"])
    # `all-tss` satisfies a `tss` pairing (TSS_REGIONS).
    paired = (theta["region"] == want
              or (want == "tss" and theta["region"] in TSS_REGIONS))
    refuse(want is not None and not paired,
           f"_protocol=unified-t1 forbids assay={theta['assay']} with "
           f"region={theta['region']}: {theta['assay']} pairs with "
           f"region={want}. Under this protocol assay and region are "
           "one axis -- the readout scheme -- with levels "
           + ", ".join(f"{a}@{r}" for a, r in READOUT_SCHEMES.items())
           + f". Set region={want} (and tss_width accordingly: a value "
           "for tss, null for exons), or drop _protocol if you "
           "deliberately want an unpaired readout.")


def _no_track_set(meta: ModelMeta, key: Tuple[str, str]) -> str:
    """The refusal for a readout the model declares no tracks for, naming
    what to declare."""
    return (f"{meta.name} has no track set for assay={key[0]!r} "
            f"cell_type={key[1]!r}. Declared: {sorted(meta.tracks)}. Register "
            "the set from an add-on: registry.register_track_set(score_eg."
            f"MODEL_META[{meta.name!r}], {key!r}, tracks, strands) "
            "(docs/extending.md#add-a-cell-type).")


def validate(theta: Dict[str, Any]) -> List[str]:
    """Refuse illegal parameter combinations; return the warnings."""
    warnings: List[str] = []

    # ---- every argument is in its declared domain -----------------
    for name, p in PARAMS.items():
        v = theta[name]
        if v is None:
            # fill_defaults turns a null into the default; a theta built
            # in code can still carry one.
            refuse(p.default is not None,
                   f"{name} is null, which is not one of its values")
            continue
        if p.kind == "int":
            refuse(isinstance(v, bool) or not isinstance(v, numbers.Integral),
                   f"{name}={v!r} is not an integer")
        elif p.kind == "float":
            refuse(isinstance(v, bool) or not isinstance(v, numbers.Real),
                   f"{name}={v!r} is not a number")
        elif p.kind == "bool":
            refuse(not isinstance(v, (bool, np.bool_)),
                   f"{name}={v!r} is not true or false")
        elif p.kind == "set":
            refuse(not isinstance(v, (list, tuple)), f"{name}={v!r} is not a list")
            for member in v:
                refuse(member not in p.members,
                       f"{name} member {member!r} unknown; allowed: {p.members}")
            continue
        elif p.kind == "dict":
            # A misspelt key would otherwise be ignored and the setting
            # silently not applied.
            refuse(not isinstance(v, dict)
                   or bool(p.members) and not set(v) <= set(p.members),
                   f"{name}={v!r} is not a mapping with keys among {p.members}")
            continue
        if p.choices is not None:
            refuse(v not in p.choices, f"{name}={v!r} is not one of {p.choices}")
    meta = MODEL_META[theta["model"]]

    refuse(theta["method"] == "ism"
           and theta["ism_statistic"] in RELATIVE_STATISTICS
           and theta["log_scalar"],
           f"ism_statistic={theta['ism_statistic']} requires "
           "log_scalar=false (dividing by a logarithm is meaningless, "
           "and with pseudocount 0 it can be negative)")
    refuse(theta["assay"] == "multi" and theta["log_scalar"],
           "assay=multi is already a sum of per-assay logs "
           "(u = sum_a log E_a); log_scalar=true would take a log of a "
           "log. Set log_scalar=false.")
    refuse(theta["assay"] == "multi" and theta["model"] != "enformer",
           "assay=multi is declared only for enformer: MULTI_GROUPS "
           "carries Enformer head indices, which would address "
           "unrelated tracks on another trunk.")

    # Both TSS_REGIONS place a tss_width window; only `exons`, whose
    # extent comes from the annotation, refuses one.
    refuse(theta["region"] in TSS_REGIONS and theta["tss_width"] is None,
           f"region={theta['region']} requires tss_width")
    refuse(theta["region"] not in TSS_REGIONS
           and theta["tss_width"] is not None,
           f"tss_width is only meaningful when region is one of {TSS_REGIONS}")
    if theta["region"] in TSS_REGIONS:
        refuse(theta["tss_width"] % meta.bin_size != 0,
               f"tss_width={theta['tss_width']} is not a multiple of "
               f"{meta.name}'s {meta.bin_size} bp bin")
    refuse(theta["enh_agg"] in ("sum", "mean", "max")
           and theta["enh_span"] is None,
           f"enh_agg={theta['enh_agg']} requires enh_span")
    refuse(theta["enh_agg"] not in ("sum", "mean", "max")
           and theta["enh_span"] is not None,
           "enh_span is only meaningful when enh_agg is one of sum, mean, max")
    refuse(theta["enh_agg"] == "gaussian"
           and (theta["gaussian_sigma"] is None
                or theta["gaussian_truncate"] is None),
           "enh_agg=gaussian requires gaussian_sigma and gaussian_truncate")
    refuse(theta["enh_agg"] != "gaussian"
           and (theta["gaussian_sigma"] is not None
                or theta["gaussian_truncate"] is not None),
           "gaussian_sigma / gaussian_truncate are only meaningful when "
           "enh_agg=gaussian")
    refuse(theta["anchor_agg"] is not None and theta["anchor"] != "each-tss",
           "anchor_agg is only meaningful when anchor=each-tss")
    refuse(theta["anchor_agg"] is None and theta["anchor"] == "each-tss",
           "anchor=each-tss requires anchor_agg")
    refuse(theta["tss_major_assay"] is not None and not theta["tss_major"],
           "tss_major_assay is only meaningful when tss_major=true")
    refuse(theta["tss_major_assay"] is None and theta["tss_major"],
           "tss_major=true requires tss_major_assay")
    refuse(theta["tss_major_cell_type"] is not None and not theta["tss_major"],
           "tss_major_cell_type is only meaningful when tss_major=true")
    # A warning, not a refusal: scripts/tss_piece_cache.py sets tss_major,
    # whatever the anchor, to widen Borzoi's narrow forward.
    if theta["tss_major"] and theta["anchor"] != "single-tss":
        warnings.append(
            "tss_major picks the window's TSS only under anchor=single-tss; "
            f"under anchor={theta['anchor']} it changes no score")
    refuse(theta["method"] == "attention" and not meta.has_attention,
           f"method=attention is not available for {meta.name}; "
           f"{meta.name}'s attention is not readable on a genomic token grid")
    refuse(theta["method"] == "attention"
           and meta.attention_bp not in (None, meta.bin_size),
           f"method=attention reads a query token as an output bin, and "
           f"{meta.name} attends on {meta.attention_bp} bp tokens over "
           f"{meta.bin_size} bp bins; mapping one grid onto the other is not "
           "implemented, so attention runs only where the token is the "
           "output bin (Enformer)")
    refuse(theta["readout_anchor"] == "gene-tss"
           and theta["anchor"] == "each-tss",
           "readout_anchor=gene-tss with anchor=each-tss is not supported: "
           "a window centred on another TSS need not predict the gene's own "
           "TSS, and that window's readout would be empty")
    refuse(bool(theta["ism_inner_mean"]) and theta["method"] != "ism",
           "ism_inner_mean is only meaningful when method=ism")
    refuse(theta["track_abs_order"] == "before" and theta["method"] != "ism",
           "track_abs_order=before is implemented for method=ism only. "
           "The per-track readout returns a vector, which the gradient "
           "arm cannot differentiate to a scalar and the attention arm "
           "never reads; both would need their own per-track path")
    refuse(theta["tta_abs_order"] == "after" and theta["method"] == "ism",
           "tta_abs_order is the gradient/attention form of the "
           "question ism_inner_mean already answers on the ISM path: "
           "put 'strand' in ism_inner_mean to average signed over the "
           "orientations. Two mechanisms for one ordering would be two "
           "places to disagree")
    refuse(theta["tta_abs_order"] == "after" and theta["tta"] == "none",
           "tta_abs_order=after with tta=none is inert -- there is one "
           "augmentation to average. Set tta=rc (Linder 2025's --rc) or "
           "leave tta_abs_order at before")
    # A warning, not a refusal: on the ISM path the setting is unread,
    # not wrong.
    if theta["replicate_abs_order"] == "after" and theta["method"] == "ism":
        warnings.append(
            "replicate_abs_order is not read on the ISM path -- it is "
            "decided in merge_maps, which ism_combine returns before "
            "reaching. To average the signed replicate maps under ISM, "
            "put 'replicate' in ism_inner_mean instead.")
    # A warning, not a refusal: at replicates=1 both orders give |M|
    # exactly, and a default has to be legal everywhere it is reached.
    if theta["replicate_abs_order"] == "after" and theta["replicates"] == 1:
        warnings.append(
            "replicate_abs_order=after is inert at replicates=1 -- "
            "there is one map to average, so it reduces to `before`. "
            "Live only where replicates > 1.")
    refuse("shuffles" in theta["ism_inner_mean"],
           "the shuffle axis P is placed by ism_statistic, not by "
           "ism_inner_mean")
    refuse("tss" in theta["ism_inner_mean"] and theta["anchor"] != "each-tss",
           "ism_inner_mean contains 'tss' but anchor is not each-tss")
    refuse("strand" in theta["ism_inner_mean"] and "rc" not in theta["tta"],
           "ism_inner_mean contains 'strand' but tta does not include rc")
    refuse(theta["enh_agg"] == "point" and theta["method"] != "ism",
           "enh_agg=point is the ISM reduction; it is meaningless for "
           "a positional map")
    refuse(theta["enh_agg"] != "point" and theta["method"] == "ism",
           "method=ism requires enh_agg=point (the perturbed window IS "
           "the enhancer window)")

    refuse(theta["bin_overlap"] == "fractional"
           and theta["method"] != "attention",
           "bin_overlap=fractional weights boundary bins by their "
           "overlap, which only a coarse-grid map supports; gradient "
           "and ISM maps are per-nucleotide and their readout bins are "
           "a set, so use any or majority")
    refuse(theta["method"] == "ism" and theta["normalise"] != "none",
           "method=ism requires normalise=none; ISM-COMBINE does not "
           "apply a global normaliser (the statistic is already "
           "cross-gene calibrated)")
    # `avsec8` needs tta_shift_bp too, as the support of its uniform
    # draw, so an arm's shift range stays in the config and the manifest.
    refuse((("shift" in theta["tta"]) or theta["tta"] == "avsec8")
           != (theta["tta_shift_bp"] is not None),
           "tta_shift_bp is required by, and only by, a tta that "
           "includes shift (avsec8 included -- it is the support of "
           "Avsec 2021's uniform shift draw)")
    # Eight random 43 bp shifts are neither Avsec's protocol nor
    # Karollus's deterministic six, so avsec8 refuses them.
    refuse(theta["tta"] == "avsec8" and theta["tta_shift_bp"] not in (1, 2, 3),
           "tta=avsec8 reproduces Avsec 2021's stated test-time "
           "augmentation, which is '<=3 bp shifts'. For the 43 bp "
           "bin-thirds proposal use tta=shift or rc+shift (arms Z1/Z2)")
    key = (theta["assay"], theta["cell_type"])
    refuse(key not in meta.tracks, _no_track_set(meta, key))
    if theta["tss_major"]:
        major = (theta["tss_major_assay"], major_tss_cell_type(theta))
        refuse(major not in meta.tracks,
               "tss_major: " + _no_track_set(meta, major))
    refuse(theta["inverse_transform"] and not meta.scalar_is_squashed,
           f"inverse_transform=true but {meta.name} does not predict "
           "in a squashed space")
    # Without constants `resolve` falls back to the identity, which is
    # the un-squash only for a model whose transform is none.
    refuse(theta["inverse_transform"] and meta.transform_generation != "none"
           and key not in meta.transform_constants,
           f"inverse_transform=true but {meta.name} declares no transform "
           f"constants for assay={key[0]!r} cell_type={key[1]!r}; register "
           "the set with transform=(scale, exponent, clip_soft)")

    # Borzoi's and Cerberus's code (calico); Enformer's transform is none.
    if (theta["log_scalar"] and not theta["inverse_transform"]
            and meta.scalar_is_squashed
            and meta.transform_generation != "none"):
        warnings.append(
            "log_scalar=true with inverse_transform=false is "
            "unreachable in calico (seqnn.py:726 applies the log only "
            "on the un-transformed branch)")
    # Linder 2025 is exempt: its gradient invocations pass `--rc`, and its
    # saturation-gradient script accumulates both orientations into one
    # map. No paper settles the point for the other gradient arms.
    if (theta["method"] == "gradient" and theta["tta"] != "none"
            and theta.get("_protocol") != "linder2025"):
        warnings.append(
            "no paper states test-time augmentation for a gradient "
            "arm; this is a deviation")
    if (theta["method"] == "gradient" and theta["tta"] != "none"
            and theta["tta_abs_order"] == "before"
            and theta.get("_protocol") == "linder2025"):
        warnings.append(
            "linder2025 + gradient + tta=rc with tta_abs_order=before "
            "absolutises each orientation separately; "
            "borzoi_satg_gene.py sums the signed maps and "
            "borzoi_bench_crispr.py:356 takes |.| once, which is "
            "tta_abs_order=after")

    check_readout_scheme(theta)
    return warnings


def resolve(theta: Dict[str, Any],
            meta: Optional[ModelMeta] = None) -> Resolved:
    """Derive everything that comes from metadata, not from user choice.
    `meta` defaults to the real model's; a reduced-geometry stand-in
    backend passes its own."""
    meta = meta if meta is not None else MODEL_META[theta["model"]]
    key = (theta["assay"], theta["cell_type"])
    if key not in meta.tracks:
        # Reachable: a model declares only the track sets someone has
        # checked, so say what to declare rather than raise a bare KeyError.
        raise ConfigError(_no_track_set(meta, key))
    scale, exponent, clip_soft = meta.transform_constants.get(
        key, (1.0, 1.0, None))
    if theta["strand_mask"] == "auto":
        strand_on = meta.has_strand_column
    else:
        strand_on = theta["strand_mask"] == "on"
    # The per-set map wins over the flat one, for its own set only.
    by_set = meta.track_strand_by_set.get(key, {})
    tracks = meta.tracks[key]
    strands = tuple(by_set.get(t, meta.track_strand.get(t)) for t in tracks)
    return Resolved(meta=meta, tracks=tracks, track_strands=strands,
                    scale=scale, exponent=exponent, clip_soft=clip_soft,
                    strand_mask_on=strand_on)


# ============================================================================
# 4. Genomic inputs
# ============================================================================

@dataclass(frozen=True)
class Enhancer:
    """A candidate element, as the screen delivered it."""

    chrom: str
    start: int
    end: int
    eid: str

    def mid(self) -> int:
        """Midpoint of the interval, rounded down."""
        return (self.start + self.end) // 2


@dataclass(frozen=True)
class Gene:
    """A target gene and the anchors a window can be centred on."""

    gid: str
    chrom: str
    strand: str
    provided_tss: int
    gencode_tss: Tuple[int, ...]
    exons: Tuple[Tuple[int, int], ...]        # half-open [begin, end)
    # A precomputed MAJOR-TSS, filled by --anchors; it depends only on
    # (model, gencode, tss_major_assay, cell_type), so it is computed once.
    # Kept apart from `provided_tss`, the TSS the screen shipped, which is
    # also the distance reference for `distance_to_tss` and pair_filters:
    # overwriting it would redefine the distance bins.
    anchor_tss: Optional[int] = None
    # Which GENCODE release `gencode_tss` and `exons` came from. Building
    # the pair table refuses a mismatch with the configured release: v32
    # and v41 disagree on the 5' TSS of 7.2% of shared genes, and a swap is
    # invisible downstream. `None` (synthetic genes) makes no claim; every
    # loader sets it.
    gencode: Optional[str] = None


@dataclass(frozen=True)
class Window:
    """The model's input window, in genomic coordinates."""

    #: Genomic, and may be negative near a chromosome end.
    start: int
    length: int

    @property
    def centre(self) -> int:
        """Centre of the window, rounded down."""
        return self.start + self.length // 2


def window_at(centre: int, length: int) -> Window:
    """A window of `length` bp whose centre is `centre`."""
    return Window(start=centre - length // 2, length=length)


def exon_centroid(gene: Gene) -> int:
    """The mean of every exonic base position, introns excluded,
    truncated: the Borzoi reference gene midpoint."""
    twice_total = 0          # 2 * sum of exonic positions, so this stays exact
    count = 0
    for begin, end in gene.exons:
        n = end - begin
        # sum_{i=begin}^{end-1} i = n * (begin + end - 1) / 2
        twice_total += n * (begin + end - 1)
        count += n
    if count == 0:
        raise ConfigError(
            f"gene {gene.gid} has no exons in this GENCODE release")
    return int((twice_total / 2) / count)          # truncate, not round


# ============================================================================
# 4b. Eulerian dinucleotide shuffle
#
# The Altschul-Erickson algorithm, as implemented in kundajelab/deeplift
# (deeplift/dinuc_shuffle.py, commit 0201a21). Reproduced rather than
# reimplemented: a hand-rolled Eulerian shuffle that omits the last-edge
# arborescence still runs and looks plausible but does not sample a
# valid Eulerian path, an error nothing downstream would catch. An
# all-zero one-hot position round-trips as token D, so an ambiguous base
# stays ambiguous.
# ============================================================================

def one_hot_to_tokens(one_hot):
    """Turn an L x D one-hot array into L integers in [0, D], the token D
    marking an all-zero position. Assumes at most one 1 per position."""
    tokens = np.tile(one_hot.shape[1], one_hot.shape[0])  # Vector of all D
    seq_inds, dim_inds = np.where(one_hot)
    tokens[seq_inds] = dim_inds
    return tokens


def tokens_to_one_hot(tokens, one_hot_dim):
    """Turn L integers in [0, D] back into an L x D one-hot array
    (D = `one_hot_dim`); the token D decodes to all 0s."""
    identity = np.identity(one_hot_dim + 1)[:, :-1]  # Last row is all 0s
    return identity[tokens]


def dinuc_shuffle(seq, num_shufs=None, rng=None):
    """Shuffle a sequence, preserving its dinucleotide frequencies.

    `seq` is an L x D one-hot array, `num_shufs` the number of shuffles
    N to create and `rng` a NumPy RandomState. Returns an N x L x D
    one-hot array, or a single L x D array when `num_shufs` is not
    given.
    """
    if type(seq) is str:
        raise ValueError(
            "this vendored copy takes one-hot only; strings are unused here")
    elif type(seq) is np.ndarray and len(seq.shape) == 2:
        seq_len, one_hot_dim = seq.shape
        arr = one_hot_to_tokens(seq)
    else:
        raise ValueError("Expected string or one-hot encoded array")

    if not rng:
        rng = np.random.RandomState()

    # The set of characters present, and where each one occurs; work in
    # `tokens`, the integer representation of the characters.
    chars, tokens = np.unique(arr, return_inverse=True)

    # For each token, the indices of the tokens that come after it.
    shuf_next_inds = []
    for t in range(len(chars)):
        mask = tokens[:-1] == t  # Excluding last char
        inds = np.where(mask)[0]
        shuf_next_inds.append(inds + 1)  # Add 1 for next token

    all_results = np.empty(
        (num_shufs if num_shufs else 1, seq_len, one_hot_dim),
        dtype=seq.dtype
    )

    for i in range(num_shufs if num_shufs else 1):
        # Shuffle the next indices
        for t in range(len(chars)):
            inds = np.arange(len(shuf_next_inds[t]))
            inds[:-1] = rng.permutation(len(inds) - 1)  # Keep last index same
            shuf_next_inds[t] = shuf_next_inds[t][inds]

        counters = [0] * len(chars)

        # Build the resulting array
        ind = 0
        result = np.empty_like(tokens)
        result[0] = tokens[ind]
        for j in range(1, len(tokens)):
            t = tokens[ind]
            ind = shuf_next_inds[t][counters[t]]
            counters[t] += 1
            result[j] = tokens[ind]

        all_results[i] = tokens_to_one_hot(chars[result], one_hot_dim)
    return all_results if num_shufs else all_results[0]


# ============================================================================
# 5. Model backends
# ============================================================================

class Backend:
    """What the algorithm needs from a model: methods and geometry (`meta`).

    Only `forward` is mandatory. Each other method is optional and decides
    which `method` values the backend can serve:

        forward           -> ism, and any config with tss_major (the
                             major TSS is an argmax over predicted CAGE,
                             so it is forward-only)
        scalar_gradient   -> gradient
        attention         -> attention

    So a new model runs ISM as soon as `forward` works. `check_backend`
    refuses a method the backend lacks before the run starts, detecting an
    implementation by identity against this class: inherit the stubs below
    unchanged rather than override them with a raise. A backend that does
    override one only to raise (`UnavailableBackend`) must declare
    `IMPLEMENTS`, or it is reported fully capable and fails mid-run.
    """

    meta: ModelMeta

    #: Capabilities declared by a subclass that identity cannot read; None
    #: means detect by identity.
    IMPLEMENTS: Optional[FrozenSet[str]] = None

    #: One line shown when `check_backend` refuses this backend.
    capability_note: str = ""

    #: The gene readout of the LAST `scalar_gradient` call: `_last_u` as
    #: differentiated (logged under log_scalar), `_last_T` un-logged
    #: (`scalar_fn.linear`). NaN until a call has been made. The frame
    #: agreement gate reads them, so it costs no model call.
    _last_T: float = float("nan")
    _last_u: float = float("nan")

    def forward(self, x: np.ndarray, replicate: Any) -> np.ndarray:
        """x: (L, 4) -> predictions (n_bins, n_tracks). REQUIRED."""
        raise NotImplementedError

    def scalar_gradient(
            self, x: np.ndarray, replicate: Any,
            scalar_fn: Callable[[np.ndarray], float]) -> np.ndarray:
        """d scalar_fn(forward(x))/dx, shape (L, 4). One backward pass.

        Optional: without it `method = gradient` is refused. `scalar_fn` is
        numpy, so form dU/dy on the entries it advertises (`scalar_fn.bins`,
        `scalar_fn.tracks`) and let autodiff supply the vector-Jacobian
        product: tests/test_example_backend.py is the worked example, and
        backend_alphagenome.py a full one (a torch copy of the scalar,
        checked against `scalar_fn` on every call).
        """
        raise NotImplementedError

    def attention(self, x: np.ndarray, replicate: Any,
                  how: str) -> np.ndarray:
        """(n_tokens, n_tokens) attention, already reduced per `how`.

        Optional: without it `method = attention` is refused. Implementing
        it is a claim about the code, `ModelMeta.has_attention` one about the
        model. `attention_map` takes a token as an output bin plus the crop,
        true only where the token is the bin (Enformer); `validate` refuses
        attention where `ModelMeta.attention_bp` declares other tokens.
        Borzoi's adapter keeps its capture, unexposed, until a token-to-bin
        mapping exists. Borzoi and AlphaGenome are U-Nets whose encoder skips
        re-join the decoder unattended, so for them an attention map would be
        a partial account of enhancer-to-gene information flow.
        """
        raise NotImplementedError


#: Which Backend method each `method` value needs. `tss_major` needs
#: `forward` too, which is mandatory anyway.
METHOD_REQUIRES = {"gradient": "scalar_gradient",
                   "attention": "attention",
                   "ism": "forward"}


def backend_capabilities(backend: Backend) -> Dict[str, bool]:
    """Which of Backend's methods this backend actually implements.

    By identity against the base class, not by calling anything: a call
    would need an input, a device and maybe a forward pass, the setup this
    check exists to run before.
    """
    cls = type(backend)
    names = ("forward", "scalar_gradient", "attention")
    declared = getattr(cls, "IMPLEMENTS", None)
    if declared is not None:
        return {n: n in declared for n in names}
    # A class that does not subclass Backend may lack a method outright.
    return {n: callable(getattr(cls, n, None))
            and getattr(cls, n) is not getattr(Backend, n) for n in names}


def check_backend(theta: Dict[str, Any], backend: Backend) -> None:
    """Refuse a (config, backend) pair the backend cannot serve."""
    caps = backend_capabilities(backend)
    have = sorted(k for k, v in caps.items() if v)
    can = sorted(m for m, req in METHOD_REQUIRES.items()
                 if caps[req]) or ["nothing"]
    name = type(backend).__name__

    # A backend that does not subclass Backend may not define a note.
    note = getattr(backend, "capability_note", "")
    note = f"\n  {note}" if note else ""
    if not caps["forward"]:
        raise ConfigError(
            f"{name} does not implement `forward`, which is mandatory.{note}")

    need = METHOD_REQUIRES[theta["method"]]
    if not caps[need]:
        raise ConfigError(
            f"method={theta['method']!r} needs {name}.{need}(), "
            "which is not implemented.\n"
            f"  {name} implements: {', '.join(have)}\n"
            f"  so it can serve method= {', '.join(can)}\n"
            f"  Implement {need}() on {name}, or run one of those "
            f"methods instead.{note}")


class SyntheticBackend(Backend):
    """A deterministic stand-in with an exact Jacobian, for testing.

    `forward` is linear in the one-hot input, through a receptive field S:

        y[b,t] = sum_c S[b,c] sum_{i in bin c} sum_k x[i,k] K[k,t] w[i] + 0.05

    `scalar_gradient` differentiates the gene scalar numerically over the
    entries it reads and chains through that Jacobian, so the scalar is
    exercised verbatim rather than reimplemented.
    """

    def __init__(self, meta: ModelMeta, n_replicates: int = 1,
                 n_tracks: int = 32, seed: int = 0):
        # Bins of at least 32 bp: a 1 bp bin (AlphaGenome) would make S
        # (L x L), and the stand-in only has to exercise control flow.
        bs = max(meta.bin_size, 32)
        # Deliberately uncropped (output bins == input bins): a crop would
        # perturb the receptive-field decay check. The grid offset this
        # cannot exercise is checked on the real ModelMetas in the self-test.
        #
        # Track indices fold modulo n_tracks, and a folded column keeps the
        # strand of the last track mapped onto it. A stranded set whose '+'
        # and '-' tracks collide (Borzoi RNA-seq, the stranded cell_type=all
        # sets) loses its strand balance, so its frame probe fails on the
        # stand-in although the real geometry passes.
        self.meta = ModelMeta(
            name=meta.name, seq_len=SYNTH_SEQ_LEN, bin_size=bs,
            n_bins=SYNTH_SEQ_LEN // bs, has_attention=meta.has_attention,
            scalar_is_squashed=meta.scalar_is_squashed,
            transform_generation=meta.transform_generation,
            log_base=meta.log_base,
            has_strand_column=meta.has_strand_column,
            tracks={k: tuple(i % n_tracks for i in v)
                    for k, v in meta.tracks.items()},
            track_strand={i % n_tracks: s
                          for i, s in meta.track_strand.items()},
            track_strand_by_set={k: {i % n_tracks: s for i, s in v.items()}
                                 for k, v in meta.track_strand_by_set.items()},
            transform_constants=meta.transform_constants,
        )
        self.n_tracks = n_tracks
        self.n_replicates = max(1, n_replicates)
        self.seed = seed
        self.rf = 1500.0                  # receptive-field decay length, bp
        self._S: Optional[np.ndarray] = None
        self._cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    @property
    def S(self) -> np.ndarray:
        """Receptive field in bin space, shape (n_bins, n_bins).

        Entry (i, j) is how much output bin i draws on bin j, decaying with
        distance. Without it a distal enhancer's gradient would be exactly
        zero and every distal test vacuous; decaying over bins rather than
        base pairs keeps the many ISM forward passes cheap.
        """
        if self._S is None:
            nb, bs = self.meta.n_bins, self.meta.bin_size
            b = np.arange(nb)
            self._S = np.exp(-np.abs(b[:, None] - b[None, :]) * bs / self.rf)
        return self._S

    def _params(self, r: int) -> Tuple[np.ndarray, np.ndarray]:
        """Draw one replicate's parameters.

        Independent per replicate, as real replicates are, so an ISM effect's
        sign can disagree between them: the only case in which an
        ism_inner_mean containing `replicate` differs from one without it.
        """
        if r not in self._cache:
            rng = np.random.RandomState(1000 * self.seed + r)
            # The offsets keep every prediction strictly positive.
            K = np.abs(rng.randn(4, self.n_tracks)) + 0.2
            w = np.abs(rng.randn(self.meta.seq_len)) + 0.05
            self._cache[r] = (K, w)
        return self._cache[r]

    def _replicate_ids(self, replicate: Any) -> Tuple[int, ...]:
        """The replicates named by `replicate`; ENSEMBLE means all."""
        if replicate == "ENSEMBLE":
            return tuple(range(1, self.n_replicates + 1))
        return (int(replicate),)

    def _forward_one(self, x: np.ndarray, r: int) -> np.ndarray:
        K, w = self._params(r)
        contrib = (x * w[:, None]) @ K                            # (L, T)
        nb, bs = self.meta.n_bins, self.meta.bin_size
        # The predicted bins cover the centre of the input, not its start,
        # as on every real backend: the output grid is not the input grid.
        lo = self.meta.crop_bins * bs             # 0 for the stand-in
        per_bin = (contrib[lo: lo + nb * bs]
                   .reshape(nb, bs, self.n_tracks).sum(axis=1))
        return self.S @ per_bin + 0.05                            # (n_bins, T)

    def forward(self, x: np.ndarray, replicate: Any) -> np.ndarray:
        ids = self._replicate_ids(replicate)
        out = self._forward_one(x, ids[0])
        for r in ids[1:]:
            out = out + self._forward_one(x, r)
        return out / len(ids)

    @staticmethod
    def _dscalar_dy(y: np.ndarray,
                    scalar_fn: Callable[[np.ndarray], float]) -> np.ndarray:
        """dU/dy by central differences, on only the entries the gene scalar
        advertises it reads; every other entry's derivative is exactly zero.
        """
        bins = getattr(scalar_fn, "bins", range(y.shape[0]))
        tracks = getattr(scalar_fn, "tracks", range(y.shape[1]))
        dUdy = np.zeros_like(y)
        h = 1e-4
        for b in bins:
            for t in tracks:
                yp = y.copy()
                yp[b, t] += h
                ym = y.copy()
                ym[b, t] -= h
                dUdy[b, t] = (scalar_fn(yp) - scalar_fn(ym)) / (2 * h)
        return dUdy

    def scalar_gradient(
            self, x: np.ndarray, replicate: Any,
            scalar_fn: Callable[[np.ndarray], float]) -> np.ndarray:
        y = self.forward(x, replicate)
        self._last_u = float(scalar_fn(y))
        self._last_T = float(getattr(scalar_fn, "linear", scalar_fn)(y))
        if not math.isfinite(scalar_fn(y)):
            raise ConfigError(
                "the gene scalar is not finite on the reference sequence")
        dUdy = self._dscalar_dy(y, scalar_fn)
        # Chain through the receptive field:
        #   dU/dx[i,k] = w[i] * sum_t K[k,t] * (S^T dU/dy)[bin(i), t]
        # averaged over whatever replicates `forward` averaged over.
        nb, bs = self.meta.n_bins, self.meta.bin_size
        per_pos = np.repeat(self.S.T @ dUdy, bs, axis=0)           # (nb*bs, T)
        ids = self._replicate_ids(replicate)
        grad = np.zeros_like(x)
        for r in ids:
            K, w = self._params(r)
            grad[: nb * bs] += (per_pos @ K.T) * w[: nb * bs, None]
        return grad / len(ids)

    def attention(self, x: np.ndarray, replicate: Any, how: str) -> np.ndarray:
        """A distance kernel on the bin grid, rows summing to one. One head,
        one layer: `how` has nothing to reduce over and is ignored."""
        n = self.meta.n_bins
        idx = np.arange(n)
        A = np.exp(-np.abs(idx[:, None] - idx[None, :]) / 12.0)
        return A / A.sum(axis=1, keepdims=True)


class UnavailableBackend(Backend):
    """A model this repository ships no adapter for: every entry point
    raises, naming the weights and packages an adapter would need."""

    # Declared, not detected: all three methods are overridden (to raise),
    # so detection by identity would report this backend fully capable.
    IMPLEMENTS: FrozenSet[str] = frozenset()

    def __init__(self, meta: ModelMeta, what: str):
        self.meta = meta
        self.what = what
        self.capability_note = (
            f"no backend is wired up for {meta.name}. Needed: {what}")

    def _die(self, verb: str):
        raise NotImplementedError(
            f"{self.meta.name}: no {verb} backend wired up.\n"
            f"  Needed: {self.what}\n"
            "  Run with --backend synthetic to exercise the algorithm "
            "without weights.")

    def forward(self, *a, **k): self._die("forward")
    def scalar_gradient(self, *a, **k): self._die("gradient")
    def attention(self, *a, **k): self._die("attention")


#: What a model's real run needs, quoted when a backend is missing and the
#: repository has no requirements-<model>.txt for it (_packages_hint).
BACKEND_REQUIREMENTS = {
    "enformer": "enformer-pytorch with EleutherAI/enformer-official-rough "
                "at backend_enformer.REVISIONS",
    "borzoi": "borzoi-pytorch with johahi/borzoi-replicate-0..3 at "
              "backend_borzoi.REVISIONS",
    "alphagenome": "alphagenome-pytorch with the converted weights "
                   "ALPHAGENOME_PT_WEIGHTS names",
}


def _borzoi_narrow_tracks(theta: Dict[str, Any], meta: ModelMeta,
                          rho: Resolved) -> List[int]:
    """Every track index a Borzoi run may be asked to read.

    Borzoi's `forward` computes only the tracks it is told to and leaves
    the rest NaN, so a major-TSS set joins the readout set; both come from
    the resolver the algorithm uses, so backend and score cannot disagree.
    """
    narrow = set(rho.tracks)
    if theta["tss_major"]:
        key = (theta["tss_major_assay"], major_tss_cell_type(theta))
        narrow |= set(meta.tracks[key])
    return sorted(narrow)


def make_backend(theta: Dict[str, Any], which: str, device: str = "cuda",
                 fasta: Optional[str] = None) -> Backend:
    """Build the backend named by `theta["model"]`, or a stand-in."""
    meta = MODEL_META[theta["model"]]
    if which == "synthetic":
        return SyntheticBackend(meta, n_replicates=theta["replicates"],
                                seed=theta["seed"])
    if theta["model"] == "enformer":
        from backend_enformer import EnformerBackend
        # Explicit rather than the adapter's defaults: the output geometry
        # follows `meta`, and the gamma convention is pinned module-wide.
        return EnformerBackend(meta, device=device, target_length=meta.n_bins,
                               use_tf_gamma=FROZEN_USE_TF_GAMMA)
    if theta["model"] == "alphagenome":
        from backend_alphagenome import AlphaGenomeBackend
        return AlphaGenomeBackend(meta, theta, device=device, fasta=fasta)
    if theta["model"] == "borzoi":
        from backend_borzoi import BorzoiBackend
        rho = resolve(theta, meta)
        narrow = _borzoi_narrow_tracks(theta, meta, rho)
        return BorzoiBackend(meta, theta, rho, device=device,
                             narrow_tracks=narrow)
    return UnavailableBackend(meta, BACKEND_REQUIREMENTS.get(
        theta["model"], "an adapter (docs/extending.md#add-a-model)"))


# ============================================================================
# 6. THE ALGORITHM
# ============================================================================

@dataclass(frozen=True)
class Aug:
    """A shift in bp plus an optional reverse complement."""

    shift: int = 0
    rc: bool = False


# An `Aug` field the readout frame does not map would be applied to the input and ignored by the
# readout. Refuse at import; `frame_for`, `augment`, `unaugment`, `augment_position` and the frame
# probe must all learn a new augmentation kind before it can exist.
if tuple(f.name for f in _dc_fields(Aug)) != ("shift", "rc"):
    raise RuntimeError("Aug gained a field that the readout frame does not map")


#: How many augmentations `tta = avsec8` averages.
#:
#: Avsec 2021: "we averaged the predictions from 8 sequences randomly
#: augmented the same way as during training (<=3 bp shifts and
#: reverse-complementation)". Training draws shift and orientation
#: independently per sequence, so the eight are i.i.d. with replacement
#: over 2(2k+1) = 14 cells, a repeated cell weighing twice in the mean; the
#: enumerating `tta` values cannot express that. A constant, not a
#: parameter: averaging another number is another protocol.
AVSEC8_N = 8


def avsec8_seed(seed: int, key: str) -> int:
    """Per-sequence RNG seed for `tta = avsec8`, free of run order.

    A pure function of (theta.seed, key). Not `hash()`, which Python salts
    per process, so no manifest could pin the draw; not one global stream,
    which would make a gene's draw depend on the genes before it, so a
    shard, the unsharded run and `score_pair` would average different eights.
    """
    h = hashlib.blake2b(f"avsec8|{seed}|{key}".encode(), digest_size=8)
    return int.from_bytes(h.digest(), "big")


def augmentations(theta: Dict[str, Any],
                  key: Optional[str] = None) -> Tuple[Aug, ...]:
    """The augmentations averaged for one input sequence.

    `key` names that sequence (the gene id); only `tta = avsec8` reads it,
    the other values enumerating the same augmentations for every sequence.
    """
    if theta["tta"] == "avsec8":
        if key is None:
            raise ConfigError(
                "tta=avsec8 draws its augmentations per input "
                "sequence, so it needs that sequence's key: call "
                "augmentations(theta, gene.gid)")
        k = theta["tta_shift_bp"]
        rng = np.random.default_rng(avsec8_seed(theta["seed"], key))
        # One stream, shifts drawn before orientations, so the seed alone
        # fixes the pairing. As in Basenji2's training layers, which the
        # paper points to: the shift is uniform over range(-k, k+1), not
        # `tta = shift`'s {-k, 0, +k}; the rc is an independent Bernoulli(1/2);
        # a shifted sequence is zero-padded, the very array `augment` makes
        # by rolling and zeroing the vacated end. So this arm differs from
        # the enumerated shift arms on one axis only.
        return tuple(Aug(shift=int(sh), rc=bool(rc))
                     for sh, rc in zip(rng.integers(-k, k + 1, size=AVSEC8_N),
                                       rng.random(AVSEC8_N) < 0.5))
    k = theta["tta_shift_bp"]
    shifts = (0,) if k is None else (-k, 0, k)
    rcs = (False, True) if "rc" in theta["tta"] else (False,)
    return tuple(Aug(shift=s, rc=r) for r in rcs for s in shifts)


def augment(x: np.ndarray, a: Aug) -> np.ndarray:
    """Apply one augmentation, zero-filling the end a shift vacates."""
    y = np.roll(x, a.shift, axis=0)
    if a.shift > 0:
        y[: a.shift] = 0
    elif a.shift < 0:
        y[a.shift:] = 0
    if a.rc:
        # Reversing the channels (A, C, G, T) complements them, so one flip
        # of both axes is the whole reverse complement.
        y = y[::-1, ::-1].copy()
    return y


def unaugment(m: np.ndarray, a: Aug) -> np.ndarray:
    """Map a positional map back to unaugmented window coordinates.

    The roll wraps: the |shift| bases a shifted pass zero-filled come back
    at the opposite edge of the window, carrying the map values of that
    padding, and a shift-TTA arm averages them into its edge positions
    and its divisors. The published shift-TTA tables carry it.
    """
    y = m[::-1].copy() if a.rc else m
    y = np.roll(y, -a.shift, axis=0)
    return y


def augment_position(i: int, a: Aug, length: int) -> int:
    """Map one window-relative position through an augmentation."""
    j = i + a.shift
    return length - 1 - j if a.rc else j


def augment_interval(i: int, j: int, a: Aug, length: int) -> Tuple[int, int]:
    """Map a half-open interval [i, j) through an augmentation.

    Under `rc` the endpoints' images come back reversed, and a slice on
    them would be empty and silently perturb nothing: map both, then sort.
    Mapping `j - 1`, not `j`, keeps the interval half-open; `j` would widen
    it by one under `rc`.
    """
    u = augment_position(i, a, length)
    v = augment_position(j - 1, a, length)
    lo, hi = (v, u) if a.rc else (u, v)
    return lo, hi + 1


def reduce_over(values: Sequence[float], op: str) -> float:
    """Reduce a sequence to one float by sum, mean or max."""
    arr = np.asarray(values, dtype=np.float64)
    if op == "sum":
        return float(arr.sum())
    if op == "mean":
        return float(arr.mean())
    if op == "max":
        return float(arr.max())
    raise ConfigError(f"unknown reduction {op!r}")


def out_of_window(theta: Dict[str, Any]):
    """The score an unreachable pair gets: 0.0, or ABSENT to drop it."""
    return 0.0 if theta["out_of_window"] == "zero" else ABSENT


def pair_in_window(enh: Enhancer, windows: Sequence[Window]) -> bool:
    """Is the enhancer midpoint inside any anchor window?

    Reachability is a property of the pair and the model, not of the
    scoring policy. `out_of_window=zero` writes an unreachable pair as 0.0
    and `drop` removes it, so neither tells "cannot see this enhancer" from
    "sees it and ranks it last", the dominant confounder across receptive
    fields that differ by 5x (Enformer 196 kb, Borzoi 524 kb, AlphaGenome
    1 Mb). So every row carries `in_window` whatever `out_of_window` says,
    and one run gives common-support, reachable-support and full-cohort
    auPRC and coverage. For one window per pair `drop` is the filter
    `in_window == True`; under `anchor=each-tss` a pair reached from only
    some windows is in_window, scores the mean with 0 for the other windows
    under `zero`, and is dropped whole under `drop`.

    The test, `0 <= mid - start < length`, is `run_experiment`'s gene-level
    skip; `reduce_pair` applies it to `M.shape[0]`, equal to `w.length` for
    gradient and ISM maps (one entry per base), and `--self-test` checks
    that the rows surviving `drop` are exactly the reachable ones.
    """
    return any(0 <= enh.mid() - w.start < w.length for w in windows)


def readout_unreachable(gene: Gene, windows: Sequence[Window],
                        theta: Dict[str, Any], meta: ModelMeta) -> bool:
    """Under `readout_anchor=gene-tss`, does no window predict the gene's TSS?

    The readout is then empty, so the driver and `score_pair` both write
    the pair as out of window: score 0 (or dropped) and `in_window`
    false, although the window may reach the enhancer. The published
    gene-tss tables carry that meaning of `in_window`. All windows must
    miss, which is exact for one window per pair; `validate` refuses
    gene-tss with `anchor=each-tss`.
    """
    return (theta.get("readout_anchor") == "gene-tss" and bool(windows)
            and all(bin_of(gene.provided_tss, w, meta) is None
                    for w in windows))


# ---- A.1 choosing the window ----------------------------------------------

def anchor_windows(enh: Optional[Enhancer], gene: Gene, theta: Dict[str, Any],
                   rho: Resolved, backend: Backend) -> Tuple[Window, ...]:
    """The input windows this pair is scored in, one per anchor."""
    L = backend.meta.seq_len
    mode = theta["anchor"]
    if mode == "single-tss":
        c = (major_tss(gene, theta, rho, backend) if theta["tss_major"]
             else gene.provided_tss)
        return (window_at(c, L),)
    if mode == "each-tss":
        return tuple(window_at(t, L) for t in gene.gencode_tss)
    if mode == "gene-midpoint":
        # No exon record, no centroid, no window: the pairs fall through to
        # the out-of-window policy, as under `each-tss` for a gene without
        # TSSs. Raising would stop the run at the first screen row whose
        # symbol GENCODE renamed, and gain nothing: the reference
        # implementation's own annotation cannot hold such a gene either.
        if not gene.exons:
            return ()
        return (window_at(exon_centroid(gene), L),)
    if enh is None:
        raise ConfigError(
            f"anchor={mode} places the window from the enhancer, so it "
            "cannot be resolved for a gene on its own")
    if mode == "enhancer":
        return (window_at(enh.mid(), L),)
    if mode == "enhancer-tss-midpoint":
        return (window_at((enh.mid() + gene.provided_tss) // 2, L),)
    raise ConfigError(f"unknown anchor {mode!r}")


def major_tss_unreadable(theta: Dict[str, Any],
                         meta: ModelMeta) -> Optional[str]:
    """Why the major-TSS search cannot read its track set, or None.

    A model that numbers each track set from 0 (`track_strand_by_set`:
    AlphaGenome, NTv3) returns only the readout set's columns, so
    another set's tracks are not among them.
    """
    major = (theta["tss_major_assay"], major_tss_cell_type(theta))
    if meta.track_strand_by_set and major != (theta["assay"],
                                              theta["cell_type"]):
        return (f"{meta.name} returns only the readout set's tracks, "
                "numbered from 0, so the major-TSS search cannot read the "
                f"{major[0]}/{major[1]} set from them; pass --anchors with "
                "precomputed major TSSs, or set tss_major_assay and "
                "tss_major_cell_type to the readout's own")
    return None


def major_tss(gene: Gene, theta: Dict[str, Any], rho: Resolved,
              backend: Backend) -> int:
    """The gene's dominant TSS: one forward pass per candidate, argmax.

    Returns the precomputed anchor when `--anchors` supplied one: the same
    quantity (it depends only on the model, the annotation and the anchor
    track set) without every run repeating the cohort's forward passes.
    """
    if gene.anchor_tss is not None:
        return gene.anchor_tss
    why = major_tss_unreadable(theta, backend.meta)
    if why:
        raise ConfigError(why)
    L = backend.meta.seq_len
    # The anchor's tracks, not the readout's: they differ on the
    # cell-type-agnostic arms, and Avsec 2021 defines the major TSS by these.
    tracks = backend.meta.tracks[(theta["tss_major_assay"],
                                 major_tss_cell_type(theta))]
    best, best_t = -math.inf, None
    for t in gene.gencode_tss:
        w = window_at(t, L)
        y = backend.forward(one_hot(w, gene, backend), replicate=1)
        b = bin_of(t, w, backend.meta)
        if b is None:
            continue
        v = reduce_over([y[b, k] for k in tracks], theta["track_agg"])
        if v > best:
            best, best_t = v, t
    if best_t is None:
        raise ConfigError(f"no usable candidate TSS for {gene.gid}")
    return best_t


def stable_seed(*parts: Any) -> int:
    """A reproducible 31-bit seed from arbitrary components.

    Not `hash()`, which Python salts per process, so every invocation would
    draw new ISM perturbations despite `seed: 0`; with Avsec 2021's
    `ism_shuffles: 1` no average damps that, and no score would reproduce.
    """
    payload = "|".join(repr(x) for x in parts).encode()
    return int(hashlib.sha256(payload).hexdigest()[:8], 16) % (2 ** 31)


def bin_of(pos: int, w: Window, meta: ModelMeta) -> Optional[int]:
    """Genomic position to output-bin index, or None if unpredicted.

    The output grid (`n_bins` wide, what the tracks index) is the centre of
    the input or token grid (`seq_len // bin_size`, what attention indexes,
    since attention runs before the crop), offset by `meta.crop_bins`.
    Omitting the offset raises nothing (Enformer: input bin 768 is a legal
    index into 896 output bins) and reads a crop width away. Hence None,
    never a clamp, which would make "unpredicted" read as the edge bin.
    """
    off = pos - w.start
    if off < 0 or off >= w.length:
        return None
    b = off // meta.bin_size - meta.crop_bins
    return b if 0 <= b < meta.n_bins else None


# ---- A.2 the gene scalar --------------------------------------------------

def unsquash(y: np.ndarray, rho: Resolved) -> np.ndarray:
    """Invert the squashing a model applies to its training targets; its
    form follows `transform_generation`, not the model name."""
    cs, e, sc = rho.clip_soft, rho.exponent, rho.scale
    if rho.meta.transform_generation == "old":
        y = y / sc
        if cs is not None:
            y = np.where(y > cs, (y - cs) ** 2 + cs, y)
        return np.power(np.maximum(y, 0.0), 1.0 / e)
    if cs is not None:
        y = np.where(y > cs, (y - cs + 1) ** 2 + cs - 1, y)
    y = -1.0 + np.power(np.maximum(y + 1.0, 0.0), 1.0 / e)
    return y / sc


def readout_bins(gene: Gene, w: Window, theta: Dict[str, Any],
                 meta: ModelMeta) -> Tuple[int, ...]:
    """The output bins the gene scalar reads."""
    if theta["region"] == "exons":
        # Mirrors baskerville's gene `output_slice`, whose `majority_overlap`
        # defaults to False at every CRISPRi call site, so `any` is the
        # released behaviour; validation refuses `fractional`, meaningless
        # for a bin *set*.
        #
        # `- meta.crop_bins` moves the exon onto the output grid, as
        # baskerville measures from the first predicted base; exact because
        # the crop is whole bins: floor((lo - c*bs)/bs) == floor(lo/bs) - c.
        # A wrong crop reads elsewhere silently (Borzoi's is 16 bins here,
        # not 5,120: BORZOI_META).
        out = set()
        bs = meta.bin_size
        for begin, end in gene.exons:
            lo = max(0, begin - w.start)
            hi = max(0, min(end, w.start + w.length) - w.start)
            if lo >= hi:
                continue                          # exon outside window
            if theta["bin_overlap"] == "majority":  # nearest edge; halves to even
                b0, b1 = int(round(lo / bs)), int(round(hi / bs))
            else:                                  # any overlap
                b0, b1 = int(math.floor(lo / bs)), int(math.ceil(hi / bs))
            b0, b1 = b0 - meta.crop_bins, b1 - meta.crop_bins
            out.update(b for b in range(b0, b1) if 0 <= b < meta.n_bins)
        return tuple(sorted(out))
    k = theta["tss_width"] // meta.bin_size

    def bins_at(pos: int) -> Tuple[int, ...]:
        """The k bins centred on `pos`, or () if `pos` is unpredicted; an
        even k takes its extra bin downstream. Shared so that `tss` and
        `all-tss` place the identical window."""
        i0 = bin_of(pos, w, meta)
        if i0 is None:
            return ()
        downstream = 1 if gene.strand == "+" else -1
        lo = i0 - (k - 1) // 2
        if k % 2 == 0 and downstream < 0:
            lo -= 1
        return tuple(b for b in range(lo, lo + k) if 0 <= b < meta.n_bins)

    if theta["region"] == "all-tss":
        # The readout half of `anchor=each-tss`, without the re-anchoring:
        # one window (1x the model calls, not 15.7x) whose readout sums
        # every TSS inside it, so the two halves can be varied apart.
        # `bin_of` bounds it to the predicted extent (Enformer 114,688 bp),
        # not the input length (196,608 bp). The anchor's own bins are always
        # included, since the screen's TSS need not be a GENCODE TSS, so
        # `all-tss` reads a superset of `tss` (same window, same anchor).
        out = set(bins_at(w.centre))
        for t in gene.gencode_tss:
            out.update(bins_at(t))
        return tuple(sorted(out))

    # `window-centre`, the default, reads wherever the anchor put the
    # window; `gene-tss` pins the readout to the gene while the anchor
    # still places the window.
    return bins_at(w.centre if theta["readout_anchor"] == "window-centre"
                   else gene.provided_tss)


# ---- THE FRAME GUARD ------------------------------------------------------------------------------------
# An augmentation moves the INPUT, so every read of that pass's OUTPUT (readout bins, track strands, the
# attention query, the ISM lesion) must move into the same frame. Four layers (docs/scoring.md):
#   1. ONE MAPPING. Only `frame_for` turns an augmentation into a readout frame (strand, whole-bin offset,
#      mirror); GENE-SCALAR and the attention query take their bins from it.
#   2. NO SILENT DEFAULT. attribution_map and ism_map run each model pass inside `augmented_frame(a)`; a
#      readout built there for any other augmentation (a forgotten `aug=` included) raises FrameError.
#   3. AN EXACT PROBE ON THE REAL GEOMETRY before the first model call: `frame_selftest`.
#   4. THE REAL MODEL AGREES WITH ITSELF across rc, from the passes the run makes: `FrameAgreementGate`.


class FrameError(ConfigError):
    """An augmentation and the readout disagree about which frame the model's output is in."""


#: The fields of `Aug` the frame mapping knows (checked at import, under the `Aug` definition).
_FRAME_FIELDS = ("shift", "rc")


@dataclass(frozen=True)
class ReadoutFrame:
    """Where the gene's readout sits in the OUTPUT of a pass on an augmented input: the strand whose
    tracks carry the gene (swapped under rc), a whole-bin offset (`shift_bins`, applied first) and a
    mirror (rc, applied second) -- the order `augment` shifts and then reverse-complements in."""
    strand: str
    offset: int
    mirror: bool

    def map_bins(self, bins: Iterable[int], meta: "ModelMeta") -> Tuple[int, ...]:
        out = [b + self.offset for b in bins]
        if self.mirror:
            out = [meta.n_bins - 1 - b for b in out]
        bad = [b for b in out if not 0 <= b < meta.n_bins]
        if bad:
            raise FrameError(f"readout bins {bad[:5]} fall off the {meta.n_bins}-bin output under {self}")
        return tuple(sorted(out))


def shift_bins(shift: int, meta: "ModelMeta") -> int:
    """Whole OUTPUT bins an input shift of `shift` bp moves the gene's readout by: 0 for a shift under half
    a bin (the readout stays, as Basenji, Avsec 2021 and calico define shift augmentation), shift //
    bin_size for an exact multiple of the bin size (the readout follows; AlphaGenome's 1 bp heads make every
    shift one). Anything in between is refused: the readout would sit a fraction of a bin off."""
    bs = meta.bin_size
    if shift % bs == 0:
        return shift // bs
    if 2 * abs(shift) < bs:
        return 0
    raise FrameError(f"a {shift} bp shift on {meta.name}'s {bs} bp output bins is neither under half a bin "
                     f"nor a whole number of bins; use |shift| < {bs // 2 + (bs % 2)} or a multiple of {bs}")


#: The augmentation of the model pass currently running, innermost last (`augmented_frame`).
_FRAME_STACK: List[Optional["Aug"]] = []


def _aug_key(a: Optional["Aug"]) -> Tuple[int, bool]:
    return (0, False) if a is None else (int(a.shift), bool(a.rc))


class augmented_frame:
    """Context: every model pass inside runs on an input augmented by `a`. A readout built for any other
    augmentation inside it -- above all the `aug=None` a forgotten argument leaves -- raises FrameError."""

    def __init__(self, a: Optional["Aug"]):
        self.a = a

    def __enter__(self):
        _FRAME_STACK.append(self.a)
        return self

    def __exit__(self, *exc):
        _FRAME_STACK.pop()
        return False


def frame_for(gene: "Gene", aug: Optional["Aug"], meta: "ModelMeta") -> ReadoutFrame:
    """THE mapping from an augmentation to the frame the gene's readout must be read in. `aug=None` is the
    forward reference."""
    if _FRAME_STACK and _aug_key(aug) != _aug_key(_FRAME_STACK[-1]):
        raise FrameError(f"the readout of {gene.gid} was built for augmentation {aug!r} inside a model pass "
                         f"on an input augmented by {_FRAME_STACK[-1]!r}; pass `aug=` the pass's own one")
    if aug is None:
        return ReadoutFrame(gene.strand, 0, False)
    off = shift_bins(aug.shift, meta)
    if not aug.rc:
        return ReadoutFrame(gene.strand, off, False)
    return ReadoutFrame({"+": "-", "-": "+"}.get(gene.strand, gene.strand), off, True)


def gene_scalar_fn(gene: Gene, w: Window, theta: Dict[str, Any],
                   rho: Resolved, only_bin: Optional[int] = None,
                   per_track: bool = False,
                   aug: Optional["Aug"] = None) -> Callable[[np.ndarray], Any]:
    """The gene's scalar readout, curried for differentiation.

    `only_bin` keeps one readout bin, for `bin_abs_order: before` (one
    gradient per bin). `per_track` returns one value per resolved track
    instead of a float, for `track_abs_order: before`; that is no scalar to
    differentiate, so only the ISM arm asks for it. `aug` is the
    augmentation the INPUT went through (None = the forward reference): the
    bins and strand mask are resolved in the forward frame and moved into
    the augmented one by `frame_for`, so `only_bin` is in forward-frame
    coordinates.
    """
    meta = rho.meta
    frame = frame_for(gene, aug, meta)
    tracks = list(rho.tracks)
    if rho.strand_mask_on:
        # rho.track_strands, not meta.track_strand: resolved against this
        # track set, it cannot pick up another set's strand.
        tracks = [t for t, st in zip(tracks, rho.track_strands)
                  if st in (None, frame.strand)]
    if not tracks:
        raise ConfigError(
            f"strand mask removed every track for {gene.gid} "
            f"({gene.strand})")
    bins = readout_bins(gene, w, theta, meta)
    if not bins:
        raise ConfigError(f"no readout bins for {gene.gid} in this window")
    if only_bin is not None:
        if only_bin not in bins:
            raise ConfigError(
                f"only_bin={only_bin} is not a readout bin of "
                f"{gene.gid}: {bins}")
        bins = (only_bin,)
    bins = frame.map_bins(bins, meta)      # into the augmented input's frame (identity for aug=None)
    # Only the rows lo..hi-1 are read, so they are sliced out before any arithmetic: a 1 bp model has a
    # million rows. Each row is reduced exactly as in y[:, tracks], which numpy lays out column-major and
    # sums along the tracks in order; a single-row slice would be summed pairwise, hence two rows at least.
    lo = max(0, min(min(bins), meta.n_bins - 2))
    hi = max(max(bins) + 1, lo + 2)
    rows = [b - lo for b in bins]

    def per_track_readout(z: np.ndarray) -> np.ndarray:
        """One value per resolved track: the scalar path one axis over, the
        cross-track step skipped (the caller takes |.| per track)."""
        tot = _reduce_axis(np.asarray(z, dtype=np.float64)[rows, :],
                           axis=0, op=FROZEN_BIN_AGG)
        if not theta["log_scalar"]:
            return tot
        arg = tot + FROZEN_PSEUDOCOUNT + LOG_EPS
        with np.errstate(divide="ignore", invalid="ignore"):
            lg = np.log2(arg) if meta.log_base == "2" else np.log(arg)
        return np.where(arg > 0.0, lg, -np.inf)

    def multi_assay_readout(z: np.ndarray) -> float:
        """`assay=multi`: log each assay separately, then sum, which makes
        the readout scale-free (ENFORMER_MULTI_GROUPS says why):

            u = sum_a log( agg_bins( agg_tracks( E_a ) ) + pc )
        """
        groups = MULTI_GROUPS.get(
            (meta.name, theta["assay"], theta["cell_type"]), ())
        n_want = sum(n for _, n in groups)
        if n_want != len(tracks):
            raise ConfigError(
                f"assay=multi group sizes sum to {n_want} but "
                f"{len(tracks)} tracks resolved for {gene.gid}: the "
                "contiguous-slice assumption is broken (a strand "
                "mask, or a changed declaration), so the per-assay "
                "split would silently mis-group tracks")
        acc, off = 0.0, 0
        for _name, gn in groups:
            gz = z[:, off:off + gn]
            off += gn
            gper = _reduce_axis(gz, axis=1, op=theta["track_agg"])
            gtot = reduce_over([gper[b] for b in rows], FROZEN_BIN_AGG)
            garg = gtot + FROZEN_PSEUDOCOUNT + LOG_EPS
            if garg <= 0.0:
                return -math.inf
            acc = acc + (math.log(garg, 2) if meta.log_base == "2"
                         else math.log(garg))
        return float(acc)

    def scalar(y: np.ndarray) -> Any:
        z = y[lo:hi, tracks]
        if theta["inverse_transform"]:
            z = unsquash(z, rho)
        if per_track:
            return per_track_readout(z)
        # Gated on the assay value, so every other arm takes the plain
        # path below bit for bit.
        if theta["assay"] == "multi":
            return multi_assay_readout(z)
        per_bin = _reduce_axis(z, axis=1, op=theta["track_agg"])
        total = reduce_over([per_bin[b] for b in rows], FROZEN_BIN_AGG)
        if not theta["log_scalar"]:
            return float(total)
        arg = total + FROZEN_PSEUDOCOUNT + LOG_EPS
        if arg <= 0.0:
            return -math.inf
        return float(math.log(arg, 2) if meta.log_base == "2"
                     else math.log(arg))

    # Advertise exactly which entries of `y` the scalar reads: backends form
    # dU/dy on only these.
    scalar.bins = bins            # type: ignore[attr-defined]
    scalar.tracks = tuple(tracks)  # type: ignore[attr-defined]
    # The transform constants belong to the track set, not the run (CAGE and
    # RNA-seq differ on K562): a backend mirroring this scalar must un-squash
    # with these, since one backend can differentiate two readouts while its
    # own `rho` holds one set.
    scalar.xform = (  # type: ignore[attr-defined]
        rho.scale, rho.exponent, rho.clip_soft)
    # The frame the bins and tracks were mapped into.
    scalar.frame = frame  # type: ignore[attr-defined]
    # The reduction chain, declared so a backend can form dU/dy in closed form when the scalar is
    # linear-then-log, and gate it against this closure (backend_enformer). `transform_generation ==
    # "none"` means un-squashing is the identity whatever `inverse_transform` says.
    scalar.ops = {"track_agg": theta["track_agg"],  # type: ignore[attr-defined]
                  "log_scalar": bool(theta["log_scalar"]),
                  "inverse_transform": bool(theta["inverse_transform"]),
                  "transform_generation": meta.transform_generation, "log_base": meta.log_base,
                  "multi": theta["assay"] == "multi", "per_track": bool(per_track),
                  "only_bin": only_bin, "pseudocount": FROZEN_PSEUDOCOUNT, "eps": LOG_EPS}
    # The un-logged readout T beside the scalar that is differentiated; backends report it per pass
    # (`_last_T`), which the frame agreement gate reads.
    if theta["log_scalar"] and theta["assay"] != "multi" and not per_track:
        scalar.linear = gene_scalar_fn(  # type: ignore[attr-defined]
            gene, w, dict(theta, log_scalar=False), rho, only_bin=only_bin,
            per_track=False, aug=aug)
    else:
        scalar.linear = scalar  # type: ignore[attr-defined]
    return scalar


def _reduce_axis(a: np.ndarray, axis: int, op: str) -> np.ndarray:
    """`reduce_over` one axis of an array instead of a sequence."""
    if op == "sum":
        return a.sum(axis=axis)
    if op == "mean":
        return a.mean(axis=axis)
    if op == "max":
        return a.max(axis=axis)
    raise ConfigError(f"unknown reduction {op!r}")


# ---- A.3 the attribution map ---------------------------------------------

# --- reference genome ------------------------------------------------------
# Set by --fasta, not a PARAMS setting: which FASTA sits on this disk is a
# runtime fact (the manifest's runtime block), not a scientific choice (the
# cache key).
_REFERENCE: Dict[str, Any] = {"path": None, "handle": None}
_BASE_INDEX = {"A": 0, "C": 1, "G": 2, "T": 3, "a": 0, "c": 1, "g": 2, "t": 3}
#: The same map as a 256-entry table over byte values, for `one_hot`; -1 = not a base (N etc).
_BASE_LUT = np.full(256, -1, dtype=np.int64)
for _c, _i in _BASE_INDEX.items():
    _BASE_LUT[ord(_c)] = _i


def set_reference(path: Optional[str]) -> None:
    """Name the indexed FASTA that `one_hot` reads. Called once."""
    _REFERENCE["path"] = path
    _REFERENCE["handle"] = None
    if path and not os.path.exists(path):
        raise ConfigError(f"reference FASTA not found: {path}")


def _reference_handle():
    """The open FASTA, opened on first use."""
    if _REFERENCE["handle"] is None:
        if not _REFERENCE["path"]:
            raise ConfigError(
                "no reference genome. Pass --fasta <hg38.fa> (indexed).\n"
                "  Refusing to invent sequence: a synthetic fallback "
                "here would run the model on random DNA\n  and emit "
                "plausible, meaningless scores. gradient x input is "
                "defined against the REFERENCE\n  nucleotide, so "
                "without the real sequence the method is not the "
                "method.")
        import pyfaidx
        _REFERENCE["handle"] = pyfaidx.Fasta(_REFERENCE["path"], as_raw=True,
                                             sequence_always_upper=True)
    return _REFERENCE["handle"]


@lru_cache(maxsize=64)
def _reference_seq(chrom: str, start: int, length: int) -> str:
    """`length` bp from `start`, N-padded past either contig end (a window
    centred near a telomere overhangs it)."""
    fa = _reference_handle()
    if chrom not in fa:
        raise ConfigError(f"{chrom!r} is not in {_REFERENCE['path']}")
    n = len(fa[chrom])
    lo, hi = max(0, start), min(n, start + length)
    seq = fa[chrom][lo:hi] if hi > lo else ""
    if start < 0:
        seq = "N" * (-start) + seq
    if start + length > n:
        seq = seq + "N" * (start + length - n)
    return seq[:length]


def one_hot(w: Window, gene: Gene, backend: Backend) -> np.ndarray:
    """Reference sequence of the window, one-hot (L, 4).

    A non-ACGT base (N) is an all-zero row. Stand-in backends
    (`SYNTHETIC_SEQUENCE`) get deterministic pseudo-sequence: their "model"
    is arithmetic, and real DNA tells it nothing. Every real backend needs
    the FASTA (`_reference_handle` says why).
    """
    if isinstance(backend, SyntheticBackend) or getattr(backend, "SYNTHETIC_SEQUENCE", False):
        digest = hashlib.sha256(
            f"{gene.chrom}:{w.start}:{w.length}".encode()).hexdigest()
        rng = np.random.RandomState(int(digest[:8], 16))
        idx = rng.randint(0, 4, size=w.length)
        x = np.zeros((w.length, 4), dtype=np.float64)
        x[np.arange(w.length), idx] = 1.0
        return x
    seq = _reference_seq(gene.chrom, w.start, w.length)
    x = np.zeros((w.length, 4), dtype=np.float64)
    # Byte-table lookup: identical to `_BASE_INDEX.get(c, -1)` per character (FASTA is ASCII) and ~200x
    # faster than a per-character generator over a 1 Mb window.
    idx = _BASE_LUT[np.frombuffer(seq.encode("latin-1"), dtype=np.uint8)]
    keep = idx >= 0
    x[np.nonzero(keep)[0], idx[keep]] = 1.0
    return x


def attribution_map(w: Window, gene: Gene, r: Any, a: Aug,
                    theta: Dict[str, Any], rho: Resolved,
                    backend: Backend) -> np.ndarray:
    """The positional attribution map for one augmentation.

    Gradient and attention only: ISM returns per-enhancer signed draws, not
    a positional map to un-augment, so callers reach `ism_map` directly.
    """
    x = augment(one_hot(w, gene, backend), a)
    with augmented_frame(a):
        if theta["method"] == "gradient":
            M = gradient_map(x, gene, w, r, theta, rho, backend, a)
        elif theta["method"] == "attention":
            M = attention_map(x, w, r, theta, backend, gene, a)
        else:
            raise ConfigError("attribution_map does not handle "
                              f"method={theta['method']!r}")
    M = unaugment(M, a)
    return M


def gradient_map(x: np.ndarray, gene: Gene, w: Window, r: Any,
                 theta: Dict[str, Any], rho: Resolved,
                 backend: Backend, a: Optional[Aug] = None) -> np.ndarray:
    """The gradient of the gene scalar at the reference sequence.

    `bin_abs_order` places the absolute value relative to the readout-bin
    sum, which Avsec 2021 leaves open: "'CAGE at TSS' always means summing
    the absolute gradient values from three adjacent bins, as is also done
    in gene-focused model evaluation." By word order that is |.| per bin,
    then summed (`before`, one backward pass per readout bin); by the
    cross-reference, where the sum is over predictions, it is the gradient
    of the summed readout, absolutised once (`after`, the default, one
    pass). The two differ only where a base pushes the readout bins in
    opposite directions.
    """
    # An all-zero row (N) argmaxes to A, so ambiguous bases read the
    # A channel rather than raising.
    ref = x.argmax(axis=1)
    idx = np.arange(x.shape[0])

    def at_ref(scalar: Callable[[np.ndarray], float]) -> np.ndarray:
        G = backend.scalar_gradient(x, r, scalar)
        if FREE_MEAN_SUBTRACT:
            # Both terms, so `mean_subtract` stays choosable after the map
            # exists: they span A (false) and A - m (true) exactly. Positions
            # stay on axis 0, the map length `reduce_pair` reads.
            return np.stack([G[idx, ref], G.mean(axis=1)], axis=1)     # (L, 2)
        if theta["mean_subtract"]:
            G = G - G.mean(axis=1, keepdims=True)
        return G[idx, ref]

    if theta["bin_abs_order"] == "before":
        bins = readout_bins(gene, w, theta, rho.meta)
        return sum(
            np.abs(at_ref(gene_scalar_fn(gene, w, theta, rho, only_bin=b, aug=a)))
            for b in bins)
    return at_ref(gene_scalar_fn(gene, w, theta, rho, aug=a))


def attention_map(x: np.ndarray, w: Window, r: Any, theta: Dict[str, Any],
                  backend: Backend, gene: Optional[Gene] = None,
                  a: Optional[Aug] = None) -> np.ndarray:
    """Attention from the TSS tokens, spread back over base pairs.

    The query is the gradient path's readout bins, not one token: Avsec
    2021's "at the TSS" (`gradient_map`) governs the attention query as much
    as the gradient readout, and a single-token query runs high against its
    Figure 2b. The reference TensorFlow implementation averages tokens 767
    to 769: `readout_bins` (447, 448, 449) plus the crop, added because
    attention lives on the uncropped token grid.
    """
    A = backend.attention(x, r, FROZEN_ATTENTION_AGGREGATION)
    meta = backend.meta
    if A.shape[0] != meta.seq_len // meta.bin_size:
        raise ConfigError(
            f"{meta.name}'s attention has {A.shape[0]} tokens, not one per "
            f"{meta.bin_size} bp bin ({meta.seq_len // meta.bin_size}); set "
            "ModelMeta.attention_bp so that validate refuses method=attention")
    if gene is not None:
        bins = frame_for(gene, a, meta).map_bins(       # in x's frame
            readout_bins(gene, w, theta, meta), meta)
        q = [b + meta.crop_bins for b in bins]   # output bin -> token
        q = [i for i in q if 0 <= i < A.shape[0]]
    else:
        q = []
    if not q:                          # no gene, or all off-grid
        q = [min(A.shape[0] - 1, (w.length // 2) // meta.bin_size)]
    row = A[q].mean(axis=0)
    return np.repeat(row, meta.bin_size)[: w.length]


def perturb(x: np.ndarray, p: int, q: int, mode: str,
            rng: np.random.RandomState) -> np.ndarray:
    """A copy of `x` with the span [p, q) replaced, per `mode`."""
    xp = x.copy()
    seg = x[p:q]
    n = q - p
    if mode == "random-probs":
        # Uniform random values per channel, not a random base: no valid
        # one-hot and, like a zero block, off-manifold (an input the model
        # never saw in training). It matches one Fulco distance bin best,
        # but within that bin's sampling interval; on Gasperini it is the
        # worst mode tested.
        xp[p:q] = rng.rand(n, 4).astype(x.dtype)
    elif mode == "zero-replace":
        # All-zero, no base set: the only mode that removes sequence without
        # adding any. A uniform-random block (50% GC, no CpG depletion) is new
        # sequence to the model, so |f(mod) - f(ref)| mixes "this element is
        # gone" with "a new element sits here"; BPNet's reference input is all
        # zeros too. Not the default: Avsec 2021 says a random sequence, and
        # that reading reproduces most of its bars. Deterministic, so `rng`
        # and `ism_shuffles` are inert and there is no draw variance.
        xp[p:q] = 0.0
    elif mode == "random-replace":
        xp[p:q] = 0.0
        xp[np.arange(p, q), rng.randint(0, 4, size=n)] = 1.0
    elif mode == "genomic-replace":
        # Avsec 2021's "replaced by a random sequence" read as real genome:
        # how much more the gene depends on this element than on a typical
        # piece of genome there. On-manifold, it ties for the best mode on
        # one Fulco distance bin. The donor comes from the same window, away
        # from the span itself and the TSS, so the promoter is never copied
        # into the enhancer slot.
        L = x.shape[0]
        # Scaled with the window: a fixed 5 kb could leave a short window no
        # legal donor, silently making this mode a shuffle.
        guard = min(5000, L // 20)
        tss_lo, tss_hi = L // 2 - guard, L // 2 + guard
        for _ in range(64):
            r0 = int(rng.randint(0, L - n))
            if (not (r0 < q and p < r0 + n)
                    and not (r0 < tss_hi and tss_lo < r0 + n)):
                xp[p:q] = x[r0:r0 + n]
                break
        else:            # pathological window; fall back to a shuffle
            xp[p:q] = seg[rng.permutation(n)]
    elif mode == "mononuc-shuffle":
        xp[p:q] = seg[rng.permutation(n)]
    elif mode == "dinuc-shuffle":
        # Not dinucleotide-preserving despite the name: a block shuffle of
        # adjacent 2-mers, so only even-offset dinucleotides survive. It is
        # Linder 2025's `--dinuc_shuffle` (which scatters where this gathers:
        # inverse permutations, the same distribution); the field's meaning
        # of the phrase is `eulerian-dinuc-shuffle`.
        pairs = [seg[i:i + 2] for i in range(0, n, 2)]
        order = rng.permutation(len(pairs))
        xp[p:q] = np.concatenate([pairs[i] for i in order], axis=0)[:n]
    elif mode == "eulerian-dinuc-shuffle":
        # The Altschul-Erickson shuffle (`dinuc_shuffle`), what deeplift,
        # ChromBPNet, GRAMMAR and CREME mean by "dinucleotide shuffle": the
        # only mode preserving dinucleotide frequency exactly (CpG depletion
        # included), so the only compositionally neutral ISM null.
        xp[p:q] = dinuc_shuffle(seg, rng=rng).astype(x.dtype)
    else:
        raise ConfigError(f"unknown ism_mode {mode!r}")
    return xp


def ism_map(gene: Gene, enhancers: Sequence[Enhancer], w: Window,
            r: Any, a: Aug, theta: Dict[str, Any], rho: Resolved,
            backend: Backend) -> Tuple[Dict[str, np.ndarray], float]:
    """The signed ISM draws per enhancer, and the shared wild type. Every forward pass runs inside
    `augmented_frame(a)`."""
    with augmented_frame(a):
        return _ism_map_in_frame(gene, enhancers, w, r, a, theta, rho, backend)


def _ism_map_in_frame(gene: Gene, enhancers: Sequence[Enhancer], w: Window,
                      r: Any, a: Aug, theta: Dict[str, Any], rho: Resolved,
                      backend: Backend) -> Tuple[Dict[str, np.ndarray], float]:
    """The body of `ism_map`."""
    x = augment(one_hot(w, gene, backend), a)
    per_track = theta["track_abs_order"] == "before"                # A.3 1b
    # The lesion is placed in x's (augmented) frame below, so the readout must be too.
    scalar = gene_scalar_fn(gene, w, theta, rho, per_track=per_track, aug=a)
    u_wt = scalar(backend.forward(x, r))                            # A.3 2
    D: Dict[str, np.ndarray] = {}
    P = theta["ism_shuffles"]
    half = theta["ism_window"] // 2
    mode = FROZEN_ISM_WINDOW_MODE
    for e in enhancers:                                             # A.3 4
        m0 = e.mid() - w.start
        if not (0 <= m0 < w.length):
            continue
        # A.3 5-6  Place the lesion. The midpoint gates scoreability in every
        # mode, so all three score the same pairs and their rankings stay
        # comparable; only the span differs. `center` is Avsec 2021's reading.
        if mode == "center":
            # Under rc this is one base off the exact mirror of the forward
            # lesion (augment_interval gives [p + 1, q + 1)): the rc pass
            # perturbs forward bases [m0 - half + 1, m0 + half + 1). The
            # published rc ISM tables carry that offset; the frame probe
            # checks augment_interval, not this placement.
            m = augment_position(m0, a, w.length)                   # A.3 5
            p, q = m - half, m - half + theta["ism_window"]         # A.3 6
        elif mode == "start":
            s0 = e.start - w.start
            p, q = augment_interval(s0, s0 + theta["ism_window"],
                                    a, w.length)
        elif mode == "element":
            p, q = augment_interval(e.start - w.start, e.end - w.start,
                                    a, w.length)
        else:
            raise ConfigError(f"unknown ism_window_mode {mode!r}")
        want = q - p                              # intended span, pre-clip
        # Clip, do not discard: the midpoint is inside the window (checked
        # above), so the pair is scoreable; discarding would score pairs near
        # the window edge 0.0 where gradient and attention score them. Python
        # slicing truncates Avsec 2021's `seq[mid-1000 : mid+1000]` the same
        # way. `max(0, p)` matters on its own: a negative p would wrap the
        # slice to the far end of the sequence.
        p, q = max(0, p), min(w.length, q)                          # A.3 7
        # Guard on the intended span, not `ism_window`: under `element` it is
        # the element, legitimately shorter than half a window. For `center`
        # (want == ism_window) it is the same test, and only a backstop: the
        # midpoint is inside, so at least half the span survives the clip.
        if q - p < max(1, want // 2):
            continue
        # A.3 7b  The RNG is keyed on the pair, so each pair's noise is
        # independent and averages out across the ranking instead of being
        # common-mode.
        rng = np.random.RandomState(
            stable_seed(theta["seed"], gene.gid, e.eid, r, a.shift, a.rc))
        # Shape () for the scalar readout, (T,) under track_abs_order=before.
        d = np.empty((P,) + np.shape(u_wt), dtype=np.float64)
        for j in range(P):                                          # A.3 8-10
            xp = perturb(x, p, q, theta["ism_mode"], rng)
            d[j] = u_wt - scalar(backend.forward(xp, r))
        D[e.eid] = d
    return D, u_wt                                                  # A.3 11


# ---- the frame guard, layers 3 and 4 ---------------------------------------

class _ProbeOutput:
    """A (n_bins, n_tracks) prediction held as columns: the gene scalar reads
    only its readout rows, and a dense Borzoi or AlphaGenome array would
    cost a gigabyte to say so."""

    def __init__(self, cols: Dict[int, np.ndarray], n_bins: int):
        self.cols = cols
        self.shape = (n_bins, (max(cols) + 1) if cols else 0)

    def __getitem__(self, key):
        rows, cols = key
        if isinstance(cols, (list, tuple, np.ndarray)):
            return np.stack([self.cols[int(c)][rows] for c in cols], axis=1)
        return self.cols[int(cols)][rows]

    def with_entry(self, b: int, t: int, v: float) -> "_ProbeOutput":
        cols = dict(self.cols)
        c = cols[t].copy()
        c[b] = v
        cols[t] = c
        return _ProbeOutput(cols, self.shape[0])


class FrameProbeBackend(Backend):
    """An exactly equivariant stand-in on a model's real geometry (layer 3).

    Track t of output bin b sums a per-base weight over the bases it covers:

        y[b, t] = sum_{i in bin b} H[strand(t)] . x_i

    with H['+'] = (1, 2, 3, 5) over (A, C, G, T), H['-'] its complement
    (5, 3, 2, 1) and an unstranded track complement-symmetric (1, 5, 5, 1);
    H['+'] + H['-'] depends on the base, so a strand-averaging readout still
    sees the sequence. As every crop is symmetric and whole bins, exactly:

        reverse complement:    y_rc[n_bins - 1 - b, t] = y[b, partner(t)]
        whole-bin shift by k:  y_k[b + k, t]           = y[b, t]

    (partner swaps '+' and '-'; the shift holds away from the zero-filled
    edge). A correct frame gives an augmented pass the forward pass's gene
    scalar, un-augmented gradient map, ISM wild type and attention row; a
    wrong mirror reads other bases, an unswapped strand the other weights,
    an offset a neighbouring bin. Only the weights are invented: the
    geometry, track indices and strands are the model's own. dU/dy is
    closed-form for linear-then-log readouts, gated by central differences;
    anything else is differenced entry by entry.
    """
    SYNTHETIC_SEQUENCE = True    # one_hot() gives it pseudo-sequence, no FASTA
    H = {"+": np.array([1.0, 2.0, 3.0, 5.0]),
         "-": np.array([5.0, 3.0, 2.0, 1.0]),
         None: np.array([1.0, 5.0, 5.0, 1.0])}
    MAX_ATTENTION_TOKENS = 4096

    def __init__(self, meta: ModelMeta, rho: Resolved):
        self.meta = meta
        self.strand_of = {int(t): st
                          for t, st in zip(rho.tracks, rho.track_strands)}

    def _profile(self, x: np.ndarray, h: np.ndarray) -> np.ndarray:
        bs, nb = self.meta.bin_size, self.meta.n_bins
        off = self.meta.crop_bins * bs
        return (x @ h)[off: off + nb * bs].reshape(nb, bs).sum(axis=1)

    def forward(self, x: np.ndarray, replicate: Any) -> Any:
        prof: Dict[Optional[str], np.ndarray] = {}
        cols: Dict[int, np.ndarray] = {}
        for t, st in self.strand_of.items():
            if st not in prof:
                prof[st] = self._profile(x, self.H[st])
            cols[t] = prof[st]
        return _ProbeOutput(cols, self.meta.n_bins)

    @staticmethod
    def _fd(scalar_fn, y, b: int, t: int) -> float:
        v = float(y.cols[t][b])
        h = 1e-3 * max(1.0, abs(v))
        return (float(scalar_fn(y.with_entry(b, t, v + h)))
                - float(scalar_fn(y.with_entry(b, t, v - h)))) / (2.0 * h)

    def _dU_dy(self, y, scalar_fn) -> np.ndarray:
        bins, tracks = list(scalar_fn.bins), list(scalar_fn.tracks)
        ops = getattr(scalar_fn, "ops", None) or {}
        if (ops and not ops.get("multi") and not ops.get("per_track")
                and ops.get("track_agg") in ("sum", "mean")):
            Y = np.stack([y.cols[t][bins] for t in tracks],
                         axis=1).astype(np.float64)
            if (ops["inverse_transform"]
                    and ops["transform_generation"] != "none"):
                sc, ex, cs = scalar_fn.xform
                rr = SimpleNamespace(scale=sc, exponent=ex, clip_soft=cs,
                                     meta=self.meta)
                hY = 1e-4 * np.maximum(1.0, np.abs(Y))
                dY = (unsquash(Y + hY, rr) - unsquash(Y - hY, rr)) / (2.0 * hY)
            else:
                dY = np.ones_like(Y)
            w_t = 1.0 if ops["track_agg"] == "sum" else 1.0 / len(tracks)
            d_total = 1.0
            if ops["log_scalar"]:
                arg = float(scalar_fn.linear(y)) + ops["pseudocount"] + ops["eps"]
                d_total = 1.0 / (arg * (math.log(2.0)
                                        if ops["log_base"] == "2" else 1.0))
            g = d_total * w_t * dY
            rng = np.random.RandomState(0)
            ok = True
            for _ in range(min(4, g.size)):      # gate against the closure
                i, j = rng.randint(len(bins)), rng.randint(len(tracks))
                fd = self._fd(scalar_fn, y, bins[i], tracks[j])
                if abs(fd - g[i, j]) > 1e-5 * max(1e-300, abs(fd), abs(g[i, j])):
                    ok = False
                    break
            if ok:
                return g
        if len(bins) * len(tracks) > 20_000:
            raise FrameError(
                "frame probe: the gene scalar's reduction is not the "
                f"linear-then-log form the probe differentiates in closed "
                f"form (ops={ops}), and {len(bins)} x {len(tracks)} readout "
                "entries are too many to difference one by one")
        g = np.zeros((len(bins), len(tracks)))
        for i, b in enumerate(bins):
            for j, t in enumerate(tracks):
                g[i, j] = self._fd(scalar_fn, y, b, t)
        return g

    def scalar_gradient(self, x: np.ndarray, replicate: Any,
                        scalar_fn: Callable[[np.ndarray], float]) -> np.ndarray:
        y = self.forward(x, replicate)
        g = self._dU_dy(y, scalar_fn)                               # (B, T)
        Ht = np.stack([self.H[self.strand_of[int(t)]]
                       for t in scalar_fn.tracks])
        wb = g @ Ht                        # (B, 4): dU/dx per base of bin b
        bs = self.meta.bin_size
        off = self.meta.crop_bins * bs
        G = np.zeros(x.shape, dtype=np.float64)
        for i, b in enumerate(scalar_fn.bins):
            G[off + b * bs: off + (b + 1) * bs, :] = wb[i]
        lin = getattr(scalar_fn, "linear", None)
        self._last_T = float(lin(y)) if lin is not None else float("nan")
        self._last_u = float(scalar_fn(y))
        return G

    def attention(self, x: np.ndarray, replicate: Any, how: str) -> np.ndarray:
        """Token q attends to token k with weight s(q) exp(-|q - k| / 64).

        s is complement-symmetric content, so the map is mirror
        equivariant: A_rc[n-1-q, n-1-k] = A[q, k]. On the input token
        grid, as `attention_map` expects.
        """
        bs = self.meta.bin_size
        n_tok = self.meta.seq_len // bs
        sv = (x @ self.H[None]).reshape(n_tok, bs).sum(axis=1)
        k = np.arange(n_tok)
        return sv[:, None] * np.exp(-np.abs(k[:, None] - k[None, :]) / 64.0)


#: The probe's reports for this process, keyed by the geometry and
#: readout each one certified.
_FRAME_SELFTEST_DONE: Dict[Any, Dict[str, Any]] = {}
#: The report of the run in progress; the manifest records it under
#: `runtime.frame_guard`.
FRAME_REPORT: Dict[str, Any] = {}


def _probe_genes(meta: ModelMeta, bs: int,
                 attempt: int = 0) -> Tuple[Window, List[Gene]]:
    """Two genes, one per strand, in one window, with readouts NOT symmetric
    about the centre, so a mirrored or offset read lands on other bases.
    `attempt` moves the window by whole bins: the same geometry on another
    pseudo-sequence (`frame_selftest` searches for one with teeth).
    """
    c = 50_000_000 + 7 * bs + 3 + attempt * 1000 * bs
    w = window_at(c, meta.seq_len)
    span = max(bs, 32)
    exons = ((c - 90 * span, c - 77 * span), (c + 29 * span, c + 37 * span),
             (c + 300 * span + 5, c + 380 * span))
    lo = w.start + meta.crop_bins * bs + 4 * bs
    hi = w.start + w.length - meta.crop_bins * bs - 4 * bs
    exons = tuple((max(lo, a), min(hi, b)) for a, b in exons
                  if min(hi, b) > max(lo, a))
    out = []
    for strand in "+-":
        tss = c + (5 * bs + 17 if strand == "+" else -(9 * bs) - 11)
        extra = tuple(t for t in (c + 61 * span + 1, c - 140 * span)
                      if lo < t < hi)
        out.append(Gene(gid=f"FRAMEPROBE{strand}", chrom="chrFrameProbe",
                        strand=strand, provided_tss=tss,
                        gencode_tss=(tss,) + extra, exons=exons,
                        gencode=None))
    return w, out


def frame_selftest(meta: ModelMeta, theta: Dict[str, Any]) -> Dict[str, Any]:
    """Layer 3: certify this geometry and readout before any model call.

    Drives the production gene scalar, gradient map (through
    `attribution_map`, so `augment` and `unaugment` too), ISM lesion mapping
    and, where cheap, attention map through `FrameProbeBackend`, for a '+'
    and a '-' gene, under rc, whole-bin shifts both ways, their compositions
    and the run's own whole-bin augmentations: each augmented pass must
    reproduce the forward pass. The probe must also be able to fail: the
    forward frame read on the rc pass must change the readout, or it says
    it is blind. Raises FrameError; returns the report the manifest records.
    """
    key = (meta.name, meta.seq_len, meta.bin_size, meta.n_bins,
           FREE_MEAN_SUBTRACT,
           tuple(sorted((k, repr(v)) for k, v in theta.items()
                        if not str(k).startswith("_"))))
    if key in _FRAME_SELFTEST_DONE:
        return _FRAME_SELFTEST_DONE[key]
    th = dict(theta, replicates=1, tss_major=False)
    rho = resolve(th, meta)
    probe = FrameProbeBackend(meta, rho)
    bs = meta.bin_size
    augs = [Aug(0, True), Aug(bs, False), Aug(-2 * bs, False), Aug(bs, True),
            Aug(-3 * bs, True)]
    run_augs: List[Aug] = []
    if theta.get("tta") not in (None, "none"):
        k = theta.get("tta_shift_bp") or 0
        rcs = ((False, True) if ("rc" in theta["tta"]
                               or theta["tta"] == "avsec8") else (False,))
        run_augs = [Aug(sh, rc) for sh in range(-k, k + 1) for rc in rcs]
    for a in run_augs:
        if _aug_key(a) != (0, False) and a.shift % bs == 0 and a not in augs:
            augs.append(a)                     # exact for whole-bin shifts
    w, genes = _probe_genes(meta, bs)

    def close(u, v):
        u = np.asarray(u, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        return (u.shape == v.shape
                and bool(np.all(np.abs(u - v) <= 1e-9 * (1.0 + np.abs(v)))))

    def rc_teeth(g, w):
        """Does reading the forward frame on the rc pass change g's readout?"""
        try:
            f = gene_scalar_fn(g, w, th, rho, aug=None)
        except ConfigError:
            return True          # the loop below raises the clearer error
        x = one_hot(w, g, probe)
        return not close(f(probe.forward(augment(x, Aug(0, True)), 1)),
                         f(probe.forward(x, 1)))

    # A readout averaging both strands at the centre (strand_mask off)
    # differs from its rc mirror only by a bin or two at each edge, which
    # some pseudo-sequences make agree by chance (1 bp bins): then move the
    # window by whole bins. Window 0 is the default.
    attempt = 0
    while attempt < 8 and not any(rc_teeth(g, w) for g in genes):
        attempt += 1
        w, genes = _probe_genes(meta, bs, attempt)

    n_checks, teeth = 0, []
    L = meta.seq_len
    for g in genes:
        try:
            f0 = gene_scalar_fn(g, w, th, rho, aug=None)
        except FrameError:
            raise
        except ConfigError as e:
            raise FrameError(
                f"frame probe: no readout for the probe gene ({e}); the "
                "probe geometry needs updating for this readout") from e
        x0 = one_hot(w, g, probe)
        u0 = f0(probe.forward(x0, 1))
        # Teeth: the forward frame read off the rc pass must differ, or
        # this probe could not see a forward-frame readout at all.
        teeth.append(not close(f0(probe.forward(augment(x0, Aug(0, True)), 1)),
                               u0))
        for a in augs:
            ua = gene_scalar_fn(g, w, th, rho, aug=a)(
                probe.forward(augment(x0, a), 1))
            if not close(ua, u0):
                raise FrameError(
                    f"frame probe ({meta.name}, gene strand {g.strand}, {a}): "
                    f"the augmented pass reads {np.asarray(ua).ravel()[:3]} "
                    f"where the forward pass reads {np.asarray(u0).ravel()[:3]}"
                    " -- the readout is not in the augmented frame")
            n_checks += 1
        if th["method"] == "gradient":
            m0 = attribution_map(w, g, 1, Aug(0, False), th, rho, probe)
            scale = float(np.max(np.abs(m0)))
            if not scale > 0.0:
                raise FrameError(f"frame probe ({meta.name}): the forward "
                                 "gradient map is all zero")
            for a in augs:
                ma = attribution_map(w, g, 1, a, th, rho, probe)
                if (ma.shape != m0.shape
                        or float(np.max(np.abs(ma - m0))) > 1e-9 * scale):
                    raise FrameError(
                        f"frame probe ({meta.name}, gene strand {g.strand}, "
                        f"{a}): the un-augmented gradient map differs from "
                        "the forward map by "
                        f"{float(np.max(np.abs(ma - m0))) / scale:.3e} of its "
                        "scale")
                n_checks += 1
        if (th["method"] == "attention"
                and L // bs <= FrameProbeBackend.MAX_ATTENTION_TOKENS):
            m0 = attribution_map(w, g, 1, Aug(0, False), th, rho, probe)
            for a in [a for a in augs if a.rc and a.shift == 0]:
                ma = attribution_map(w, g, 1, a, th, rho, probe)
                if (float(np.max(np.abs(ma - m0)))
                        > 1e-9 * float(np.max(np.abs(m0)))):
                    raise FrameError(f"frame probe ({meta.name}, {a}): the "
                                     "attention query is not mirrored")
                n_checks += 1
        # The ISM lesion: the interval placed in the augmented frame must
        # hold the forward bases.
        for a in augs + run_augs:
            xa = augment(x0, a)
            for i, j in ((L // 2 - 1000, L // 2 + 1000),
                         (L // 3 + 7, L // 3 + 2055),
                         (5 * L // 8 + 1, 5 * L // 8 + 38)):
                lo, hi = augment_interval(i, j, a, L)
                want = x0[i:j][::-1, ::-1] if a.rc else x0[i:j]
                if hi - lo != j - i or not np.array_equal(xa[lo:hi], want):
                    raise FrameError(
                        f"frame probe ({meta.name}, {a}): the ISM lesion "
                        f"interval [{i}, {j}) maps to [{lo}, {hi}), which "
                        "does not hold the forward bases")
                n_checks += 1
    if not any(teeth):
        raise FrameError(
            f"frame probe ({meta.name}): reading the forward frame on the rc "
            "pass gives the same readout for both probe genes in "
            f"{attempt + 1} probe windows, so the probe could not detect a "
            "forward-frame readout for this geometry; make _probe_genes "
            "asymmetric for it")
    report = {"status": "passed", "model": meta.name,
              "geometry": {"seq_len": meta.seq_len, "bin_size": bs,
                           "n_bins": meta.n_bins, "crop_bins": meta.crop_bins},
              "readout": {"assay": th.get("assay"),
                          "cell_type": th.get("cell_type"),
                          "region": th.get("region"),
                          "strands": sorted({str(st)
                                             for st in rho.track_strands})},
              "method": th["method"], "checks": n_checks,
              "augmentations": [f"shift={a.shift},rc={a.rc}" for a in augs],
              "teeth": "reading the forward frame on the rc pass changes "
                       "the probe readout"}
    if attempt:
        report["probe_window"] = attempt   # window 0 had no teeth here
    _FRAME_SELFTEST_DONE[key] = report
    return report


class FrameAgreementGate:
    """Layer 4: the real model's gene readout must agree with itself
    across reverse complement.

    Enformer, Borzoi and AlphaGenome were trained with rc augmentation, so
    in the right frame a gene's readout T on an rc pass is close to T
    forward at the same shift: the median |log(T_rc / T_fwd)| is about 0.05
    for Enformer CAGE at the TSS and 2.8 for a forward-frame readout of
    Borzoi RNA-seq at exons, hence the default threshold of 0.5. T comes
    from the passes the run makes anyway (`backend._last_T`, or the ISM
    wild type). After MIN_GENES genes, and at the end, a median above the
    threshold stops the run. It backstops what the exact probe cannot see
    (a backend that augments internally, a wrong strand table, a misstated
    crop), not a one-bin offset of an unstranded 3-bin readout, which
    layer 3 catches. `SCORE_EG_FRAME_GATE_MAX` sets the threshold,
    `SCORE_EG_FRAME_GATE=off` disables the gate; the manifest records both.
    """
    MIN_GENES = 16

    def __init__(self, theta: Dict[str, Any]):
        self.enabled = (theta.get("tta") not in (None, "none")
                        and ("rc" in theta["tta"] or theta["tta"] == "avsec8")
                        and os.environ.get("SCORE_EG_FRAME_GATE",
                                           "on").lower() != "off")
        self.threshold = float(os.environ.get("SCORE_EG_FRAME_GATE_MAX", "0.5"))
        self.log_base: Optional[str] = None
        self.theta = theta
        self.d: List[float] = []
        self.no_readout = 0      # rc/forward pairs without a finite readout
        self.checked = False

    def _linear(self, v: Any) -> float:
        v = float(np.mean(np.asarray(v, dtype=np.float64)))
        if self.theta["method"] == "ism" and self.theta.get("log_scalar"):
            return float(2.0 ** v if self.log_base == "2"
                         else math.exp(min(v, 700.0)))
        return v

    def observe(self, gid: str, augs: Sequence[Aug],
                T: Dict[Tuple[int, int, int], Any], meta: ModelMeta) -> None:
        """Record one gene's rc-vs-forward readout disagreement."""
        if not self.enabled:
            return
        self.log_base = meta.log_base
        diffs = []
        for (iw, ir, ia), v in T.items():
            a = augs[ia]
            if not a.rc:
                continue
            for ib, b in enumerate(augs):
                if not b.rc and b.shift == a.shift and (iw, ir, ib) in T:
                    t_rc = self._linear(v)
                    t_f = self._linear(T[(iw, ir, ib)])
                    if not (math.isfinite(t_rc) and math.isfinite(t_f)):
                        self.no_readout += 1
                        continue
                    eps = 1e-3 * (abs(t_rc) + abs(t_f)) / 2.0 + 1e-12
                    diffs.append(abs(math.log(abs(t_rc) + eps)
                                     - math.log(abs(t_f) + eps)))
                    break
        if diffs:
            self.d.append(float(np.median(diffs)))
            if len(self.d) == self.MIN_GENES:
                self.check()

    def check(self) -> None:
        self.checked = True
        if self.enabled and self.d and float(np.median(self.d)) > self.threshold:
            raise FrameError(
                f"FRAME AGREEMENT GATE: over {len(self.d)} genes the model's "
                "rc readout departs from its forward readout by a median "
                f"|log(T_rc / T_fwd)| of {float(np.median(self.d)):.3f} "
                f"(threshold {self.threshold}). A correct frame gives about "
                "0.05; a forward-frame readout gave 2.8 on Borzoi RNA-seq at "
                "exons. Stopping before more model time is spent on a wrong "
                "readout.")

    def report(self) -> Dict[str, Any]:
        if not self.enabled:
            why = ("no rc augmentation"
                   if self.theta.get("tta") in (None, "none")
                   or not ("rc" in self.theta["tta"]
                           or self.theta["tta"] == "avsec8")
                   else "SCORE_EG_FRAME_GATE=off")
            return {"status": "inactive", "why": why}
        if not self.d and self.no_readout:
            return {"status": "no-readout",
                    "why": "the backend reported no gene readout (_last_T) "
                           f"for any of {self.no_readout} rc/forward pairs"}
        if not self.d:
            return {"status": "no-pairs",
                    "why": "no gene had an rc pass with a same-shift forward "
                           "pass"}
        d = np.asarray(self.d)
        return {"status": ("passed" if float(np.median(d)) <= self.threshold
                           else "failed"),
                "n_genes": int(d.size),
                "median_abs_log_ratio": round(float(np.median(d)), 5),
                "p90_abs_log_ratio": round(float(np.quantile(d, 0.9)), 5),
                "max_abs_log_ratio": round(float(d.max()), 5),
                "threshold": self.threshold}


def check_frame_contract(theta: Dict[str, Any], backend: Backend) -> None:
    """Refuse, before any model call, augmentations whose frame cannot be
    made exact: a shift neither under half a bin nor a whole number of
    bins, and per-track ISM (`track_abs_order=before`) on stranded tracks,
    which would pair each '+' track with an arbitrary '-' track across
    orientations.
    """
    if theta.get("tta") in (None, "none"):
        return
    meta = backend.meta
    k = theta.get("tta_shift_bp") or 0
    for sh in range(-k, k + 1):
        shift_bins(sh, meta)
    has_rc = "rc" in theta["tta"] or theta["tta"] == "avsec8"
    if not has_rc:
        return
    rho = resolve(theta, meta)
    stranded = any(st in ("+", "-") for st in rho.track_strands)
    if (theta["method"] == "ism" and theta.get("track_abs_order") == "before"
            and stranded):
        raise FrameError(
            "track_abs_order=before keeps one ISM value per track, and under "
            "rc the '+' tracks are read on the '-' pass in list order, which "
            "pairs each with whichever '-' track sits at the same position, "
            "not necessarily its own library. No strand-pair table is "
            "declared for this track set, so the per-track pairing cannot be "
            "made exact; refusing.")


# ---- A.4 map -> pair score ------------------------------------------------

def map_grid(theta: Dict[str, Any], meta: ModelMeta) -> int:
    """The bp resolution of the attribution map: per-nucleotide for
    gradient and ISM, the token grid (Enformer: 128 bp) for attention."""
    return meta.bin_size if theta["method"] == "attention" else 1


def snap_to_grid(lo: int, hi: int, grid: int, rule: str) -> Tuple[int, int]:
    """Snap the bp interval [lo, hi) to `grid`-bp token edges, in bp.

    Bites only on attention (128 bp tokens for Enformer: 2 kb is 15.625
    tokens). `fractional` returns the interval unchanged, as the
    boundary tokens are weighted by their overlap instead.
    """
    if grid <= 1 or rule == "fractional":
        return lo, hi
    if rule == "fixed":
        # round(width/grid) tokens around the token holding the
        # midpoint, whatever its phase on the grid (the edge rules vary:
        # 2 kb on 128 bp is 16-17 tokens under `any`, 15-16 under
        # `majority`). An even count puts the extra token on the + side,
        # so the centre sits 0-1 token downstream of the midpoint.
        mid = (lo + hi) / 2.0
        n = max(1, int(round((hi - lo) / grid)))
        start = int(math.floor(mid / grid)) - (n - 1) // 2
        return start * grid, (start + n) * grid
    if rule == "majority":    # nearest token edge; an exact half goes to the even edge
        return int(round(lo / grid)) * grid, int(round(hi / grid)) * grid
    return (int(math.floor(lo / grid)) * grid,            # any overlap
            int(math.ceil(hi / grid)) * grid)


#: Every candidate divisor `nu` of a map, written as `nu_*` columns so
#: the normalise family is post-hoc. `global` (the mean of |M|, Linder's)
#: is the default and the only published one. A per-gene divisor moves
#: only the cross-gene ranking, and how depends on what it measures, so
#: the kinds run from background to signal: median, trim99 (the floor
#: without the peak); global; rms, std (weighted toward large values);
#: p90-p999 (background into signal); max (the peak, normally the
#: promoter). No `l1`: the window length is fixed, so sum |M| ranks as
#: the mean does.
DIVISOR_KINDS: Tuple[str, ...] = ("global", "median", "trim99", "rms", "std",
                                  "p90", "p95", "p99", "p999", "max")


def map_divisors(M: np.ndarray) -> Dict[str, float]:
    """Every candidate `nu` (DIVISOR_KINDS) of a 1-D map.

    Every entry describes |M|, even under `abs_map=false`: `std` is the
    spread of the absolute map. One `np.partition` gives all five
    quantiles in O(L) where `np.percentile` sorts; this runs per map
    over up to 524,288 positions.
    """
    a = np.abs(M)
    n = a.size
    if n == 0:
        return {k: 1.0 for k in DIVISOR_KINDS}
    ks = [min(n - 1, max(0, int(round(p * (n - 1)))))
          for p in (0.50, 0.90, 0.95, 0.99, 0.999)]
    part = np.partition(a, ks)
    med, p90, p95, p99, p999 = (float(part[k]) for k in ks)
    # trim99 masks `a`, not `part`: the partition reorders the values.
    keep = a <= p99
    return {"global": float(a.mean()),
            "median": med,
            "trim99": float(a[keep].mean()) if keep.any() else float(a.mean()),
            "rms": float(np.sqrt(float((a * a).mean()))),
            "std": float(a.std()),
            "p90": p90, "p95": p95, "p99": p99, "p999": p999,
            "max": float(a.max())}


def _collapse_map(M: np.ndarray, theta: Dict[str, Any]) -> np.ndarray:
    """The 1-D signed map `reduce_pair` reduces, on both of its paths.

    One function for the cached and uncached paths, so they agree bit
    for bit. A two-channel (L, 2) map (FREE_MEAN_SUBTRACT) becomes A - m
    under `mean_subtract`, else A; a 1-D map passes through.
    """
    # Branch on the shape, not a flag, so the layouts cannot be confused.
    if M.ndim == 2 and M.shape[1] == 2:
        return M[:, 0] - M[:, 1] if theta["mean_subtract"] else M[:, 0]
    return M


def _collapse_map_key(M: np.ndarray, theta: Dict[str, Any]) -> Tuple[Any, ...]:
    """Which collapse `_collapse_map` applies to `M`, without forming it."""
    if M.ndim == 2 and M.shape[1] == 2:
        return ("ms", bool(theta["mean_subtract"]))
    return ("raw",)


class PostMapCache:
    """Per-gene memo of what `reduce_pair` derives from a map alone.

    The merged maps, the channel collapse, |M| and the divisors depend
    on the gene, not the enhancer; memoised, the post-map stage costs
    O(L) per (gene, variant) plus O(window) per (pair, cell) instead of
    O(L) per (pair, cell, map). Bit-identical to the uncached path
    (`_test_post_map_cache`, `_test_definition_matches_driver`).
    `run_experiment` keeps one per gene group and drops it with the
    group. Entries hold their source array, so an `id()` key can never
    be recycled under them.
    """

    def __init__(self) -> None:
        self._merged: Dict[Tuple[Any, ...], Any] = {}
        self._prep: Dict[Tuple[Any, ...], Tuple[Any, ...]] = {}

    def merged(self, store: Dict[Tuple[int, int, int], Any], n_w: int,
               n_r: int, n_a: int, theta: Dict[str, Any]):
        """`merge_maps`, once per distinct merge per gene.

        Only `replicate_abs_order` and `tta_abs_order` reach the merge,
        so a grid merges once per value of those, not once per cell.
        """
        k = (id(store), theta["replicate_abs_order"], theta["tta_abs_order"],
             n_w, n_r, n_a)
        hit = self._merged.get(k)
        if hit is None or hit[0] is not store:
            hit = (store, merge_maps(store, n_w, n_r, n_a, theta))
            self._merged[k] = hit
        return hit[1]

    def prepared(self, M: np.ndarray, theta: Dict[str, Any]):
        """(M, the collapsed 1-D map, its absolute value, divisors or None).

        The key never touches the array, so a hit costs no O(L) work.
        """
        k = (id(M),) + _collapse_map_key(M, theta)
        ent = self._prep.get(k)
        if ent is None or ent[0] is not M:
            C = _collapse_map(M, theta)
            ent = (M, C, np.abs(C), None)
            self._prep[k] = ent
        return ent

    def divisors(self, M: np.ndarray, theta: Dict[str, Any]) -> Dict[str, float]:
        """`map_divisors` of the collapsed map, computed once."""
        ent = self.prepared(M, theta)
        if ent[3] is None:
            ent = ent[:3] + (map_divisors(ent[1]),)
            self._prep[(id(M),) + _collapse_map_key(M, theta)] = ent
        return ent[3]


_GAUSSIAN_WEIGHTS: Dict[Tuple[float, int], np.ndarray] = {}


def _gaussian_weights(sigma: float, h: int) -> np.ndarray:
    """exp(-d^2 / (2 sigma^2)) for offsets d = -h .. h, memoised per (sigma, h).

    `reduce_pair` slices it rather than evaluating the exponential per
    (enhancer, cell); the same float64 expression, so bit-identical.
    """
    key = (float(sigma), int(h))
    om = _GAUSSIAN_WEIGHTS.get(key)
    if om is None:
        d = np.arange(-int(h), int(h) + 1)
        om = np.exp(-(d ** 2) / (2.0 * sigma * sigma))
        _GAUSSIAN_WEIGHTS[key] = om
    return om


def reduce_pair(M: np.ndarray, enh: Enhancer, w: Window, theta: Dict[str, Any],
                grid: int = 1, cache: Optional[PostMapCache] = None):
    """Reduce one attribution map to a single pair score, per A.4.

    `grid` is the map's resolution in bp: 1 for a gradient or ISM map,
    the token size for attention. `cache`, the gene's `PostMapCache`,
    supplies the collapse, |M| and the divisor; without it they are
    computed here, by the same arithmetic.
    """
    M_src = M
    if cache is not None:
        _, M, A, _ = cache.prepared(M, theta)
    else:
        M, A = _collapse_map(M, theta), None
    m = enh.mid() - w.start                                         # A.4 1
    L = M.shape[0]
    if not (0 <= m < L):                                            # A.4 2
        return out_of_window(theta)
    if theta["abs_map"]:                                            # A.4 3
        N = A if A is not None else np.abs(M)
    else:
        N = M
    norm = theta["normalise"]                                       # A.4 4-6
    if norm == "none":
        nu = 1.0
    elif cache is not None:
        nu = cache.divisors(M_src, theta)[norm]
    else:
        nu = map_divisors(M)[norm]
    if nu == 0.0:
        nu = 1.0
    op = theta["enh_agg"]
    if op == "point":                                               # A.4 8
        s = float(N[m])
    elif op in ("sum", "mean", "max"):                              # A.4 9-11
        half = theta["enh_span"] // 2
        lo, hi = snap_to_grid(m - half, m + half, grid, theta["bin_overlap"])
        lo, hi = max(0, lo), min(L, hi)
        s = reduce_over(N[lo:hi], op)
        if op == "sum" and grid > 1:
            # The map repeats each token's value over its `grid` bp, so
            # this gives the sum over tokens (a constant factor, inert
            # for ranking).
            s /= grid
    elif op == "gaussian":                                          # A.4 12-16
        sigma = float(theta["gaussian_sigma"])
        h = theta["gaussian_truncate"] * theta["gaussian_sigma"]
        lo, hi = max(0, m - h), min(L, m + h + 1)
        omega = _gaussian_weights(sigma, h)[lo - (m - h): hi - (m - h)]
        s = float((omega * N[lo:hi]).sum() / omega.sum())
    else:
        raise ConfigError(f"unknown enh_agg {op!r}")
    return s / nu                                                   # A.4 17


def statistic(d: np.ndarray, u_wt, kind: str, axis: int) -> np.ndarray:
    """Reduce the ISM draws over the shuffle axis `axis`.

    `u_wt` broadcasts against `d` without that axis, so a relative
    statistic divides by the wild type of its own (window, replicate,
    augmentation).
    """
    if kind == "abs_mean_diff":                              # A.3 2  P inside
        return np.abs(d.mean(axis=axis))
    if kind == "abs_diff":                                   # A.3 3  P outside
        return np.abs(d).mean(axis=axis)
    # nan, not a division by ~0: an infinity would rank above every score.
    denom = np.where(np.abs(u_wt) < LOG_EPS, np.nan, u_wt)
    if kind == "abs_mean_rel_diff":                          # A.3 4  P inside
        return np.abs(d.mean(axis=axis) / denom)
    if kind == "rel_abs_diff":                               # A.3 5  P outside
        return np.abs(d / denom).mean(axis=axis)
    raise ConfigError(f"unknown ism_statistic {kind!r}")


#: Axes of the ISM draw tensor `d`, in order. `strand` is the
#: augmentation axis: every tta pass, shifts included.
AXIS = {"shuffle": 0, "tss": 1, "replicate": 2, "strand": 3}


def ism_combine(D, u_wt, enh: Enhancer, windows, reps, augs, theta,
                gene_id=None):
    """Assemble one pair's draws into a tensor and reduce them.

    The absolute value is taken inside `statistic`.
    """
    P = theta["ism_shuffles"]
    # `track_abs_order: before` adds a track axis to the wild type and
    # every draw; it goes last, so AXIS still holds.
    tail = np.shape(next(iter(u_wt.values()))) if u_wt else ()
    grid = (len(windows), len(reps), len(augs))
    d = np.zeros((P,) + grid + tail, dtype=np.float64)
    wt = np.ones((1,) + grid + tail, dtype=np.float64)
    present = False
    for iw in range(len(windows)):                                    # A.3 1-3
        for ir in range(len(reps)):
            for ia in range(len(augs)):
                wt[0, iw, ir, ia] = u_wt[(iw, ir, ia)]
                draws = D[(iw, ir, ia)].get(enh.eid)
                if draws is None:
                    if theta["out_of_window"] == "drop":
                        return ABSENT     # one window that misses drops the pair
                    continue                              # imputed zero
                d[:, iw, ir, ia] = draws
                present = True
    if not present:                                                   # A.3 4
        return out_of_window(theta)

    # A.3 5b  Persist the raw signed draws (ISM_DRAWS) before any
    # reduction; everything after is `ism_reduce_draws`, which can
    # replay them.
    if ISM_DRAWS is not None:
        ISM_DRAWS.append({"gene": gene_id, "enhancer": enh.eid,
                          "draws": np.asarray(d, dtype=np.float64).ravel(),
                          "wt": np.asarray(wt, dtype=np.float64).ravel(),
                          "shape": tuple(np.shape(d))})

    return ism_reduce_draws(d, wt, theta, bool(tail))


def ism_reduce_draws(d: np.ndarray, wt: np.ndarray, theta: Dict[str, Any],
                     tail: bool = False):
    """Everything downstream of the raw ISM draws, and nothing else.

    `d` is (shuffle, tss, replicate, strand[, track]), as AXIS; `wt` the
    same with one shuffle; `tail` says the track axis is there. Replaying
    an `--ism-draws` file under another `ism_statistic` calls this, so
    it runs the run's own arithmetic, not a copy.
    """
    inner = set(theta["ism_inner_mean"])
    # A.3 6-8  Signed means over the inner axes, of the wild type too, so
    # a relative statistic divides by the matching u_wt; keepdims keeps
    # the AXIS numbering valid.
    for name in ("strand", "replicate", "tss"):
        if name in inner:
            d = d.mean(axis=AXIS[name], keepdims=True)
            wt = wt.mean(axis=AXIS[name], keepdims=True)
    # A.3 9
    q = statistic(d, wt[0], theta["ism_statistic"], axis=AXIS["shuffle"])
    if tail:                                                        # A.3 10b
        # Reduce the tracks by `track_agg` after the per-track |.|: left
        # to the final reshape they would pool with the anchors (a mean
        # by default), where a sum_t |d_t| readout needs the sum. sum and
        # mean commute with the outer means below; max does not.
        q = _reduce_axis(q, axis=q.ndim - 1, op=theta["track_agg"])
    # q is (tss, replicate, strand); collapse what `inner` left.
    if "strand" not in inner:                                       # A.3 11
        q = q.mean(axis=2, keepdims=True)
    if "replicate" not in inner:                                    # A.3 12
        q = q.mean(axis=1, keepdims=True)
    if "tss" not in inner:                                          # A.3 13
        return reduce_over(q.reshape(-1), theta["anchor_agg"] or "mean")
    return float(q.reshape(-1).mean())


def merge_maps(store: Dict[Tuple[int, int, int], np.ndarray],
               n_w: int, n_r: int, n_a: int, theta: Dict[str, Any]
               ) -> Tuple[Dict[Tuple[int, int, int], np.ndarray], int, int]:
    """Average the signed maps over whichever axes take |.| last.

    `tta_abs_order = after` collapses the augmentation axis,
    `replicate_abs_order = after` the replicate axis (each a no-op at
    length 1, as on every Avsec 2021 arm). The two means commute; |.|
    does not, which is why these parameters exist. Returns the store
    with the counts `combine` needs, so a caller cannot shrink one
    without the other.
    Linder 2025's code sums where this averages: a constant factor that
    `normalise = global` cancels exactly (self-test, 1e-12); the mean
    keeps the map's units, which only `normalise = none` sees.
    """
    merge_a = theta["tta_abs_order"] == "after" and n_a > 1
    merge_r = theta["replicate_abs_order"] == "after" and n_r > 1
    if not (merge_a or merge_r):
        return store, n_r, n_a
    out: Dict[Tuple[int, int, int], np.ndarray] = {}
    for iw in range(n_w):
        rs = [0] if merge_r else range(n_r)
        for ir in rs:
            aas = [0] if merge_a else range(n_a)
            for ia in aas:
                src = [store[(iw, jr, ja)]
                       for jr in (range(n_r) if merge_r else [ir])
                       for ja in (range(n_a) if merge_a else [ia])]
                out[(iw, ir, ia)] = np.mean(src, axis=0)
    return out, (1 if merge_r else n_r), (1 if merge_a else n_a)


def combine(per_wra: Dict[Tuple[int, int, int], Any],
            n_w: int, n_r: int, n_a: int, theta: Dict[str, Any]):
    """Pool a pair's scores over augmentation, replicate and anchor."""
    s2 = []
    for iw in range(n_w):
        s1 = []
        for ir in range(n_r):
            vals = [per_wra[(iw, ir, ia)] for ia in range(n_a)]
            if any(v is ABSENT for v in vals):
                # under drop, one window that misses drops the whole pair
                return ABSENT
            s1.append(float(np.mean(vals)))                # A 16 augmentations
        s2.append(float(np.mean(s1)))                      # A 17 replicates
    return reduce_over(s2, theta["anchor_agg"] or "mean")  # A 18 anchors


# ---- B the driver ---------------------------------------------------------

def score_columns(score: Any, theta: Dict[str, Any]) -> Dict[str, Any]:
    """A pair's score columns: `{"score": s}`, or the free grid's dict.

    Every row passes here (`pair_row`), out-of-window rows included.
    """
    if isinstance(score, dict):
        return dict(score)
    # A bare float under a free grid is a pair scored without a map
    # (`emit_unreachable`): every grid column, nu_* included, takes it.
    if FREE_GRID:
        return dict({c: score for c in free_grid_columns()}, score=score)
    return {"score": score}


#: The free grid, set by `--free-grid`: (column, theta overlay) cells,
#: each a post-map reduction of the same maps. They act after the map
#: exists, so one model pass serves every cell (and columns cost ~40
#: bytes per row, where stored maps cost gigabytes per arm). Overlays,
#: not configs, because `validate()` refuses `enh_span` beside
#: `enh_agg=gaussian` and needs it for `sum`; no overlay can reach the
#: model, the window, the readout or the map.
FREE_GRID: Tuple[Tuple[str, Dict[str, Any]], ...] = ()

#: The grid's levels: 32 cells (16 kernels x 2 normalisations; x2 with
#: -ms, x2 with -r) plus one diagnostic, read as main effects against
#: the backbone cell, not as an all-pairs tournament. `anchor_agg` and
#: `bin_overlap` are not varied: at `anchor=single-tss` one window
#: makes the first inert, and a gradient map's grid=1 the second.
FREE_GRID_NORMALISATIONS = ("global", "none")
#: Gaussian cells as (matched_span, sigma, truncate): 4 widths x
#: truncate {1, 2, 3}, sigma solved so each cell has the sd of the flat
#: window it is named after (`g1000*` matches `s1000`), so gaussian
#: against flat tests kernel shape, not width. A flat window of width W
#: has sd W/sqrt(12); a gaussian cut at t*sigma has sd sigma*c(t), with
#: c(1)=0.539, c(2)=0.880, c(3)=0.987: sigma = W/(sqrt(12)*c(t)). With
#: the sd held, t is a pure shape axis (peak/mean 1.17, 1.67, 2.40 at
#: t = 1, 2, 3; 1.00 flat), where t at fixed sigma would move the width.
#: The supports differ: t=2 needs +/-1968 to match a flat +/-1500.
FREE_GRID_GAUSSIANS = (
    (500, 268, 1), (500, 164, 2), (500, 147, 3),         # sd ~144
    (1000, 535, 1), (1000, 329, 2), (1000, 293, 3),      # sd ~289
    (2000, 1070, 1), (2000, 657, 2), (2000, 586, 3),     # sd ~577
    (3000, 1605, 1), (3000, 985, 2), (3000, 878, 3),     # sd ~866
)
#: Flat-window full widths in bp, each matched by a gaussian cell above.
FREE_GRID_SPANS = (500, 1000, 2000, 3000)
#: Crossed under FREE_MEAN_SUBTRACT: the setting on which Avsec 2021
#: (false) differs from Linder 2025 and Avsec 2026 (true).
FREE_GRID_MEAN_SUBTRACT = (True, False)

#: Set by `--free-mean-subtract`: `gradient_map` returns (L, 2) =
#: [A, m], the reference-base gradient and its mean over the four
#: bases, so one backward pass gives both variants, A (false) and A - m
#: (true). One finished channel cannot give the other: `abs_map` takes
#: |.| in `reduce_pair`, and |A - m| != |A| - |m|. Where maps are merged
#: first (replicate_abs_order or tta_abs_order = after) this forms
#: mean(A) - mean(m), where a run without the flag forms mean(A - m):
#: the same value, not the same bits. Positions stay on axis 0:
#: `reduce_pair`'s out-of-window test reads `M.shape[0]`, so (2, L)
#: would make every pair unreachable.
FREE_MEAN_SUBTRACT: bool = False


def build_free_grid(theta: Dict[str, Any]
                    ) -> Tuple[Tuple[str, Dict[str, Any]], ...]:
    """The post-map cross of pooling and normalisation cells.

    Cells are `score__<pooling>-<normalise>`, with `-ms<0|1>` and
    `-r<order>` on the live axes, plus one `abs_map` diagnostic; pooling
    is `g<span>t<truncate>` (FREE_GRID_GAUSSIANS) or `s<span>`.
    `mean_subtract` is crossed only with the two-channel map: a
    one-channel map has committed to one variant.
    """
    geoms = [(f"g{W}t{t}", {"enh_agg": "gaussian", "enh_span": None,
                            "gaussian_sigma": s, "gaussian_truncate": t})
             for W, s, t in FREE_GRID_GAUSSIANS]
    geoms += [(f"s{p}", {"enh_agg": "sum", "enh_span": p,
                         "gaussian_sigma": None, "gaussian_truncate": None})
              for p in FREE_GRID_SPANS]
    subs = (FREE_GRID_MEAN_SUBTRACT if FREE_MEAN_SUBTRACT
            else (theta["mean_subtract"],))
    # `replicate_abs_order` is post-map (`merge_maps`) but a no-op at one
    # replicate, so it is crossed only where live (replicates > 1).
    # Duplicate columns would otherwise double the grid.
    rao_live = theta["replicates"] > 1
    raos = ("before", "after") if rao_live else (theta["replicate_abs_order"],)
    grid = []
    for gname, geom in geoms:
        for norm in FREE_GRID_NORMALISATIONS:
            for ms in subs:
                for rao in raos:
                    name = (f"score__{gname}-{norm}"
                            + (f"-ms{int(ms)}" if FREE_MEAN_SUBTRACT else "")
                            + (f"-r{rao}" if rao_live else ""))
                    grid.append((name, dict(geom, normalise=norm,
                                            mean_subtract=ms,
                                            replicate_abs_order=rao)))
    # One signed (abs_map=false) cell, to see whether the sign carries
    # information. Despite its name it is not at the config's kernel: it
    # is g500t1 for a Gaussian config, else s3000, as in every published
    # grid table.
    backbone = (geoms[0][1] if theta["enh_agg"] == "gaussian"
                else geoms[-1][1])
    grid.append(("score__signed-backbone",
                 dict(backbone, normalise=theta["normalise"],
                      mean_subtract=theta["mean_subtract"],
                      abs_map=False)))
    return tuple(grid)


def free_grid_columns() -> Tuple[str, ...]:
    """The columns the grid adds, which every row must carry.

    `nu_*` are divisors, not scores. A row scored without a map holds
    the out-of-window value in all of them (`score_columns`).
    """
    if not FREE_GRID:
        return ()
    subs = sorted({dict({"mean_subtract": None}, **ov).get("mean_subtract")
                   for _, ov in FREE_GRID} - {None}) or [None]
    # Without FREE_MEAN_SUBTRACT both mean_subtract values name one column.
    nus = dict.fromkeys(
        f"nu_{k}" + (f"-ms{int(ms)}"
                     if FREE_MEAN_SUBTRACT and ms is not None else "")
        for ms in subs for k in DIVISOR_KINDS)
    return tuple(name for name, _ in FREE_GRID) + tuple(nus)


def divisor_columns(maps: Sequence[np.ndarray], ms: bool,
                    cache: Optional[PostMapCache] = None) -> Dict[str, float]:
    """One pair's `nu_*` columns: every divisor, averaged over its maps.

    `reduce_pair` ends in `s / nu`, so the score under any divisor is
    `score__<pooling>-none-ms<k>` / `nu_<kind>-ms<k>`: these columns
    give the whole normalise family. Exact only for a pair with one map
    (`combine` averages per-map quotients), so not e.g. under Borzoi's
    four replicates or tta, where a divisor must run as `normalise`.
    `nu_global` checks it: score__X-none / score__X-global must equal
    it to machine precision. `ms` collapses a two-channel map as
    `reduce_pair` does; `cache` reuses the grid cells' divisors.
    """
    divs = []
    for M in maps:
        two_channel = M.ndim == 2 and M.shape[1] == 2
        if M.ndim == 2 and not two_channel:   # (L, 4): nu does not factorise
            divs = []
            break
        if cache is not None:
            # the same collapse, keyed as `reduce_pair` keys it
            divs.append(cache.divisors(M, {"mean_subtract": ms}))
            continue
        Mc = (M[:, 0] - M[:, 1] if ms else M[:, 0]) if two_channel else M
        divs.append(map_divisors(Mc))
    suffix = f"-ms{int(ms)}" if FREE_MEAN_SUBTRACT else ""
    return {f"nu_{kind}{suffix}": (float(np.mean([d[kind] for d in divs]))
                                   if divs else float("nan"))
            for kind in DIVISOR_KINDS}


def free_grid_scores(store: Dict[Tuple[int, int, int], Any], enh: Enhancer,
                     windows: Sequence[Window], n_w: int, n_reps: int,
                     n_augs: int, theta: Dict[str, Any], grid: int,
                     cache: Optional[PostMapCache] = None) -> Dict[str, Any]:
    """Score one pair under every overlay, reusing its computed maps.

    Takes the UNMERGED `store`: merged maps would freeze
    `replicate_abs_order` (decided in `merge_maps`) at the config's
    value, and it is live on every multi-replicate arm. `tta_abs_order` is not
    varied. `cache` is the gene's `PostMapCache`, shared with the
    primary score and the gene's other enhancers. Reachability cannot
    depend on the overlay: `reduce_pair` tests the midpoint before it
    reads `enh_agg` or `normalise`, and the caller asserts agreement.
    """
    out: Dict[str, Any] = {}
    pm = cache if cache is not None else PostMapCache()
    for name, overlay in FREE_GRID:
        vtheta = dict(theta, **overlay)
        merged, n_r, n_a = pm.merged(store, n_w, n_reps, n_augs, vtheta)
        per = {k: reduce_pair(M, enh, windows[k[0]], vtheta, grid, cache=pm)
               for k, M in merged.items()}
        out[name] = combine(per, n_w, n_r, n_a, vtheta)

    ms_values = sorted({dict(theta, **ov)["mean_subtract"]
                        for _, ov in FREE_GRID})
    merged0, _, _ = pm.merged(store, n_w, n_reps, n_augs, theta)
    for ms in ms_values:
        out.update(divisor_columns(list(merged0.values()), ms, cache=pm))

    return out


def score_pair(enh: Enhancer, gene: Gene, theta: Dict[str, Any], rho: Resolved,
               backend: Backend):
    """Score one pair: the definition, with no cache and no grouping.

    `run_experiment` must match it pair for pair, in every configuration
    (`_test_definition_matches_driver`). Literal by design: its job is
    to be obviously correct, not fast.
    """
    A = anchor_windows(enh, gene, theta, rho, backend)
    if not A or readout_unreachable(gene, A, theta, backend.meta):
        return out_of_window(theta)
    R = tuple(range(1, theta["replicates"] + 1))
    T = augmentations(theta, gene.gid)

    if theta["method"] == "ism":
        D, wt = {}, {}
        for iw, w in enumerate(A):
            for ir, r in enumerate(R):
                for ia, a in enumerate(T):
                    D[(iw, ir, ia)], wt[(iw, ir, ia)] = \
                        ism_map(gene, [enh], w, r, a, theta, rho, backend)
        return ism_combine(D, wt, enh, A, R, T, theta)

    maps: Dict[Tuple[int, int, int], Any] = {}
    for iw, w in enumerate(A):
        for ir, r in enumerate(R):
            for ia, a in enumerate(T):
                maps[(iw, ir, ia)] = attribution_map(
                    w, gene, r, a, theta, rho, backend)
    maps, n_r, n_a = merge_maps(maps, len(A), len(R), len(T), theta)
    grid = map_grid(theta, backend.meta)
    per = {k: reduce_pair(M, enh, A[k[0]], theta, grid)
           for k, M in maps.items()}
    return combine(per, len(A), n_r, n_a, theta)


def build_pair_table(pairs: List[Tuple[Enhancer, Gene]],
                     theta: Dict[str, Any]) -> List[Tuple[Enhancer, Gene]]:
    """Apply the configured pair filters to the loaded pair list."""
    f = theta["pair_filters"] or {}
    out = list(pairs)
    # Every anchor and exon readout depends on the genes' annotation
    # matching the config's gencode, and a mismatch is invisible downstream.
    wanted = theta["gencode"]
    for _, g in out:
        got = getattr(g, "gencode", None)
        if got is not None and got != wanted:
            raise ConfigError(
                f"gene {g.gid} carries GENCODE {got} annotations "
                f"but the config's gencode={wanted}")
    if f.get("require_gene_in_annotation"):
        out = [(e, g) for e, g in out if g.gencode_tss and g.exons]
    if f.get("max_tss_distance"):
        lim = int(f["max_tss_distance"])
        out = [(e, g) for e, g in out if abs(e.mid() - g.provided_tss) <= lim]
    if f.get("min_tss_distance"):
        # Saves compute when testing one distance bin, and is exact: a
        # pair's score never depends on the other pairs. Measured from
        # `provided_tss`, like `max_tss_distance` and the distance bins,
        # not from the anchor.
        lo = int(f["min_tss_distance"])
        out = [(e, g) for e, g in out if abs(e.mid() - g.provided_tss) >= lo]
    if f.get("min_elements_per_gene"):
        need = int(f["min_elements_per_gene"])
        counts: Dict[str, int] = {}
        for _, g in out:
            counts[g.gid] = counts.get(g.gid, 0) + 1
        out = [(e, g) for e, g in out if counts[g.gid] >= need]
    return out


def gpu_subset(theta: Dict[str, Any]) -> Dict[str, Any]:
    """The theta fields of the artefact cache key: those that shape it.

    Fields left out only reduce a finished map, which is what makes the
    free grid free. The cache lives for one gene of one run, where theta
    is fixed, so the key is unique there whatever this lists; not listed
    are `mean_subtract` (it shapes a gradient map unless
    `--free-mean-subtract`) and add-on settings (`readout_tss_set`).
    """
    keys = ("model", "replicates", "gencode", "anchor", "tss_major",
            "tss_major_assay", "tss_major_cell_type",
            "assay", "cell_type", "region", "tss_width", "track_agg",
            # Both move READOUT-BINS, so the differentiated scalar changes;
            # exon_source also moves EXON-CENTROID, and with it the window.
            "readout_anchor",
            "exon_source",
            "strand_mask", "inverse_transform", "log_scalar", "method",
            # Not reductions: bin_abs_order sets the backward passes,
            # track_abs_order makes an ISM draw per track.
            "bin_abs_order", "track_abs_order",
            "ism_window", "ism_mode", "ism_shuffles",
            "tta", "tta_shift_bp",
            "seed")
    d = {k: theta[k] for k in keys}
    if theta["method"] != "attention":
        # READOUT-BINS reads it; an attention map has no gene scalar.
        d["bin_overlap"] = theta["bin_overlap"]
    return d


def cache_key(theta: Dict[str, Any], rho: Resolved, gene: Gene,
              w: Window, r: Any, a: Aug) -> str:
    """A short digest identifying one cached artefact."""
    blob = json.dumps({"theta": gpu_subset(theta), "tracks": list(rho.tracks),
                       "gene": gene.gid, "w": [w.start, w.length],
                       "r": str(r), "a": [a.shift, a.rc]}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def pair_row(rank: int, theta: Dict[str, Any], gene: Gene, enh: Enhancer,
             in_window: bool, score: Any) -> Dict[str, Any]:
    """One output row: the pair's identity, then its score columns.

    Every row is built here, scored or out of window, so none can be
    ragged (the DictWriter would reject it).
    """
    row = {"_gene_rank": rank,
           "screen": theta["screen"], "gene": gene.gid,
           "enhancer": enh.eid, "chrom": enh.chrom,
           "start": enh.start, "end": enh.end,
           # from the gene's one TSS, its first screen row's (load_screen)
           "distance_to_tss": enh.mid() - gene.provided_tss,
           "in_window": in_window}
    row.update(score_columns(score, theta))
    return row


@dataclass
class RunStats:
    """What one run did, for the manifest."""

    #: One per gradient or attention map (however many backward passes
    #: `bin_abs_order=before` makes) and per ISM forward pass.
    gpu_calls: int = 0
    cache_hits: int = 0
    pairs_scored: int = 0
    pairs_dropped: int = 0
    #: "i/n" for one shard of the gene list, so a partial table is never
    #: taken for a complete one; else None.
    shard: Optional[str] = None


def run_experiment(pairs: List[Tuple[Enhancer, Gene]], theta: Dict[str, Any],
                   backend: Backend) -> Tuple[List[Dict[str, Any]], RunStats]:
    """Score every pair in `pairs`, sharing one artefact per gene.

    The cached driver of `score_pair`, which it must match pair for
    pair. Returns (rows, stats); rows come grouped by gene, genes in
    order of first appearance.
    """
    validate(theta)
    rho = resolve(theta, backend.meta)
    # The frame guard, before any model call: refuse an augmentation with
    # no exact frame, certify the readout with the exact probe on the
    # model's geometry, and arm the run-time agreement gate.
    check_frame_contract(theta, backend)
    FRAME_REPORT.clear()
    FRAME_REPORT.update(frame_selftest(backend.meta, theta))
    frame_gate = FrameAgreementGate(theta)
    reps = tuple(range(1, theta["replicates"] + 1))
    table = build_pair_table(pairs, theta)
    stats = RunStats()
    # One gene's artefacts, cleared per gene. It serves a repeated
    # (window, replicate, augmentation): tta=avsec8 draws with
    # replacement, and pair anchors can share a window.
    cache: Dict[Any, Any] = {}
    rows: List[Dict[str, Any]] = []

    by_gene: Dict[str, List[Enhancer]] = {}
    genes: Dict[str, Gene] = {}
    order: List[str] = []
    for e, g in table:
        if g.gid not in by_gene:
            by_gene[g.gid], genes[g.gid] = [], g
            order.append(g.gid)
        by_gene[g.gid].append(e)

    # An `--only-genes` id the cohort lacks (a typo, an old alias) would
    # give an empty table that a top-up merges as "nothing to add".
    if ONLY_GENES is not None:
        missing = sorted(ONLY_GENES - by_gene.keys())
        if missing:
            raise ConfigError(
                "--only-genes names %d gene(s) absent from this "
                "cohort: %s. The cohort has %d genes; check "
                "GENE_ID_ALIASES and the screen's own gene column"
                % (len(missing), ", ".join(missing), len(by_gene)))

    enhancer_anchored = theta["anchor"] in ("enhancer",
                                            "enhancer-tss-midpoint")

    # The genes this process scores, selected by the GLOBAL rank `i`
    # (`order` spans the whole pair table on every shard). Rows carry it
    # as `_gene_rank`, and a stable sort on it rebuilds the unsharded
    # table bit for bit (self-tested). Row order is part of the result:
    # a statistic that numbers its resampling units in table order would
    # draw other resamples from a permutation of the same rows.
    shard_i, shard_n = SHARD
    mine = [(i, gid) for i, gid in enumerate(order)
            if i % shard_n == shard_i
            and (ONLY_GENES is None or gid in ONLY_GENES)]

    # Progress reads only `stats` and the clock, so no score depends on
    # it. It goes to stderr, flushed: redirected stdout is block-buffered,
    # so a live run would look stalled.
    t_start = time.time()
    n_genes = len(mine)
    try:
        every = int(os.environ.get("SCORE_EG_PROGRESS_EVERY", "200"))
    except ValueError:
        every = 200            # a bad env value must not kill a long run

    def report_progress(done: int) -> None:
        elapsed = time.time() - t_start
        rate = done / elapsed if elapsed > 0 else 0.0
        eta = (n_genes - done) / rate / 60.0 if rate > 0 else float("nan")
        sys.stderr.write(
            "progress %d/%d genes (%.1f%%)  %.0f s elapsed  %.2f genes/s  "
            "%d gpu calls  %d pairs scored  ETA %.0f min\n"
            % (done, n_genes, 100.0 * done / max(n_genes, 1), elapsed,
               rate, stats.gpu_calls, stats.pairs_scored, eta))
        sys.stderr.flush()

    def gather_artefacts(gene: Gene, group: Sequence[Enhancer],
                         windows: Sequence[Window], augs: Sequence[Aug]):
        """The maps for one gene, keyed (window, replicate, augment).

        Shared by every enhancer of the group (the saving over
        `score_pair`). The second dict is the ISM wild type, else empty.
        """
        store: Dict[Tuple[int, int, int], Any] = {}
        wt: Dict[Tuple[int, int, int], float] = {}
        gate_T: Dict[Tuple[int, int, int], Any] = {}   # the agreement gate
        ism = theta["method"] == "ism"
        # An ISM artefact holds the draws of this group's enhancers only.
        group_ids = tuple(e.eid for e in group) if ism else ()
        for iw, w in enumerate(windows):
            for ir, r in enumerate(reps):
                for ia, a in enumerate(augs):
                    key = (cache_key(theta, rho, gene, w, r, a), group_ids)
                    if key in cache:
                        stats.cache_hits += 1
                    elif ism:
                        cache[key] = ism_map(gene, group, w, r, a,
                                             theta, rho, backend)
                        stats.gpu_calls += (
                            1 + len(cache[key][0]) * theta["ism_shuffles"])
                        gate_T[(iw, ir, ia)] = cache[key][1]
                    else:
                        cache[key] = attribution_map(w, gene, r, a,
                                                     theta, rho, backend)
                        stats.gpu_calls += 1
                        gate_T[(iw, ir, ia)] = getattr(backend, "_last_T",
                                                       float("nan"))
                    if ism:
                        store[(iw, ir, ia)], wt[(iw, ir, ia)] = cache[key]
                    else:
                        store[(iw, ir, ia)] = cache[key]
        frame_gate.observe(gene.gid, augs, gate_T, backend.meta)
        return store, wt

    def score_enhancer(gene: Gene, enh: Enhancer,
                       windows: Sequence[Window], augs: Sequence[Aug],
                       store: Dict[Tuple[int, int, int], Any],
                       wt: Dict[Tuple[int, int, int], float],
                       pm: PostMapCache):
        """One pair's score, plus the columns any free grid adds.

        The grid is scored here, the one place where a pair and its maps
        are both in hand. `pm` is the gene group's `PostMapCache`.
        """
        if theta["method"] == "ism":
            return ism_combine(store, wt, enh, windows, reps, augs, theta,
                               gene_id=gene.gid)
        n_w, n_reps, n_augs = len(windows), len(reps), len(augs)
        grid = map_grid(theta, backend.meta)
        merged, n_r, n_a = pm.merged(store, n_w, n_reps, n_augs, theta)
        per = {k: reduce_pair(M, enh, windows[k[0]], theta, grid, cache=pm)
               for k, M in merged.items()}
        score = combine(per, n_w, n_r, n_a, theta)
        if FREE_GRID and score is not ABSENT:
            # `store`, not `merged`: the grid re-merges per variant.
            extra = free_grid_scores(store, enh, windows, n_w, n_reps,
                                     n_augs, theta, grid, cache=pm)
            absent = [k for k, v in extra.items() if v is ABSENT]
            if absent:
                raise AssertionError(
                    f"free-grid variant(s) {absent} returned "
                    f"OUT-OF-WINDOW for {gene.gid}/{enh.eid} while the "
                    "primary reduction did not. Reachability is decided "
                    "before enh_agg/normalise are read, so this cannot "
                    "happen unless reduce_pair's out-of-window test has "
                    "started depending on the pooling.")
            score = dict(extra, score=score)
        return score

    def emit_unreachable(rank: int, gene: Gene,
                         group: Sequence[Enhancer]) -> None:
        """Record pairs that no anchor window reaches.

        `in_window` is a literal False, not `pair_in_window`, so it
        cannot disagree with the branch that wrote it.
        """
        for e in group:
            s = out_of_window(theta)
            if s is ABSENT:
                stats.pairs_dropped += 1
                continue
            stats.pairs_scored += 1
            rows.append(pair_row(rank, theta, gene, e, False, s))

    if shard_n > 1:
        stats.shard = f"{shard_i}/{shard_n}"
    for done, (i, gid) in enumerate(mine):
        if every > 0 and done > 0 and done % every == 0:
            report_progress(done)
        cache.clear()
        gene, enhs = genes[gid], by_gene[gid]
        # Drawn per gene, never hoisted: `tta = avsec8` draws a fresh
        # eight per input sequence (Avsec 2021 augments each one
        # independently), keyed as `score_pair` keys it, so the driver
        # matches the definition.
        augs = augmentations(theta, gid)
        # Skip a gene no window reaches before computing its maps.
        # `reduce_pair` and `ism_map` decide OUT-OF-WINDOW by the same
        # test (the enhancer MIDPOINT in the window), so the score columns
        # are exactly the full path's (the self-test asserts it bit for
        # bit). Under --free-grid the skipped rows' nu_* hold the
        # out-of-window value, where the full path would write the
        # divisors of a map computed for nothing. The windows are reused
        # below: without `--anchors`, MAJOR-TSS costs one forward pass per
        # candidate TSS.
        gene_windows = None
        if not enhancer_anchored:
            gene_windows = anchor_windows(None, gene, theta, rho, backend)
            if not any(0 <= e.mid() - w.start < w.length
                       for w in gene_windows for e in enhs):
                emit_unreachable(i, gene, enhs)
                continue
        # An enhancer anchor gives each enhancer its own window and group.
        groups = [[e] for e in enhs] if enhancer_anchored else [enhs]
        for group in groups:
            windows = (anchor_windows(group[0], gene, theta, rho, backend)
                       if enhancer_anchored else gene_windows)
            if readout_unreachable(gene, windows, theta, backend.meta):
                emit_unreachable(i, gene, group)
                continue
            store, wt = gather_artefacts(gene, group, windows, augs)
            # One post-map memo per gene group, dropped with it.
            pm = PostMapCache()
            for e in group:
                score = score_enhancer(gene, e, windows, augs, store, wt, pm)
                if score is ABSENT:
                    stats.pairs_dropped += 1
                    continue
                stats.pairs_scored += 1
                rows.append(pair_row(i, theta, gene, e,
                                     pair_in_window(e, windows), score))
            # Dropped here, not when the next group's are gathered, so a
            # run holds one gene's maps at a time.
            del store, wt, pm
    # The whole run's rate, only for runs long enough to have reported
    # progress: else each small self-test run adds a line, burying a FAIL.
    if every > 0 and n_genes >= every:
        report_progress(n_genes)
    if not frame_gate.checked:
        frame_gate.check()             # a short run is checked at its end
    FRAME_REPORT["agreement"] = frame_gate.report()
    return rows, stats


# ============================================================================
# 7. CLI
# ============================================================================

def manifest(theta: Dict[str, Any], rho: Resolved, stats: RunStats,
             runtime: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build the run's audit trail.

    `runtime`: the weights, FASTA and device that ran it, kept out of
    `config` (so out of the cache key) and recorded so a score traces
    to its checkpoint. `_shard` names a partial table's shard;
    scripts/merge_shards.py sets it to null when merging.
    """
    shard = {"_shard": stats.shard} if stats.shard else {}
    return {
        **shard,
        "runtime": runtime or {},
        "config": {k: (list(v) if isinstance(v, tuple) else v)
                   for k, v in theta.items() if not k.startswith("_")},
        "name": theta.get("_name"), "protocol": theta.get("_protocol"),
        # How the RESOLVED `config` was reached: it alone cannot say a
        # run was a one-flag ablation off a named config.
        "overrides": list(theta.get("_overrides", ())),
        "resolved": {"model": rho.meta.name, "seq_len": rho.meta.seq_len,
                     "bin_size": rho.meta.bin_size, "tracks": list(rho.tracks),
                     "transform_generation": rho.meta.transform_generation,
                     "scale": rho.scale, "exponent": rho.exponent,
                     "clip_soft": rho.clip_soft, "log_base": rho.meta.log_base,
                     "strand_mask_on": rho.strand_mask_on},
        "warnings": rho.warnings,
        "stats": {"gpu_calls": stats.gpu_calls, "cache_hits": stats.cache_hits,
                  "pairs_scored": stats.pairs_scored,
                  "pairs_dropped": stats.pairs_dropped},
    }


SYNTH_SEQ_LEN = 8192


def toy_cohort(n_genes: int = 4, per_gene: int = 3,
               seq_len: int = SYNTH_SEQ_LEN) -> List[Tuple[Enhancer, Gene]]:
    """A small in-memory screen: every pair is reachable under every anchor,
    and a 2 kb ISM window around any enhancer fits inside the input."""
    pairs = []
    for gi in range(n_genes):
        tss = seq_len // 2 + 137 * gi
        strand = "+" if gi % 2 == 0 else "-"
        exons = tuple((tss + 200 + 400 * k, tss + 200 + 400 * k + 200)
                      for k in range(3))
        gene = Gene(gid=f"G{gi}", chrom="chr1", strand=strand,
                    provided_tss=tss, gencode_tss=(tss, tss + 41),
                    exons=exons)
        for ei in range(per_gene):
            mid = tss + (-1) ** ei * (400 + 600 * ei)
            pairs.append((Enhancer("chr1", mid - 250, mid + 250,
                                   f"G{gi}_E{ei}"), gene))
    return pairs


def _synthetic_run(pairs: List[Tuple[Enhancer, Gene]],
                   theta: Dict[str, Any]
                   ) -> Tuple[List[Dict[str, Any]], RunStats]:
    """Score `pairs` under `theta` on a fresh stand-in backend."""
    return run_experiment(pairs, theta, make_backend(theta, "synthetic"))


#: The self-test's assertion sink, `check(label, condition, detail)`.
_Check = Callable[..., None]


def self_test() -> int:
    """Exercise every method, reduction and combiner without weights.
    `check` counts the checks and prints only the failures."""
    ok, fail = 0, 0

    def check(label: str, cond: bool, detail: str = "") -> None:
        nonlocal ok, fail
        if cond:
            ok += 1
        else:
            fail += 1
            print(f"  FAIL  {label}  {detail}")

    pairs = toy_cohort()

    base = fill_defaults({
        "model": "enformer", "screen": "gasperini2019", "gencode": "v32",
        "anchor": "single-tss", "assay": "cage", "cell_type": "k562",
        "region": "tss", "tss_width": 384, "track_agg": "sum",
        "log_scalar": False, "inverse_transform": False,
        "method": "gradient", "mean_subtract": False,
        "abs_map": True, "normalise": "none", "enh_agg": "sum",
        "enh_span": 2000,
    })
    # The ISM fixture the track and lever checks vary one field of; the
    # per-track sum check scales its track_agg=mean by the track count.
    ism_base = dict(base, method="ism", enh_agg="point", enh_span=None,
                    normalise="none", track_agg="mean", ism_shuffles=4,
                    ism_mode="random-replace",
                    ism_statistic="abs_mean_diff")

    groups = ((_test_methods, (pairs, base)),
              (_test_scale_invariance, (pairs, base)),
              (_test_bin_abs_order, (pairs, base)),
              (_test_pair_filters, (pairs, base)),
              (_test_ism_statistics, (pairs, base)),
              (_test_cage_track_sets, (ism_base,)),
              (_test_ism_levers, (pairs, base, ism_base)),
              (_test_overrides, (base, ism_base)),
              (_test_anchor_provenance, (base,)),
              (_test_unreachable_gene, (pairs, base)),
              (_test_validator, (base,)),
              (_test_refusals, (pairs, base)),
              (_test_out_of_window, (pairs, base)),
              (_test_free_grid, (pairs, base)),
              (_test_free_replicate_order, (pairs, base)),
              (_test_receptive_field, (pairs, base)),
              (_test_output_bin_geometry, ()),
              (_test_bin_overlap, (pairs, base)),
              (_test_ism_edge_clipping, (pairs, base)),
              (_test_perturb, ()),
              (_test_definition_matches_driver, (pairs, base)),
              (_test_artefact_cache, (pairs, base)),
              (_test_post_map_cache, (base,)),
              (_test_frame_guard, (pairs, base)),
              (_test_abs_order_vacuity, (pairs, base)),
              (_test_shipped_configs, ()),
              (_test_backend_capabilities, (base,)))
    for fn, args in groups:
        # A group that raises is one failure; the groups after it still run.
        try:
            fn(check, *args)
        except Exception as exc:                                # noqa: BLE001
            check(fn.__name__, False, f"raised {type(exc).__name__}: {exc}")

    print(f"\nself-test: {ok} passed, {fail} failed")
    return 0 if fail == 0 else 1


def _test_methods(check: _Check,
                  pairs: List[Tuple[Enhancer, Gene]],
                  base: Dict[str, Any]) -> None:
    """Every method and reduction scores every pair, finitely, and the
    cache makes one backward pass per gene, not per pair."""
    for method, extra in (("gradient", {}),
                          ("attention", {}),
                          ("ism", {"enh_agg": "point", "enh_span": None,
                                   "ism_shuffles": 1,
                                   "ism_mode": "random-replace",
                                   "ism_statistic": "abs_mean_diff"})):
        theta = dict(base, method=method, **extra)
        rows, stats = _synthetic_run(pairs, theta)
        check(f"{method}: all pairs scored", len(rows) == len(pairs),
              f"{len(rows)} of {len(pairs)}")
        check(f"{method}: scores finite",
              all(math.isfinite(r["score"]) for r in rows))
        check(f"{method}: scores non-negative",
              all(r["score"] >= 0 for r in rows))
        check(f"{method}: gpu_calls > 0", stats.gpu_calls > 0)

    theta = dict(base)
    rows, stats = _synthetic_run(pairs, theta)
    n_genes = len({g.gid for _, g in pairs})
    check("gradient: one backward pass per gene, not per pair",
          stats.gpu_calls == n_genes,
          f"{stats.gpu_calls} calls for {n_genes} genes, "
          f"{len(pairs)} pairs")

    for agg, extra in (("sum", {}), ("mean", {}), ("max", {}),
                       ("gaussian", {"gaussian_sigma": 300,
                                     "gaussian_truncate": 4})):
        theta = dict(base, enh_agg=agg, **extra)
        if agg == "gaussian":
            theta["enh_span"] = None
        rows, _ = _synthetic_run(pairs, theta)
        check(f"enh_agg={agg}", len(rows) == len(pairs)
              and all(math.isfinite(r["score"]) for r in rows))

    # A wide Gaussian approaches the global mean ratio.
    theta = dict(base, enh_agg="gaussian", enh_span=None,
                 gaussian_sigma=375, gaussian_truncate=4,
                 normalise="global")
    rows_g, _ = _synthetic_run(pairs, theta)
    check("normalise=global yields scale-free scores",
          all(0 < r["score"] < 1e3 for r in rows_g))


def _test_scale_invariance(check: _Check,
                           pairs: List[Tuple[Enhancer, Gene]],
                           base: Dict[str, Any]) -> None:
    """`normalise=global` divides out a positive rescaling of the map, which
    makes `log_scalar` inert for a gradient: d log(C+S)/dx = (1/(C+S)) dS/dx
    is dS/dx times a per-gene positive constant. Exact on `reduce_pair`,
    so tested there first, at machine precision."""
    rng = np.random.RandomState(7)
    M = rng.randn(SYNTH_SEQ_LEN)
    e0, g0 = pairs[0]
    w0 = window_at(g0.provided_tss, SYNTH_SEQ_LEN)
    for agg, extra in (("sum", {"enh_span": 2000}),
                       ("mean", {"enh_span": 2000}),
                       ("gaussian", {"enh_span": None,
                                     "gaussian_sigma": 300,
                                     "gaussian_truncate": 4})):
        theta = dict(base, enh_agg=agg, normalise="global", **extra)
        s1 = reduce_pair(M, e0, w0, theta, 1)
        s2 = reduce_pair(1234.5 * M, e0, w0, theta, 1)
        check(f"normalise=global is scale-invariant ({agg})",
              abs(s1 - s2) < 1e-12, f"{s1!r} vs {s2!r}")
    theta = dict(base, enh_agg="sum", enh_span=2000, normalise="none")
    check("normalise=none is NOT scale-invariant",
          abs(reduce_pair(M, e0, w0, theta, 1)
              - reduce_pair(2.0 * M, e0, w0, theta, 1)) > 1e-9)

    # End to end the identity holds only to the stand-in's finite
    # differences: a loose tolerance, with the residual printed.
    raw = dict(base, log_scalar=False, normalise="global",
               inverse_transform=False)
    logged = dict(raw, log_scalar=True)
    rows_raw, _ = _synthetic_run(pairs, raw)
    rows_logged, _ = _synthetic_run(pairs, logged)
    worst = max(abs(x["score"] - y["score"])
                for x, y in zip(rows_raw, rows_logged))
    check("log is inert end-to-end for gradients under normalise=global",
          worst < 1e-4,
          f"max |delta| = {worst:.3e} (finite-difference limited)")
    print(f"  note: end-to-end log-vs-raw residual = {worst:.3e} "
          f"(central differences at h=1e-4; the identity is exact)")

    # mean_subtract, by contrast, must move the score.
    subtracted = dict(base, mean_subtract=True)
    rows_subtracted, _ = _synthetic_run(pairs, subtracted)
    check("mean_subtract changes the score",
          any(abs(x["score"] - y["score"]) > 1e-12
              for x, y in zip(rows_raw, rows_subtracted)))


def _test_bin_abs_order(check: _Check,
                        pairs: List[Tuple[Enhancer, Gene]],
                        base: Dict[str, Any]) -> None:
    """|.| before or after the readout-bin sum: `before` takes one gradient
    per readout bin, `after` one in all. The values differ only where the
    per-bin gradients differ in sign (sum_b |g_b| >= |sum_b g_b|), never on
    the stand-in's positive kernel, so only the plumbing is tested here."""
    # Patch the bound method, not a wrapper: `one_hot` dispatches on
    # isinstance(backend, SyntheticBackend), and a wrapper would need a FASTA.
    cfg = dict(base, tss_width=384)          # 384 / 128 = 3 readout bins
    scores = {}
    for order, expect in (("after", 1), ("before", 3)):
        backend = make_backend(cfg, "synthetic")
        seen: List[Tuple[int, ...]] = []
        inner = backend.scalar_gradient

        def counted(x, r, scalar, _inner=inner, _seen=seen):
            _seen.append(tuple(getattr(scalar, "bins", ())))
            return _inner(x, r, scalar)

        backend.scalar_gradient = counted     # type: ignore[method-assign]
        rows, _ = run_experiment(pairs, dict(cfg, bin_abs_order=order),
                                 backend)
        scores[order] = [r["score"] for r in rows]
        n_genes = len({r["gene"] for r in rows})
        check(f"bin_abs_order={order} takes {expect} gradient(s) per gene",
              len(seen) == expect * n_genes,
              f"{len(seen)} calls over {n_genes} genes")
        check(f"bin_abs_order={order} reads {expect} distinct bin set(s)",
              len(set(seen)) == expect, f"saw {sorted(set(seen))}")
    rel = max(abs(a - b) / max(abs(a), 1e-30)
              for a, b in zip(scores["after"], scores["before"]))
    # Finite differences (h = 1e-4; three in `before`, one in `after`)
    # limit the agreement to about 1e-8, not machine epsilon.
    check("the two orders agree on the synthetic backend, whose "
          "per-bin gradients share a sign",
          rel < 1e-6, f"worst relative difference {rel:.3e}")
    # Printed on success too: the residual shows how much of the
    # agreement is finite-difference limited.
    print(f"  note: bin_abs_order before-vs-after residual = {rel:.3e} "
          f"(central differences at h=1e-4; `before` accumulates three "
          f"where `after` takes one)")


def _test_pair_filters(check: _Check,
                       pairs: List[Tuple[Enhancer, Gene]],
                       base: Dict[str, Any]) -> None:
    """`pair_filters.min_tss_distance` (a saving when one distance bin is
    scored) cuts the table where it says. The toy distances (400, 1000,
    1600 bp) pin an inclusive bound, measured from `provided_tss`, that
    forms a band with `max_tss_distance`."""
    def dists(sel):
        table = build_pair_table(pairs, dict(base, pair_filters=sel))
        return sorted(abs(e.mid() - g.provided_tss) for e, g in table)

    band = {"min_tss_distance": 1000, "max_tss_distance": 1000}
    check("min_tss_distance keeps only pairs at or beyond the bound",
          dists({"min_tss_distance": 1000})
          == [1000, 1000, 1000, 1000, 1600, 1600, 1600, 1600],
          f"got {dists({'min_tss_distance': 1000})}")
    check("min_tss_distance composes with max_tss_distance into a "
          "closed band",
          dists(band) == [1000] * 4, f"got {dists(band)}")
    check("min_tss_distance above every pair empties the table",
          dists({"min_tss_distance": 10_000}) == [])
    check("no filter keeps everything", len(dists({})) == len(pairs))


def _test_ism_statistics(check: _Check,
                         pairs: List[Tuple[Enhancer, Gene]],
                         base: Dict[str, Any]) -> None:
    """The four ISM statistics are reachable, finite and distinct."""
    seen = {}
    for stat in ("abs_mean_diff", "abs_diff", "abs_mean_rel_diff",
                 "rel_abs_diff"):
        theta = dict(base, method="ism", enh_agg="point", enh_span=None,
                     ism_shuffles=10, ism_mode="dinuc-shuffle",
                     ism_statistic=stat, log_scalar=False,
                     normalise="none")
        rows, _ = _synthetic_run(pairs, theta)
        seen[stat] = [r["score"] for r in rows]
        check(f"ism_statistic={stat}", len(rows) == len(pairs)
              and all(math.isfinite(v) and v >= 0 for v in seen[stat]))
    check("abs_mean_diff <= abs_diff pointwise (Jensen)",
          all(m <= d + 1e-12
              for m, d in zip(seen["abs_mean_diff"], seen["abs_diff"])))

    # A Borzoi RNA-seq arm, where the inner mean has axes to take.
    strand_only = fill_defaults({
        "model": "borzoi", "screen": "gasperini2019", "gencode": "v41",
        "anchor": "gene-midpoint", "assay": "rnaseq", "cell_type": "k562",
        "region": "exons", "tss_width": None,
        "track_agg": "mean",
        "inverse_transform": True, "log_scalar": True,
        "method": "ism", "enh_agg": "point", "ism_shuffles": 16,
        "ism_mode": "dinuc-shuffle", "ism_statistic": "abs_mean_diff",
        "normalise": "none", "replicates": 4, "tta": "rc",
        "ism_inner_mean": ["strand"]})
    both = dict(strand_only, ism_inner_mean=("strand", "replicate"))
    rows_strand, _ = _synthetic_run(pairs, strand_only)
    rows_both, _ = _synthetic_run(pairs, both)
    check("ism_inner_mean={strand} vs {strand,replicate} differ",
          any(abs(x["score"] - y["score"]) > 1e-12
              for x, y in zip(rows_strand, rows_both)))
    check("Borzoi ISM arm scores every pair",
          len(rows_strand) == len(pairs))


def _test_cage_track_sets(check: _Check, ism_base: Dict[str, Any]) -> None:
    """Each CAGE cell-type key resolves to the tracks it names.

    1. The strand mask bites: the gene scalar keeps a track whose strand
       is None, so undeclared strands would average 1,276 tracks where the
       name says 638, unseen in the table. Checked as reads per strand.
    2. Borzoi's random draws are Enformer's: the target files align by
       sample, so ordinal k is Enformer 4675+k and Borzoi (2k, 2k+1);
       otherwise the two models' bands compare different samples.
    3. ("cage", "k562") still resolves to its own tracks.
    """
    # The singleton keys isolate exactly one FANTOM library each.
    for ct, want in (("k562", (4828, 5111)),
                     ("k562-cnhs11250", (4828,)),
                     ("k562-encode", (5111,))):
        rho = resolve(dict(ism_base, cell_type=ct), ENFORMER_META)
        got = tuple(rho.tracks)
        check("cell_type=%s resolves to %s" % (ct, want), got == want,
              "got %s" % (got,))

    borzoi = dict(ism_base, model="borzoi")
    for ct, n_declared, n_read in (("k562", 4, 2), ("all", 1276, 638),
                                   ("not-k562", 1272, 636),
                                   ("rand2-s0", 4, 2)):
        rho = resolve(dict(borzoi, cell_type=ct), BORZOI_META)
        check("borzoi cell_type=%s declares %d tracks" % (ct, n_declared),
              len(rho.tracks) == n_declared, "got %d" % len(rho.tracks))
        check("borzoi cell_type=%s: strand mask is ON" % ct,
              rho.strand_mask_on)
        check("borzoi cell_type=%s: every track has a declared strand" % ct,
              all(st is not None for st in rho.track_strands))
        for gs in ("+", "-"):
            kept = sum(1 for st in rho.track_strands if st in (None, gs))
            check("borzoi cell_type=%s: a '%s' gene reads %d tracks"
                  % (ct, gs, n_read), kept == n_read, "got %d" % kept)
    k562_borzoi = resolve(dict(borzoi, cell_type="k562"), BORZOI_META)
    check("borzoi ('cage','k562') still resolves to its own four tracks",
          tuple(k562_borzoi.tracks) == (306, 307, 872, 873))
    for i in range(10):
        name = "rand2-s%d" % i
        ords = BORZOI_CAGE_RAND2_ORDINALS[name]
        enformer_draw = ENFORMER_META.tracks[("cage", name)]
        check("%s: Borzoi draw is Enformer's draw, same FANTOM samples"
              % name, tuple(4675 + k for k in ords) == enformer_draw,
              "ordinals %s -> %s, Enformer has %s"
              % (ords, tuple(4675 + k for k in ords), enformer_draw))
        check("%s: expands to both strands of both samples" % name,
              BORZOI_META.tracks[("cage", name)]
              == tuple(sorted([2 * k for k in ords]
                              + [2 * k + 1 for k in ords])))
        check("%s: draws no K562 CAGE track" % name,
              not set(BORZOI_META.tracks[("cage", name)])
              & {306, 307, 872, 873})
    check("the ten Borzoi draws cover 20 distinct samples",
          len({t // 2 for i in range(10)
               for t in BORZOI_META.tracks[("cage", "rand2-s%d" % i)]})
          == 20)
    # The (even, odd) = (+, -) strand rule the block rests on.
    check("Borzoi CAGE strand map follows (even, odd) = (+, -) for "
          "all 1,276",
          all(BORZOI_META.track_strand[t] == ("+" if t % 2 == 0 else "-")
              for t in BORZOI_CAGE_BLOCK))
    check("Borzoi CAGE block is 638 samples",
          len(BORZOI_CAGE_BLOCK) == 1276)
    check("not-k562 is the block minus K562's own two samples",
          set(BORZOI_META.tracks[("cage", "not-k562")])
          == set(BORZOI_CAGE_BLOCK) - {306, 307, 872, 873})

    # AlphaGenome adds two hazards of its own:
    #   4. sample k's strands are (k, k+273), not Borzoi's (2k, 2k+1); the
    #      wrong rule pairs two samples' strands and raises nothing.
    #   5. the CAGE head is 640 wide but 546 are tracks; the rest is padding
    #      shared with the mouse head, which a range(640) slice would read.
    alphagenome = dict(ism_base, model="alphagenome", assay="cage")
    for ct, n_declared, n_read in (("k562", 2, 1), ("all", 546, 273),
                                   ("not-k562", 544, 272),
                                   ("rand1-s0", 2, 1)):
        rho = resolve(dict(alphagenome, cell_type=ct), ALPHAGENOME_META)
        check("alphagenome cell_type=%s declares %d tracks"
              % (ct, n_declared),
              len(rho.tracks) == n_declared, "got %d" % len(rho.tracks))
        check("alphagenome cell_type=%s: strand mask is ON" % ct,
              rho.strand_mask_on)
        check("alphagenome cell_type=%s: every track has a declared "
              "strand" % ct,
              all(st is not None for st in rho.track_strands))
        for gs in ("+", "-"):
            kept = sum(1 for st in rho.track_strands if st in (None, gs))
            check("alphagenome cell_type=%s: a '%s' gene reads %d tracks"
                  % (ct, gs, n_read), kept == n_read, "got %d" % kept)
    k562_alphagenome = _alphagenome_cage_tracks(
        [ALPHAGENOME_CAGE_K562_ORDINAL])
    check("alphagenome ('cage','k562') still resolves to its own two "
          "tracks", k562_alphagenome == (150, 423),
          "got %s" % (k562_alphagenome,))
    for name, k in ALPHAGENOME_CAGE_RAND1_ORDINALS.items():
        check("%s: expands by the CONSTANT OFFSET rule (k, k+273)" % name,
              _alphagenome_cage_tracks([k]) == (k, k + 273),
              "ordinal %d -> %s" % (k, _alphagenome_cage_tracks([k])))
        check("%s: draws no K562 CAGE track" % name,
              not set(_alphagenome_cage_tracks([k])) & {150, 423})
    check("the ten AlphaGenome draws are ten DISTINCT samples",
          len(set(ALPHAGENOME_CAGE_RAND1_ORDINALS.values())) == 10,
          "ten size-1 draws from 272 collide with ~15% probability, so "
          "this is checked rather than implied")
    every_set = ([range(ALPHAGENOME_CAGE_N_SAMPLES),
                  ALPHAGENOME_CAGE_NOT_K562_ORDINALS]
                 + [[v] for v
                    in ALPHAGENOME_CAGE_RAND1_ORDINALS.values()])
    check("no CAGE set leaks a padding channel (546-639 are not real)",
          all(i <= 545 for ords in every_set
              for i in _alphagenome_cage_tracks(ords)),
          "AlphaGenome's CAGE head is 640 wide but only 0-545 carry a "
          "strand")
    check("alphagenome not-k562 is the 273 samples minus K562's own one",
          set(ALPHAGENOME_CAGE_NOT_K562_ORDINALS)
          == set(range(ALPHAGENOME_CAGE_N_SAMPLES))
          - {ALPHAGENOME_CAGE_K562_ORDINAL})
    check("AlphaGenome draws are NOT Borzoi's: the panels differ in size",
          ALPHAGENOME_CAGE_N_SAMPLES != 638,
          "273 vs 638; only 4 of the 20 samples the other two trunks "
          "drew exist in AlphaGenome's panel at all, so the three bands "
          "are independent and a figure must say so")


def _test_ism_levers(check: _Check,
                     pairs: List[Tuple[Enhancer, Gene]],
                     base: Dict[str, Any],
                     ism_base: Dict[str, Any]) -> None:
    """The ISM parameters that decide what is perturbed and how."""
    # ism_window: a wider window must widen the lesion.
    narrow = dict(ism_base, ism_window=500)
    wide = dict(ism_base, ism_window=2000)
    s_narrow = [r["score"] for r in _synthetic_run(pairs, narrow)[0]]
    s_wide = [r["score"] for r
              in run_experiment(pairs, wide,
                                make_backend(ism_base, "synthetic"))[0]]
    check("a 2000 bp lesion differs from a 500 bp one",
          any(abs(x - y) > 1e-12 for x, y in zip(s_narrow, s_wide)))

    # track_abs_order: on one track both orders are one expression (equal
    # to machine precision, or the per-track path reduces the wrong axis);
    # on many, mean_T |y_T| >= |mean_T y_T|, so `before` never scores below
    # `after`, on any model.
    single = dict(ism_base, cell_type="k562-cnhs11250")
    after_one = [r["score"] for r
                 in run_experiment(pairs,
                                   dict(single, track_abs_order="after"),
                                   make_backend(single, "synthetic"))[0]]
    before_one = [r["score"] for r
                  in run_experiment(pairs,
                                    dict(single,
                                         track_abs_order="before"),
                                    make_backend(single, "synthetic"))[0]]
    worst = max(abs(x - y) for x, y in zip(after_one, before_one))
    check("track_abs_order is inert on a single track",
          worst < 1e-12, "worst |delta| = %.3e" % worst)
    after_all = [r["score"] for r
                 in run_experiment(pairs,
                                   dict(ism_base, cell_type="all",
                                        track_abs_order="after"),
                                   make_backend(ism_base,
                                                "synthetic"))[0]]
    before_all = [r["score"] for r
                  in run_experiment(pairs,
                                    dict(ism_base, cell_type="all",
                                         track_abs_order="before"),
                                    make_backend(ism_base,
                                                 "synthetic"))[0]]
    slack = min(y - x for x, y in zip(after_all, before_all))
    check("track_abs_order=before never scores below after "
          "(triangle inequality)",
          slack > -1e-12, "worst shortfall %.3e" % slack)

    # track_agg must reach the per-track path: an implicit mean would make
    # a 638-track sum 638 times too small, a factor auPRC never shows.
    meta = make_backend(ism_base, "synthetic").meta
    n_tracks = len(resolve(dict(ism_base, cell_type="all"), meta).tracks)
    before_sum = [r["score"] for r
                  in run_experiment(pairs,
                                    dict(ism_base, cell_type="all",
                                         track_abs_order="before",
                                         track_agg="sum"),
                                    make_backend(ism_base,
                                                 "synthetic"))[0]]
    worst = max(abs(s - n_tracks * m)
                for s, m in zip(before_sum, before_all) if abs(m) > 1e-12)
    check("track_agg=sum on the per-track path is exactly %d x the mean"
          % n_tracks, worst < 1e-9,
          "worst |delta| = %.3e over %d tracks" % (worst, n_tracks))

    # The draws nest (stable_seed keys on the pair, not the draw index), so
    # a P=4 run is the prefix of a P=10 run, not an independent experiment.
    backend = make_backend(ism_base, "synthetic")
    rho = resolve(ism_base, backend.meta)
    enh, gene = pairs[0]
    window = anchor_windows(None, gene, ism_base, rho, backend)[0]
    fwd = Aug(shift=0, rc=False)
    draws4 = ism_map(gene, [enh], window, 1, fwd,
                     dict(ism_base, ism_shuffles=4), rho,
                     backend)[0][enh.eid]
    draws10 = ism_map(gene, [enh], window, 1, fwd,
                      dict(ism_base, ism_shuffles=10), rho,
                      backend)[0][enh.eid]
    check("ism_shuffles draws nest: P=4 is the prefix of P=10",
          len(draws4) == 4 and len(draws10) == 10
          and np.allclose(draws10[:4], draws4, rtol=0, atol=0),
          "P=4 %s vs P=10[:4] %s"
          % (np.round(draws4, 6), np.round(draws10[:4], 6)))

    # tss_width=128 reads exactly the TSS bin on either strand: the
    # downstream tie-break applies only to an even number of bins.
    backend = make_backend(base, "synthetic")
    rho = resolve(base, backend.meta)
    for gene in {g.gid: g for _, g in pairs}.values():
        window = anchor_windows(None, gene, base, rho, backend)[0]
        one_bin = readout_bins(gene, window, dict(base, tss_width=128),
                               backend.meta)
        three_bin = readout_bins(gene, window, dict(base, tss_width=384),
                                 backend.meta)
        check("tss_width=128 reads exactly the TSS bin (%s, %s)"
              % (gene.gid, gene.strand),
              len(one_bin) == 1
              and one_bin[0] == bin_of(window.centre, window,
                                       backend.meta),
              "got %s" % (one_bin,))
        check("the 1-bin readout is the middle of the 3-bin readout (%s)"
              % gene.gid, three_bin[1] == one_bin[0],
              "%s vs %s" % (three_bin, one_bin))


def _test_overrides(check: _Check,
                    base: Dict[str, Any],
                    ism_base: Dict[str, Any]) -> None:
    """`--set` equals writing the value in the config, checked per kind of
    value: an uncoerced string would fail later, blaming the value rather
    than the parsing."""
    flags = ["ism_shuffles=4", "tss_major=true", "cell_type=all",
             "ism_inner_mean=strand,replicate",
             'pair_filters={"min_tss_distance": 1000}',
             "tss_width=null"]
    ov = apply_overrides({"model": "enformer"}, flags)
    check("--set coerces int",
          ov["ism_shuffles"] == 4 and isinstance(ov["ism_shuffles"], int))
    check("--set coerces bool", ov["tss_major"] is True)
    # Add a float case when a parameter declares kind="float" (none does).
    check("--set coerces a comma set",
          ov["ism_inner_mean"] == ("strand", "replicate"))
    check("--set coerces a JSON dict",
          ov["pair_filters"] == {"min_tss_distance": 1000})
    check("--set coerces null", ov["tss_width"] is None)
    named = apply_overrides({"model": "enformer"},
                            ["normalise=none", "tta=none"])
    check("--set keeps `none` where the parameter declares it as a value",
          named["normalise"] == "none" and named["tta"] == "none")
    check("--set records itself for the manifest",
          ov.get("_overrides") == flags)
    yaml_form = fill_defaults(dict(ism_base, ism_mode="genomic-replace"))
    set_form = fill_defaults(
        apply_overrides(dict(ism_base), ["ism_mode=genomic-replace"]))
    set_form.pop("_overrides", None)
    check("--set is equivalent to writing the value in the config",
          set_form == yaml_form)
    for bad_set in (["nonesuch=1"], ["ism_shuffles"], ["tss_major=maybe"]):
        try:
            apply_overrides({}, bad_set)
            check("--set rejects %s" % (bad_set,), False, "accepted it")
        except ConfigError:
            check("--set rejects %s" % (bad_set,), True)
    try:
        validate(fill_defaults(
            apply_overrides(dict(base), ["track_abs_order=before"])))
        check("--set is still validated", False,
              "gradient + track_abs_order=before was allowed")
    except ConfigError:
        check("--set is still validated", True)


def _test_anchor_provenance(check: _Check, base: Dict[str, Any]) -> None:
    """An anchor table is checked against the anchor's cell type
    (`tss_major_cell_type`), not the readout's: a cell-type-agnostic run
    reads `all` with K562 anchors."""
    anchored = dict(base, tss_major=True, tss_major_assay="cage")
    check("major_tss_cell_type follows cell_type when unset",
          major_tss_cell_type(dict(anchored, cell_type="all")) == "all")
    check("major_tss_cell_type overrides when set",
          major_tss_cell_type(dict(anchored, cell_type="all",
                                   tss_major_cell_type="k562")) == "k562")

    prov = {"model": "eleutherai/enformer-official-rough",
            "gencode": "v32", "tss_major_assay": "cage",
            "cell_type": "k562", "screen": "gasperini",
            "use_tf_gamma": "true"}
    agnostic = dict(anchored, cell_type="all", tss_major_cell_type="k562",
                    screen="gasperini2019")
    label = "K562 anchors are ACCEPTED for a cell-type-agnostic run"
    try:
        warns = validate_anchors(dict(prov), agnostic, "x.tsv")
        check(label, not warns, "warned: %s" % warns)
    except ConfigError as exc:
        check(label, False, str(exc))
    try:
        validate_anchors(dict(prov, cell_type="hepg2"), agnostic,
                         "x.tsv")
        check("a genuinely wrong anchor cell type still raises", False,
              "accepted it")
    except ConfigError:
        check("a genuinely wrong anchor cell type still raises", True)
    missing = {k: v for k, v in prov.items() if k != "gencode"}
    warns = validate_anchors(missing, agnostic, "x.tsv")
    check("a missing provenance field warns rather than passing "
          "silently",
          any("records no gencode" in w for w in warns),
          "got %s" % warns)
    # The run's use_tf_gamma is fixed at true, so only the table's varies.
    for val, want in (("true", False), ("false", True),
                      ("unrecorded", True), ("", True)):
        warns = validate_anchors(dict(prov, use_tf_gamma=val), agnostic,
                                 "x.tsv")
        hit = any("use_tf_gamma" in w for w in warns)
        check("use_tf_gamma=%r %s"
              % (val, "warns" if want else "is silent"),
              hit == want, "warnings: %s" % warns)
    try:
        validate(fill_defaults(dict(base, tss_major=False,
                                    tss_major_cell_type="k562")))
        check("tss_major_cell_type without tss_major is refused", False,
              "accepted it")
    except ConfigError:
        check("tss_major_cell_type without tss_major is refused", True)


def _test_unreachable_gene(check: _Check,
                           pairs: List[Tuple[Enhancer, Gene]],
                           base: Dict[str, Any]) -> None:
    """A gene no window reaches (enhancers 10 Mb away, so its model call
    would score nothing), under skipping, sharding and topping up. Checked
    exactly: these optimisations sit on every arm's path."""
    far_gene = Gene(gid="FARGENE", chrom="chr1", strand="+",
                    provided_tss=SYNTH_SEQ_LEN // 2,
                    gencode_tss=(SYNTH_SEQ_LEN // 2,),
                    exons=((SYNTH_SEQ_LEN // 2,
                            SYNTH_SEQ_LEN // 2 + 200),))
    far_pairs = list(pairs) + [
        (Enhancer("chr1", 10 ** 7, 10 ** 7 + 500, "FAR1"), far_gene),
        (Enhancer("chr1", 10 ** 7 + 900, 10 ** 7 + 1400, "FAR2"),
         far_gene)]
    ism_cfg = dict(base, method="ism", enh_agg="point", enh_span=None,
                   normalise="none", ism_shuffles=1,
                   ism_mode="random-replace",
                   ism_statistic="abs_mean_diff")
    n_far_genes = len({g.gid for _, g in far_pairs})
    for label, cfg in (("gradient", dict(base)),
                       ("attention", dict(base, method="attention")),
                       ("ism", ism_cfg)):
        rows_far, stats_far = run_experiment(
            far_pairs, cfg, make_backend(cfg, "synthetic"))
        rows_ref, stats_ref = run_experiment(pairs, cfg,
                                             make_backend(cfg, "synthetic"))
        seen_genes = {r["gene"] for r in rows_far}
        # The far gene costs no model call: the run without it makes as many.
        check("skip fires on a gene with nothing scoreable (%s)" % label,
              stats_far.gpu_calls == stats_ref.gpu_calls
              and len(seen_genes) == n_far_genes,
              "gpu_calls=%d, %d without the far gene; genes=%d"
              % (stats_far.gpu_calls, stats_ref.gpu_calls, len(seen_genes)))
        far_rows = [r for r in rows_far if r["gene"] == "FARGENE"]
        check("the skipped gene still gets its rows, at OUT-OF-WINDOW "
              "(%s)" % label,
              len(far_rows) == 2
              and all(r["score"] == 0.0 for r in far_rows),
              "%s" % [(r["enhancer"], r["score"]) for r in far_rows])
        ref = {(r["gene"], r["enhancer"]): r["score"] for r in rows_ref}
        got = {(r["gene"], r["enhancer"]): r["score"] for r in rows_far
               if r["gene"] != "FARGENE"}
        check("adding a skipped gene leaves every other score "
              "BIT-IDENTICAL (%s)" % label, ref == got,
              "differ on %s"
              % [k for k in ref if ref.get(k) != got.get(k)][:3])

    # Sharding then merging, compared as a row sequence: a bootstrap that
    # numbers its resampling units in table order moves with the order.
    global SHARD

    def without_rank(rows):
        return [{k: v for k, v in r.items() if k != "_gene_rank"}
                for r in rows]

    for label, cfg in (("gradient", dict(base)), ("ism", ism_cfg)):
        try:
            SHARD = (0, 1)
            whole, _ = _synthetic_run(far_pairs, cfg)
            for n_shards in (2, 3):
                parts = []
                for i in range(n_shards):
                    SHARD = (i, n_shards)
                    rows, stats = _synthetic_run(far_pairs, cfg)
                    check("shard %d/%d records its identity (%s)"
                          % (i, n_shards, label),
                          stats.shard == "%d/%d" % (i, n_shards),
                          "got %r" % stats.shard)
                    parts.extend(rows)
                # Merging is a stable sort on the recorded rank.
                parts.sort(key=lambda r: r["_gene_rank"])
                check("%d shards merge BIT-IDENTICALLY to one run, in "
                      "order (%s)" % (n_shards, label),
                      without_rank(parts) == without_rank(whole),
                      "%d vs %d rows" % (len(parts), len(whole)))
                ranks = [r["_gene_rank"] for r in parts]
                check("%d shards partition the genes (%s)"
                      % (n_shards, label),
                      len(set(ranks))
                      == len({r["_gene_rank"] for r in whole}),
                      "%d distinct ranks" % len(set(ranks)))
        finally:
            SHARD = (0, 1)

    # A top-up rests on a score being a pure function of (gene, enhancer,
    # theta): a gene scored alone gives its rows of the full run, bit for
    # bit. A cohort-wide quantity leaking into a row fails here.
    global ONLY_GENES
    try:
        whole, _ = _synthetic_run(far_pairs, base)
        present = list(dict.fromkeys(r["gene"] for r in whole))
        for gid in present:
            ONLY_GENES = frozenset({gid})
            part, _ = _synthetic_run(far_pairs, base)
            check("--only-genes %s == that gene's rows in a full run"
                  % gid, part == [r for r in whole if r["gene"] == gid],
                  "%d rows vs %d in the full table"
                  % (len(part), sum(1 for r in whole
                                    if r["gene"] == gid)))
        rebuilt = []
        for gid in present:
            ONLY_GENES = frozenset({gid})
            rows, _ = _synthetic_run(far_pairs, base)
            rebuilt.extend(rows)
        rebuilt.sort(key=lambda r: r["_gene_rank"])
        check("per-gene runs splice back into the full table "
              "BIT-IDENTICALLY", rebuilt == whole,
              "%d vs %d rows" % (len(rebuilt), len(whole)))
        ONLY_GENES = frozenset({"NO_SUCH_GENE"})
        try:
            _synthetic_run(far_pairs, base)
            check("--only-genes with an unknown gene ID is fatal", False,
                  "it returned instead of raising")
        except ConfigError:
            check("--only-genes with an unknown gene ID is fatal", True)
    finally:
        ONLY_GENES = None

    dropping = dict(base, out_of_window="drop")
    rows_dropped, stats_dropped = _synthetic_run(far_pairs, dropping)
    far_kept = sum(1 for r in rows_dropped if r["gene"] == "FARGENE")
    check("out_of_window=drop drops the skipped gene's pairs",
          far_kept == 0 and stats_dropped.pairs_dropped >= 2,
          "dropped=%d, FARGENE rows=%d"
          % (stats_dropped.pairs_dropped, far_kept))


def _test_validator(check: _Check, base: Dict[str, Any]) -> None:
    """The validator refuses what it must, and only that."""
    ism_cfg = dict(base, method="ism", enh_agg="point", enh_span=None)
    bad = [
        ("relative statistic on a logged scalar",
         dict(ism_cfg, ism_statistic="rel_abs_diff", log_scalar=True)),
        # unified-t1's readout-scheme pairing, on Borzoi: it owns both
        # sets, so only the pairing rule can refuse (Enformer has no
        # RNA-seq set and would be refused earlier, for another reason).
        ("cage@exons under unified-t1",
         dict(base, model="borzoi", _protocol="unified-t1",
              assay="cage", region="exons", tss_width=None)),
        ("rnaseq@tss under unified-t1",
         dict(base, model="borzoi", _protocol="unified-t1",
              assay="rnaseq", region="tss", tss_width=384)),
        ("tss_width not a multiple of the bin size",
         dict(base, tss_width=300)),
        ("tss_width set while region=exons",
         dict(base, region="exons", tss_width=384)),
        ("region=tss without tss_width",
         dict(base, tss_width=None)),
        ("gaussian without sigma",
         dict(base, enh_agg="gaussian", enh_span=None)),
        ("enh_span set on a gaussian window",
         dict(base, enh_agg="gaussian", gaussian_sigma=300,
              gaussian_truncate=4)),
        ("sum without enh_span",
         dict(base, enh_agg="sum", enh_span=None)),
        ("anchor_agg without each-tss",
         dict(base, anchor_agg="mean")),
        ("each-tss without anchor_agg",
         dict(base, anchor="each-tss")),
        ("shuffles inside ism_inner_mean",
         dict(ism_cfg, ism_inner_mean=("shuffles",))),
        ("track_abs_order=before on the gradient arm",
         dict(base, track_abs_order="before")),
        ("strand inside ism_inner_mean without rc",
         dict(ism_cfg, ism_inner_mean=("strand",), tta="none")),
        ("ism without point aggregation",
         dict(base, method="ism", enh_agg="sum", enh_span=2000)),
        ("point aggregation without ism",
         dict(base, enh_agg="point", enh_span=None)),
        ("inverse_transform on alphagenome",
         dict(base, model="alphagenome", assay="rnaseq",
              inverse_transform=True)),
        ("tss_major without an assay",
         dict(base, tss_major=True)),
        ("shift TTA without a shift size",
         dict(base, tta="shift")),
        ("bin_overlap=fractional off the attention path",
         dict(base, method="gradient", bin_overlap="fractional")),
    ]
    for label, theta in bad:
        try:
            validate(theta)
            check(f"refuses: {label}", False, "accepted it")
        except ConfigError:
            check(f"refuses: {label}", True)

    # The readout-scheme rule is scoped to unified-t1: elsewhere a
    # reproduction config must stay free to mirror what a paper did.
    incoherent = dict(base, model="borzoi", assay="rnaseq", region="tss",
                      tss_width=384)
    scoped = "rnaseq@tss is ACCEPTED with no _protocol"
    try:
        validate(incoherent)
        check(scoped, True)
    except ConfigError as e:
        check(scoped, False, str(e))
    for proto in ("avsec2021", "linder2025", "avsec2026"):
        try:
            validate(dict(incoherent, _protocol=proto))
            check(f"the rule does not touch _protocol={proto}", True)
        except ConfigError as e:
            check(f"the rule does not touch _protocol={proto}", False,
                  str(e))
    try:
        validate(dict(incoherent, _protocol="unified-t1"))
        check("the refusal names the readout scheme", False,
              "accepted it")
    except ConfigError as e:
        check("the refusal names the readout scheme",
              "readout scheme" in str(e) and "rnaseq@exons" in str(e),
              str(e))
    for assay, region, width, model in (("cage", "tss", 384, "borzoi"),
                                        ("rnaseq", "exons", None,
                                         "borzoi"),
                                        ("cage", "tss", 384, "enformer")):
        theta_ok = dict(base, model=model, _protocol="unified-t1",
                        assay=assay, region=region, tss_width=width)
        try:
            validate(theta_ok)
            check(f"unified-t1 accepts {assay}@{region} on {model}", True)
        except ConfigError as e:
            check(f"unified-t1 accepts {assay}@{region} on {model}",
                  False, str(e))

    try:
        fill_defaults({"model": "enformer", "sigma": 300})
        check("rejects unknown key", False, "accepted 'sigma'")
    except ConfigError:
        check("rejects unknown key", True)


def _test_refusals(check: _Check,
                   pairs: List[Tuple[Enhancer, Gene]],
                   base: Dict[str, Any]) -> None:
    """What the engine cannot run is refused before any model call; each
    case would otherwise score a different table, crash mid-run, or be
    refused only after the run."""
    ism = dict(base, method="ism", enh_agg="point", enh_span=None,
               normalise="none")
    agnostic_ag = dict(base, model="alphagenome", cell_type="all",
                       tss_major=True, tss_major_assay="cage",
                       tss_major_cell_type="k562")
    ap = _build_parser()

    def flags(argv: List[str], th: Dict[str, Any]) -> Callable[[], None]:
        return lambda: _check_flags(ap.parse_args(argv), th)

    def major(th: Dict[str, Any]) -> Callable[[], int]:
        backend = make_backend(th, "synthetic")
        return lambda: major_tss(pairs[0][1], th, resolve(th, backend.meta),
                                 backend)

    class WrongTokens(SyntheticBackend):
        """Attention on a coarser grid than the output bins."""
        def attention(self, x, replicate, how):
            n = self.meta.n_bins // 4
            return np.full((n, n), 1.0 / n)

    wrong = WrongTokens(ENFORMER_META)
    cases = (
        ("a misspelt model", "'enformerr' is not one of",
         lambda: validate(dict(base, model="enformerr"))),
        ("a null where the setting has none", "abs_map is null",
         lambda: validate(dict(base, abs_map=None))),
        ("an integer setting given a float", "384.0 is not an integer",
         lambda: validate(dict(base, tss_width=384.0))),
        ("an integer setting given true", "True is not an integer",
         lambda: validate(dict(base, replicates=True))),
        ("a true/false setting given 1", "1 is not true or false",
         lambda: validate(dict(base, log_scalar=1))),
        ("a misspelt pair_filters key", "a mapping with keys among",
         lambda: validate(dict(base, pair_filters={"min_tss_distanc": 1000}))),
        ("pair_filters that is not a mapping", "a mapping with keys among",
         lambda: validate(dict(base, pair_filters=[1000]))),
        ("a major-TSS set the model does not declare", "has no track set",
         lambda: validate(dict(base, tss_major=True, tss_major_assay="procap"))),
        ("attention on 128 bp tokens over 32 bp bins", "attends on 128 bp",
         lambda: validate(dict(base, model="borzoi", method="attention"))),
        ("readout_anchor=gene-tss with anchor=each-tss",
         "anchor=each-tss is not supported",
         lambda: validate(dict(base, anchor="each-tss", anchor_agg="mean",
                               readout_anchor="gene-tss"))),
        ("an unknown _protocol", "is unknown",
         lambda: fill_defaults({"_protocol": "linder2O25"})),
        ("a null where none is a value (tta)", "null is ambiguous",
         lambda: fill_defaults(apply_overrides({}, ["tta=null"]))),
        ("--set with a malformed integer", "expected an integer",
         lambda: apply_overrides({}, ["seed=abc"])),
        ("--set with a malformed mapping", "neither JSON nor YAML",
         lambda: apply_overrides({}, ["pair_filters=[1,2"])),
        ("--ism-draws on a gradient arm", "--ism-draws is meaningless",
         flags(["--ism-draws", "d.npz"], base)),
        ("--ism-draws with anchor=each-tss", "one draw shape per run",
         flags(["--ism-draws", "d.npz"],
               dict(ism, anchor="each-tss", anchor_agg="mean"))),
        ("--free-grid on an ISM arm", "--free-grid is meaningless",
         flags(["--free-grid"], ism)),
        # main adds --free-grid to --free-mean-subtract, as here
        ("--free-mean-subtract on an ISM arm", "--free-mean-subtract needs",
         flags(["--free-mean-subtract", "--free-grid"], ism)),
        ("--free-mean-subtract on an attention arm",
         "--free-mean-subtract needs",
         flags(["--free-mean-subtract", "--free-grid"],
               dict(base, method="attention"))),
        ("--free-mean-subtract with bin_abs_order=before",
         "incompatible with bin_abs_order=before",
         flags(["--free-mean-subtract", "--free-grid"],
               dict(base, bin_abs_order="before"))),
        ("the major-TSS search on a set AlphaGenome does not return",
         "pass --anchors", flags([], agnostic_ag)),
        ("...and in major_tss itself", "pass --anchors", major(agnostic_ag)),
        ("an attention map with fewer tokens than bins",
         "ModelMeta.attention_bp",
         lambda: attention_map(np.zeros((wrong.meta.seq_len, 4)),
                               window_at(0, wrong.meta.seq_len), 1,
                               dict(base, method="attention"), wrong)),
    )
    for label, words, f in cases:
        try:
            f()
            check(f"refuses: {label}", False, "accepted it")
        except ConfigError as exc:
            # refused for its own reason: a refusal for another reason
            # would hide the loss of this one
            check(f"refuses: {label}", words in str(exc), str(exc))
    check("...but runs the major-TSS search from --anchors",
          _check_flags(ap.parse_args(["--anchors", "a.tsv"]), agnostic_ag)
          is None)

    # Borzoi's code un-squashes per set: a set without constants would
    # get the identity. The cell type is one Borzoi does not declare.
    BORZOI_META.tracks[("cage", "rand1-s0")] = (306, 307)
    try:
        validate(dict(base, model="borzoi", cell_type="rand1-s0",
                      inverse_transform=True))
        refused = False
    except ConfigError as e:
        refused = "transform constants" in str(e)
    finally:
        del BORZOI_META.tracks[("cage", "rand1-s0")]
    check("refuses: inverse_transform on a set without transform constants",
          refused)

    geometry = dict(name="x", seq_len=8192, bin_size=128, n_bins=64,
                    has_attention=False, scalar_is_squashed=False,
                    transform_generation="none", log_base="e",
                    has_strand_column=False, tracks={})
    for label, bad in (("an off-centre output grid", {"n_bins": 63}),
                       ("an unknown transform", {"transform_generation": "Old"}),
                       ("an unknown log base", {"log_base": 2})):
        try:
            ModelMeta(**dict(geometry, **bad))
            check(f"ModelMeta refuses {label}", False, "accepted it")
        except ValueError:
            check(f"ModelMeta refuses {label}", True)

    check("a null setting takes its default (the protocol's first)",
          fill_defaults({"abs_map": None})["abs_map"] is True
          and fill_defaults({"_protocol": "avsec2021",
                             "mean_subtract": None})["mean_subtract"] is False
          and fill_defaults(apply_overrides(
              {}, ["ism_inner_mean=null"]))["ism_inner_mean"] == ())
    check("--set reads the YAML flow form of a mapping",
          apply_overrides({}, ["pair_filters={require_gene_in_annotation: "
                               "true}"])["pair_filters"]
          == {"require_gene_in_annotation": True})
    check("the calico warning is not printed for Enformer",
          not any("calico" in w for w in validate(dict(base, log_scalar=True)))
          and any("calico" in w for w in validate(dict(
              base, model="borzoi", log_scalar=True))))


def _test_out_of_window(check: _Check,
                        pairs: List[Tuple[Enhancer, Gene]],
                        base: Dict[str, Any]) -> None:
    """`out_of_window` and the `in_window` column agree on reachability.
    `pair_in_window` and `reduce_pair` (on `M.shape[0]`) decide it by
    different expressions, so `drop` must keep exactly the rows `zero`
    marks in_window, which fails if a map's length ever differs from its
    window's."""
    far = list(pairs) + [(Enhancer("chr1", 10 ** 7, 10 ** 7 + 500,
                                   "FAR"), pairs[0][1])]
    kept: Dict[str, List[Dict[str, Any]]] = {}
    for policy, expect in (("zero", len(far)), ("drop", len(pairs))):
        theta = dict(base, out_of_window=policy)
        rows, _ = run_experiment(far, theta,
                                 make_backend(theta, "synthetic"))
        kept[policy] = rows
        check(f"out_of_window={policy}", len(rows) == expect,
              f"{len(rows)} rows, expected {expect}")

    def key(row):
        return (row["gene"], row["enhancer"])

    for policy in ("zero", "drop"):
        missing = sum("in_window" not in r for r in kept[policy])
        check(f"every row carries in_window (out_of_window={policy})",
              missing == 0, f"{missing} rows lack it")
    dropped = {key(r) for r in kept["drop"]}
    reachable = {key(r) for r in kept["zero"] if r["in_window"]}
    check("out_of_window=drop keeps exactly the rows marked in_window",
          dropped == reachable,
          "drop=%s vs reachable=%s"
          % (sorted(dropped), sorted(reachable)))
    check("every surviving row under drop is in_window=True",
          all(r["in_window"] for r in kept["drop"]))
    unreached = [r for r in kept["zero"] if not r["in_window"]]
    check("the deliberately-distal pair is marked unreachable, and "
          "only it",
          [key(r) for r in unreached] == [(pairs[0][1].gid, "FAR")],
          f"{[key(r) for r in unreached]}")
    far_row = unreached[0]
    check("an unreachable pair scores 0.0 AND says so",
          float(far_row["score"]) == 0.0
          and far_row["in_window"] is False,
          f"score={far_row['score']} in_window={far_row['in_window']}")


def _test_free_grid(check: _Check,
                    pairs: List[Tuple[Enhancer, Gene]],
                    base: Dict[str, Any]) -> None:
    """The post-map grid costs no model call and equals dedicated runs.

    Each {gaussian, sum} x {global, none} cell must equal a run of that
    cell bit for bit, since the columns stand in for such runs; so must
    both `mean_subtract` variants of the two-channel map, A and A - m (A
    the reference-base gradient, m the per-position four-base mean),
    formed before |.| since |A - m| != |A| - |m|.
    """
    # Only this comparison catches a cell that keeps the other geometry's
    # enh_span or gaussian_sigma (build_free_grid must null it).
    global FREE_GRID
    grid_base = dict(base, enh_agg="gaussian", enh_span=None,
                     gaussian_sigma=329, gaussian_truncate=2,
                     normalise="global")
    FREE_GRID = build_free_grid(grid_base)
    try:
        grid_rows, grid_stats = _synthetic_run(pairs, grid_base)
        check("free grid emits every 2x2 column on every row",
              all(all(c in r for c in free_grid_columns())
                  for r in grid_rows),
              f"columns={free_grid_columns()}")
        FREE_GRID = ()
        plain_rows, plain_stats = _synthetic_run(pairs, grid_base)
        check("free grid costs NO extra model call",
              grid_stats.gpu_calls == plain_stats.gpu_calls,
              f"{grid_stats.gpu_calls} with grid vs "
              f"{plain_stats.gpu_calls} without")
        check("free grid leaves the primary `score` untouched",
              [float(r["score"]) for r in grid_rows]
              == [float(r["score"]) for r in plain_rows])
        cells = ([(f"g{W}t{t}",
                   {"enh_agg": "gaussian", "enh_span": None,
                    "gaussian_sigma": s, "gaussian_truncate": t})
                  for W, s, t in FREE_GRID_GAUSSIANS]
                 + [(f"s{p}",
                     {"enh_agg": "sum", "enh_span": p,
                      "gaussian_sigma": None, "gaussian_truncate": None})
                    for p in FREE_GRID_SPANS])
        for name, geom in cells:
            for norm in FREE_GRID_NORMALISATIONS:
                cell = dict(grid_base, normalise=norm, **geom)
                validate(cell)      # each cell is a legal config itself
                dedicated, _ = _synthetic_run(pairs, cell)
                col = f"score__{name}-{norm}"
                worst = max(abs(float(a[col]) - float(b["score"]))
                            for a, b in zip(grid_rows, dedicated))
                check(f"free-grid {col} == a dedicated run of that cell",
                      worst == 0.0, f"max |delta| = {worst:.3e}")
    finally:
        FREE_GRID = ()

    # The two-channel map, where mean_subtract becomes a free axis.
    global FREE_MEAN_SUBTRACT
    FREE_MEAN_SUBTRACT = True
    FREE_GRID = build_free_grid(grid_base)
    try:
        ms_rows, ms_stats = _synthetic_run(pairs, grid_base)
        check("two-channel grid still costs no extra model call",
              ms_stats.gpu_calls == plain_stats.gpu_calls,
              f"{ms_stats.gpu_calls} vs {plain_stats.gpu_calls}")
        check("grid includes BOTH mean_subtract variants",
              any(c.endswith("-ms1") for c in free_grid_columns())
              and any(c.endswith("-ms0") for c in free_grid_columns()),
              f"{free_grid_columns()}")
        for ms in (True, False):
            for name, geom in (
                    ("g1000t2", {"enh_agg": "gaussian", "enh_span": None,
                                 "gaussian_sigma": 329,
                                 "gaussian_truncate": 2}),
                    ("s2000", {"enh_agg": "sum", "enh_span": 2000,
                               "gaussian_sigma": None,
                               "gaussian_truncate": None})):
                cell = dict(grid_base, mean_subtract=ms,
                            normalise="global", **geom)
                validate(cell)
                dedicated, _ = _synthetic_run(pairs, cell)
                col = f"score__{name}-global-ms{int(ms)}"
                worst = max(abs(float(a[col]) - float(b["score"]))
                            for a, b in zip(ms_rows, dedicated))
                check(f"two-channel {col} == a dedicated "
                      f"mean_subtract={ms} run",
                      worst == 0.0, f"max |delta| = {worst:.3e}")
        # The variants must differ, or the checks above are vacuous.
        spread = max(abs(float(r["score__g1000t2-global-ms1"])
                         - float(r["score__g1000t2-global-ms0"]))
                     for r in ms_rows)
        check("the two mean_subtract variants are genuinely different",
              spread > 1e-12, f"max |delta| = {spread:.3e}")
    finally:
        FREE_MEAN_SUBTRACT = False
        FREE_GRID = ()


def _test_free_replicate_order(check: _Check,
                               pairs: List[Tuple[Enhancer, Gene]],
                               base: Dict[str, Any]) -> None:
    """`replicate_abs_order` is a free axis wherever replicates > 1:
    `merge_maps` applies it after the maps exist, so the grid needs the
    unmerged store. Each cell equals a dedicated run; at one replicate the
    axis is absent (its columns would be duplicates)."""
    global FREE_GRID
    rep_base = dict(base, model="borzoi", replicates=4,
                    replicate_abs_order="before", enh_agg="gaussian",
                    enh_span=None, gaussian_sigma=329,
                    gaussian_truncate=2, normalise="global")
    FREE_GRID = build_free_grid(rep_base)
    try:
        cols = free_grid_columns()
        check("replicate_abs_order IS an axis when replicates>1",
              any(c.endswith("-rbefore") for c in cols)
              and any(c.endswith("-rafter") for c in cols),
              f"{cols[:4]}")
        rep_rows, _ = _synthetic_run(pairs, rep_base)
        for order in ("before", "after"):
            cell = dict(rep_base, replicate_abs_order=order)
            validate(cell)
            dedicated, _ = _synthetic_run(pairs, cell)
            col = f"score__g1000t2-global-r{order}"
            worst = max(abs(float(a[col]) - float(b["score"]))
                        for a, b in zip(rep_rows, dedicated))
            check(f"free-grid {col} == a dedicated "
                  f"replicate_abs_order={order} run",
                  worst == 0.0, f"max |delta| = {worst:.3e}")
        spread = max(abs(float(r["score__g1000t2-global-rbefore"])
                         - float(r["score__g1000t2-global-rafter"]))
                     for r in rep_rows)
        check("the two replicate_abs_order variants are genuinely "
              "different", spread > 1e-12, f"max |delta| = {spread:.3e}")
    finally:
        FREE_GRID = ()
    # The two-channel map on merged replicates: the -ms1 cells form
    # mean(A) - mean(m) where a dedicated run forms mean(A - m), equal to
    # rounding; -ms0 subtracts nothing and stays exact.
    global FREE_MEAN_SUBTRACT
    FREE_MEAN_SUBTRACT = True
    FREE_GRID = build_free_grid(rep_base)
    try:
        ms_rows, _ = _synthetic_run(pairs, rep_base)
    finally:
        FREE_MEAN_SUBTRACT = False
        FREE_GRID = ()
    for ms, tol in ((True, 1e-12), (False, 0.0)):
        dedicated, _ = _synthetic_run(pairs, dict(
            rep_base, replicate_abs_order="after", mean_subtract=ms))
        col = f"score__g1000t2-global-ms{int(ms)}-rafter"
        worst = max(abs(float(a[col]) - float(b["score"]))
                    / max(abs(float(b["score"])), 1e-300)
                    for a, b in zip(ms_rows, dedicated))
        check(f"two-channel {col} == a dedicated run"
              + (" to rounding" if tol else ""), worst <= tol,
              f"max relative |delta| = {worst:.3e}")
    FREE_GRID = build_free_grid(dict(base, model="borzoi", replicates=1))
    check("replicate_abs_order is OMITTED at replicates=1 (it would be "
          "duplicate columns)",
          not any(c.endswith(("-rbefore", "-rafter"))
                  for c in free_grid_columns()),
          f"{free_grid_columns()[:4]}")
    FREE_GRID = ()


def _test_receptive_field(check: _Check,
                          pairs: List[Tuple[Enhancer, Gene]],
                          base: Dict[str, Any]) -> None:
    """The stand-in has a receptive field: scores decay with distance, so
    no distal check elsewhere passes on gradients that are exactly zero."""
    for method in ("gradient", "attention"):
        theta = dict(base, method=method)
        rows, _ = _synthetic_run(pairs, theta)
        by_gene: Dict[str, List[Tuple[int, float]]] = {}
        for r in rows:
            by_gene.setdefault(r["gene"], []).append(
                (abs(int(r["distance_to_tss"])), float(r["score"])))
        monotone = all(
            all(s0 > s1
                for (_, s0), (_, s1) in zip(sorted(v), sorted(v)[1:]))
            for v in by_gene.values())
        check(f"{method}: scores decay with |distance| (backend has a "
              f"receptive field)",
              monotone, str({g: [round(s) for _, s in sorted(v)]
                             for g, v in list(by_gene.items())[:1]}))


def _test_output_bin_geometry(check: _Check) -> None:
    """Output-bin geometry on the real model metadata (the stand-in is
    uncropped). The models predict only the centre of their input, and an
    input-bin index read as an output bin stays in range: on Enformer the
    TSS readout would sit 40,960 bp downstream. Borzoi's crop is its
    prediction-time 16 bins, which scoring uses, not its training crop.
    """
    exon_readout = dict(region="exons", bin_overlap="any")
    for meta, want_crop in ((ENFORMER_META, 320), (BORZOI_META, 16),
                            (ALPHAGENOME_META, 0)):
        check(f"{meta.name}: crop_bins == {want_crop}",
              meta.crop_bins == want_crop, f"got {meta.crop_bins}")
        check(f"{meta.name}: n_bins x bin_size + 2*crop == seq_len",
              meta.n_bins * meta.bin_size
              + 2 * meta.crop_bins * meta.bin_size == meta.seq_len)
        window = Window(start=0, length=meta.seq_len)
        centre = meta.seq_len // 2
        check(f"{meta.name}: anchor at window centre -> middle output "
              f"bin",
              bin_of(centre, window, meta) == meta.n_bins // 2,
              f"got {bin_of(centre, window, meta)}, "
              f"want {meta.n_bins // 2}")
        first = meta.crop_bins * meta.bin_size
        last = first + meta.n_bins * meta.bin_size - 1
        check(f"{meta.name}: first predicted bp -> output bin 0",
              bin_of(first, window, meta) == 0,
              f"got {bin_of(first, window, meta)}")
        check(f"{meta.name}: last predicted bp -> output bin n_bins-1",
              bin_of(last, window, meta) == meta.n_bins - 1)
        if meta.crop_bins:
            check(f"{meta.name}: inside the leading crop -> None "
                  f"(not clamped)",
                  bin_of(first - 1, window, meta) is None,
                  f"got {bin_of(first - 1, window, meta)}")
            check(f"{meta.name}: inside the trailing crop -> None "
                  f"(not clamped)",
                  bin_of(meta.seq_len - 1, window, meta) is None,
                  f"got {bin_of(meta.seq_len - 1, window, meta)}")

        # readout_bins' exon branch on bin_of's grid (region=tss arms never
        # reach it): a one-base exon lands in the bin bin_of names.
        for pos in (first, centre, last):
            gene = Gene(gid="X", chrom="chrN", strand="+",
                        provided_tss=centre, gencode_tss=(centre,),
                        exons=((pos, pos + 1),))
            want = bin_of(pos, window, meta)
            got = readout_bins(gene, window, exon_readout, meta)
            check(f"{meta.name}: one-base exon at {pos} -> output bin "
                  f"{want} (crop applied)",
                  got == (want,), f"got {got}, want {(want,)}")
        if meta.crop_bins:
            gene = Gene(gid="X", chrom="chrN", strand="+",
                        provided_tss=centre, gencode_tss=(centre,),
                        exons=((0, meta.bin_size),))
            check(f"{meta.name}: exon inside the leading crop -> no "
                  f"readout bin",
                  readout_bins(gene, window, exon_readout, meta) == (),
                  "an un-cropped exon index would have returned bin 0")


def _test_bin_overlap(check: _Check,
                      pairs: List[Tuple[Enhancer, Gene]],
                      base: Dict[str, Any]) -> None:
    """`bin_overlap`: a bp interval read on Enformer's 128 bp attention
    tokens, where 2 kb is 15.625 tokens. The three readings differ, and
    only on that grid."""
    bin_size = 128
    ones = np.ones(SYNTH_SEQ_LEN)      # counts tokens when summed
    window = Window(0, SYNTH_SEQ_LEN)
    seen_counts = {}
    for rule in ("any", "majority", "fractional"):
        theta = dict(base, method="attention", enh_agg="sum",
                     enh_span=2000, normalise="none", bin_overlap=rule)
        counts = set()
        for phase in range(0, bin_size, 16):
            mid = SYNTH_SEQ_LEN // 2 + phase
            enh = Enhancer("chr1", mid - 250, mid + 250, "E")
            counts.add(round(reduce_pair(ones, enh, window, theta,
                                         bin_size), 3))
        seen_counts[rule] = sorted(counts)
    check("bin_overlap=any gives 16-17 whole tokens",
          seen_counts["any"] == [16.0, 17.0], str(seen_counts["any"]))
    check("bin_overlap=majority gives 15-16 whole tokens",
          seen_counts["majority"] == [15.0, 16.0],
          str(seen_counts["majority"]))
    check("bin_overlap=fractional gives exactly 2000/128 tokens, "
          "phase-independent",
          seen_counts["fractional"] == [15.625],
          str(seen_counts["fractional"]))
    check("the three readings genuinely differ",
          len({tuple(v) for v in seen_counts.values()}) == 3)
    rows_any, _ = _synthetic_run(pairs, dict(base, bin_overlap="any"))
    rows_maj, _ = _synthetic_run(pairs,
                                 dict(base, bin_overlap="majority"))
    check("bin_overlap does not touch a bp-resolution gradient window",
          all(abs(x["score"] - y["score"]) < 1e-12
              for x, y in zip(rows_any, rows_maj)))
    # Off the attention path it moves the readout, so it keys the cache.
    check("bin_overlap is in the cache key off the attention path",
          "bin_overlap" in gpu_subset(dict(base, method="gradient"))
          and "bin_overlap"
          not in gpu_subset(dict(base, method="attention")))


def _test_ism_edge_clipping(check: _Check,
                            pairs: List[Tuple[Enhancer, Gene]],
                            base: Dict[str, Any]) -> None:
    """ISM clips a perturbation span at the input edge rather than drop a
    pair whose midpoint is inside, which gradient and attention score (a
    dozen Fulco pairs sit just inside Enformer's half-window). Checked as a
    draw from `ism_map` itself, which keeps anchor resolution out of it."""
    theta = dict(base, method="ism", enh_agg="point", enh_span=None,
                 ism_shuffles=1, ism_mode="random-replace",
                 ism_statistic="abs_mean_diff", normalise="none",
                 log_scalar=False, seed=0)
    backend = make_backend(theta, "synthetic")
    gene = pairs[0][1]
    window = window_at(gene.provided_tss, backend.meta.seq_len)
    # Inside the window; its 2 kb span overhangs the edge by 750 bp.
    mid = window.start + window.length - 250
    edge = Enhancer(gene.chrom, mid - 150, mid + 150, "EDGE")
    draws, _ = ism_map(gene, [edge], window, 1, Aug(shift=0, rc=False),
                       theta, resolve(theta, backend.meta), backend)
    check("ISM clips an edge-overhanging perturbation window instead "
          "of dropping the pair", "EDGE" in draws,
          "the pair got no perturbation draw: it was discarded, not "
          "clipped")


def _test_perturb(check: _Check) -> None:
    """Every `ism_mode` edits a copy, only inside [p, q), and keeps a
    one-hot where it should: a leak would pass for a disagreement with the
    published recipe (the ISM arm reproduces Avsec 2021's Figure 2b)."""
    rng = np.random.RandomState(0)
    length = 8192
    x = np.zeros((length, 4), dtype="float32")
    bases = np.random.RandomState(1).randint(0, 4, size=length)
    x[np.arange(length), bases] = 1.0
    p, q = 3000, 5000
    for mode in ("random-probs", "zero-replace", "random-replace",
                 "genomic-replace", "mononuc-shuffle", "dinuc-shuffle",
                 "eulerian-dinuc-shuffle"):
        out = perturb(x, p, q, mode, rng)
        if mode == "random-probs":
            check("perturb random-probs: window in [0,1), not a "
                  "one-hot, nothing else touched",
                  bool(out[p:q].min() >= 0.0)
                  and bool(out[p:q].max() < 1.0)
                  and not bool(np.all(out[p:q].sum(axis=1) == 1.0))
                  and bool(np.array_equal(out[:p], x[:p]))
                  and bool(np.array_equal(out[q:], x[q:])))
        elif mode == "zero-replace":
            check("perturb zero-replace: the window is blank, nothing "
                  "else is",
                  bool(np.all(out[p:q] == 0.0))
                  and bool(np.all(out[:p].sum(axis=1) == 1.0))
                  and bool(np.all(out[q:].sum(axis=1) == 1.0)))
        else:
            check(f"perturb {mode}: still a one-hot",
                  bool(np.all(out.sum(axis=1) == 1.0)))
        check(f"perturb {mode}: leaves everything outside [p,q) "
              f"untouched",
              bool(np.array_equal(out[:p], x[:p])
                   and np.array_equal(out[q:], x[q:])))
        check(f"perturb {mode}: does not alias the input array",
              out is not x)
    check("perturb zero-replace is deterministic: the seed cannot "
          "matter",
          all(np.array_equal(
              perturb(x, p, q, "zero-replace", np.random.RandomState(k)),
              perturb(x, p, q, "zero-replace", np.random.RandomState(0)))
              for k in range(4)))

    def dinuc_counts(one_hot):
        """The 16 overlapping-dinucleotide counts of a one-hot."""
        tokens = one_hot.argmax(1)
        counts = np.zeros(16)
        for a, b in zip(tokens[:-1], tokens[1:]):
            counts[a * 4 + b] += 1
        return counts

    # eulerian-dinuc-shuffle keeps the dinucleotide counts exactly and
    # dinuc-shuffle does not; if both did, the two modes would be one.
    ref = dinuc_counts(x[p:q])
    check("perturb eulerian-dinuc-shuffle preserves dinucleotide "
          "counts EXACTLY",
          all(bool(np.array_equal(
              dinuc_counts(perturb(x, p, q, "eulerian-dinuc-shuffle",
                                   np.random.RandomState(k))[p:q]), ref))
              for k in range(6)))
    check("perturb eulerian-dinuc-shuffle preserves base composition "
          "too (it must, a fortiori)",
          bool(np.array_equal(
              np.sort(perturb(x, p, q, "eulerian-dinuc-shuffle",
                              np.random.RandomState(3))[p:q].argmax(1)),
              np.sort(x[p:q].argmax(1)))))
    check("perturb dinuc-shuffle does NOT preserve dinucleotide counts "
          "(it is a block shuffle)",
          any(not bool(np.array_equal(
              dinuc_counts(perturb(x, p, q, "dinuc-shuffle",
                                   np.random.RandomState(k))[p:q]), ref))
              for k in range(6)))
    check("perturb eulerian-dinuc-shuffle actually reorders (it is not "
          "the identity)",
          any(not bool(np.array_equal(
              perturb(x, p, q, "eulerian-dinuc-shuffle",
                      np.random.RandomState(k))[p:q], x[p:q]))
              for k in range(4)))
    check("ism_shuffles admits 5 (half of Avsec 2026's published 10)",
          5 in PARAMS["ism_shuffles"].choices)
    check("eulerian-dinuc-shuffle is a declared ism_mode",
          "eulerian-dinuc-shuffle" in PARAMS["ism_mode"].choices)
    check("perturb mononuc-shuffle preserves base composition",
          bool(np.array_equal(
              np.sort(perturb(x, p, q, "mononuc-shuffle",
                              rng)[p:q].argmax(1)),
              np.sort(x[p:q].argmax(1)))))
    # genomic-replace copies real sequence from outside the span and away
    # from the TSS, so the promoter never lands in the enhancer slot.
    span = q - p
    guard = min(5000, length // 20)
    donor_ok = []
    for seed in range(12):
        segment = perturb(x, p, q, "genomic-replace",
                          np.random.RandomState(seed))[p:q].argmax(1)
        hits = [start for start in range(length - span)
                if np.array_equal(x[start:start + span].argmax(1),
                                  segment)]
        donor_ok.append(bool(hits) and all(
            not (start < q and p < start + span)
            and not (start < length // 2 + guard
                     and length // 2 - guard < start + span)
            for start in hits))
    check("perturb genomic-replace copies real sequence from outside "
          "[p,q) and off the TSS", all(donor_ok))
    check("perturb genomic-replace guard leaves a legal donor even on "
          "a short window", guard * 2 + span < length)


def _test_definition_matches_driver(check: _Check,
                                    pairs: List[Tuple[Enhancer, Gene]],
                                    base: Dict[str, Any]) -> None:
    """`score_pair` and `run_experiment` agree, pair for pair."""
    equality_cases = {
        "gradient, single-tss": dict(base),
        "gradient, each-tss": dict(base, anchor="each-tss",
                                   anchor_agg="mean"),
        "gradient, each-tss max": dict(base, anchor="each-tss",
                                       anchor_agg="max"),
        "gradient, enhancer-anchored": dict(base, anchor="enhancer"),
        "gradient, rc+shift TTA": dict(base, tta="rc+shift",
                                       tta_shift_bp=3),
        # avsec8 draws its eight augmentations at random: equality asserts
        # the draw is keyed on the gene alone, not on the driver's walk.
        "gradient, Avsec 2021 random-8 TTA": dict(base, tta="avsec8",
                                                  tta_shift_bp=3),
        "gradient, 4 replicates": dict(base, replicates=4),
        "attention": dict(base, method="attention"),
        "ism, P=10": dict(base, method="ism", enh_agg="point",
                          enh_span=None, ism_shuffles=10,
                          normalise="none", log_scalar=False),
        "ism, each-tss + rc + 4 reps": dict(
            base, method="ism", enh_agg="point", enh_span=None,
            ism_shuffles=10, normalise="none", log_scalar=False,
            anchor="each-tss", anchor_agg="mean", tta="rc",
            replicates=4, ism_inner_mean=("strand",)),
        "ism, inner mean over tss": dict(
            base, method="ism", enh_agg="point", enh_span=None,
            ism_shuffles=10, normalise="none", log_scalar=False,
            anchor="each-tss", anchor_agg="mean",
            ism_inner_mean=("tss",)),
        # The augmentation merge is a branch of both paths, crossed with
        # the loops around it: replicates, and enhancer anchors.
        "gradient, tta_abs_order=after": dict(base, tta="rc",
                                              tta_abs_order="after"),
        "gradient, tta_abs_order=after x 4 reps": dict(
            base, tta="rc", tta_abs_order="after", replicates=4),
        "gradient, tta_abs_order=after, enhancer-anchored": dict(
            base, tta="rc", tta_abs_order="after", anchor="enhancer"),
        "attention, tta_abs_order=after": dict(
            base, method="attention", tta="rc", tta_abs_order="after"),
        # The replicate merge, and both at once (Linder 2025's Borzoi
        # gradient arm): the merged maps must match the counts combine gets.
        "gradient, replicate_abs_order=after": dict(
            base, replicates=4, replicate_abs_order="after"),
        "gradient, both abs_orders=after": dict(
            base, replicates=4, replicate_abs_order="after", tta="rc",
            tta_abs_order="after"),
        "gradient, both after + each-tss max": dict(
            base, replicates=4, replicate_abs_order="after", tta="rc",
            tta_abs_order="after", anchor="each-tss",
            anchor_agg="max"),
        "gradient, both after + enhancer-anchored": dict(
            base, replicates=4, replicate_abs_order="after", tta="rc",
            tta_abs_order="after", anchor="enhancer"),
    }
    for label, theta in equality_cases.items():
        backend = make_backend(theta, "synthetic")
        rho = resolve(theta, backend.meta)
        rho.warnings = validate(theta)
        rows, _ = _synthetic_run(pairs, theta)
        worst, n = 0.0, 0
        for row in rows:
            enh, gene = next((e, g) for e, g in pairs
                             if e.eid == row["enhancer"])
            defn = score_pair(enh, gene, theta, rho, backend)
            worst = max(worst, abs(float(defn) - float(row["score"])))
            n += 1
        check(f"definition == implementation ({label})",
              n == len(pairs) and worst < 1e-12,
              f"{n} pairs, max |delta| = {worst:.3e}")


def _test_artefact_cache(check: _Check,
                         pairs: List[Tuple[Enhancer, Gene]],
                         base: Dict[str, Any]) -> None:
    """An artefact is shared only where it is the same artefact: under
    anchor=enhancer two elements with one midpoint share a window and its
    gradient map, but each gets its own ISM draws."""
    gene = pairs[0][1]
    mid = gene.provided_tss + 900
    wide = Enhancer(gene.chrom, mid - 900, mid + 900, "WIDE")
    narrow = Enhancer(gene.chrom, mid - 100, mid + 100, "NARROW")
    ism = dict(base, method="ism", enh_agg="point", enh_span=None,
               normalise="none", ism_shuffles=2, ism_mode="random-replace",
               anchor="enhancer")
    both, _ = _synthetic_run([(wide, gene), (narrow, gene)], ism)
    alone, _ = _synthetic_run([(narrow, gene)], ism)
    s = {r["enhancer"]: r["score"] for r in both}
    check("ISM: an element sharing a window gets its own draws",
          s["NARROW"] == alone[0]["score"] != 0.0,
          f"{s['NARROW']!r} beside its sibling, {alone[0]['score']!r} alone")
    rows, stats = _synthetic_run([(wide, gene), (narrow, gene)],
                                 dict(base, anchor="enhancer"))
    check("gradient: two elements with one midpoint share one map",
          stats.gpu_calls == 1 and stats.cache_hits == 1,
          f"{stats.gpu_calls} maps, {stats.cache_hits} cache hits")

    far_tss = Gene(gid="FARTSS", chrom="chr1", strand="+", provided_tss=1000,
                   gencode_tss=(1000,),
                   exons=((20_000, 20_200), (20_600, 20_800)))
    enh = Enhancer("chr1", 20_300, 20_500, "E")
    th = dict(base, anchor="gene-midpoint", readout_anchor="gene-tss")
    rows, _ = _synthetic_run([(enh, far_tss)], th)
    backend = make_backend(th, "synthetic")
    defn = score_pair(enh, far_tss, th, resolve(th, backend.meta), backend)
    check("an unpredicted gene-tss readout is out of window in both the "
          "driver and score_pair",
          len(rows) == 1 and rows[0]["score"] == defn == 0.0
          and rows[0]["in_window"] is False,
          f"driver {rows[0] if rows else None}, definition {defn!r}")


def _test_post_map_cache(check: _Check, base: Dict[str, Any]) -> None:
    """The per-gene `PostMapCache` and the Gaussian memo change no number:
    the cache reorders no arithmetic, so any difference means it served
    the wrong array."""
    rng = np.random.default_rng(7)
    L = 6000
    maps = {"1-D": rng.standard_normal(L),
            "two-channel": rng.standard_normal((L, 2))}
    w = Window(start=0, length=L)
    enhs = [Enhancer("chrS", c - 250, c + 250, f"e{c}")
            for c in (40, 900, 3001, 5990)]
    pm = PostMapCache()
    n_cmp, bad = 0, []
    for mname, M in maps.items():
        for ms in (False, True):
            for abs_map in (True, False):
                for norm in ("none",) + tuple(DIVISOR_KINDS):
                    for agg, extra in (("point", {"enh_span": None}),
                                       ("sum", {}), ("mean", {}),
                                       ("max", {}),
                                       ("gaussian", {"enh_span": None,
                                                     "gaussian_sigma": 300,
                                                     "gaussian_truncate": 4})):
                        th = dict(base, mean_subtract=ms, abs_map=abs_map,
                                  normalise=norm, enh_agg=agg, **extra)
                        for e in enhs:
                            a = reduce_pair(M, e, w, th, 1)
                            b = reduce_pair(M, e, w, th, 1, cache=pm)
                            n_cmp += 1
                            if not (a == b or (a != a and b != b)):
                                bad.append((mname, ms, abs_map, norm, agg,
                                            e.eid, a, b))
    check("post-map cache: reduce_pair identical with and without it",
          not bad, f"{len(bad)} of {n_cmp} differ, e.g. {bad[:2]}")
    for ms in (False, True):
        ref = divisor_columns(list(maps.values()), ms)
        got = divisor_columns(list(maps.values()), ms, cache=pm)
        check(f"post-map cache: divisor columns identical (ms={ms})",
              ref == got)
    # The memo's slice against the per-call expression it stands in for.
    sigma, h, m, L2 = 300.0, 1200, 700, 5000
    lo, hi = max(0, m - h), min(L2, m + h + 1)
    idx = np.arange(lo, hi)
    direct = np.exp(-((idx - m) ** 2) / (2.0 * sigma * sigma))
    check("Gaussian memo: slice equals the per-call weights bit for bit",
          np.array_equal(_gaussian_weights(sigma, h)[lo - (m - h): hi - (m - h)],
                         direct))
    # A merge served from the cache is the merge itself.
    store = {(0, r, 0): rng.standard_normal(L) for r in range(3)}
    th = dict(base, replicate_abs_order="after")
    m1, n_r1, n_a1 = merge_maps(store, 1, 3, 1, th)
    m2, n_r2, n_a2 = pm.merged(store, 1, 3, 1, th)
    check("post-map cache: merged maps identical",
          (n_r1, n_a1) == (n_r2, n_a2) and m1.keys() == m2.keys()
          and all(np.array_equal(m1[k], m2[k]) for k in m1))
    check("post-map cache: a second request is served, not recomputed",
          pm.merged(store, 1, 3, 1, th)[0] is m2)


def _test_frame_guard(check: _Check,
                      pairs: List[Tuple[Enhancer, Gene]],
                      base: Dict[str, Any]) -> None:
    """The readout follows the augmentation, on every real geometry: the
    frame probe, which has the rc symmetry the stand-in lacks, certifies an
    rc + shift readout and catches a `frame_for` that ignores the
    augmentation."""
    cases = ((ENFORMER_META, dict(model="enformer", assay="cage",
                                  cell_type="k562", region="tss",
                                  tss_width=384)),
             (BORZOI_META, dict(model="borzoi", assay="rnaseq",
                                cell_type="k562", region="exons",
                                anchor="gene-midpoint", tss_width=None,
                                log_scalar=True)),
             (ALPHAGENOME_META, dict(model="alphagenome", assay="cage",
                                     cell_type="k562", region="tss",
                                     tss_width=384)))
    for meta, over in cases:
        th = fill_defaults(dict(base, **over, tta="rc+shift", tta_shift_bp=3,
                                method="gradient", screen="gschwind",
                                gencode="v41"))
        _FRAME_SELFTEST_DONE.clear()
        try:
            rep = frame_selftest(meta, th)
            check(f"{meta.name}: frame probe certifies rc+shift",
                  rep.get("status") == "passed", str(rep))
        except Exception as e:                                  # noqa: BLE001
            check(f"{meta.name}: frame probe certifies rc+shift", False,
                  f"{type(e).__name__}: {e}")
        orig = globals()["frame_for"]
        globals()["frame_for"] = (
            lambda gene, aug, meta_: ReadoutFrame(gene.strand, 0, False))
        _FRAME_SELFTEST_DONE.clear()
        try:
            frame_selftest(meta, th)
            check(f"{meta.name}: frame probe catches the forward-frame rc "
                  "readout", False, "probe passed")
        except FrameError:
            check(f"{meta.name}: frame probe catches the forward-frame rc "
                  "readout", True)
        finally:
            globals()["frame_for"] = orig
            _FRAME_SELFTEST_DONE.clear()

    # A shift between half a bin and a whole bin is refused before any
    # model call; under half a bin the readout stays, a whole bin moves it.
    check("shift_bins: under half a bin stays", shift_bins(3, ENFORMER_META) == 0)
    check("shift_bins: a whole bin follows",
          shift_bins(-256, ENFORMER_META) == -2)
    try:
        shift_bins(64, ENFORMER_META)
        check("shift_bins: half a bin is refused", False, "accepted")
    except FrameError:
        check("shift_bins: half a bin is refused", True)
    # A readout built for one augmentation inside a pass on another raises.
    g = pairs[0][1]
    try:
        with augmented_frame(Aug(0, True)):
            frame_for(g, None, ENFORMER_META)
        check("augmented_frame: a forgotten aug= raises", False, "no error")
    except FrameError:
        check("augmented_frame: a forgotten aug= raises", True)
    # A synthetic rc run carries a passed certificate and an active gate.
    th = dict(base, tta="rc")
    _synthetic_run(pairs, th)
    check("run_experiment records the probe certificate",
          FRAME_REPORT.get("status") == "passed", str(FRAME_REPORT)[:200])
    check("run_experiment records the agreement gate",
          FRAME_REPORT.get("agreement", {}).get("status")
          in ("passed", "no-pairs"), str(FRAME_REPORT.get("agreement")))
    # Attention computes no gene readout, so the gate has nothing to compare.
    _synthetic_run(pairs, dict(th, method="attention"))
    check("the agreement gate says when the backend reports no readout",
          FRAME_REPORT.get("agreement", {}).get("status") == "no-readout",
          str(FRAME_REPORT.get("agreement")))


def _test_abs_order_vacuity(check: _Check,
                            pairs: List[Tuple[Enhancer, Gene]],
                            base: Dict[str, Any]) -> None:
    """What the `abs_order` equality cases do and do not establish.

    The `tta_abs_order=after` cases of `_test_definition_matches_driver`
    merge maps that differ but agree in sign at every position, so
    mean_a |M_a| == |mean_a M_a| and the two orders coincide. That is
    structural: the stand-in is linear in the one-hot, so its map is
    w[i] * f(ref[i]) with a positive envelope w; the rc pass reads each
    reference base at the same locus, and mean_subtract leaves
    w[i] * (f(ref[i]) - mean f). Only a real model can show the order
    moving a score; these checks record that.
    """
    theta_before = dict(base, tta="rc", tta_abs_order="before",
                        normalise="none")
    theta_after = dict(base, tta="rc", tta_abs_order="after",
                       normalise="none")
    backend = make_backend(theta_before, "synthetic")
    rho = resolve(theta_before, backend.meta)
    e0, g0 = pairs[0]
    w0 = anchor_windows(e0, g0, theta_before, rho, backend)[0]
    orient = [attribution_map(w0, g0, 1, a, theta_before, rho, backend)
              for a in augmentations(theta_before, g0.gid)]
    spread = float(np.abs(orient[0] - orient[1]).max())
    scale = float(np.abs(orient[0]).max())
    check("the two orientations' maps are genuinely different arrays "
          "(so MERGE-MAPS is executed, not skipped)",
          len(orient) == 2 and spread > 0.1 * scale,
          f"max |M_fwd - M_rc| = {spread:.3e} against "
          f"max |M_fwd| = {scale:.3e}")
    nz = np.abs(orient[0]) > 0
    check("...but their signs agree everywhere, so Jensen is tight and "
          "the two orderings "
          "COINCIDE on the stand-in -- the score-level test needs a "
          "real model",
          bool(nz.any())
          and np.all(np.sign(orient[0][nz]) == np.sign(orient[1][nz])),
          "signs differ somewhere, which would make the score-level "
          "check below meaningful")
    # Replicates likewise: maps that differ, signs that agree. Asserted, as
    # a stand-in whose signs varied would make this reasoning wrong.
    theta_rep = dict(base, replicates=4, normalise="none")
    backend_rep = make_backend(theta_rep, "synthetic")
    rho_rep = resolve(theta_rep, backend_rep.meta)
    w_rep = anchor_windows(e0, g0, theta_rep, rho_rep, backend_rep)[0]
    fwd = augmentations(theta_rep, g0.gid)[0]
    reps = [attribution_map(w_rep, g0, r, fwd, theta_rep, rho_rep,
                            backend_rep) for r in (1, 2, 3, 4)]
    spread = float(np.abs(reps[0] - reps[1]).max())
    check("the four replicate maps are genuinely different arrays",
          spread > 0.1 * float(np.abs(reps[0]).max()),
          f"max |M_r1 - M_r2| = {spread:.3e}")
    nz = np.abs(reps[0]) > 0
    check("...and their signs agree across all four, so "
          "replicate_abs_order is vacuous here too",
          bool(nz.any())
          and all(np.all(np.sign(reps[0][nz]) == np.sign(reps[k][nz]))
                  for k in (1, 2, 3)),
          "signs differ across replicates, which would make the "
          "score-level difference measurable on the stand-in")
    rows_before, _ = _synthetic_run(pairs, theta_before)
    rows_after, _ = _synthetic_run(pairs, theta_after)
    s_before = {r["enhancer"]: r["score"] for r in rows_before}
    s_after = {r["enhancer"]: r["score"] for r in rows_after}
    check("un-normalised: mean_a |M_a| >= |mean_a M_a| for every pair "
          "(Jensen, with equality here)",
          all(s_before[k] >= s_after[k] - 1e-9
              for k in s_before if k in s_after),
          "found a pair where the signed-mean-then-abs is LARGER, "
          "which is impossible")


def _test_shipped_configs(check: _Check) -> None:
    """Every config at the top of configs/ validates and resolves
    (configs/preprint/ needs score.py's add-ons; every ledger row's config is
    resolved by tests/test_release_consistency.py)."""
    cfg_dir = os.path.join(_HERE, "configs")
    if os.path.isdir(cfg_dir):
        names = sorted(f for f in os.listdir(cfg_dir)
                       if f.endswith((".yaml", ".yml", ".json")))
        check("configs/ is not empty", bool(names))
        for name in names:
            try:
                theta = fill_defaults(
                    load_config(os.path.join(cfg_dir, name)))
                validate(theta)
                resolve(theta)
                check(f"config {name}", True)
            except Exception as exc:                    # noqa: BLE001
                check(f"config {name}", False,
                      f"{type(exc).__name__}: {exc}")


def _test_backend_capabilities(check: _Check, base: Dict[str, Any]) -> None:
    """Optional backend methods: only `forward` is mandatory, and a backend
    serves exactly the methods it implements, refused before the run, not
    as a NotImplementedError after the weights and pairs have loaded."""
    meta = MODEL_META["enformer"]

    class ForwardOnly(Backend):
        def __init__(self):
            self.meta = meta

        def forward(self, x, replicate):
            return np.zeros((self.meta.n_bins, 8))

    class ForwardAndGradient(ForwardOnly):
        def scalar_gradient(self, x, replicate, scalar_fn):
            return np.zeros_like(x)

    capable = SyntheticBackend(meta)
    caps_capable = backend_capabilities(capable)
    caps_forward = backend_capabilities(ForwardOnly())
    check("capabilities: SyntheticBackend implements all three",
          all(caps_capable.values()), str(caps_capable))
    check("capabilities: forward-only backend detected as forward-only",
          caps_forward == {"forward": True, "scalar_gradient": False,
                           "attention": False},
          str(caps_forward))
    class DuckForward:
        """An adapter that does not subclass Backend."""
        def forward(self, x, replicate):
            return np.zeros((meta.n_bins, 8))

    check("capabilities: a method a duck-typed backend lacks is missing",
          backend_capabilities(DuckForward())
          == {"forward": True, "scalar_gradient": False, "attention": False},
          str(backend_capabilities(DuckForward())))
    check("capabilities: UnavailableBackend declares nothing, despite "
          "overriding all three",
          backend_capabilities(UnavailableBackend(meta, "x"))
          == {"forward": False, "scalar_gradient": False,
              "attention": False})

    def refusal(backend, method):
        """The message `check_backend` refuses with, or None."""
        theta = dict(base, method=method)
        if method == "ism":
            theta = fill_defaults(dict(theta, ism_shuffles=1,
                                       ism_mode="dinuc-shuffle"))
        try:
            check_backend(theta, backend)
            return None
        except ConfigError as exc:
            return str(exc)

    # Forward-only: ISM runs; gradient and attention are refused by name.
    check("fail-fast: forward-only serves ism",
          refusal(ForwardOnly(), "ism") is None)
    for method, needed in (("gradient", "scalar_gradient"),
                           ("attention", "attention")):
        msg = refusal(ForwardOnly(), method)
        check(f"fail-fast: forward-only refuses {method}",
              msg is not None)
        check(f"fail-fast: the {method} message names {needed}()",
              bool(msg) and needed in msg, msg or "")
        check(f"fail-fast: the {method} message says what CAN run",
              bool(msg) and "ism" in msg, msg or "")
    # Adding scalar_gradient turns on the gradient arm, and only it.
    check("fail-fast: +scalar_gradient enables gradient",
          refusal(ForwardAndGradient(), "gradient") is None)
    check("fail-fast: +scalar_gradient still refuses attention",
          refusal(ForwardAndGradient(), "attention") is not None)
    for method in ("gradient", "attention", "ism"):
        check(f"fail-fast: full backend serves {method}",
              refusal(capable, method) is None)
    # An unwired model is refused up front, with its requirement quoted.
    msg = refusal(UnavailableBackend(meta, "a Borzoi checkpoint"), "ism")
    check("fail-fast: UnavailableBackend refused before the run",
          msg is not None)
    check("fail-fast: its message quotes the requirement",
          bool(msg) and "Borzoi checkpoint" in msg, msg or "")


def _build_parser() -> argparse.ArgumentParser:
    """The command line. One process scores one arm."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config",
                    help="YAML or JSON file of parameter values")
    ap.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE",
        help="override one parameter, repeatable. Applied after the "
             "config and validated identically, so an override cannot "
             "reach a state a config could not, and --manifest records "
             "the protocol it produced")
    ap.add_argument("--out",
                    help="TSV of per-pair scores (default: stdout)")
    ap.add_argument("--manifest",
                    help="write the resolved run manifest here as JSON")
    ap.add_argument("--backend", default="real",
                    choices=("real", "synthetic"),
                    help="real: the config's model (its weights, --fasta); "
                         "synthetic: a stand-in model on 12 toy pairs, no "
                         "weights or genome")
    ap.add_argument("--fasta",
                    help="uncompressed reference FASTA, required by a real "
                         "backend (its .fai index is written beside it on "
                         "first use)")
    ap.add_argument("--anchors",
                    help="TSV of precomputed MAJOR-TSS per gene; "
                         "without it every candidate TSS costs a "
                         "forward pass")
    ap.add_argument("--device", default="cuda",
                    help="torch device for a real backend")
    ap.add_argument("--print-config", action="store_true",
                    help="resolve and validate the protocol, print it as "
                         "JSON, score nothing")
    ap.add_argument("--self-test", action="store_true",
                    help="check the algorithm's numerical identities "
                         "and exit; needs no data and no accelerator")
    ap.add_argument(
        "--ism-draws", metavar="PATH.npz", default=None,
        help="method=ism only, and not anchor=each-tss (one draw shape "
             "per run): write the raw per-shuffle signed differences "
             "here, which leaves every ism_statistic and every "
             "ism_inner_mean subset recoverable by post-processing "
             "rather than by another full ISM run")
    ap.add_argument(
        "--shard", metavar="I/N", default=None,
        help="score only the genes whose global rank %% N == I, to "
             "spread one arm over N accelerators. Each shard writes a "
             "partial table carrying a `_gene_rank` column, and a "
             "stable sort on that column rebuilds the table an "
             "unsharded run writes. Row order is load-bearing, so "
             "merge -- never concatenate")
    ap.add_argument(
        "--only-genes", metavar="GID[,GID...]", default=None,
        help="score only these gene keys (Ensembl ids, or symbols on "
             "symbol-keyed screens); their rows equal a full run's, in "
             "its order. To top up a sharded run, pass the same --shard "
             "I/N: the rows then carry `_gene_rank`, and "
             "scripts/merge_shards.py merges them with the other shards. "
             "A gene key absent from the cohort is a fatal error, not an "
             "empty table")
    ap.add_argument(
        "--free-grid", action="store_true",
        help="also emit every post-map reduction in FREE_GRID as a "
             "`score__<pooling>-<normalise>` column, computed from the "
             "same attribution maps as `score` and so costing no "
             "further model call. Gradient and attention arms only: an "
             "ISM arm reduces at enh_agg=point and has no window to "
             "re-pool, where --ism-draws is the same idea")
    ap.add_argument(
        "--free-mean-subtract", action="store_true",
        help="add mean_subtract to the free grid by making the "
             "gradient map carry TWO channels, the reference-base "
             "gradient and the per-position mean over the four bases, "
             "so both variants come from one backward pass. Requires "
             "method=gradient and bin_abs_order=after. Implies "
             "--free-grid. Where maps are merged (replicate_abs_order or "
             "tta_abs_order after, with several maps) the -ms1 cells and "
             "`score` form mean(A) - mean(m) where a run without the flag "
             "forms mean(A - m): equal in value, not in the last bits")
    return ap


def _apply_scope_flags(args: argparse.Namespace,
                       ap: argparse.ArgumentParser) -> None:
    """Set the switches that narrow what this process computes. Not Params:
    they choose which rows a process computes and what it records, never
    what a row means."""
    global ISM_DRAWS, SHARD, ONLY_GENES
    if args.ism_draws:
        ISM_DRAWS = []
    if args.shard:
        try:
            i, n = (int(v) for v in args.shard.split("/"))
        except ValueError:
            ap.error(f"--shard must look like I/N, got {args.shard!r}")
        if not (n >= 1 and 0 <= i < n):
            ap.error(f"--shard {args.shard}: need N >= 1 and 0 <= I < N")
        SHARD = (i, n)
    if args.only_genes:
        gids = tuple(g.strip() for g in args.only_genes.split(",")
                     if g.strip())
        if not gids:
            ap.error("--only-genes was given but lists no gene IDs")
        ONLY_GENES = frozenset(gids)


def _check_flags(args: argparse.Namespace, theta: Dict[str, Any]) -> None:
    """Refuse a flag this configuration cannot honour, before any model or
    screen is loaded: refused after the run, it would cost the run."""
    method = theta["method"]
    if args.ism_draws:
        refuse(method != "ism",
               f"--ism-draws is meaningless for method={method!r}: only the "
               "ISM path produces per-shuffle draws. Refusing rather than "
               "writing an empty file, which would look like a run that "
               "recorded nothing.")
        refuse(theta["anchor"] == "each-tss",
               "--ism-draws stores one draw shape per run, and "
               "anchor=each-tss gives each gene its own number of TSS windows")
    # Checked before --free-grid, which main switches on with it, so the
    # refusal names the flag that was given.
    if args.free_mean_subtract:
        refuse(method != "gradient",
               "--free-mean-subtract needs the gradient map's second "
               f"channel, which method={method!r} does not produce")
        refuse(theta["bin_abs_order"] == "before",
               "--free-mean-subtract is incompatible with "
               "bin_abs_order=before: that setting takes |.| per "
               "readout bin inside GRADIENT-MAP, before the bins are "
               "summed, so the mean_subtract variant can no longer "
               "be formed after the fact (|A - m| != |A| - |m|). Use "
               "bin_abs_order=after, which is the backbone.")
    if args.free_grid:
        refuse(method not in ("gradient", "attention"),
               "--free-grid is meaningless for "
               f"method={method!r}: only the gradient and "
               "attention arms produce a re-poolable map. An ISM arm "
               "already reduces at enh_agg=point, so there is no window "
               "to re-weight; use --ism-draws, which is the same idea "
               "for ism_statistic. Refusing rather than emitting four "
               "identical columns.")
    if (theta["tss_major"] and theta["anchor"] == "single-tss"
            and not args.anchors):
        why = major_tss_unreadable(theta, MODEL_META[theta["model"]])
        refuse(why is not None, str(why))


def _configure_free_grid(theta: Dict[str, Any],
                         free_mean_subtract: bool) -> None:
    """Switch the post-map reduction grid on (`_check_flags` has refused
    the combinations it cannot serve)."""
    global FREE_GRID, FREE_MEAN_SUBTRACT
    if free_mean_subtract:
        FREE_MEAN_SUBTRACT = True
    FREE_GRID = build_free_grid(theta)
    cols = free_grid_columns()
    print(f"free grid: {len(cols)} post-map cells from the same maps "
          "(no extra model calls)"
          + (" [two-channel map: mean_subtract is a free axis]"
             if free_mean_subtract else ""), file=sys.stderr)
    print("  " + ", ".join(cols), file=sys.stderr)


def _output_fields(sharded: bool) -> List[str]:
    """The score table's columns, in the order they are written.

    `in_window` describes the pair (inside the model's window or not), so
    it sits with the pair attributes; readers key columns by name, and a
    table without it means "unknown", never False. `_gene_rank` is on a
    shard's table only.
    """
    fields = ["screen", "gene", "enhancer", "chrom", "start", "end",
              "distance_to_tss", "in_window", "score"]
    if FREE_GRID:
        fields += list(free_grid_columns())
    if sharded:
        return ["_gene_rank"] + fields
    return fields


def _runtime_record(args: argparse.Namespace,
                    backend: Backend) -> Dict[str, Any]:
    """What the manifest records about how the run was invoked. A synthetic
    run builds `toy_cohort()` and reads no anchors or FASTA, so it records
    neither path."""
    used_cohort = args.backend != "synthetic"
    runtime = {"backend": args.backend,
               "fasta": args.fasta if used_cohort else None,
               "anchors": args.anchors if used_cohort else None,
               "cohort": ("screen table" if used_cohort else
                          "toy_cohort() -- anchors/fasta NOT read"),
               "device": args.device,
               # the frame guard's certificate for this run: the probe's
               # report and the agreement gate's verdict
               "frame_guard": dict(FRAME_REPORT),
               # the flags that shape the table's columns and rows
               "free_grid": bool(FREE_GRID),
               "free_mean_subtract": FREE_MEAN_SUBTRACT,
               "only_genes": sorted(ONLY_GENES) if ONLY_GENES else None}
    if ADDONS:
        runtime["addons"] = list(ADDONS)
    if hasattr(backend, "provenance"):
        runtime.update(backend.provenance())
    return runtime


def _write_ism_draws(path: str, theta: Dict[str, Any]) -> None:
    """Write the run's raw per-shuffle ISM differences to `path`."""
    if not ISM_DRAWS:
        raise ConfigError(
            "--ism-draws was requested but no draws were recorded. "
            "Every pair was out-of-window, or ism_combine was not "
            "reached -- either way the run did not do what the flag "
            "assumes.")
    shp = ISM_DRAWS[0]["shape"]
    if any(r["shape"] != shp for r in ISM_DRAWS):
        raise ConfigError(
            "per-pair draw shapes differ; the npz would be ragged")
    np.savez_compressed(
        path,
        gene=np.array([r["gene"] for r in ISM_DRAWS]),
        enhancer=np.array([r["enhancer"] for r in ISM_DRAWS]),
        draws=np.stack([r["draws"] for r in ISM_DRAWS]),
        wt=np.stack([r["wt"] for r in ISM_DRAWS]),
        # (shuffle, tss, replicate, strand[, track]). Stored so a
        # reader can reshape without guessing the axis order.
        draw_shape=np.array(shp),
        ism_shuffles=np.array(theta["ism_shuffles"]),
        ism_mode=np.array(theta["ism_mode"]),
        ism_statistic_used=np.array(theta["ism_statistic"]),
        ism_inner_mean_used=np.array(list(theta["ism_inner_mean"]),
                                     dtype=str),
        seed=np.array(theta["seed"]))
    print(f"wrote {len(ISM_DRAWS):,} pairs of raw ISM draws to {path}",
          file=sys.stderr)


def _packages_hint(model: str, exc: BaseException) -> str:
    """What to install when a backend's import fails: its requirements file
    where the repository has one, else what its registration says."""
    req = f"requirements-{model}.txt"
    if os.path.exists(os.path.join(_HERE, req)):
        how = f"pip install -r {req}, in a virtual environment of its own"
    else:
        how = BACKEND_REQUIREMENTS.get(
            model, "an adapter (docs/extending.md#add-a-model)")
    return f"{exc}. The {model} backend needs its packages: {how}"


def _first_run_checks(args: argparse.Namespace) -> None:
    """Say what a real-backend run is missing before a model is loaded,
    not after the weights load or from inside torch."""
    if not args.fasta:
        raise ConfigError("no reference genome. Pass --fasta <hg38.fa>")
    if not os.path.exists(args.fasta):
        raise ConfigError(f"reference FASTA not found: {args.fasta}")
    if args.anchors:
        fh = _open_data(args.anchors)       # as load_screen will open it
        if fh is None:
            raise ConfigError(f"anchor table not found: {args.anchors}")
        fh.close()
    try:
        import torch
    except ImportError:
        # A backend in another framework needs no torch; one that does
        # says so when it is built (make_backend's ImportError).
        return
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise ConfigError(f"--device {args.device}: no CUDA GPU is "
                          "available. Pass --device cpu to run on the CPU")


def _write_table(rows: List[Dict[str, Any]], fields: Sequence[str],
                 path: Optional[str]) -> None:
    """Write the score table as TSV to `path`, or to stdout."""
    sink = open(path, "w", newline="") if path else sys.stdout
    try:
        wr = csv.DictWriter(sink, fieldnames=fields, delimiter="\t",
                            lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    finally:
        if path:
            sink.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Parse the command line, score one arm, and write its table."""
    ap = _build_parser()
    args = ap.parse_args(argv)
    if args.self_test:
        # Before the scope flags: the self-test's runs set their own.
        return self_test()
    if args.free_mean_subtract:
        args.free_grid = True
    _apply_scope_flags(args, ap)
    if not args.config:
        ap.error("--config is required (or use --self-test)")

    theta = fill_defaults(
        apply_overrides(load_config(args.config), args.set))
    warns = validate(theta)
    _check_flags(args, theta)
    rho = resolve(theta)
    rho.warnings = warns

    if args.print_config:
        print(json.dumps(manifest(theta, rho, RunStats()), indent=2,
                         sort_keys=True))
        for w in warns:
            print(f"WARNING: {w}", file=sys.stderr)
        return 0
    if args.free_grid:
        _configure_free_grid(theta, args.free_mean_subtract)
    # The outputs are written after the run, so a folder that is not there
    # would cost the run.
    for flag, path in (("--out", args.out), ("--manifest", args.manifest),
                       ("--ism-draws", args.ism_draws)):
        folder = os.path.dirname(os.path.abspath(path or "."))
        refuse(bool(path) and not os.path.isdir(folder),
               f"{flag} {path}: the folder {folder} does not exist")

    # Build and check the backend before reading the cohort (78k rows for
    # Gasperini), so a backend that cannot serve the method says so first.
    if args.backend == "real":
        _first_run_checks(args)
    try:
        backend = make_backend(theta, args.backend, device=args.device,
                               fasta=args.fasta)
    except ImportError as exc:
        raise ConfigError(_packages_hint(theta["model"], exc)) from exc
    check_backend(theta, backend)

    if args.backend == "synthetic":
        pairs = toy_cohort()
    else:
        set_reference(args.fasta)
        pairs = load_screen(theta, anchors_path=args.anchors)
        rho.warnings = warns + [w for w in LOAD_WARNINGS if w not in warns]

    rows, stats = run_experiment(pairs, theta, backend)
    fields = _output_fields(bool(stats.shard))
    if not stats.shard:
        # `_gene_rank` is a shard's merge key only.
        for r in rows:
            r.pop("_gene_rank", None)
    runtime = _runtime_record(args, backend)
    # The table first, so a failure below cannot cost the run its output.
    _write_table(rows, fields, args.out)
    if args.ism_draws is not None:
        _write_ism_draws(args.ism_draws, theta)
    if args.manifest:
        with open(args.manifest, "w") as fh:
            json.dump(manifest(theta, rho, stats, runtime), fh,
                      indent=2, sort_keys=True)
    # The configuration's warnings; load_screen printed its own as it read.
    for w in warns:
        print(f"WARNING: {w}", file=sys.stderr)
    print(f"scored {stats.pairs_scored} pairs, dropped "
          f"{stats.pairs_dropped}, {stats.gpu_calls} model calls, "
          f"{stats.cache_hits} cache hits", file=sys.stderr)
    return 0


# ============================================================================
# 8. Screens and annotations
# ============================================================================

#: screen -> (pair table, the column its genes are keyed on).
#: `gasperini2019` and `gasperini2019-linder` filter GSE120861 as Avsec et
#: al. and Linder et al. did (Linder keeps rows without an empirical p-value
#: as negatives and applies no promoter filter; Avsec the reverse), so each
#: protocol has its own cohort. `gschwind` joins on `gene_id`, as
#: its paper does: 465 of its 10,356 rows carry a symbol GENCODE has since
#: renamed (H1FX, C19orf43, the HIST1 and ATP5 families), and a symbol join
#: would lose 88 genes where the id join loses two.
SCREEN_TABLES = {
    "fulco2019": ("inputs/fulco2019.hg38.tsv", "gene_symbol"),
    "gasperini2019": ("inputs/gasperini2019.hg38.tsv", "gene_id"),
    "flowfish-plus": ("inputs/flowfish-plus.hg38.tsv", "gene_symbol"),
    "gasperini2019-linder": ("inputs/gasperini2019-linder.hg38.tsv",
                             "gene_id"),
    # The Linder et al. (2025) authors' own pair tables
    # (inputs/linder2025-authors/README.md). gene_id comes from their
    # annotation by their symbol rule, so run these under
    # `gencode: linder2025`.
    "flowfish-plus-authors": ("inputs/flowfish-plus-authors.hg38.tsv",
                              "gene_id"),
    "gasperini2019-linder-authors": (
        "inputs/gasperini2019-linder-authors.hg38.tsv", "gene_id"),
    "gschwind": ("inputs/gschwind.hg38.tsv", "gene_id"),
}

#: GENCODE renamed these (TRIR by v32, H1-10 by v41); the screens' tables
#: carry the older symbols, and a gene with no record would drop out of
#: its 30- or 61-gene cohort.
SYMBOL_ALIASES = {"C19orf43": "TRIR", "H1FX": "H1-10"}

#: Retired -> current gene ID, for screens keyed on `gene_id` (GENCODE
#: sometimes reissues a locus under a new ID, and an ID join has no symbol
#: to fall back on). Each entry claims that two IDs name one gene: justify
#: it by coordinates, not by symbol agreement alone.
GENE_ID_ALIASES = {
    # PAXX (C9orf142), v46 -> v50, an ID reissue: the screen's TSS
    # chr9:136,992,416 is 16 bp from v50's gene start
    # (chr9:136,992,400-136,993,381, +), same symbol.
    "ENSG00000148362": "ENSG00000310560",
    # LINC01033, v46 -> v50: a two-gene merge that drops the symbol. v50's
    # chr5:54,310,711-54,415,238 is the union of the two v46 genes; 19 of
    # their 20 transcripts keep their start, 39 of 41 exons are exact.
    # Judge a merge on the transcript TSSs (`all_tss`, which each-tss and
    # tss_major read; nearest 28 bp from the screen's TSS), not the gene's
    # 5' end, here the partner's promoter ~10 kb away. Restores 2 positives
    # (v50 cohort 10,353 / 471, the published denominator). Inert under
    # single-tss, tss_major false and region tss; gene-midpoint and
    # region=exons read the merged locus (16 -> 23 TSSs, exonic bp
    # 3,566 -> 5,938, centroid 26,728 bp away).
    "ENSG00000249069": "ENSG00000293676",
}

#: Genes a release drops for want of a successor, with the reason (none
#: yet). `load_screen` reports each drop: better than failing the run or
#: shrinking the cohort silently. A nearby gene is no successor: aliasing
#: to it keeps the screen's TSS but swaps in another gene's TSS and exon
#: sets, which each-tss and region=exons read.
GENE_ID_RETIRED: Dict[str, str] = {}


def _open_data(path: str):
    """A text handle on `path`, or on `path + ".gz"` when only the gzipped
    copy exists (the repository ships the annotations gzipped); None when
    neither exists."""
    if os.path.exists(path):
        return gzip.open(path, "rt") if path.endswith(".gz") else open(path)
    if not path.endswith(".gz") and os.path.exists(path + ".gz"):
        return gzip.open(path + ".gz", "rt")
    return None


def _load_gencode_defs(version: str = "v32") -> Dict[str, Any]:
    """Transcript-5'-end definitions for one GENCODE release. 7.2% of the
    genes v32 and v41 share moved their 5' TSS, so `Gene.gencode` carries
    the release and `build_pair_table` refuses a mismatch."""
    path = os.path.join(_HERE, "data", f"gencode_{version}_tssdefs.json")
    fh = _open_data(path)
    if fh is None:
        raise ConfigError(f"missing {path} (and {path}.gz)")
    with fh:
        return json.load(fh)


def _load_exon_spans(version: str,
                     source: str = "all-transcripts") -> Dict[str, Any]:
    """gene_id (stripped) -> merged half-open exonic intervals, read by
    anchor=gene-midpoint (the exon centroid), region=exons and
    pair_filters.require_gene_in_annotation. {} where no spans ship (v32,
    v41 all-transcripts), and `load_screen` refuses those settings there;
    a missing basic-nort file is an error instead.
    """
    stem = f"gencode_{version}" + ("_basic_nort"
                                   if source == "basic-nort" else "")
    path = os.path.join(_HERE, "data", f"{stem}_exon_spans.json")
    fh = _open_data(path)
    if fh is None:
        if source == "basic-nort":
            # No fallback: the two transcript sets give different scalars.
            raise ConfigError(
                f"exon_source=basic-nort needs {path} (or {path}.gz), "
                "which is absent. Only the v41 basic-nort spans ship")
        return {}
    with fh:
        return json.load(fh)


def _load_anchor_table(
        path: Optional[str]) -> Tuple[Dict[str, int], Dict[str, str]]:
    """gene key -> precomputed MAJOR-TSS, plus the `#!` provenance line.

    MAJOR-TSS depends only on (model, gencode, tss_major_assay, cell_type),
    so one table serves many runs (Gasperini alone is 82,979 forward
    passes); but it joins by gene, so a table made for another model would
    join cleanly. Hence the provenance, for `validate_anchors`.
    """
    if not path:
        return {}, {}
    fh = _open_data(path)
    if fh is None:
        raise ConfigError(f"anchor table not found: {path}")
    out: Dict[str, int] = {}
    prov: Dict[str, str] = {}
    with fh:
        for line in fh:
            if line.startswith("#!"):
                for tok in line[2:].split():
                    if "=" in tok:
                        k, v = tok.split("=", 1)
                        prov[k.strip()] = v.strip()
                continue
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 3 or f[0] == "gene_key":
                continue
            out[f[0]] = int(f[2])
    return out, prov


#: Warnings of the latest `load_screen` (anchor provenance, rows whose TSS
#: is not their gene's), for the manifest; module-level so load_screen's
#: signature stays, and cleared per load.
LOAD_WARNINGS: List[str] = []


def validate_anchors(prov: Dict[str, str], theta: Dict[str, Any],
                     path: str) -> List[str]:
    """Refuse an anchor file not computed for this theta; return a warning
    per compatibility question its provenance leaves open."""
    warns: List[str] = []
    name = os.path.basename(path)
    if not prov:
        warns.append(
            f"anchor table {name} has no `#!` provenance line, so "
            f"compatibility with model={theta['model']} / "
            f"gencode={theta['gencode']} / "
            f"{theta['tss_major_assay']}:{theta['cell_type']} is "
            "UNVERIFIED")
        return warns
    # MAJOR-TSS's four dependencies. `model` is a checkpoint string, so
    # match by substring.
    if theta["model"] not in prov.get("model", "").lower():
        raise ConfigError(
            f"anchor/config model mismatch: {name} was computed with "
            f"model={prov.get('model')!r} but the config's model="
            f"{theta['model']!r}. MAJOR-TSS is model-specific; these "
            "anchors would join by gene and score silently wrong.")
    # The anchor's cell_type is the one its argmax ran over, not always the
    # readout's: a cell-type-agnostic run reads `all` with K562 anchors.
    expect = {"gencode": theta["gencode"],
              "tss_major_assay": theta["tss_major_assay"],
              "cell_type": major_tss_cell_type(theta)}
    for key, want_v in expect.items():
        want, got = str(want_v).lower(), prov.get(key, "").lower()
        if not got:
            # Absent is unknown, not matching: a warning.
            warns.append(f"anchor table {name} records no {key}; "
                         f"compatibility with the config's {key}={want!r} is "
                         "UNVERIFIED")
            continue
        if got != want:
            raise ConfigError(f"anchor/config {key} mismatch: {name} "
                              f"has {key}={got!r}, the config {want!r}")
    scr = prov.get("screen", "")
    if scr and not str(theta["screen"]).startswith(scr):
        warns.append(f"anchor table was exported for screen={scr!r} "
                     f"but the config's screen={theta['screen']!r}; "
                     "gene keys may not join")
    # use_tf_gamma is a setting of the Enformer port only
    if theta["model"] != "enformer":
        return warns
    # Recorded and matching, recorded and different, or unrecorded (unknown:
    # a warning); compared with this run's setting, not a fixed `true`.
    tfg = prov.get("use_tf_gamma", "").lower()
    want = str(FROZEN_USE_TF_GAMMA).lower()
    if tfg not in ("true", "false"):
        warns.append(
            f"anchor table {name} records "
            f"use_tf_gamma={tfg or 'nothing'!r}, so whether it matches "
            "the scoring model is UNKNOWN. On Gasperini the flag moves "
            "17.3% of argmaxes (median 34 bp, 3.7% by a whole output "
            "bin); re-export the anchors before trusting the bars")
    elif tfg != want:
        warns.append(
            f"anchors were computed with use_tf_gamma={tfg} while this "
            f"run scores with {want} -- anchor and score come from "
            "slightly different models")
    return warns


def _screen_table_path(screen: str) -> Tuple[str, str]:
    """The pair table for one screen, and its gene-key column."""
    if screen not in SCREEN_TABLES:
        raise ConfigError(
            f"no loader for screen={screen!r}. Known: "
            f"{sorted(SCREEN_TABLES)}. Use --backend synthetic to "
            "exercise the algorithm without data.")
    rel, gene_key = SCREEN_TABLES[screen]
    path = os.path.join(_HERE, rel)
    # Only the gzipped table ships; the reader sees the same rows either way.
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        path += ".gz"
    if not os.path.exists(path):
        raise ConfigError(f"missing {path} (and {path}.gz); the screen "
                          "tables ship in inputs/")
    return path, gene_key


def _annotation_index(gencode: str, exon_source: str) -> Tuple[
        Dict[str, Any], Dict[str, List[Any]], Dict[str, Any]]:
    """One GENCODE release, indexed by id and by symbol, plus exons."""
    defs = _load_gencode_defs(gencode)
    by_symbol: Dict[str, List[Any]] = {}
    for gid, d in defs.items():
        # A symbol hit finds its exons by this id; `defs` is read afresh
        # per call, so the mutation stays local.
        d["_gid"] = gid.split(".")[0]
        by_symbol.setdefault(d["name"], []).append(d)
    by_id = {gid.split(".")[0]: d for gid, d in defs.items()}
    return by_id, by_symbol, _load_exon_spans(gencode, exon_source)


def _record_by_id(stem: str, by_id: Dict[str, Any]) -> Tuple[Any, str]:
    """A gene record by stable ID, and the reissued ID it was found under,
    or "": the screen's own ID is tried first, so `GENE_ID_ALIASES` is
    consulted only where that ID is retired."""
    d = by_id.get(stem)
    if d is not None:
        return d, ""
    new = GENE_ID_ALIASES.get(stem, "")
    d = by_id.get(new) if new else None
    return d, (new if d is not None else "")


def _record_by_symbol(sym: str, chrom: str,
                      by_symbol: Dict[str, List[Any]]) -> Any:
    """A gene record by symbol: the screen's own first, its `SYMBOL_ALIASES`
    entry only as a fallback (an alias is release-specific: v32 still names
    H1FX). Only records on the row's chromosome count, as another
    chromosome is another locus; prefer a protein-coding one, then the one
    with the most TSSs.
    """
    def on_chrom(s: str) -> List[Any]:
        return [c for c in by_symbol.get(s, []) if c["chrom"] == chrom]
    cands = on_chrom(sym) or on_chrom(SYMBOL_ALIASES.get(sym, sym))
    pc = [c for c in cands if c.get("type") == "protein_coding"] or cands
    if not pc:
        return None
    return max(pc, key=lambda c: len(c.get("all_tss") or ()))


def _gene_from_row(key: str, row: Dict[str, str], rec: Dict[str, Any],
                   spans: Dict[str, Any], anchor: Optional[int],
                   gencode: str) -> Gene:
    """One cohort gene from its first screen row and GENCODE record. One
    TSS per gene: that row's `tss` is `provided_tss` for all the gene's
    pairs; the model's anchor is `anchor_tss`; `exons` is empty where the
    release ships no spans."""
    ex = spans.get(rec.get("_gid") or key.split(".")[0]) or ()
    return Gene(gid=key, chrom=row["chrom"],
                strand=rec.get("strand", "+"),
                provided_tss=int(row["tss"]),
                gencode_tss=tuple(sorted(rec.get("all_tss")
                                         or (int(row["tss"]),))),
                exons=tuple((int(b), int(e)) for b, e in ex),
                anchor_tss=anchor, gencode=gencode)


def _note_cohort_changes(screen: str, gencode: str,
                         reissued: Dict[str, str],
                         retired: Dict[str, str]) -> None:
    """Announce the gene-ID aliases and drops a load applied (each changes
    the cohort), on stderr: stdout can be the score table."""
    for old, new in sorted(reissued.items()):
        print(f"note: {screen}/GENCODE {gencode}: gene id {old} is "
              f"retired; using its reissued id {new} (GENE_ID_ALIASES)",
              file=sys.stderr)
    for old, why in sorted(retired.items()):
        print(f"note: {screen}/GENCODE {gencode}: DROPPED gene {old} "
              f"-- {why} (GENE_ID_RETIRED)", file=sys.stderr)


def load_screen(theta: Dict[str, Any], anchors_path: Optional[str] = None
                ) -> List[Tuple[Enhancer, Gene]]:
    """Read this theta's screen table into (Enhancer, Gene) pairs, joined on
    the column `SCREEN_TABLES` names (Fulco's `gene_id` is empty)."""
    screen, gencode = theta["screen"], theta["gencode"]
    path, gene_key = _screen_table_path(screen)
    by_id, by_symbol, spans = _annotation_index(gencode,
                                                theta["exon_source"])
    # Without exon spans these settings find no exons for any gene, and
    # every pair would score 0 or be dropped.
    needs = [s for s, on in (
        ("anchor=gene-midpoint", theta["anchor"] == "gene-midpoint"),
        ("region=exons", theta["region"] == "exons"),
        ("pair_filters.require_gene_in_annotation",
         bool((theta["pair_filters"] or {}).get("require_gene_in_annotation"))))
        if on]
    if needs and not spans:
        shipped = sorted(f[len("gencode_"):f.index("_exon_spans")]
                         .replace("_basic_nort", " (basic-nort)")
                         for f in os.listdir(os.path.join(_HERE, "data"))
                         if "_exon_spans.json" in f)
        raise ConfigError(
            f"the genes' exons are read by {' and '.join(needs)}, but "
            f"GENCODE {gencode} ({theta['exon_source']}) ships no exon "
            f"spans; data/ has them for {', '.join(shipped)}")
    anchors, anchor_prov = _load_anchor_table(anchors_path)
    LOAD_WARNINGS.clear()
    if anchors_path:
        for w in validate_anchors(anchor_prov, theta, anchors_path):
            print(f"  WARN {w}", file=sys.stderr)
            LOAD_WARNINGS.append(w)

    genes: Dict[str, Gene] = {}
    pairs: List[Tuple[Enhancer, Gene]] = []
    missing_gencode: set = set()
    missing_anchor: set = set()
    reissued: Dict[str, str] = {}      # old id -> current id used
    retired_hits: Dict[str, str] = {}  # old id -> why it is dropped
    other_tss: Dict[str, int] = {}     # gene -> rows not at its first row's tss

    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            key = r[gene_key]
            if not key:
                raise ConfigError(
                    f"{screen}: empty {gene_key!r} in {path}. Fulco "
                    "keys on gene_symbol, Gasperini on gene_id; "
                    "register_screen's key names the column "
                    "(docs/extending.md#add-a-screen).")
            if key not in genes:
                if gene_key == "gene_id":
                    stem = key.split(".")[0]
                    d, new = _record_by_id(stem, by_id)
                    if new:
                        reissued[stem] = new
                    if d is None and stem in GENE_ID_RETIRED:
                        retired_hits[stem] = GENE_ID_RETIRED[stem]
                        continue
                else:
                    d = _record_by_symbol(key, r["chrom"], by_symbol)
                if d is None:
                    missing_gencode.add(key)
                    continue
                a = anchors.get(key)
                if anchors_path and a is None:   # an empty table anchors no gene
                    missing_anchor.add(key)
                genes[key] = _gene_from_row(key, r, d, spans, a, gencode)
            elif int(r["tss"]) != genes[key].provided_tss:
                other_tss[key] = other_tss.get(key, 0) + 1
            pairs.append((Enhancer(chrom=r["chrom"],
                                   start=int(r["enhancer_start"]),
                                   end=int(r["enhancer_end"]),
                                   eid=r["enhancer_id"]),
                          genes[key]))

    _note_cohort_changes(screen, gencode, reissued, retired_hits)
    if other_tss:
        w = (f"{screen}: {sum(other_tss.values())} rows of {len(other_tss)} "
             "genes carry a tss other than their gene's first row (e.g. "
             f"{sorted(other_tss)[:3]}); one TSS per gene is used, its first "
             "row's: the single-tss window centre and the reference of "
             "every pair's distance_to_tss")
        print(f"note: {w}", file=sys.stderr)
        LOAD_WARNINGS.append(w)
    if missing_gencode:
        remedy = ("From an add-on, map it to its successor with "
                  "registry.put(score_eg.GENE_ID_ALIASES, old, new, "
                  "'GENE_ID_ALIASES') (verify the two ids name the same "
                  "LOCUS, not merely the same symbol), or, if the gene has "
                  "no honest successor in this release, retire it explicitly "
                  "with registry.put(score_eg.GENE_ID_RETIRED, gene_id, "
                  "reason, 'GENE_ID_RETIRED')"
                  if gene_key == "gene_id" else
                  "From an add-on, alias a renamed symbol with "
                  "registry.put(score_eg.SYMBOL_ALIASES, old, new, "
                  "'SYMBOL_ALIASES'); a symbol is looked up on its row's "
                  "chromosome only")
        raise ConfigError(
            f"{screen}: {len(missing_gencode)} genes absent from "
            f"GENCODE {gencode} (e.g. {sorted(missing_gencode)[:5]}); "
            f"dropping them silently would shrink the cohort. {remedy}.")
    if missing_anchor:
        raise ConfigError(
            f"{screen}: --anchors supplied but {len(missing_anchor)} of "
            f"{len(genes)} genes have no precomputed MAJOR-TSS (e.g. "
            f"{sorted(missing_anchor)[:5]}). Falling back to the "
            "annotation TSS for those would score part of the cohort "
            "under a different protocol; extend the anchor table or "
            "drop those genes explicitly.")
    return pairs


if __name__ == "__main__":
    # One engine module: a backend's `import score_eg` then gets this
    # one, with its ConfigError and its settings, not a second copy.
    sys.modules.setdefault("score_eg", sys.modules["__main__"])
    try:
        raise SystemExit(main())
    except ConfigError as exc:
        # a wrong setting or a missing input is a message, not a traceback
        raise SystemExit(f"error: {exc}") from None
