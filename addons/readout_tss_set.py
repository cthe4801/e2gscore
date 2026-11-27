"""
readout_tss_set.py -- the setting `readout_tss_set`: which annotated TSSs a CAGE readout at `region: all-tss` sums
over (the every-TSS readout, CAGE@every TSS). score.py registers it.

  gencode-all        (default) the engine's `all-tss`, untouched
  all-transcripts    every transcript's 5' end, WITHOUT the window-centre bins
  protein-coding     5'-complete protein-coding transcripts only (transcript_type protein_coding, not tagged
                     mRNA_start_NF / cds_start_NF), WITHOUT the window-centre bins. A gene with no such transcript
                     reads its GENCODE `basic` transcripts' starts.

The engine's `all-tss` reads every transcript's start and always adds the bins at the window centre, which under a
gene-midpoint anchor is the exon centroid: gene body, not a promoter. Here THE READOUT IS THE UNION OF THE PER-TSS
WINDOWS, each `tss_width` bp placed exactly as `region: tss` places one (the engine's readout_bins once per TSS with
readout_anchor=gene-tss, so no bin arithmetic is re-implemented). A union and not a per-TSS sum: GENCODE often starts
several transcripts within a few bp, and a sum would weight a promoter by how many transcript models share it. TSSs
outside the model's predicted region contribute nothing, as in `all-tss`. If none of a gene's set is predicted, the
readout falls back to all its transcript starts, then to the window centre, and names the gene on stderr once
(FALLBACKS holds every fallback taken).

all-transcripts reads the gene's own transcript starts (`gencode_tss`, from the run's GENCODE release), so it needs no
file and serves any screen. protein-coding needs transcript types, from data/gencode_<release>_<screen>_tss_sets.json
(scripts/build_screen_tss_sets.py); a screen read at another TSS rule (addons/tss_rules.py) has its screen's genes and
reads its screen's file, and validate() refuses the setting when the file does not exist. sets_path may be replaced:
e2gmap/tssset_genome.py points it at the genome-wide file, which holds no protein-coding sets. A gene that makes no
annotation claim (gene.gencode is None: the frame guard's probe genes, the self-test's toy genes) reads its own starts
under either set, silently, so the frame guard certifies the many-TSS geometry real genes take.
"""
import dataclasses
import json
import os
import sys

import registry as R
import score_eg as S

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # the repository root (data/ lives there)
CHOICES = ("gencode-all", "all-transcripts", "protein-coding")
#: the suffixes of addons/tss_rules.py: a screen at another TSS rule has the same genes as the screen it names
TSS_RULES = ("-mane", "-5p", "-refseq")
#: (gene id, note) of every fallback taken in this process; map mode refuses a gene that adds one
FALLBACKS = set()
_sets = {}


def sets_path(theta):
    """The TSS-set file of this arm: data/gencode_<release>_<screen>_tss_sets.json."""
    screen = theta["screen"]
    for rule in TSS_RULES:
        if screen.endswith(rule):
            screen = screen[:-len(rule)]
    return os.path.join(ROOT, "data", f"gencode_{theta['gencode']}_{screen}_tss_sets.json")


def tss_sets(theta):
    """{gene id without version: {"all": [...], "pc_complete": [...], "basic": [...], ...}} of this arm's file."""
    path = sets_path(theta)
    if path not in _sets:
        with open(path) as fh:
            _sets[path] = json.load(fh)["genes"]
    return _sets[path]


def _union(gene, w, theta, meta, positions):
    th1 = dict(theta, region="tss", readout_anchor="gene-tss")
    out = set()
    for t in positions:
        out.update(_readout_bins(dataclasses.replace(gene, provided_tss=int(t)), w, th1, meta))
    return out


def _window_centre(gene, w, theta, meta):
    return set(_readout_bins(gene, w, dict(theta, region="tss", readout_anchor="window-centre"), meta))


def _note(gene, msg):
    if gene.gencode is not None and (gene.gid, msg) not in FALLBACKS:
        FALLBACKS.add((gene.gid, msg))
        print(f"note: readout_tss_set: {gene.gid} {msg}", file=sys.stderr)


def _protein_coding(gene, theta):
    s = tss_sets(theta).get(gene.gid.split(".")[0])
    if s is None:
        raise S.ConfigError(f"{gene.gid}: absent from {sets_path(theta)}")
    if "pc_complete" not in s:
        raise S.ConfigError(f"{sets_path(theta)} has no protein-coding sets; use all-transcripts")
    if s["pc_complete"]:
        return s["pc_complete"]
    _note(gene, "has no 5'-complete protein-coding transcript; reading its basic transcripts' starts")
    return s["basic"]


def readout_bins(gene, w, theta, meta):
    choice = theta.get("readout_tss_set", "gencode-all")
    if theta["region"] != "all-tss" or choice == "gencode-all":
        return _readout_bins(gene, w, theta, meta)
    every = gene.gencode_tss
    pos = every if choice == "all-transcripts" or gene.gencode is None else _protein_coding(gene, theta)
    out = _union(gene, w, theta, meta, pos)
    if not out and pos is not every:
        out = _union(gene, w, theta, meta, every)
        _note(gene, "has no predicted TSS in its set; fell back to all-transcript starts")
    if not out:
        out = _window_centre(gene, w, theta, meta)
        _note(gene, "has no predicted annotated TSS at all; fell back to the window centre")
    return tuple(sorted(out))


def validate(theta):
    choice = theta.get("readout_tss_set", "gencode-all")
    if choice != "gencode-all" and theta["region"] != "all-tss":
        raise S.ConfigError("readout_tss_set is only meaningful when region=all-tss")
    if choice == "protein-coding" and not os.path.exists(sets_path(theta)):
        raise S.ConfigError(f"readout_tss_set: protein-coding reads {sets_path(theta)}, which does not exist; for "
                            "GENCODE v50 build it with  python3 scripts/build_screen_tss_sets.py --screen <screen> "
                            "[--addon <module>] --gtf gencode.v50.annotation.gtf.gz --out <that file>")
    return _validate(theta)


R.add_param("readout_tss_set", S.Param(
    CHOICES, "gencode-all", note="which annotated TSSs a region=all-tss readout sums over (addons/readout_tss_set.py)"))
_readout_bins = R.wrap("readout_bins", readout_bins)
_validate = R.wrap("validate", validate)
