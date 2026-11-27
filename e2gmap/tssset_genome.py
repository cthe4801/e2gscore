"""
tssset_genome.py -- the genome-wide TSS sets of the map, on top of addons/readout_tss_set.py.

The map's CAGE readout sums over every transcript's start (readout_tss_set: all-transcripts), which each gene's own
annotation gives, so it reads no file. The map also lists each gene's TSSs (T.tss_sets, in map_mode and map_build) for
every gene it scores, which a screen's file does not hold: it reads the genome-wide file instead,
data/gencode_v50_genome_tss_sets.json, the all-transcripts set of every gene of data/gencode_v50_tssdefs.json
(scripts/build_genome_tss_sets.py), the same starts the readout sums over. This module adds one setting,

  readout_tss_file    screen (default: the per-screen file, so every screen arm reads the file it ran on) | genome

by replacing the readout's sets_path. The genome-wide file holds the all-transcripts sets only, so the readout refuses
a protein-coding set on it.
"""
import os

import readout_tss_set as T
import registry as R
import score_eg as S

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # the repository root (data/ lives there)
GENOME_SETS = "gencode_v50_genome_tss_sets.json"

R.add_param("readout_tss_file", S.Param(
    ("screen", "genome"), "screen",
    note="the TSS-set file of a readout_tss_set readout: the per-screen file or the genome-wide one (e2gmap)"))

_screen_sets_path = T.sets_path


def sets_path(theta):
    """The readout's file, or the genome-wide file under readout_tss_file=genome."""
    if theta.get("readout_tss_file", "screen") == "genome":
        return os.path.join(ROOT, "data", GENOME_SETS)
    return _screen_sets_path(theta)


T.sets_path = sets_path
