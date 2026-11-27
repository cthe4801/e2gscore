"""
astrocytes.py -- the primary-astrocyte CRISPRi screen (Green et al., 2026) and the astrocyte track sets of Enformer,
Borzoi and AlphaGenome, registered with score_eg at import (score.py imports it).

It adds:

  * screen `green`: inputs/green.hg38.tsv[.gz], the 2,307 tested enhancer-gene pairs of the astrocyte screen,
    keyed by `gene_id` as the K562 screen is;
  * cell_type `astrocytes`, every astrocyte track the model was trained on, and its per-sample subsets
    (`astrocytes-cortex` and `astrocytes-cerebellum` for CAGE; `astrocytes-lonza`, `astrocytes-pgp1` and
    `astrocytes-ucsf` for Borzoi RNA-seq);
  * tss_major_cell_type `astrocytes`;
  * one retired gene: PRR34-AS1 (ENSG00000241990) is absent from GENCODE v50 with no successor, so its 4 negative
    pairs are dropped with a message, as score_eg drops any retired gene.

Each track set lists the model's own tracks for that cell type, read from the model's published track table:
Enformer and Borzoi by track index; AlphaGenome by head column (backend_alphagenome.ABSOLUTE_TRACKS), which its
metadata numbers 0..n-1 within each set. A set is the mean over its tracks, as for K562. Every key is new, and the
registry refuses to change one that exists.
"""
from __future__ import annotations

import backend_alphagenome as BA
import registry as R
import score_eg as S

SCREEN = {"green": ("inputs/green.hg38.tsv", "gene_id")}

ENFORMER_TRACKS = {
    ("cage", "astrocytes"): (4769, 4873),
    ("cage", "astrocytes-cerebellum"): (4873,),
    ("cage", "astrocytes-cortex"): (4769,),
}

#: 7440/7441 are the UCSF primary-astrocyte sample (ENCODE ENCSR920UAO), whose ENCODE signal is truncated. NTv3 and
#: Cerberus have no track for it (backend_ntv3.py, backend_cerberus.py): their astrocyte RNA-seq sets hold two samples.
BORZOI_TRACKS = {
    ("cage", "astrocytes"): (188, 189, 396, 397),
    ("cage", "astrocytes-cerebellum"): (396, 397),
    ("cage", "astrocytes-cortex"): (188, 189),
    ("rnaseq", "astrocytes"): (6484, 6485, 6585, 6586, 7440, 7441),
    ("rnaseq", "astrocytes-lonza"): (6585, 6586),
    ("rnaseq", "astrocytes-pgp1"): (6484, 6485),
    ("rnaseq", "astrocytes-ucsf"): (7440, 7441),
}
#: Borzoi's un-squash constants (scale, exponent, clip_soft) per set, as in its track table
BORZOI_TRANSFORM = {
    ("cage", "astrocytes"): (1.0, 1.0, 384.0),
    ("cage", "astrocytes-cerebellum"): (1.0, 1.0, 384.0),
    ("cage", "astrocytes-cortex"): (1.0, 1.0, 384.0),
    ("rnaseq", "astrocytes"): (0.3, 0.75, 384.0),
    ("rnaseq", "astrocytes-lonza"): (0.3, 0.75, 384.0),
    ("rnaseq", "astrocytes-pgp1"): (0.3, 0.75, 384.0),
    ("rnaseq", "astrocytes-ucsf"): (0.3, 0.75, 384.0),
}
#: strand of each stranded Borzoi RNA-seq track (coverage+ / coverage- pairs in the track table)
BORZOI_STRAND = {6484: "+", 6485: "-", 6585: "+", 6586: "-", 7440: "+", 7441: "-"}

#: AlphaGenome head columns per set, and the strand of each by its position in the set
ALPHAGENOME_ABSOLUTE = {
    ("cage", "astrocytes"): (128, 129, 401, 402),
    ("cage", "astrocytes-cerebellum"): (128, 401),
    ("cage", "astrocytes-cortex"): (129, 402),
    ("rnaseq", "astrocytes"): (5, 276),
}
ALPHAGENOME_STRANDS = {
    ("cage", "astrocytes"): {0: "+", 1: "+", 2: "-", 3: "-"},
    ("cage", "astrocytes-cerebellum"): {0: "+", 1: "-"},
    ("cage", "astrocytes-cortex"): {0: "+", 1: "-"},
    ("rnaseq", "astrocytes"): {0: "+", 1: "-"},
}

RETIRED = {
    "ENSG00000241990": "PRR34-AS1: absent from v50; only 1 of 3 transcript TSSs and not the screen's anchor TSS "
                       "survive inside MIRLET7BHG, so no honest successor. 4 negative pairs dropped.",
}

CELL_TYPES = ("astrocytes", "astrocytes-cortex", "astrocytes-cerebellum", "astrocytes-lonza", "astrocytes-ucsf",
              "astrocytes-pgp1")

for _name, (_table, _key) in SCREEN.items():
    R.register_screen(_name, _table, _key)
R.extend_choices("cell_type", *CELL_TYPES)
R.extend_choices("tss_major_cell_type", "astrocytes")
for _k, _v in ENFORMER_TRACKS.items():
    R.register_track_set(S.ENFORMER_META, _k, _v, strands={})
for _k, _v in BORZOI_TRACKS.items():
    R.register_track_set(S.BORZOI_META, _k, _v, strands={t: BORZOI_STRAND[t] for t in _v if t in BORZOI_STRAND},
                         transform=BORZOI_TRANSFORM[_k])
for _k, _v in ALPHAGENOME_ABSOLUTE.items():
    R.register_track_set(S.ALPHAGENOME_META, _k, range(len(_v)), strands=ALPHAGENOME_STRANDS[_k], positional=True)
    R.put(BA.ABSOLUTE_TRACKS, _k, _v, "ABSOLUTE_TRACKS")
for _k, _v in RETIRED.items():
    R.put(S.GENE_ID_RETIRED, _k, _v, "GENE_ID_RETIRED")
