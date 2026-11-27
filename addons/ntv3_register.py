"""
ntv3_register.py -- registers `model: ntv3` with score_eg at import (registry.register_model). It adds:

  * MODEL_META["ntv3"]: 1,048,576 bp in, 1 bp bins, 393,216 predicted (the central 37.5 %), POSITIONAL track blocks as
    for AlphaGenome (backend_ntv3 returns only the columns of the configured set, in signal units, hence
    scalar_is_squashed False and transform_generation "none").
  * "ntv3" among PARAMS["model"]'s choices, a BACKEND_REQUIREMENTS line, and the backend of a real run.
  * a one_hot wrapper telling an NTv3 backend which window `x` is, because the model needs the FASTA's soft mask and
    score_eg's one-hot has no case (backend_ntv3 docstring, point 1). Other backends pass through untouched.
"""
from __future__ import annotations

import registry as R
import score_eg as S
import backend_ntv3 as B

NTV3_META = S.ModelMeta(
    name="ntv3", seq_len=1_048_576, bin_size=1, n_bins=393_216,
    has_attention=False, scalar_is_squashed=False, transform_generation="none",
    log_base="2", has_strand_column=True,
    tracks=B.positional_tracks(), track_strand={}, track_strand_by_set=B.positional_strands())
REQUIREMENTS = (f"{B.REPO}@{B.REVISION} and {B.CODE_REPO}@{B.CODE_REVISION} under NTV3_WEIGHTS (scripts/fetch_ntv3.py; "
                "gated, non-commercial licence); Python >= 3.10, torch >= 2.4, safetensors; a soft-masked hg38 FASTA")


def build(theta, device="cuda", fasta=None):
    return B.NTv3Backend(S.MODEL_META["ntv3"], theta, device=device, fasta=fasta)


def one_hot(w, gene, backend):
    x = _one_hot(w, gene, backend)
    if isinstance(backend, B.NTv3Backend):
        backend.note_window(gene.chrom, w.start, w.length, x)
    return x


R.register_model(NTV3_META, REQUIREMENTS, build)
_one_hot = R.wrap("one_hot", one_hot)
