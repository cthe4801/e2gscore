"""
cerberus_register.py -- registers `model: cerberus` (backend_cerberus) at import (registry.register_model):

  * MODEL_META["cerberus"]: 786,432 bp in, 32 bp bins, 24,576 bins and no crop; absolute head indices, as for Borzoi,
    resolved by rule from the release's track table (backend_cerberus.cerberus_track_sets); the "new" inverse
    transform (exponent 0.5, the set's own scale, no clip_soft); natural log, as for Borzoi.
  * 8 among the `replicates` choices (its eight folds) and "astrocytes-plus-sc" among the `cell_type` choices (a
    second astrocyte CAGE set).
  * the backend of a real run, given the tracks score_eg's Borzoi branch would give BorzoiBackend
    (`_borzoi_narrow_tracks`: the readout's, plus the major-TSS set's).
"""
from __future__ import annotations

import registry as R
import score_eg as S
import backend_cerberus as B

_tracks, _strand, _xform = B.cerberus_track_sets()
CERBERUS_META = S.ModelMeta(
    name="cerberus", seq_len=786_432, bin_size=32, n_bins=24_576,
    has_attention=False, scalar_is_squashed=True, transform_generation="new",
    log_base="e", has_strand_column=True,
    tracks=_tracks, track_strand=_strand, transform_constants=_xform)
REQUIREMENTS = (f"calico/baskerville @ {B.BASKERVILLE_COMMIT} (SeqNN) with mamba-ssm 2.3.2.post1 (Triton kernels) and "
                f"the releases/cerberus weights f0c0..f7c0 in the folder CERBERUS_WEIGHTS names; an NVIDIA GPU; "
                "TRITON_F32_DEFAULT=ieee")


def build(theta, device="cuda", fasta=None):
    meta = S.MODEL_META["cerberus"]
    rho = S.resolve(theta, meta)
    return B.CerberusBackend(meta, theta, rho, device=device, narrow_tracks=S._borzoi_narrow_tracks(theta, meta, rho))


R.register_model(CERBERUS_META, REQUIREMENTS, build, replicates=(B.N_FOLDS,))
R.extend_choices("cell_type", "astrocytes-plus-sc")
