"""
flashzoi_register.py -- registers `model: flashzoi`, a second implementation of Borzoi (registry.register_model).

Flashzoi changes only Borzoi's attention module (backend_flashzoi), so every geometry and track fact is Borzoi's:
MODEL_META["flashzoi"] is BORZOI_META renamed and shares its track dicts, so a track set registered on either model
(addons/astrocytes.py) is a set of both. A real run gets FlashzoiBackend with the tracks score_eg's Borzoi branch gives
BorzoiBackend (`_borzoi_narrow_tracks`: the readout's, plus the major-TSS set's), and installs from Borzoi's
requirements file. A model with metadata of its own registers as addons/ntv3_register.py and
tests/test_example_backend.py do.
"""
from __future__ import annotations

import dataclasses

import registry as R
import score_eg as S

REQUIREMENTS = ("borzoi-pytorch 0.5.1 with johahi/flashzoi-replicate-0..3 at backend_flashzoi.FLASHZOI_REVISIONS; "
                "attention evaluated in fp32 by backend_flashzoi.FlashzoiAttentionFP32 (flash_attn not needed)")


def build(theta, device="cuda", fasta=None):
    import backend_flashzoi
    meta = S.MODEL_META["flashzoi"]
    rho = S.resolve(theta, meta)
    return backend_flashzoi.FlashzoiBackend(meta, theta, rho, device=device,
                                            narrow_tracks=S._borzoi_narrow_tracks(theta, meta, rho))


def packages_hint(model, exc):
    """The missing-package message names requirements-<model>.txt; Flashzoi's is Borzoi's."""
    return _packages_hint("borzoi" if model == "flashzoi" else model, exc)


R.register_model(dataclasses.replace(S.BORZOI_META, name="flashzoi"), REQUIREMENTS, build)
_packages_hint = R.wrap("_packages_hint", packages_hint)
