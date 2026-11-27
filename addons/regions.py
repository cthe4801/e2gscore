"""
regions.py -- the decoder regions a tiled gradient decodes a readout over (the lean AlphaGenome backend and
backend_ntv3 plan theirs here), and the gate that checks a tiled gradient's torch gene scalar against score_eg's.

A U-Net decoder output depends on its input only within the decoder's receptive field (762 bp for AlphaGenome), and
the heads are position-wise, so a readout needs the decoder only over regions that hold its positions, each run on
its own with a halo of at least that field: every value at a readout position is then the full decoder's.
"""
from __future__ import annotations

import numpy as np

ALIGN = 128               # the coarsest stride of both U-Nets: region bounds fall on its grid
DEC_HALO = 2048           # bp each side of a region's interior; above the decoder's receptive field
MAX_REGION = 1 << 14      # longest interior, which bounds one region's activations


def _down(v, m=ALIGN):
    return (v // m) * m


def _up(v, m=ALIGN):
    return -(-v // m) * m


def plan_regions(pos, L, dec_halo=DEC_HALO, max_region=MAX_REGION):
    """Sorted window positions -> decoder regions (a, b, lo, hi, positions). The interior [lo, hi) is 128-aligned,
    holds the positions and spans at most max_region bp from its first; [a, b) adds dec_halo each side, clipped to
    [0, L). A gap wider than 2 * dec_halo starts a new region, since the two halos would not meet."""
    pos = np.asarray(pos, dtype=np.int64)
    step = np.diff(pos)
    if (step < 0).any():
        raise ValueError("plan_regions needs sorted positions")
    if max_region < 1:
        raise ValueError("plan_regions needs max_region >= 1")
    gap = np.flatnonzero(step > 2 * dec_halo) + 1                   # first index after each wide gap
    out, i, n = [], 0, len(pos)
    while i < n:                                                     # one step per region, not per position
        k = np.searchsorted(gap, i, side="right")
        j = min(int(gap[k]) if k < gap.size else n, int(np.searchsorted(pos, pos[i] + max_region))) - 1
        lo, hi = _down(int(pos[i])), _up(int(pos[j]) + 1)
        out.append((max(0, lo - dec_halo), min(L, hi + dec_halo), lo, hi, pos[i:j + 1]))
        i = j + 1
    return out


def scalar_gate(backend, scalar_fn, bins, y, u_t):
    """Check the gene scalar u_t that the torch mirror differentiated against scalar_fn, the numpy specification, on
    the readout rows y (one per sorted bin): a wrong track, strand mask or log raises here instead of scoring. Sets
    the backend's _last_u and _last_T (the frame agreement gate reads T) and gate_worst."""
    from backend_alphagenome import SCALAR_GATE_RTOL
    y_probe = np.zeros((backend.meta.n_bins, y.shape[1]), dtype=np.float64)
    y_probe[bins] = y
    u_np = float(scalar_fn(y_probe))
    if not np.isfinite(u_np):
        raise ValueError("the gene scalar is not finite on the reference sequence")
    backend._last_u = u_np
    lin = getattr(scalar_fn, "linear", None)
    backend._last_T = float(lin(y_probe)) if lin is not None else float("nan")
    rel = abs(u_t - u_np) / max(1.0, abs(u_np))
    backend.gate_worst = max(backend.gate_worst, rel)
    if not rel <= SCALAR_GATE_RTOL:
        raise RuntimeError(f"torch gene scalar {u_t!r} vs GENE-SCALAR {u_np!r}, rel {rel:.3e}")
