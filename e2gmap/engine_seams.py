"""
engine_seams.py -- what the enhancer-gene map needs from the engine and the released engine does not have, attached at
import. Nothing in score_eg.py or backend_alphagenome.py is edited, and nothing that exists is replaced: each name is
checked to be absent before it is added.

score_eg gains
    gene_from_annotation   the Gene of one annotated gene, built as load_screen builds a screen gene
    ENH_WIDTH, ENH_AGG     the element-activity rule on the 128 bp heads: the mean over the 3 bins (384 bp) centred
    enh_span_bins          on the bin that holds the element midpoint
    enh_aggregate

AlphaGenomeBackend gains
    gathered_embeddings    the forward pass up to the 1 bp embeddings at the readout positions (and the 128 bp
                           embeddings): the released `_gathered_readout`, run with its head step skipped
    head_at                any head at gathered embeddings: at 1 bp the released `_sliced_head` for the requested head
                           and tracks, at 128 bp `_head128_at`
    _head128_at            a 128 bp head at gathered embeddings
    set_checkpointing      activation checkpoints on or off
    scalar_gradients       every readout of a gene from one forward pass, then one backward pass per readout
"""
from __future__ import annotations

import os
import sys
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, os.path.join(ROOT, "addons"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import score_eg as S                                    # noqa: E402
import backend_alphagenome as BA                        # noqa: E402  (torch is imported by the backend's __init__)


# ---- score_eg ------------------------------------------------------------------------------------------------------
def gene_from_annotation(key: str, d: Dict[str, Any], spans: Dict[str, Any], gencode: str,
                         chrom: Optional[str] = None, provided_tss: Optional[int] = None,
                         anchor_tss: Optional[int] = None) -> S.Gene:
    """The Gene for one annotated gene. `d` is its record in `_load_gencode_defs(gencode)` (with `_gid` = the record's
    stripped id when the key is a symbol), `spans` is `_load_exon_spans(...)`.

    For a screen gene, pass the screen table's chrom and TSS: the result equals the Gene `load_screen` builds. A gene
    without a screen row takes the record's chrom and its 5' end (`<gencode>_5p`) as `provided_tss`, which is the
    distance reference only: the map's readouts read the exon union and the TSS set, never `provided_tss`.
    """
    if provided_tss is None:
        provided_tss = d.get(f"{gencode}_5p")
        if provided_tss is None:
            raise S.ConfigError(f"{key}: GENCODE {gencode} record has no {gencode}_5p; pass provided_tss")
    # load_screen's own constructor, given the screen row's two fields, so the two cannot drift apart
    return S._gene_from_row(key, {"chrom": d["chrom"] if chrom is None else chrom, "tss": provided_tss}, d, spans,
                            anchor_tss, gencode)


ENH_WIDTH: int = 384                   # bp, centred on the element midpoint
ENH_AGG: str = "mean"                  # "mean" | "sum" over the span's native output bins


def enh_span_bins(mid: int, length: int, bin_size: int, crop_bins: int, n_bins: int,
                  width: int) -> Optional[Tuple[int, int]]:
    """Output-grid bins [lo, hi) covering the `width` bp span centred on window position `mid`.

    k = width // bin_size bins, centred on the bin that CONTAINS the midpoint (3 bins at 128 bp, 12 at 32 bp); for even
    k the extra bin falls on the right. Phase-independent: an interval [mid-192, mid+192) snapped by overlap would cover
    3 or 4 bins depending on where mid sits in its bin. None if the midpoint is outside the window or any bin is outside
    the predicted region.
    """
    if mid < 0 or mid >= length:
        return None
    k = max(1, width // bin_size)
    i0 = mid // bin_size - crop_bins
    lo = i0 - (k - 1) // 2
    hi = lo + k
    if lo < 0 or hi > n_bins:
        return None
    return lo, hi


def enh_aggregate(pred: np.ndarray, spans: Sequence[Tuple[int, int, int]], length: int,
                  bin_size: int, crop_bins: int, n_bins: int, width: int,
                  agg: str) -> np.ndarray:
    """(n_spans, n_tracks): each span's `agg` ("mean" | "sum") over its bins of `pred`
    (n_bins, n_tracks); NaN rows where `enh_span_bins` returns None."""
    out = np.full((len(spans), pred.shape[1]), np.nan, dtype=np.float64)
    for j, (_lo, _hi, mid) in enumerate(spans):
        b = enh_span_bins(mid, length, bin_size, crop_bins, n_bins, width)
        if b is None:
            continue
        blk = np.asarray(pred[b[0]:b[1]], dtype=np.float64)
        out[j] = blk.mean(axis=0) if agg == "mean" else blk.sum(axis=0)
    return out


# ---- AlphaGenomeBackend --------------------------------------------------------------------------------------------
def _no_head(emb_ncl, bins):
    """Stands in for `_sliced_head` inside `_gathered_readout`, which calls it as `_sliced_head(emb1, None)`: returns
    the 1 bp embeddings unchanged."""
    if bins is not None:
        raise RuntimeError("_gathered_readout called its head with positions; gathered_embeddings expects None")
    return emb_ncl


def gathered_embeddings(self, x_t, bins, offload_skips: Optional[bool] = None, with_128: bool = False):
    """The model forward up to the 1 bp embeddings at `bins`, (B, 1536, n). With `with_128`, returns (1 bp embeddings,
    128 bp embeddings (B, 3072, 8192)) for the 128 bp heads.

    This runs the released `_gathered_readout` itself -- encoder, tower, 128 bp embedder, the decoder over the crop, the
    1 bp embedder at `bins` -- with the instance's `_sliced_head` shadowed by a function that returns its input, so the
    forward pass stops at the 1 bp embeddings. The 128 bp embeddings are the output of `model.embedder_128bp` in that
    same call, taken by a forward hook (which returns None, so it changes nothing). Both are removed before returning.
    """
    got = {}
    hook = None
    if with_128:
        hook = self.model.embedder_128bp.register_forward_hook(
            lambda module, args, output: got.__setitem__("emb128", output))
    self._sliced_head = _no_head                       # an instance attribute: shadows the class method
    try:
        emb1 = self._gathered_readout(x_t, bins, offload_skips)
    finally:
        del self._sliced_head
        if hook is not None:
            hook.remove()
    if with_128:
        if "emb128" not in got:
            raise RuntimeError("embedder_128bp did not run in _gathered_readout")
        return emb1, got["emb128"]
    return emb1


def head_at(self, emb, head_name: str, cols, resolution: int = 1):
    """Any head at gathered embeddings, for the absolute track indices `cols` (long tensor on the device) ->
    (n, len(cols)), experimental scale. Resolution 1: `emb` is (B, 1536, n) 1 bp embeddings, and this is the released
    `_sliced_head` run with `head_name` and `_cols` set to the requested head and tracks for the call. Resolution 128:
    `emb` is (B, 3072, n) 128 bp embeddings and this is `_head128_at`. Both are exact for the same reasons (position-wise,
    per channel)."""
    if resolution == 1:
        saved = (self.head_name, self._cols)
        self.head_name, self._cols = head_name, cols
        try:
            return self._sliced_head(emb, None)
        finally:
            self.head_name, self._cols = saved
    if resolution == 128:
        return self._head128_at(head_name, cols, emb)
    raise S.ConfigError(f"head_at: resolution {resolution} is not 1 or 128")


def _head128_at(self, name, cols, e):
    """One 128 bp genome-track head at gathered embeddings `e` (B, 3072, n) -> (n, n_tracks):
    conv1x1 -> softplus x softplus(residual_scale) -> predictions_scaling (experimental scale per 128 bp bin)."""
    torch = self._torch
    from alphagenome_pytorch.heads import predictions_scaling
    head = self.model.heads[name]
    conv = head.convs["128"]
    w = conv.weight[0] if cols is None else conv.weight[0].index_select(0, cols)
    b = conv.bias[0] if cols is None else conv.bias[0].index_select(0, cols)
    pred = torch.einsum("bcs,oc->bos", e.float(), w.float()) + b.float().view(1, -1, 1)
    sc = head.residual_scales["128"][0]
    sc = sc if cols is None else sc.index_select(0, cols)
    pred = torch.nn.functional.softplus(pred) * torch.nn.functional.softplus(
        sc.float().view(1, -1, 1))
    tm = head.track_means[0]
    tm = tm if cols is None else tm.index_select(0, cols)
    pred = predictions_scaling(pred, track_means=tm.float().view(1, -1), resolution=128,
                               apply_squashing=head.apply_squashing, channels_last=False)
    return pred[0].transpose(0, 1)


def set_checkpointing(self, on: bool) -> None:
    """Activation checkpoints on or off in the encoder, the tower and the decoder."""
    for mod in (self.model.encoder, self.model.tower, self.model.decoder):
        mod.gradient_checkpointing = bool(on)


def scalar_gradients(self, x: np.ndarray, readouts, consume, after_forward=None):
    """One forward pass to the union of all readout positions, then one backward pass for each readout.

    readouts: sequence of (bins, head_name, cols): sorted unique 1 bp positions, a 1 bp head, and absolute track
        indices of that head. Readout r is u_r = log2(sum over bins of the mean over cols + FROZEN_PSEUDOCOUNT +
        LOG_EPS), the scalar `scalar_gradient` differentiates for track_agg mean, bin_agg sum and log_scalar. Each
        head runs once, at the union of its readouts' positions and columns.
    consume(r, u_r, grad_r): called after the backward pass of readout r, with u_r (float) and the input
        gradient (L, 4) fp32 on the device. Each call gets a new tensor.
    after_forward(emb128): optional; called once after the forward pass, under no_grad, with the detached 128 bp
        embeddings (B, 3072, 8192), for 128 bp heads (for example at elements).
    Returns {head_name: (positions, cols, predictions)}: each head's union of positions and columns (int64) and
        its detached predictions (positions x cols, fp32, on the device), for the piece signals.
    """
    torch = self._torch
    dev = self.device
    if not readouts:
        raise S.ConfigError("scalar_gradients needs at least one readout")
    pos: Dict[str, Any] = {}
    cols: Dict[str, Any] = {}
    for bins, head, c in readouts:
        pos.setdefault(head, []).append(np.asarray(bins, dtype=np.int64))
        cols.setdefault(head, []).append(np.asarray(c, dtype=np.int64))
    pos = {h: np.unique(np.concatenate(v)) for h, v in pos.items()}
    cols = {h: np.unique(np.concatenate(v)) for h, v in cols.items()}
    union = np.unique(np.concatenate(list(pos.values())))
    xg = self._put(x).requires_grad_(True)
    with self._offload(), self._autocast():
        emb1, emb128 = self.gathered_embeddings(xg, torch.as_tensor(union, device=dev), with_128=True)
        ys = {h: self.head_at(emb1.index_select(2, torch.as_tensor(np.searchsorted(union, p), device=dev)), h,
                              torch.as_tensor(cols[h], device=dev)) for h, p in pos.items()}
    if after_forward is not None:
        with torch.no_grad():
            after_forward(emb128.detach())
    del emb1, emb128
    us = []
    for bins, head, c in readouts:
        bins, c = np.asarray(bins, dtype=np.int64), np.asarray(c, dtype=np.int64)
        if (np.diff(bins) <= 0).any() or (np.diff(c) <= 0).any():
            raise S.ConfigError("scalar_gradients: readout positions and columns must be sorted and unique")
        rows, cc = np.searchsorted(pos[head], bins), np.searchsorted(cols[head], c)
        total = ys[head].index_select(0, torch.as_tensor(rows, device=dev)).index_select(
            1, torch.as_tensor(cc, device=dev)).mean(dim=1).sum()
        us.append(torch.log2(total + S.FROZEN_PSEUDOCOUNT + S.LOG_EPS))
    if self.reclaim_before_backward:
        torch.cuda.empty_cache()                            # as scalar_gradient, before the first backward
    for r, u in enumerate(us):
        g = torch.autograd.grad(u, xg, retain_graph=r < len(us) - 1)[0][0]
        u_r = float(u.detach())
        if not (np.isfinite(u_r) and bool(torch.isfinite(g).all())):
            raise FloatingPointError(f"non-finite readout or gradient for readout {r}")
        consume(r, u_r, g)
    self.n_gradient += len(us)
    return {h: (pos[h], cols[h], ys[h].detach()) for h in pos}


# ---- attach --------------------------------------------------------------------------------------------------------
SCORE_EG_NAMES = dict(gene_from_annotation=gene_from_annotation, ENH_WIDTH=ENH_WIDTH, ENH_AGG=ENH_AGG,
                      enh_span_bins=enh_span_bins, enh_aggregate=enh_aggregate)
BACKEND_NAMES = dict(gathered_embeddings=gathered_embeddings, head_at=head_at, _head128_at=_head128_at,
                     set_checkpointing=set_checkpointing, scalar_gradients=scalar_gradients)
#: The backend attributes the methods above read, all set by the released AlphaGenomeBackend.__init__ or defined on it.
BACKEND_USES = ("_torch", "device", "model", "head_name", "_cols", "reclaim_before_backward", "n_gradient")
BACKEND_METHODS_USED = ("_gathered_readout", "_sliced_head", "_put", "_offload", "_autocast")


def attach() -> None:
    """Add the names above to score_eg and AlphaGenomeBackend, once; refuse if any of them exists already."""
    if getattr(S, "_E2GMAP_SEAMS", False):
        return
    for name in SCORE_EG_NAMES:
        if hasattr(S, name):
            raise RuntimeError(f"score_eg.{name} exists already: engine_seams only adds names")
    for name in BACKEND_NAMES:
        if hasattr(BA.AlphaGenomeBackend, name):
            raise RuntimeError(f"AlphaGenomeBackend.{name} exists already: engine_seams only adds names")
    missing = [m for m in BACKEND_METHODS_USED if not callable(getattr(BA.AlphaGenomeBackend, m, None))]
    if missing:
        raise RuntimeError(f"AlphaGenomeBackend has no {missing}: the seams are built on them")
    for name, value in SCORE_EG_NAMES.items():
        setattr(S, name, value)
    for name, value in BACKEND_NAMES.items():
        setattr(BA.AlphaGenomeBackend, name, value)
    S._E2GMAP_SEAMS = True


attach()
