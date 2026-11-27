"""
backend_alphagenome_lean.py -- AlphaGenome input gradients in a few GB: the same gradient, computed in two phases.

The parent's full-window backward needs a large card or host offload. This path fits an 8 GB card, and on a
40-100 GiB card it is the faster route for the ~1% of genes whose readout needs a long decoder crop (where the parent
offloads to the host, ~32 s per gene): measured 3.1x faster on those genes, with scores within 3.7e-6 of the score
scale and every ranking unchanged. `LeanAlphaGenomeBackend` subclasses the AlphaGenome backend and decides PER GENE.

THE GRADIENT IS THE SAME FUNCTION OF THE SAME WEIGHTS, in fp32 with TF32 off. Only where intermediate values live
changes (the chain rule split at the encoder output, applied tile by tile to the port's own modules):

  A  no-grad: the conv encoder over the 1 Mb window in 64 kb tiles with 2 kb halos (encoder receptive field
     <= 640 bp, so each tile's interior is exact) -> the 128 bp trunk input over the whole window, and the U-Net
     skips only around the readout positions (decoder regions of <= 16 kb, 2 kb halo; decoder RF 762 bp);
  B  grad w.r.t. those cached encoder outputs: the transformer tower (every block checkpointed, attention computed
     in query chunks from the small 512 x 512 bias, each chunk checkpointed, so the 8 x 8,192 x 8,192 logits are
     never held), the 128 bp embedder, each decoder region (checkpointed), the 1 bp embedder and the sliced head at
     the readout positions, the gene scalar exactly as the parent forms it;
  C  input gradient: the encoder re-run tile by tile (16 kb + 2 kb halos) WITH grad, each tile's exact outputs
     contracted with B's cotangents and back-propagated to the tile's one-hot; every encoder output belongs to one
     tile's interior, so the summed tile gradients are exactly dU/dx (the chain rule, regrouped).

The parent's per-call gates hold here too: the torch gene scalar is checked against `scalar_fn` (the numpy
specification) on every gene (regions.scalar_gate), and a non-finite gradient raises.

MODE  SCORE_EG_AG_GRAD = auto (default) | lean | full
  auto: a CUDA card with < 40 GiB -> lean for every gene; a card with 40-100 GiB -> lean for genes whose decoder
        crop exceeds SCORE_EG_AG_AUTO_MAX_CROP_BP (262,144 bp here, the threshold it was tested at, unless the
        environment sets another), the parent's path for the rest; larger cards and CPU -> the parent's path for
        every gene. SCORE_EG_AG_LONG_CROP=lean|offload overrides the long-gene choice. Pair it with
        SCORE_EG_AG_OFFLOAD=auto: the rest of the genes then run with no host offload.
SIZES  SCORE_EG_AG_LEAN_* (tiles, halos, region length, query chunk) change only how the work is split. A halo below
       its receptive field, or a tile or halo off the 128 bp grid, would change the gradient, and a region length
       below 1 bp holds no position: all are refused at import.
"""
from __future__ import annotations

import math
import os
from typing import Any, Callable

import numpy as np

import registry as R
import score_eg as S
from backend_alphagenome import AlphaGenomeBackend
from regions import ALIGN, plan_regions, scalar_gate

TILE_A = int(os.environ.get("SCORE_EG_AG_LEAN_TILE_A", str(1 << 16)))      # no-grad encoder tile
TILE_C = int(os.environ.get("SCORE_EG_AG_LEAN_TILE_C", str(1 << 14)))      # grad encoder tile
ENC_HALO = int(os.environ.get("SCORE_EG_AG_LEAN_ENC_HALO", "2048"))        # >= encoder RF (640 bp)
DEC_HALO = int(os.environ.get("SCORE_EG_AG_LEAN_DEC_HALO", "2048"))        # >= decoder RF (762 bp)
MAX_REGION = int(os.environ.get("SCORE_EG_AG_LEAN_MAX_REGION", str(1 << 14)))
Q_CHUNK = int(os.environ.get("SCORE_EG_AG_LEAN_Q_CHUNK", "1024"))          # attention query chunk
SMALL_GPU_GIB = float(os.environ.get("SCORE_EG_AG_LEAN_SMALL_GPU_GIB", "40"))
LARGE_GPU_GIB = float(os.environ.get("SCORE_EG_AG_LEAN_LARGE_GPU_GIB", "100"))  # larger cards keep the full path
TESTED_LONG_CROP_BP = 262_144                                               # the threshold it was tested at
for _name, _v, _least in (("TILE_A", TILE_A, ALIGN), ("TILE_C", TILE_C, ALIGN), ("ENC_HALO", ENC_HALO, 640),
                          ("DEC_HALO", DEC_HALO, 762)):
    if _v < _least or _v % ALIGN:
        raise S.ConfigError(f"SCORE_EG_AG_LEAN_{_name}={_v}: needs a multiple of {ALIGN} of at least {_least} bp, "
                            "or the tiled gradient is no longer the full one")
if MAX_REGION < 1:
    raise S.ConfigError(f"SCORE_EG_AG_LEAN_MAX_REGION={MAX_REGION}: a decoder region needs at least 1 bp")


def default_long_crop(total_gib) -> str:
    """Long genes: lean on a 40-100 GiB card (tested), else the parent's path; the environment overrides."""
    env = os.environ.get("SCORE_EG_AG_LONG_CROP")
    if env:
        return env.lower()
    return "lean" if total_gib is not None and SMALL_GPU_GIB <= total_gib < LARGE_GPU_GIB else "offload"


class LeanAlphaGenomeBackend(AlphaGenomeBackend):
    """`AlphaGenomeBackend` that takes the lean path where the mode says so (module docstring)."""

    def __init__(self, meta, theta, **kw):
        super().__init__(meta, theta, **kw)
        torch = self._torch
        self.grad_mode = os.environ.get("SCORE_EG_AG_GRAD", "auto").lower()
        if self.grad_mode not in ("auto", "lean", "full"):
            raise S.ConfigError(f"SCORE_EG_AG_GRAD={self.grad_mode!r}: use auto, lean or full")
        self.small_gpu = False
        total = None
        if str(self.device).startswith("cuda") and torch.cuda.is_available():
            total = torch.cuda.get_device_properties(torch.device(self.device)).total_memory / 2 ** 30
            self.small_gpu = total < SMALL_GPU_GIB
        self.long_crop = default_long_crop(total)
        if self.long_crop not in ("lean", "offload"):
            raise S.ConfigError(f"SCORE_EG_AG_LONG_CROP={self.long_crop!r}: use lean or offload")
        if self.long_crop == "lean" and "SCORE_EG_AG_AUTO_MAX_CROP_BP" not in os.environ:
            self.auto_max_crop_bp = TESTED_LONG_CROP_BP
        # for the manifest; per process, as ism_fast.STATS: a sharded run's merged manifest holds one shard's counts
        self._lean_stats = {"lean_genes": 0, "full_genes": 0, "lean_regions": 0}

    # ------------------------------------------------------------------ dispatch
    def _crop_bp(self, bins) -> int:
        """The length of the decoder crop the parent's path runs for these readout bins."""
        b_lo, b_hi = int(min(bins)), int(max(bins)) + 1
        return (min(self.meta.seq_len, -(-(b_hi + self.crop_halo_bp) // 128) * 128)
                - max(0, b_lo - self.crop_halo_bp) // 128 * 128)

    def use_lean(self, bins) -> bool:
        """This gene's path, by MODE (module docstring)."""
        if self.grad_mode == "lean":
            return True
        if self.grad_mode == "full":
            return False
        if self.small_gpu:
            return True
        return self.long_crop == "lean" and self._crop_bp(bins) > self.auto_max_crop_bp

    def scalar_gradient(self, x: np.ndarray, replicate: Any,
                        scalar_fn: Callable[[np.ndarray], float]) -> np.ndarray:
        bins = list(getattr(scalar_fn, "bins", ()))
        if not bins:
            raise S.ConfigError("gene_scalar_fn advertised no readout bins")
        if not self.use_lean(bins):
            self._lean_stats["full_genes"] += 1
            return super().scalar_gradient(x, replicate, scalar_fn)
        self._lean_stats["lean_genes"] += 1
        return self._lean_scalar_gradient(x, replicate, scalar_fn)

    # ------------------------------------------------------------------ the lean gradient
    def _encode(self, x_np_slice):
        m = self.model
        t = self._torch.from_numpy(np.ascontiguousarray(x_np_slice, dtype=np.float32)).unsqueeze(0).to(self.device)
        return m.encoder(m.dtype_policy.cast_to_compute(t))

    def _phase_a(self, x, regions):
        """No-grad tiled encoder: trunk input (1, C, L/128) and per-region skips {level: (1, C_l, (b-a)/level)}."""
        torch, L = self._torch, self.meta.seq_len
        trunk_in, skips = None, [None] * len(regions)
        for s in range(0, L, TILE_A):
            e = min(L, s + TILE_A)
            u, v = max(0, s - ENC_HALO), min(L, e + ENC_HALO)
            with torch.no_grad(), self._autocast():
                tr, inter = self._encode(x[u:v])
            if trunk_in is None:
                trunk_in = torch.empty(1, tr.shape[1], L // ALIGN, device=self.device, dtype=tr.dtype)
                skips = [{k: torch.empty(1, t.shape[1], (r[1] - r[0]) // int(k.rsplit("_", 1)[1]),
                                         device=self.device, dtype=t.dtype) for k, t in inter.items()}
                         for r in regions]
            trunk_in[:, :, s // ALIGN:e // ALIGN] = tr[:, :, (s - u) // ALIGN:(e - u) // ALIGN]
            for (a, b, _lo, _hi, _p), buf in zip(regions, skips):
                lo, hi = max(a, s), min(b, e)
                if lo >= hi:
                    continue
                for k, t in inter.items():
                    lv = int(k.rsplit("_", 1)[1])
                    buf[k][:, :, (lo - a) // lv:(hi - a) // lv] = t[:, :, (lo - u) // lv:(hi - u) // lv]
            del tr, inter
        return trunk_in, skips

    def _mha_chunked(self, mha, x, hb, cdt):
        """`attention.MHABlock.forward`, with the logits formed per query chunk from the un-repeated bias."""
        torch = self._torch
        from torch.utils.checkpoint import checkpoint
        from alphagenome_pytorch.attention import apply_rope
        B, Sq, D = x.shape
        x = x.to(cdt)
        h = mha.norm(x)
        q = mha.norm_q(mha.q_proj(h).view(B, Sq, 8, 128))
        k = mha.norm_k(mha.k_proj(h).view(B, Sq, 1, 128))
        v = mha.norm_v(mha.v_proj(h).view(B, Sq, 1, 192))
        q = apply_rope(q, inplace=True)
        k = apply_rope(k, inplace=True)
        q_t, k_t, v_t = q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3)

        def chunk(qc, kt, vt, hbc):
            att = torch.matmul(qc, kt.transpose(-2, -1)).float()
            att = att / math.sqrt(128.0)
            bias = hbc.repeat_interleave(16, dim=1).repeat_interleave(16, dim=2).permute(0, 3, 1, 2)
            att = att + bias.float()
            att = torch.tanh(att / 5.0) * 5.0
            w = mha.attn_softmax(att)
            return torch.matmul(w.to(cdt), vt).float()

        c = max(16, Q_CHUNK // 16 * 16)
        ys = [checkpoint(chunk, q_t[:, :, i:i + c], k_t, v_t, hb[:, i // 16:(i + c) // 16], use_reentrant=False)
              for i in range(0, Sq, c)]
        y = torch.cat(ys, dim=2).to(cdt)
        y = y.permute(0, 2, 1, 3).reshape(B, Sq, -1)
        y = mha.linear_embedding(y)
        return mha.final_norm(y)

    def _lean_block(self, block, x, pair_x, cdt):
        """`TransformerTower._forward_block` with `_mha_chunked`; AttentionBiasBlock up to (not incl.) its repeat."""
        import torch.nn.functional as F
        if block["pair_update"] is not None:
            pair_x = block["pair_update"](x, pair_x, compute_dtype=cdt)
        ab = block["attn_bias"]
        hb = ab.proj(F.gelu(ab.norm(pair_x)))                       # (B, s, s, 8)
        x = x + self._mha_chunked(block["mha"], x, hb, cdt)
        x = x + block["mlp"](x)
        return x, pair_x

    def _lean_tower(self, x, cdt):
        from torch.utils.checkpoint import checkpoint
        pair_x = None
        for block in self.model.tower.blocks:
            x, pair_x = checkpoint(self._lean_block, block, x, pair_x, cdt, use_reentrant=False)
        return x, pair_x

    def _lean_scalar_gradient(self, x, replicate, scalar_fn):
        """The phases A, B and C of the module docstring: dU/dx as (L, 4), raw, as the parent's scalar_gradient."""
        self._check_replicate(replicate)
        torch, m, oi = self._torch, self.model, self._org
        from torch.utils.checkpoint import checkpoint
        L = self.meta.seq_len
        bins = np.asarray(sorted(set(int(b) for b in getattr(scalar_fn, "bins"))), dtype=np.int64)
        kept = list(getattr(scalar_fn, "tracks", ()))
        if not kept:
            raise S.ConfigError("the strand mask removed every track")
        tt = self._theta_scalar
        n_tracks = len(self.meta.tracks[self.key])
        wv = np.zeros(n_tracks, dtype=np.float32)
        wv[kept] = (1.0 / len(kept)) if tt["track_agg"] == "mean" else 1.0
        wt = torch.as_tensor(wv, device=self.device)
        regions = plan_regions(bins, L, DEC_HALO, MAX_REGION)
        self._lean_stats["lean_regions"] += len(regions)

        # ---- A: cached encoder outputs (no grad)
        trunk_in, skips = self._phase_a(x, regions)

        # ---- B: gradient w.r.t. the encoder outputs
        cdt = m.dtype_policy.compute_dtype
        t_in = trunk_in.detach().clone().requires_grad_(True)
        sk = [{k: t.detach().clone().requires_grad_(True) for k, t in buf.items()} for buf in skips]
        with self._autocast():
            tr = t_in.transpose(1, 2) + m.organism_embed(oi).unsqueeze(1)
            tr, _pair = self._lean_tower(tr, cdt)
            tr_ncl = tr.transpose(1, 2)
            emb128 = m.embedder_128bp(tr_ncl, oi, channels_last=False)
            ys = []
            for (a, b, _lo, _hi, pos), buf in zip(regions, sk):
                keys = list(buf)

                def dec(trc, *tensors, keys=keys, a=a, pos=pos):
                    d = m.decoder(trc, dict(zip(keys, tensors)))
                    return d.index_select(2, torch.as_tensor(pos - a, dtype=torch.long, device=self.device))
                z = checkpoint(dec, tr_ncl[:, :, a // ALIGN:b // ALIGN], *[buf[k] for k in keys], use_reentrant=False)
                s128 = emb128.index_select(2, torch.as_tensor(pos // ALIGN, dtype=torch.long, device=self.device))
                e1 = m.embedder_1bp(z, oi, skip_x=s128, channels_last=False)
                ys.append(self._sliced_head(e1, None))                # (n_r, T)
            y = torch.cat(ys, dim=0)                                  # rows in `bins` order (regions are sorted)
        per_bin = (y * wt.unsqueeze(0)).sum(dim=1)                    # A.2 8
        total = per_bin.sum() if tt["bin_agg"] == "sum" else per_bin.mean()
        if tt["log_scalar"]:
            arg = total + tt["pseudocount"] + S.LOG_EPS
            u = torch.log2(arg) if tt["log_base"] == "2" else torch.log(arg)
        else:
            u = total
        leaves = [t_in] + [t for buf in sk for t in buf.values()]
        grads = torch.autograd.grad(u, leaves, allow_unused=True)
        g_trunk, it = grads[0], iter(grads[1:])
        g_sk = [{k: next(it) for k in buf} for buf in sk]
        y_np = y.detach().float().cpu().numpy()
        u_t = float(u.detach())
        del y, per_bin, total, u, tr, tr_ncl, emb128, leaves, grads, sk, skips, t_in

        # ---- C: input gradient, tile by tile
        g = np.zeros((L, 4), dtype=np.float32)
        for s in range(0, L, TILE_C):
            e = min(L, s + TILE_C)
            u0, v0 = max(0, s - ENC_HALO), min(L, e + ENC_HALO)
            xt = torch.from_numpy(np.ascontiguousarray(x[u0:v0], dtype=np.float32)).unsqueeze(0).to(self.device)
            xt.requires_grad_(True)
            with torch.enable_grad(), self._autocast():
                trc, inter = m.encoder(m.dtype_policy.cast_to_compute(xt))
                dot = (trc[:, :, (s - u0) // ALIGN:(e - u0) // ALIGN].float()
                       * g_trunk[:, :, s // ALIGN:e // ALIGN].float()).sum()
                for (a, b, _lo, _hi, _p), gbuf in zip(regions, g_sk):
                    lo, hi = max(a, s), min(b, e)
                    if lo >= hi:
                        continue
                    for k, gk in gbuf.items():
                        if gk is None:
                            continue
                        lv = int(k.rsplit("_", 1)[1])
                        dot = dot + (inter[k][:, :, (lo - u0) // lv:(hi - u0) // lv].float()
                                     * gk[:, :, (lo - a) // lv:(hi - a) // lv].float()).sum()
            gx, = torch.autograd.grad(dot, xt)
            g[u0:v0] += gx[0].float().cpu().numpy()
            del trc, inter, dot, gx, xt

        # ---- the parent's gates
        if not np.isfinite(g).all():
            raise RuntimeError(f"non-finite lean gradient: {(~np.isfinite(g)).sum():,} entries")
        scalar_gate(self, scalar_fn, bins, y_np, u_t)
        self.n_gradient += 1
        return g

    def provenance(self) -> dict:
        p = super().provenance()
        p["lean_gradients"] = {"mode": self.grad_mode, "long_crop": self.long_crop, "small_gpu": self.small_gpu,
                               "tile_a": TILE_A, "tile_c": TILE_C, "enc_halo": ENC_HALO, "dec_halo": DEC_HALO,
                               "max_region": MAX_REGION, "q_chunk": Q_CHUNK, **self._lean_stats}
        return p


def build(theta, device="cuda", fasta=None):
    return LeanAlphaGenomeBackend(S.MODEL_META["alphagenome"], theta, device=device, fasta=fasta)


def install() -> None:
    """Real AlphaGenome runs build LeanAlphaGenomeBackend. Idempotent. With SCORE_EG_AG_GRAD unset on a card of 100 GiB
    or more, or on CPU, with SCORE_EG_AG_LONG_CROP unset, every gene takes the parent's path."""
    R.register_backend("alphagenome", build)
