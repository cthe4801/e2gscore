"""
backend_borzoi.py -- Borzoi for `score_eg.py`, through `borzoi-pytorch` (johahi/borzoi-replicate-0 to -3).

    forward(x, replicate)              (524,288, 4) one-hot -> (16,352, 7,611) predictions, float64 (see 5)
    scalar_gradient(x, replicate, fn)  -> (524,288, 4) d fn(forward(x)) / dx, raw (not gradient x input)
    attention(x, replicate, how)       -> (4,096, 4,096) attention, mean over heads and layers, float32
    provenance()                       -> what ran, for the run manifest

Frames: output bin b (32 bp) is input bin b + 16 (`BORZOI_META.crop_bins`); attention runs before the crop, on 4,096
tokens of 128 bp, so input bin i is token i // 4. Columns are the head's own track indices. `replicate` 1 to 4
selects a checkpoint. Precision: fp32 with TF32 off (`backends_shared.pin_fp32`); dU/dy from a float64 torch mirror of
the gene scalar.

Easy to get silently wrong, so each is asserted or derived:

1. The crop is 16,352 bins, not the 6,144 everyone quotes: the released CRISPRi runs use params_pred.json, which
   crops 16 bins. `borzoi-pytorch` defaults to 6,144, which would put every exon bin 5,104 bins from where the paper
   reads it, so this backend turns that off and checks `model.crop.target_length`.
2. `checkpoint_sequential` is unsafe on `res_tower`: Borzoi reuses one MaxPool1d for all four pools and
   `named_children()` deduplicates it, so fewer segments would run the tower without three of its pools.
   `_install_checkpointing` iterates the Sequential, which does not deduplicate, one (conv, pool) pair per segment.
3. The transformer needs the reentrant checkpoint (`fast_relative_shift` is a `torch.vmap`, which the saved-tensor
   hooks of `use_reentrant=False` break), and that one refuses `autograd.grad(..., inputs)`. So the trunk is
   differentiated with `autograd.backward` and the gradient read off `t.grad`.
4. The gene scalar is mirrored in torch (`_gene_scalar_torch`), so autograd gives dU/dy over thousands of exon
   entries in one pass. A second implementation of the scalar is audited on every call against `fn`: GATE-VALUE (the
   value, to 1e-9) and GATE-DERIV (sampled derivatives, to 1e-3). A setting the mirror lacks raises.
5. `forward` computes only the tracks the backend was built for (`narrow_tracks`); the rest stay NaN, which fails the
   finite check where a zero would pass as a plausible prediction. Its array is a view of one buffer that the next
   call overwrites: copy it to keep it.
"""

from __future__ import annotations

import os

# Read once, when CUDA's caching allocator starts. The conv tower cycles through 0.5-0.7 GB short-lived buffers;
# expandable segments let the allocator grow one region instead of failing on fragmentation.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import types
from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np

import score_eg as S
from backends_shared import pin_fp32

#: The four replicates the released benchmark scores (data fold 3, replicates 0-3), in order: `replicate` 1 to 4
#: indexes this tuple.
CHECKPOINTS = ("johahi/borzoi-replicate-0", "johahi/borzoi-replicate-1",
               "johahi/borzoi-replicate-2", "johahi/borzoi-replicate-3")
#: The Hugging Face commit of each checkpoint, so that every machine loads the same bytes.
REVISIONS = {"johahi/borzoi-replicate-0": "521db103372769581b8d1d616e6a3b496da490c5",
             "johahi/borzoi-replicate-1": "ad05f7a1c7d5b033149e4bd68620c4b54c557b2d",
             "johahi/borzoi-replicate-2": "871a31b59e976b17a11d1f221b0907b0c593a57a",
             "johahi/borzoi-replicate-3": "da3b900237f3914cf36859ff455cd63f5a7ecc9c"}


# ---- the torch mirror of the gene scalar -----------------------------

def _unsquash_torch(z, scale: float, exponent: float,
                    clip_soft: Optional[float], generation: str):
    """`score_eg.unsquash` in torch (that one takes a `Resolved` and numpy); GATE-VALUE compares the two."""
    import torch
    if generation == "old":              # y/scale, unclip, ^(1/exponent)
        z = z / scale
        if clip_soft is not None:
            z = torch.where(z > clip_soft, (z - clip_soft) ** 2 + clip_soft, z)
        return torch.clamp(z, min=0.0) ** (1.0 / exponent)
    if generation == "new":
        if clip_soft is not None:
            z = torch.where(z > clip_soft,
                            (z - clip_soft + 1) ** 2 + clip_soft - 1, z)
        z = -1.0 + torch.clamp(z + 1.0, min=0.0) ** (1.0 / exponent)
        return z / scale
    raise NotImplementedError(f"transform_generation={generation!r}")


def _reduce_torch(a, dim: int, op: str):
    """Mirror of `score_eg._reduce_axis`."""
    if op == "sum":
        return a.sum(dim=dim)
    if op == "mean":
        return a.mean(dim=dim)
    if op == "max":
        return a.max(dim=dim).values
    raise NotImplementedError(
        f"reduction {op!r} is not mirrored in backend_borzoi")


def _patched_attention(self, x):
    """Upstream `Attention.forward` (pure einsum and softmax, no fused kernel) plus the one statement that keeps the
    head-averaged attention. It differs from `backend_enformer._patched_attention` only where the packages do."""
    from einops import rearrange
    from torch import einsum
    from borzoi_pytorch.pytorch_borzoi_transformer import (
        get_positional_embed, fast_relative_shift)

    n, h, device = x.shape[-2], self.heads, x.device
    if self.positions is None:
        self.positions = get_positional_embed(
            n, 4096, self.num_rel_pos_features, self.to_v.weight.device)
    q, k, v = self.to_q(x), self.to_k(x), self.to_v(x)
    q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=h),
                  (q, k, v))
    q = q * self.scale
    content_logits = einsum("b h i d, b h j d -> b h i j",
                            q + self.rel_content_bias, k)
    positions = self.pos_dropout(self.positions)
    rel_k = self.to_rel_k(positions)
    rel_k = rearrange(rel_k, "n (h d) -> h n d", h=h)
    rel_logits = fast_relative_shift(q + self.rel_pos_bias, rel_k)
    logits = content_logits + rel_logits
    attn = logits.softmax(dim=-1)

    # The addition. Averaging over heads here keeps one (n, n) matrix per layer, 67 MB, not 537 MB.
    if getattr(self, "_collect_attention", False):
        self._attn_head_mean = (
            attn.detach().mean(dim=1)[0].float().cpu().numpy())

    attn = self.attn_dropout(attn)
    out = einsum("b h i j, b h j d -> b h i d", attn, v)
    out = rearrange(out, "b h n d -> b n (h d)")
    return self.to_out(out)


class BorzoiBackend(S.Backend):
    """Borzoi via `borzoi-pytorch`; `replicate` selects one of four checkpoints.

    One model lives on the device and the other replicates are swapped in as state dicts. The engine changes
    replicate at most four times per gene, so a 0.69 GB copy per swap is cheap beside rebuilding the model from disk,
    and keeping all four on the device would not fit beside a 6.4 GB backward pass on an 8 GB card.
    """

    def __init__(self, meta, theta: Dict[str, Any], rho, device: str = "cuda",
                 checkpoints: Sequence[str] = CHECKPOINTS,
                 checkpoint_trunk: bool = True,
                 narrow_tracks: Optional[Sequence[int]] = None,
                 gate_deriv_samples: int = 4):
        import torch
        from borzoi_pytorch import Borzoi

        self._precision = pin_fp32(torch, device)
        self._log_eps = S.LOG_EPS
        self.meta = meta
        self.theta = theta
        self.rho = rho
        self.device = device
        self.checkpoints = tuple(checkpoints)
        #: The pinned commit of each checkpoint; None for one REVISIONS does not hold (a local directory).
        self.revisions = tuple(REVISIONS.get(c) for c in self.checkpoints)
        self.checkpoint_trunk = checkpoint_trunk
        self.gate_deriv_samples = int(gate_deriv_samples)
        self._torch = torch
        self._gate_rng = np.random.RandomState(0)
        #: Entries GATE-DERIV could not audit (no valid step exists); see `_run_gates`.
        self._gate_deriv_skipped = 0
        self._gate_worst_value = 0.0
        self._gate_worst_deriv = 0.0
        self._gate_checks = 0

        if len(self.checkpoints) < theta["replicates"]:
            raise ValueError(f"replicates={theta['replicates']} but only "
                             f"{len(self.checkpoints)} checkpoints are "
                             f"configured")

        # `return_center_bins_only=False` keeps the 16,352-bin crop (point 1 above).
        model = Borzoi.from_pretrained(
            self.checkpoints[0], revision=self.revisions[0] or "main",
            return_center_bins_only=False)
        got = int(model.crop.target_length)
        if got != meta.n_bins:
            raise RuntimeError(
                f"Borzoi's crop returns {got} bins but ModelMeta declares "
                f"{meta.n_bins}. params_pred.json crops 16 bins (=> 16,352); "
                "params.json crops 5,120 (=> 6,144). The CRISPRi runs used "
                "params_pred.json, so 16,352 is the reproduction's value.")
        # Training mode would randomise every score (dropout, BatchNorm throughout the tower).
        model = model.eval()
        # Frozen weights also save memory: autograd keeps a convolution's input only to form dL/dweight, and those
        # inputs are most of the tower's activations.
        for p in model.parameters():
            p.requires_grad_(False)
        self.model = model.to(device)

        # Attention capture patches one line into each `Attention.forward`. `FlashAttention` (`config.flashed`)
        # never materialises the matrix, so a flashed model refuses `attention` instead.
        from borzoi_pytorch.pytorch_borzoi_transformer import (
            Attention, FlashAttention)
        if any(isinstance(m, FlashAttention) for m in self.model.modules()):
            self._attn_modules = []
            self._attn_note = (
                "this Borzoi was built with flashed=True; FlashAttention "
                "never materialises the attention matrix, so it cannot be "
                "read. Rebuild with flashed=False to score method=attention.")
        else:
            self._attn_modules = [m for m in self.model.modules()
                                  if isinstance(m, Attention)]
            self._attn_note = ""
            if not self._attn_modules:
                raise RuntimeError(
                    "no Attention modules found; the package layout changed")
            for m in self._attn_modules:
                m.forward = types.MethodType(_patched_attention, m)
                m._collect_attention = False

        if checkpoint_trunk:
            self._install_checkpointing()

        # The other replicates, as state dicts, loaded now so that a missing checkpoint fails before the first gene.
        # They live on the host unless `EG_GPU_REPLICATE_CACHE=1`, which keeps them on the device: the same values
        # and the same `copy_`, a 0.69 GB copy per replicate (replicate 1's included) more in device memory, and no
        # host-to-device copy per swap.
        _gpu_cache = os.environ.get("EG_GPU_REPLICATE_CACHE", "") == "1"
        _cache_dev = device if _gpu_cache else "cpu"
        self._replicate_cache_device = str(_cache_dev)
        self._state: Dict[int, Any] = {
            1: {k: v.detach().clone().to(_cache_dev)
                for k, v in self.model.state_dict().items()}}
        for i in range(2, theta["replicates"] + 1):
            m = Borzoi.from_pretrained(
                self.checkpoints[i - 1], revision=self.revisions[i - 1] or "main",
                return_center_bins_only=False)
            self._state[i] = {k: v.detach().to(_cache_dev)
                              for k, v in m.state_dict().items()}
            del m
        self._loaded = 1

        self.n_tracks_total = int(self.model.human_head.out_channels)
        # The columns `forward` computes; every other column stays NaN.
        self._narrow = (tuple(sorted(set(int(t) for t in narrow_tracks)))
                        if narrow_tracks is not None
                        else tuple(range(self.n_tracks_total)))
        if self._narrow and self._narrow[-1] >= self.n_tracks_total:
            raise ValueError(f"track index {self._narrow[-1]} is outside "
                             f"Borzoi's {self.n_tracks_total}-track human "
                             f"head")
        self._narrow_t = torch.as_tensor(self._narrow, dtype=torch.long,
                                         device=device)
        # One reusable (n_tracks, n_bins) float64 buffer, returned transposed, so that the gene scalar's
        # `y[:, tracks]` gathers contiguous rows instead of striding a 996 MB array.
        self._buf = np.full((self.n_tracks_total, meta.n_bins), np.nan,
                            dtype=np.float64)

    # ---- setup -------------------------------------------------------
    def _install_checkpointing(self):
        """Recompute the trunk in the backward pass instead of storing its activations.

        Each convolution is grouped with the pool after it, which halves the stored boundaries of the tower (one
        post-convolution tensor is 638 MB); a forward and backward pass then peaks at 6.4 GB. The transformer uses the
        reentrant checkpoint (point 3 above).
        """
        from torch.utils.checkpoint import checkpoint

        def ck(fn, *a):
            return checkpoint(fn, *a, use_reentrant=False)

        def ckr(fn, *a):
            return checkpoint(fn, *a, use_reentrant=True)

        def segments(seq):
            """(ConvBlock, MaxPool) pairs, by `iter` not `children`."""
            mods = list(iter(seq))                 # not .children(): point 2 above
            out, i = [], 0
            while i < len(mods):
                if (i + 1 < len(mods)
                        and type(mods[i + 1]).__name__ == "MaxPool1d"):
                    out.append((mods[i], mods[i + 1]))
                    i += 2
                else:
                    out.append((mods[i],))
                    i += 1
            return out

        res_segs = segments(self.model.res_tower)
        unet_segs = segments(self.model.unet1)

        def embs(self, x):
            def run(group):
                def f(t):
                    for m in group:
                        t = m(t)
                    return t
                return f

            x = ck(self.conv_dna, x)
            for g in res_segs:
                x = ck(run(g), x)
            x_unet0 = x
            for g in unet_segs:
                x = ck(run(g), x)
            x_unet1 = x
            y = self._max_pool(x_unet1)
            x_unet1 = ck(self.horizontal_conv1, x_unet1)
            x_unet0 = ck(self.horizontal_conv0, x_unet0)
            y = y.permute(0, 2, 1)
            for blk in self.transformer:
                y = ckr(blk, y)
            y = y.permute(0, 2, 1)
            y = ck(self.upsampling_unet1, y)
            # Not `+=`: an in-place add on a checkpointed output breaks the recompute.
            y = y + x_unet1
            y = ck(self.separable1, y)
            y = ck(self.upsampling_unet0, y)
            y = y + x_unet0
            y = ck(self.separable0, y)
            y = self.crop(y.permute(0, 2, 1))
            return y.permute(0, 2, 1)

        self.model.checkpointed_embs = types.MethodType(embs, self.model)

    def _select(self, replicate: Any) -> None:
        r = self._check_replicate(replicate)
        if r == self._loaded:
            return
        self.model.load_state_dict(self._state[r])
        self._loaded = r

    def _check_replicate(self, replicate: Any) -> int:
        if replicate == "ENSEMBLE":
            raise ValueError(
                "replicate_aggregation=ensemble asks this backend for one "
                "averaged model. Linder 2025 averages the four replicates' "
                "FINAL SCORES (borzoi_bench_flowfish_folds.py:236 "
                "`np.array(site_scores).mean(axis=0)`), which is "
                "replicate_aggregation=score-mean.")
        try:
            r = int(replicate)
        except (TypeError, ValueError):
            raise ValueError(f"replicate must be an integer in "
                             f"1..{len(self.checkpoints)}, got {replicate!r}")
        if not (1 <= r <= len(self.checkpoints)):
            raise ValueError(
                f"replicate={r} is outside 1..{len(self.checkpoints)}")
        return r

    # ---- helpers -----------------------------------------------------
    def _tensor(self, x: np.ndarray):
        """(L, 4) one-hot -> (1, 4, L). Borzoi is channels-first."""
        if x.shape != (self.meta.seq_len, 4):
            raise ValueError(f"expected a ({self.meta.seq_len}, 4) one-hot, "
                             f"got {x.shape}")
        t = self._torch.from_numpy(np.ascontiguousarray(x.T, dtype=np.float32))
        return t[None, ...].to(self.device)

    def _embs(self, t):
        m = self.model
        return (m.checkpointed_embs(t)
                if self.checkpoint_trunk and t.requires_grad
                else m.get_embs_after_crop(t))

    def _head(self, e, tracks_t):
        """The head, on whatever bins `e` holds and on the rows `tracks_t` of the 7,611 tracks.

        `final_joined_convs` (BatchNorm, GELU, 1x1 conv) and `human_head` (1x1 conv) act on each bin alone, so slicing
        bins before the head is exact; the gradient then runs the head on a gene's exon bins, not on all 16,352.
        """
        torch = self._torch
        z = self.model.final_joined_convs(e)
        W = self.model.human_head.weight.index_select(0, tracks_t)
        b = self.model.human_head.bias.index_select(0, tracks_t)
        # As Borzoi's own forward does: the head in fp32, outside autocast.
        with torch.amp.autocast("cuda", enabled=False):
            y = self.model.final_softplus(
                torch.nn.functional.conv1d(z.float(), W, b))
        return y

    # ---- Backend interface -------------------------------------------
    def forward(self, x: np.ndarray, replicate: Any) -> np.ndarray:
        """Predictions as (n_bins, n_tracks) = (16352, 7611).

        Only the `narrow_tracks` columns are computed; `make_backend` sets them to every track the gene scalar and
        MAJOR-TSS can read, so a NaN reaching a score means the track resolution changed under the backend. The
        array is a view of a buffer the next call overwrites (one 996 MB allocation less per ISM draw): copy it to
        keep it.
        """
        self._select(replicate)
        torch = self._torch
        with torch.no_grad():
            e = self._embs(self._tensor(x))
            y = self._head(e, self._narrow_t)    # (1, |narrow|, n_bins)
        y = y[0].detach().float().cpu().numpy()
        if not np.isfinite(y).all():
            raise RuntimeError("Borzoi produced a non-finite prediction on "
                               "the requested tracks")
        assert y.shape == (len(self._narrow), self.meta.n_bins), \
            f"head returned {y.shape}, expected " \
            f"{(len(self._narrow), self.meta.n_bins)}"
        self._buf[list(self._narrow), :] = y
        return self._buf.T

    def scalar_gradient(self, x: np.ndarray, replicate: Any,
                        scalar_fn: Callable[[np.ndarray], float]
                        ) -> np.ndarray:
        """d scalar_fn(forward(x)) / dx, as (L, 4): dU/dy from the torch mirror of the gene scalar (point 4 above),
        audited against `scalar_fn` on every call, then one backward pass through the trunk."""
        self._select(replicate)
        torch = self._torch
        bins = tuple(int(b) for b in getattr(scalar_fn, "bins"))
        tracks = tuple(int(t) for t in getattr(scalar_fn, "tracks"))
        if not bins or not tracks:
            raise ValueError(
                "scalar_fn advertises no readout bins or no tracks")
        missing = sorted(set(tracks) - set(self._narrow))
        if missing:
            raise ValueError(
                f"scalar_fn reads tracks {missing[:5]} that this backend was "
                "not built for; narrow_tracks must cover every track "
                "resolve() produces")

        bins_t = torch.as_tensor(bins, dtype=torch.long, device=self.device)
        tracks_t = torch.as_tensor(tracks, dtype=torch.long,
                                   device=self.device)

        t = self._tensor(x).requires_grad_(True)
        e = self._embs(t)
        e = e.index_select(2, bins_t)            # (1, dim, |bins|)
        y = self._head(e, tracks_t)              # (1, |tracks|, |bins|)
        y_sub = y[0].transpose(0, 1).double()    # (|bins|, |tracks|)

        U = self._gene_scalar_torch(y_sub, getattr(scalar_fn, "xform", None))
        if not torch.isfinite(U):
            raise ValueError(
                "the gene scalar is not finite on the reference sequence")

        # `autograd.grad` is allowed here: the path from U to y_sub crosses no reentrant checkpoint.
        dUdy, = torch.autograd.grad(U, y_sub, retain_graph=True)

        self._run_gates(scalar_fn, bins, tracks, y_sub, U, dUdy)

        # The trunk crosses a reentrant checkpoint: backward, never grad(..., inputs=t) (point 3 above).
        torch.autograd.backward(y_sub, dUdy)
        g = t.grad
        if g is None:
            raise RuntimeError("no gradient reached the input tensor")
        g = g[0].transpose(0, 1).detach().float().cpu().numpy()   # (L, 4)
        if not np.isfinite(g).all():
            raise RuntimeError("Borzoi produced a non-finite input gradient")
        return g

    # ---- the mirrored scalar -----------------------------------------
    def _gene_scalar_torch(self, y_sub, xform=None):
        """GENE-SCALAR (A.2 4-15) on the sliced block: the strand mask and the readout bins already chose its rows
        and columns, so what is left is the inverse transform, the reduction over tracks, then over bins, and the
        logarithm."""
        import torch
        theta, rho = self.theta, self.rho
        # `xform` carries the constants of the readout being differentiated, which can be another track set's.
        scale, exponent, clip_soft = xform if xform is not None else (
            rho.scale, rho.exponent, rho.clip_soft)
        z = y_sub
        if theta["inverse_transform"]:                                # A.2 5-7
            z = _unsquash_torch(z, scale, exponent, clip_soft,
                                rho.meta.transform_generation)
        per_bin = _reduce_torch(z, dim=1, op=theta["track_agg"])      # A.2 8
        # `bin_agg` is frozen at "sum" (score_eg.FROZEN_BIN_AGG).
        total = _reduce_torch(per_bin, dim=0, op="sum")               # A.2 12
        if not theta["log_scalar"]:                                   # A.2 15
            return total
        # `pseudocount` is frozen at 0.0 (score_eg.FROZEN_PSEUDOCOUNT), so only LOG_EPS is added.
        arg = total + self._log_eps                                   # A.2 14
        if rho.meta.log_base == "2":
            return torch.log2(arg)
        if rho.meta.log_base == "e":
            return torch.log(arg)
        raise NotImplementedError(f"log_base={rho.meta.log_base!r}")

    def _run_gates(self, scalar_fn, bins, tracks, y_sub, U, dUdy) -> None:
        """GATE-VALUE and GATE-DERIV: the torch mirror against `scalar_fn`, the specification, on the same float64
        numbers. `scalar_fn` indexes the full output shape, so the block is written into the NaN-filled `forward`
        buffer and cleared again; the NaN entries reduce only into bins the scalar never reads."""
        yn = y_sub.detach().cpu().numpy()
        Y = self._buf                     # (n_tracks, n_bins), NaN-filled
        rows, cols = list(tracks), list(bins)
        Y[np.ix_(rows, cols)] = yn.T
        try:
            u_spec = float(scalar_fn(Y.T))
            self._last_u = u_spec
            lin = getattr(scalar_fn, "linear", None)
            self._last_T = float(lin(Y.T)) if lin is not None else float("nan")
            u_mine = float(U.detach().cpu())
            rel = abs(u_mine - u_spec) / max(1.0, abs(u_spec))
            self._gate_worst_value = max(self._gate_worst_value, rel)
            if not (rel <= 1e-9):
                raise AssertionError(
                    "GATE-VALUE failed: the torch mirror of GENE-SCALAR "
                    "disagrees with score_eg.gene_scalar_fn.  "
                    f"mine={u_mine!r} spec={u_spec!r} rel={rel:.3e}.\n"
                    "  backend_borzoi._gene_scalar_torch has drifted from "
                    "score_eg §A.2, or a parameter it does not mirror was "
                    "set.")

            k = min(self.gate_deriv_samples, yn.size)
            if k > 0:
                dmine = dUdy.detach().cpu().numpy()
                # Sample the entries that determine U, by their share |y * dU/dy|. Most exon bins predict y ~ 1e-4,
                # where no step works in float64: the third derivative of y^(4/3) needs a step small relative to y,
                # while the entry's ~1e-10 share of U needs a large one to clear round-off. The entries that carry U
                # are also where a wrong derivative would change a score.
                share = np.abs(yn * dmine)
                smax = float(share.max()) if share.size else 0.0
                elig = (np.flatnonzero(share.ravel() >= 1e-3 * smax)
                        if smax > 0 else np.array([]))
                if elig.size:
                    flat = self._gate_rng.choice(
                        elig, size=min(k, elig.size), replace=False)
                    dfloor = 1e-6 * float(np.abs(dmine).max())
                    for f in flat:
                        i, j = int(f) // yn.shape[1], int(f) % yn.shape[1]
                        b, tr = cols[i], rows[j]
                        v = yn[i, j]
                        # A relative step, floored at 1e-6. Below |y| = 10h no step is both valid and above
                        # round-off, so such an entry is counted as skipped (provenance) rather than tested.
                        h = 1e-6 * max(abs(float(v)), 1.0)
                        if abs(float(v)) < 10.0 * h:
                            self._gate_deriv_skipped += 1
                            continue
                        Y[tr, b] = v + h
                        up = float(scalar_fn(Y.T))
                        Y[tr, b] = v - h
                        dn = float(scalar_fn(Y.T))
                        Y[tr, b] = v
                        num = (up - dn) / (2.0 * h)
                        ana = float(dmine[i, j])
                        scale = max(abs(num), abs(ana), 1e-12)
                        rel = abs(num - ana) / scale
                        self._gate_worst_deriv = max(
                            self._gate_worst_deriv, rel)
                        if not (abs(num - ana) <= 1e-3 * abs(ana) + dfloor):
                            raise AssertionError(
                                "GATE-DERIV failed: autograd's dU/dy "
                                "disagrees with a central difference of "
                                "score_eg.gene_scalar_fn at "
                                f"(bin={b}, track={tr}).\n"
                                f"  autograd={ana:.6e} numeric={num:.6e} "
                                f"rel={rel:.3e} y={float(v):.6e} "
                                f"share={float(share[i, j]) / smax:.3e} "
                                "of max\n"
                                "  Before loosening this: sweep h and check "
                                "whether the error CONVERGES. A converging "
                                "error is conditioning; a constant one is a "
                                "bug in backend_borzoi._gene_scalar_torch.")
            self._gate_checks += 1
        finally:
            # Leave the buffer NaN-filled for `forward`.
            Y[np.ix_(rows, cols)] = np.nan

    #: The transformer runs at the U-Net bottleneck, two 2x upsamplings below the 32 bp output: tokens are 128 bp,
    #: so input bin i is token i // 4.
    ATTENTION_UPSAMPLE_FACTOR = 4

    def attention(self, x: np.ndarray, replicate: Any, how: str) -> np.ndarray:
        """Attention averaged over all heads and layers, on the 4,096 tokens of 128 bp before the crop. The U-Net's
        skips bypass the transformer, so this is a partial account of enhancer-to-gene flow (`Backend.attention`).
        Not reached by a run: validate refuses method=attention on 128 bp tokens until a token-to-bin mapping exists."""
        if not self._attn_modules:
            raise ValueError(
                f"attention is unavailable on this backend: {self._attn_note}")
        if how != "mean-heads-layers":
            raise ValueError(
                f"attention_aggregation={how!r} is not implementable through "
                "this interface: `Backend.attention` returns one matrix, so a "
                "per-layer or per-head choice would need a layer/head index "
                "parameter that PARAMS does not define.")
        self._select(replicate)
        for m in self._attn_modules:
            m._collect_attention = True
            m._attn_head_mean = None
        try:
            # The trunk fires the patched modules; its embeddings are discarded.
            with self._torch.no_grad():
                self._embs(self._tensor(x))
            mats = [m._attn_head_mean for m in self._attn_modules]
            if any(a is None for a in mats):
                raise RuntimeError(
                    "the attention patch did not fire on every layer")
            A = np.mean(np.stack(mats, axis=0), axis=0)   # over layers
        finally:
            for m in self._attn_modules:
                m._collect_attention = False
                m._attn_head_mean = None
        n_tok = ((self.meta.seq_len // self.meta.bin_size)
                 // self.ATTENTION_UPSAMPLE_FACTOR)
        assert A.shape == (n_tok, n_tok), \
            (f"attention must be on the uncropped 128 bp token grid "
             f"({n_tok}); got {A.shape}. A different grid would shift every "
             f"enhancer offset.")
        return A

    # ---- provenance --------------------------------------------------
    def provenance(self) -> dict:
        """What ran, for the manifest."""
        n = self.theta["replicates"]
        revisions = list(self.revisions[:n])
        return {"backend": "borzoi-pytorch",
                "checkpoints": list(self.checkpoints[:n]),
                # Only when REVISIONS pins every checkpoint: a subclass that loads local snapshot directories
                # (Flashzoi) records their commits itself.
                **({"revisions": revisions} if all(revisions) else {}),
                "device": self.device,
                "checkpoint_trunk": self.checkpoint_trunk,
                "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
                # TF32: the defaults found and the pin (`backends_shared.pin_fp32`)
                "precision": self._precision,
                "n_bins": self.meta.n_bins,
                "crop_bins": self.meta.crop_bins,
                "crop_source":
                    "params_pred.json Cropping1D=16 (NOT params.json 5120)",
                "narrow_tracks": list(self._narrow),
                "gate_calls": self._gate_checks,
                "gate_worst_value_rel": self._gate_worst_value,
                "gate_worst_deriv_rel": self._gate_worst_deriv,
                # entries GATE-DERIV could not audit (|y| < 10h)
                "gate_deriv_skipped": self._gate_deriv_skipped,
                "gate_deriv_samples": self.gate_deriv_samples}
