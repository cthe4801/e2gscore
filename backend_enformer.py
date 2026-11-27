"""
backend_enformer.py -- Enformer for `score_eg.py`, through `enformer-pytorch` (EleutherAI/enformer-official-rough).

    forward(x, replicate)              (196,608, 4) one-hot -> (896, 5,313) predictions, float32
    scalar_gradient(x, replicate, fn)  -> (196,608, 4) d fn(forward(x)) / dx, raw (not gradient x input)
    attention(x, replicate, how)       -> (1,536, 1,536) attention, mean over heads and layers, float32
    provenance()                       -> what ran, for the run manifest

Frames: output bin b (128 bp) is input bin b + 320 (`ENFORMER_META.crop_bins`); attention runs before the crop, on the
1,536 input bins. Columns are the head's own track indices, as `ENFORMER_META.tracks` names them. `replicate` is 1
(or the engine's ENSEMBLE, the same thing): there is one checkpoint. Precision: fp32 with TF32 off
(`backends_shared.pin_fp32`); dU/dy in float64.

Easy to get silently wrong, so each is asserted:

1. Attention is on the 1,536-bin input grid, not the 896 output bins: the output grid would shift every enhancer by
   the 40,960 bp crop and raise nothing.
2. `enformer-pytorch` keeps the attention weights in a local variable that no forward hook can reach, so
   `_patched_attention` re-runs the upstream body with one added statement, patched per instance.
3. `use_tf_gamma` changes the attention. The package's module-level `from_pretrained` turns it on for this checkpoint
   (TensorFlow's gamma values, the closer match to the released weights); `Enformer.from_pretrained` leaves it off.
   This backend uses the module-level helper.
"""

from __future__ import annotations

import math
import os
import types
from typing import Any, Callable

import numpy as np

import score_eg as S
from backends_shared import pin_fp32

# Read once, when CUDA's caching allocator starts. The backward pass cycles through large short-lived buffers in the
# conv tower; expandable segments let the allocator grow one region instead of failing on fragmentation.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

CHECKPOINT = "EleutherAI/enformer-official-rough"
#: The Hugging Face commit of each checkpoint, so that every machine loads the same bytes.
REVISIONS = {CHECKPOINT: "affe5713ae9017460706a44108289b13c5fee16c"}


def _patched_attention(self, x):
    """Upstream `Attention.forward` (pure einsum and softmax, no fused kernel) plus the one statement that keeps the
    head-averaged attention."""
    from einops import rearrange
    from torch import einsum
    from enformer_pytorch.modeling_enformer import (get_positional_embed,
                                                    relative_shift)

    n, h, device = x.shape[-2], self.heads, x.device
    q, k, v = self.to_q(x), self.to_k(x), self.to_v(x)
    q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=h),
                  (q, k, v))
    q = q * self.scale
    content_logits = einsum("b h i d, b h j d -> b h i j",
                            q + self.rel_content_bias, k)
    positions = get_positional_embed(n, self.num_rel_pos_features, device,
                                     use_tf_gamma=self.use_tf_gamma,
                                     dtype=self.to_rel_k.weight.dtype)
    positions = self.pos_dropout(positions)
    rel_k = self.to_rel_k(positions)
    rel_k = rearrange(rel_k, "n (h d) -> h n d", h=h)
    rel_logits = einsum("b h i d, h j d -> b h i j",
                        q + self.rel_pos_bias, rel_k)
    rel_logits = relative_shift(rel_logits)
    logits = content_logits + rel_logits
    attn = logits.softmax(dim=-1)

    # The addition. Averaging over heads here keeps one (n, n) matrix per layer, 9.4 MB, not 75 MB.
    if getattr(self, "_collect_attention", False):
        self._attn_head_mean = (
            attn.detach().mean(dim=1)[0].float().cpu().numpy())

    attn = self.attn_dropout(attn)
    out = einsum("b h i j, b h j d -> b h i d", attn, v)
    out = rearrange(out, "b h n d -> b n (h d)")
    return self.to_out(out)


class EnformerBackend(S.Backend):
    """Enformer via `enformer-pytorch`: one checkpoint, so `replicate` is 1."""

    def __init__(self, meta, device: str = "cuda", target_length: int = 896,
                 use_tf_gamma: bool = True, checkpoint: str = CHECKPOINT,
                 checkpoint_trunk: bool = True):
        import torch
        from enformer_pytorch import from_pretrained
        from enformer_pytorch.modeling_enformer import Attention

        self.meta = meta
        self.device = device
        self.checkpoint = checkpoint
        self.use_tf_gamma = use_tf_gamma
        self._torch = torch
        # Before the model reaches the device, so no kernel is chosen under TF32.
        self._precision = pin_fp32(torch, device)
        self.revision = REVISIONS.get(checkpoint)

        model = from_pretrained(checkpoint, use_tf_gamma=use_tf_gamma,
                                target_length=target_length,
                                revision=self.revision or "main")
        # Training mode would randomise every score (dropout 0.4, attention dropout 0.05, BatchNorm in the tower).
        self.model = model.eval().to(device)
        self._attn_modules = [m for m in self.model.modules()
                              if isinstance(m, Attention)]
        if not self._attn_modules:
            raise RuntimeError(
                "no Attention modules found; the package layout changed")
        for m in self._attn_modules:
            m.forward = types.MethodType(_patched_attention, m)
            m._collect_attention = False

        for m in self._attn_modules:
            assert getattr(m, "use_tf_gamma", None) == use_tf_gamma, \
                "use_tf_gamma did not propagate to the Attention modules"

        self.checkpoint_trunk = checkpoint_trunk
        if checkpoint_trunk:
            self._install_deep_checkpointing()
        # dU/dy counts and the worst audit error, for provenance().
        self._dudy_analytic = 0
        self._dudy_numeric = 0
        self._dudy_gate_worst = 0.0
        self._dudy_rng = np.random.RandomState(0)

    def _install_deep_checkpointing(self):
        """Recompute the stem and the conv tower in the backward pass, not only the transformer.

        The package's `trunk_checkpointed` wraps only the transformer, the cheap third of the trunk, so it leaves the
        peak unchanged; the stem's Conv1d over 196,608 bp and the six conv-tower blocks dominate it. About 1.4x the
        compute buys a peak that fits a small card. The package runs this trunk whenever `use_checkpointing` is set,
        forward passes included; under `torch.no_grad()` each checkpoint simply calls its function, so their numbers
        are unchanged.
        """
        from torch.utils.checkpoint import checkpoint, checkpoint_sequential
        from einops import rearrange

        def deep_trunk(self, x):
            x = rearrange(x, "b n d -> b d n")
            x = checkpoint(lambda t: self.stem(t), x, use_reentrant=False)
            for blk in self.conv_tower:
                x = checkpoint(lambda t, b=blk: b(t), x, use_reentrant=False)
            x = rearrange(x, "b d n -> b n d")
            x = checkpoint_sequential(self.transformer,
                                      len(self.transformer), x,
                                      use_reentrant=False)
            x = self.crop_final(x)
            x = self.final_pointwise(x)
            return x

        self.model.trunk_checkpointed = types.MethodType(deep_trunk,
                                                        self.model)
        self.model.use_checkpointing = True

    # ---------------------------------------------------------- helpers
    def _tensor(self, x: np.ndarray):
        t = self._torch.from_numpy(np.ascontiguousarray(x)).float()
        # `Enformer.forward` discards its own `x.to(self.device)`, so the caller moves the tensor.
        return t.to(self.device)

    @staticmethod
    def _check_replicate(replicate: Any) -> None:
        if replicate not in (1, "1", "ENSEMBLE"):
            raise ValueError(
                f"Enformer is a single checkpoint; replicate={replicate!r}")

    def _predict(self, t):
        out = self.model(t[None, ...])
        y = out["human"] if isinstance(out, dict) else out
        return y[0]

    # ------------------------------------------------ Backend interface
    def forward(self, x: np.ndarray, replicate: Any) -> np.ndarray:
        """One-hot (L, 4) -> (896, 5313) predictions."""
        self._check_replicate(replicate)
        with self._torch.no_grad():
            y = self._predict(self._tensor(x))
        y = y.float().cpu().numpy()
        assert y.shape[0] == self.meta.n_bins, \
            f"expected {self.meta.n_bins} output bins, got {y.shape[0]}"
        return y

    def attention(self, x: np.ndarray, replicate: Any, how: str) -> np.ndarray:
        """Attention averaged over every head and every layer (Avsec 2021's `mean-heads-layers`), on the 1,536-bin
        input grid."""
        self._check_replicate(replicate)
        if how != "mean-heads-layers":
            raise ValueError(
                f"attention_aggregation={how!r} is not implementable "
                "through this interface: `Backend.attention` returns one "
                "matrix, so a per-layer or per-head choice would need a "
                "layer/head index parameter that PARAMS does not define. "
                "Avsec 2021 uses mean-heads-layers.")
        for m in self._attn_modules:
            m._collect_attention = True
            m._attn_head_mean = None
        try:
            with self._torch.no_grad():
                self._predict(self._tensor(x))
            mats = [m._attn_head_mean for m in self._attn_modules]
            if any(a is None for a in mats):
                raise RuntimeError(
                    "the attention patch did not fire on every layer")
            A = np.mean(np.stack(mats, axis=0), axis=0)   # mean over layers
        finally:
            for m in self._attn_modules:
                m._collect_attention = False
                m._attn_head_mean = None
        n_tokens = self.meta.seq_len // self.meta.bin_size
        assert A.shape == (n_tokens, n_tokens), \
            ("attention must be on the uncropped token grid "
             f"({n_tokens}); got {A.shape}. The 896-bin grid would shift "
             "every enhancer offset by the crop width.")
        return A

    def scalar_gradient(
            self, x: np.ndarray, replicate: Any,
            scalar_fn: Callable[[np.ndarray], float]) -> np.ndarray:
        """d scalar_fn(forward(x)) / dx, as (L, 4).

        `scalar_fn` is numpy, so this is a vector-Jacobian product: dU/dy on the entries the scalar reads
        (`scalar_fn.bins` x `scalar_fn.tracks`, six for the K562 CAGE readout), formed from `scalar_fn` itself by
        `_dUdy_exact`, then one backward pass for dy/dx. Enformer's readouts are small enough that the scalar needs no
        second implementation in torch.
        """
        self._check_replicate(replicate)
        torch = self._torch
        t = self._tensor(x).requires_grad_(True)
        y = self._predict(t)
        y_np = y.detach().float().cpu().numpy()
        # The readout as differentiated (u) and un-logged (T); the frame agreement gate reads T.
        self._last_u = float(scalar_fn(y_np))
        lin = getattr(scalar_fn, "linear", None)
        self._last_T = float(lin(y_np)) if lin is not None else float("nan")
        if not np.isfinite(self._last_u):
            raise ValueError(
                "the gene scalar is not finite on the reference sequence")

        bins = list(getattr(scalar_fn, "bins", range(y_np.shape[0])))
        tracks = list(getattr(scalar_fn, "tracks", range(y_np.shape[1])))
        dUdy = self._dUdy_exact(y_np, bins, tracks, scalar_fn)
        g, = torch.autograd.grad(
            y, t,
            grad_outputs=torch.from_numpy(dUdy).to(y.device).to(y.dtype))
        return g.detach().float().cpu().numpy()

    def _dUdy_exact(self, y_np: np.ndarray, bins, tracks,
                    scalar_fn) -> np.ndarray:
        """dU/dy on the readout block, in float64: in closed form where the scalar allows, else by central differences.

        Float64 because a float32 sum resolves a step of 1e-4 only to about one ulp: on two K562 CAGE tracks near 150
        the derivative 0.5 of a mean would read 0.46 to 0.53, and on the 638-track `cell_type: all` readout most
        entries would read exactly zero.

        The closed form applies when `scalar_fn.ops` declares a linear-then-log scalar (a sum or mean over tracks, no
        un-squashing; Enformer's `transform_generation` is "none"): d_total * w_t on every entry, with w_t = 1 (sum)
        or 1/n_tracks (mean), and d_total = 1, or 1 / (arg * ln base) under `log_scalar`. Two audits run on every
        call: GATE-VALUE compares the closed-form U with `scalar_fn` to 1e-9, and GATE-DERIV compares four random
        entries with float64 central differences through `scalar_fn` to 1e-6. Any other scalar (max, the
        multi-assay sum of logs, per-track), or `SCORE_EG_ENF_DUDY=numeric`, takes central differences throughout.
        """
        ops = getattr(scalar_fn, "ops", None)
        mode = os.environ.get("SCORE_EG_ENF_DUDY", "analytic").lower()
        y64 = np.asarray(y_np, dtype=np.float64)
        dUdy = np.zeros(y_np.shape, dtype=np.float64)
        closed = (mode != "numeric" and ops is not None
                  and not ops.get("multi") and not ops.get("per_track")
                  and ops.get("track_agg") in ("sum", "mean")
                  and (not ops.get("inverse_transform")
                       or ops.get("transform_generation") == "none"))
        if not closed:
            self._dudy_numeric += 1
            h = 1e-4
            # One scratch buffer, perturbed in place and restored: `cell_type: all` loops 1,914 times.
            scratch = y64.copy()
            for b in bins:
                for k in tracks:
                    orig = scratch[b, k]
                    scratch[b, k] = orig + h
                    up = scalar_fn(scratch)
                    scratch[b, k] = orig - h
                    dn = scalar_fn(scratch)
                    scratch[b, k] = orig
                    dUdy[b, k] = (up - dn) / (2.0 * h)
            return dUdy.astype(np.float32)
        # ---- closed form
        w_t = 1.0 if ops["track_agg"] == "sum" else 1.0 / len(tracks)
        total = float(y64[np.ix_(bins, tracks)].sum() * w_t)
        if ops["log_scalar"]:
            arg = total + float(ops["pseudocount"]) + float(ops["eps"])
            if arg <= 0.0:
                raise ValueError("the gene scalar's log argument is not "
                                 "positive on the reference sequence")
            if ops["log_base"] == "2":
                u_mine, d_total = math.log(arg, 2), 1.0 / (arg * math.log(2.0))
            else:
                u_mine, d_total = math.log(arg), 1.0 / arg
        else:
            u_mine, d_total = total, 1.0
        u_spec = float(scalar_fn(y64))
        rel = abs(u_mine - u_spec) / max(1.0, abs(u_spec))
        self._dudy_gate_worst = max(self._dudy_gate_worst, rel)
        if not rel <= 1e-9:
            raise AssertionError(
                "GATE-VALUE (backend_enformer dU/dy): the closed-form gene "
                "scalar disagrees with score_eg.gene_scalar_fn: "
                f"mine={u_mine!r} spec={u_spec!r} rel={rel:.3e}. The ops "
                "advertised on the closure do not describe the reduction "
                "it performs.")
        val = d_total * w_t
        dUdy[np.ix_(bins, tracks)] = val
        # GATE-DERIV. The step moves the scalar's argument a by 1e-4 of itself: a fixed step would fail small
        # readouts (the central difference of log(a) is off by (w_t * h / a)^2 / 3) and large ones (round-off). It
        # stays within half the distance to -1, below which un-squashing clamps a prediction.
        n_ent = len(bins) * len(tracks)
        a = arg if ops["log_scalar"] else max(abs(total), 1.0)
        h = 1e-4 * a / w_t
        scratch = y64.copy()
        for f in self._dudy_rng.choice(n_ent, size=min(4, n_ent),
                                       replace=False):
            b, k = bins[int(f) // len(tracks)], tracks[int(f) % len(tracks)]
            orig = scratch[b, k]
            hk = min(h, 0.5 * (1.0 + orig))
            scratch[b, k] = orig + hk
            up = scalar_fn(scratch)
            scratch[b, k] = orig - hk
            dn = scalar_fn(scratch)
            scratch[b, k] = orig
            num = (up - dn) / (2.0 * hk)
            drel = abs(num - val) / max(abs(val), 1e-300)
            self._dudy_gate_worst = max(self._dudy_gate_worst, drel)
            if not drel <= 1e-6:
                raise AssertionError(
                    "GATE-DERIV (backend_enformer dU/dy): the closed form "
                    "disagrees with a float64 central difference of "
                    f"score_eg.gene_scalar_fn at (bin={b}, track={k}): "
                    f"analytic={val:.6e} numeric={num:.6e} rel={drel:.3e}.")
        self._dudy_analytic += 1
        return dUdy.astype(np.float32)

    # ------------------------------------------------------- provenance
    def provenance(self) -> dict:
        """What ran, for the run manifest."""
        return {"backend": "enformer-pytorch", "checkpoint": self.checkpoint,
                "revision": self.revision,
                "use_tf_gamma": self.use_tf_gamma, "device": self.device,
                "precision": self._precision,
                "dudy": {"mode": os.environ.get("SCORE_EG_ENF_DUDY",
                                                "analytic").lower(),
                         "closed_form_calls": self._dudy_analytic,
                         "numeric_calls": self._dudy_numeric,
                         "gate_worst_rel": self._dudy_gate_worst,
                         "precision": "float64"},
                "checkpoint_trunk": self.checkpoint_trunk,
                "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
                "target_length": self.meta.n_bins,
                "attention_grid": self.meta.seq_len // self.meta.bin_size}
