"""
backend_flashzoi.py -- Flashzoi for `score_eg.py`: Borzoi's backend with Flashzoi's weights, in fp32.

Flashzoi (johahi/flashzoi-replicate-0..3) is Borzoi with ONE architectural change. `borzoi-pytorch`
builds both from the same `Borzoi` class; its config flag `flashed` swaps only the attention module of
the 8 transformer layers:

    Borzoi    `Attention`       Enformer-style relative positional encodings, 8 heads, key 64 / value 192
    Flashzoi  `FlashAttention`  flash_attn's `MHA`: rotary positions (first 128 of 192 head dims, base
                                20,000, non-interleaved), 8 query heads sharing 4 key/value heads, qkv and
                                out projections with bias, softmax scale 192**-0.5, non-causal

Every other module (conv tower, U-Net, crop, joined convs, 7,611-track human head) and the track table
(`borzoi_pytorch/precomputed/targets.txt`, with its per-track un-squash constants) are the same. Each
Flashzoi replicate k was trained on from Borzoi replicate k (Flashzoi paper, Bioinformatics 2025,
PMC12457734), so the four replicates keep Borzoi's fold structure.

So this backend IS `backend_borzoi.BorzoiBackend` -- its points 1-5 (the 16,352-bin crop, grouped
checkpointing, the reentrant transformer checkpoint, the gated torch mirror of GENE-SCALAR, the NaN-filled
narrow forward), replicate swapping, TF32 pinned off -- with two differences:

1. **Checkpoints.** The four Flashzoi replicates at pinned Hugging Face revisions (`FLASHZOI_REVISIONS`):
   the Hugging Face cache's snapshot of the pinned revision when it holds both files (HF_HOME and
   HF_HUB_CACHE apply), else that revision is downloaded, so every machine loads the same bytes, which
   `_check_loaded` then compares with the tensors loaded.

2. **Attention in fp32, without flash_attn.** `FlashAttention.__init__` imports `flash_attn`, which is
   fp16/bf16-only and needs Ampere or newer. E2GScore computes gradients in fp32, so the module is
   replaced, for the duration of model construction only, by `FlashzoiAttentionFP32`: the same function
   written in plain torch, with flash_attn's own parameter names (`mha.Wqkv`, `mha.out_proj`) so the
   checkpoint loads into it unchanged. It follows flash_attn's reference (non-fused) path line for line:
   GQA by repeating each key/value head over its query group (`repeat "... hkv d -> ... (hkv g) d"`),
   rotary applied to q and k only, cos/sin from fp32 positions. Being an explicit softmax, it is
   differentiable by ordinary autograd and runs on any device.

   Flashzoi's authors run it in mixed precision because FlashAttention-2 requires fp16/bf16; Borzoi was
   evaluated in fp32. Evaluating Flashzoi's weights in fp32 is the more exact computation of the same
   function, and keeps every trunk on one precision policy.

Attention capture (`method: attention`) is not implemented: `IMPLEMENTS` leaves it out, so the engine
refuses it before the cohort is read.

Gates: `tests/test_flashzoi_backend.py` (the attention against an independent fp64 formula, the class
swap restored, registration), and on real weights every gate this backend inherits from backend_borzoi.
"""

from __future__ import annotations

import contextlib
import os
from typing import Any, Dict, Optional, Sequence, Tuple

import backend_borzoi as BB
from backends_shared import file_sha256

#: Hugging Face repos, 1:1 with Borzoi's replicates (score_eg replicate i -> index i-1, as for Borzoi).
FLASHZOI_REPOS: Tuple[str, ...] = tuple(f"johahi/flashzoi-replicate-{k}" for k in range(4))
#: The pinned revision of each repo.
FLASHZOI_REVISIONS: Dict[str, str] = {
    "johahi/flashzoi-replicate-0": "72040fb525d4b9abab21ead1c53b76b6bd8b6d67",
    "johahi/flashzoi-replicate-1": "3e54f34c90e007e6da7ebe7bc83282c2d70bfc18",
    "johahi/flashzoi-replicate-2": "524b05b3d3ed7f9acf28e51fc283f37affc26c28",
    "johahi/flashzoi-replicate-3": "336e45f85cbf0eafe8c8880984f1b561c79a5fe9",
}
#: flash_attn MHA settings that borzoi-pytorch 0.5.1 `FlashAttention` passes (pytorch_borzoi_transformer.py).
ROTARY_DIM = 128
KV_HEAD_DIVISOR = 2          # num_heads_kv = heads // 2


def resolve_checkpoints() -> Tuple[str, ...]:
    """One local snapshot directory per replicate, always of the pinned revision, so `from_pretrained` never
    resolves `main` on its own. A cached snapshot is used only when it holds both files, without a network
    call; otherwise the pinned revision is downloaded."""
    from huggingface_hub import snapshot_download, try_to_load_from_cache
    out = []
    for repo in FLASHZOI_REPOS:
        rev = FLASHZOI_REVISIONS[repo]
        hit = try_to_load_from_cache(repo, "model.safetensors", revision=rev)
        if not (isinstance(hit, str) and isinstance(try_to_load_from_cache(repo, "config.json", revision=rev), str)):
            hit = os.path.join(snapshot_download(repo, revision=rev, allow_patterns=["config.json", "model.safetensors"]),
                               "model.safetensors")
        out.append(os.path.dirname(hit))
    return tuple(out)


_ATTN_CLS = None


def attention_class():
    """`FlashzoiAttentionFP32`, built on first use so this module imports without torch."""
    global _ATTN_CLS
    if _ATTN_CLS is not None:
        return _ATTN_CLS
    import torch
    from torch import nn

    class FlashzoiAttentionFP32(nn.Module):
        """flash_attn `MHA` exactly as borzoi-pytorch's `FlashAttention` configures it, in plain torch.

        Same constructor signature as `FlashAttention` (so `Borzoi.__init__` builds it unchanged) and the
        same parameter names (so `from_pretrained` loads the checkpoint into it unchanged).
        """

        def __init__(self, dim=1536, heads=8, dropout=0.15, pos_dropout=0.15,
                     rotary_emb_base=20000.0, rotary_emb_scale_base=None):
            super().__init__()
            if rotary_emb_scale_base is not None:
                raise NotImplementedError("rotary_emb_scale_base (xPos) is not used by Flashzoi and not mirrored")
            if dim % heads or heads % KV_HEAD_DIVISOR:
                raise ValueError(f"dim={dim}, heads={heads} do not give whole heads / kv groups")
            self.heads = heads
            self.heads_kv = heads // KV_HEAD_DIVISOR
            self.head_dim = dim // heads
            if ROTARY_DIM > self.head_dim or ROTARY_DIM % 2:
                raise ValueError(f"rotary dim {ROTARY_DIM} does not fit head dim {self.head_dim}")
            self.softmax_scale = (dim / heads) ** -0.5            # FlashAttention passes it explicitly
            self.dropout_p = float(dropout)                       # attention dropout; identity under eval()
            self.mha = nn.Module()                                # parameter names = flash_attn's MHA
            self.mha.Wqkv = nn.Linear(dim, (self.heads + 2 * self.heads_kv) * self.head_dim, bias=True)
            self.mha.out_proj = nn.Linear(dim, dim, bias=True)
            # flash_attn RotaryEmbedding._compute_inv_freq, fp32; non-persistent, as there (not in the checkpoint)
            inv = 1.0 / (float(rotary_emb_base) ** (torch.arange(0, ROTARY_DIM, 2, dtype=torch.float32) / ROTARY_DIM))
            self.register_buffer("inv_freq", inv, persistent=False)

        def rotary(self, x):
            """Non-interleaved rotary on the first ROTARY_DIM dims of x (B, S, H, D), positions 0..S-1.

            flash_attn `apply_rotary_emb_torch`: out = x*cos + rotate_half(x)*sin on [:ro_dim], with
            rotate_half(x) = cat(-x2, x1) of the two halves and cos/sin repeated "(2 d)"; x[ro_dim:] kept.
            cos/sin come from fp32 positions (`pos_idx_in_fp32=True`) and are cast to x's dtype.
            """
            s = x.shape[1]
            t = torch.arange(s, device=x.device, dtype=torch.float32)
            freqs = torch.outer(t, self.inv_freq.to(device=x.device, dtype=torch.float32))   # (S, ro/2)
            cos = torch.cos(freqs).to(x.dtype)[None, :, None, :]
            sin = torch.sin(freqs).to(x.dtype)[None, :, None, :]
            half = ROTARY_DIM // 2
            x1, x2 = x[..., :half], x[..., half:ROTARY_DIM]
            return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, x[..., ROTARY_DIM:]], dim=-1)

        def forward(self, x):
            b, s, _ = x.shape
            h, hkv, d = self.heads, self.heads_kv, self.head_dim
            qkv = self.mha.Wqkv(x)
            q = qkv[..., : h * d].reshape(b, s, h, d)                       # "... (h d) -> ... h d"
            kv = qkv[..., h * d:].reshape(b, s, 2, hkv, d)                  # "... (two hkv d) -> ... two hkv d"
            q = self.rotary(q)
            k = self.rotary(kv[:, :, 0])                                    # rotary on k only, not v
            v = kv[:, :, 1]
            g = h // hkv                                                    # "... hkv d -> ... (hkv g) d"
            k = k.repeat_interleave(g, dim=2)
            v = v.repeat_interleave(g, dim=2)
            scores = torch.einsum("bthd,bshd->bhts", q, k * self.softmax_scale)
            attn = torch.softmax(scores, dim=-1)
            if self.training and self.dropout_p > 0:
                attn = torch.nn.functional.dropout(attn, p=self.dropout_p)
            out = torch.einsum("bhts,bshd->bthd", attn, v).reshape(b, s, h * d)
            return self.mha.out_proj(out)

    _ATTN_CLS = FlashzoiAttentionFP32
    return _ATTN_CLS


@contextlib.contextmanager
def fp32_flash_attention():
    """Install `FlashzoiAttentionFP32` as borzoi-pytorch's `FlashAttention` for the duration of the block.

    Both module globals are swapped: `pytorch_borzoi_model.FlashAttention` is what `Borzoi.__init__`
    instantiates, and `pytorch_borzoi_transformer.FlashAttention` is what `BorzoiBackend.__init__` tests
    with `isinstance` (a flashed model has no `Attention` module to patch for capture). Restored
    unconditionally, so nothing outside the block (another backend in the same process, a later Borzoi
    load) sees the replacement.
    """
    import borzoi_pytorch.pytorch_borzoi_model as BM
    import borzoi_pytorch.pytorch_borzoi_transformer as BT
    cls = attention_class()
    saved = (BM.FlashAttention, BT.FlashAttention)
    BM.FlashAttention = cls
    BT.FlashAttention = cls
    try:
        yield cls
    finally:
        BM.FlashAttention, BT.FlashAttention = saved


class FlashzoiBackend(BB.BorzoiBackend):
    """`BorzoiBackend` with Flashzoi's four replicates and fp32 attention. See the module docstring."""

    IMPLEMENTS = frozenset({"forward", "scalar_gradient"})
    capability_note = ("Flashzoi: attention capture is not implemented; like Borzoi's, its attention is on 128 bp "
                       "tokens, where method=attention is refused")

    def __init__(self, meta, theta: Dict[str, Any], rho, device: str = "cuda",
                 checkpoints: Optional[Sequence[str]] = None, **kw):
        ckpts = tuple(checkpoints) if checkpoints is not None else resolve_checkpoints()
        with fp32_flash_attention() as cls:
            super().__init__(meta, theta, rho, device=device, checkpoints=ckpts, **kw)
        n_attn = sum(isinstance(m, cls) for m in self.model.modules())
        if n_attn != len(self.model.transformer):
            raise RuntimeError(f"expected one fp32 Flashzoi attention per transformer layer "
                               f"({len(self.model.transformer)}), found {n_attn}")
        self._check_loaded()

    def _check_loaded(self) -> None:
        """Every replicate's state equals its checkpoint file on the parameters this backend swaps in.

        `from_pretrained` only WARNS about missing keys, and an attention block left at its random init
        would still produce finite numbers. So the attention and head tensors held for each replicate are
        compared with the safetensors file directly (exact equality, fp32 as stored).
        """
        import torch
        from safetensors import safe_open
        self._weights = []
        for i in range(1, self.theta["replicates"] + 1):
            src = self.checkpoints[i - 1]
            path = os.path.join(src, "model.safetensors")
            if not os.path.isfile(path):
                raise RuntimeError(f"replicate {i}: no model.safetensors in {src}")
            state = self._state[i]
            with safe_open(path, "pt") as f:
                keys = [k for k in f.keys() if ".mha." in k or k.startswith("human_head.")]
                if len(keys) != 4 * len(self.model.transformer) + 2:
                    raise RuntimeError(f"{path}: {len(keys)} attention/head tensors, expected "
                                       f"{4 * len(self.model.transformer) + 2}")
                for k in keys:
                    ref = f.get_tensor(k)
                    got = state[k].detach().to("cpu")
                    if got.shape != ref.shape or not torch.equal(got, ref.to(got.dtype)):
                        raise RuntimeError(f"replicate {i}: {k} does not match {path}")
            self._weights.append({"replicate": i, "source": src, "file": path,
                                  "revision": FLASHZOI_REVISIONS[FLASHZOI_REPOS[i - 1]],
                                  "sha256": file_sha256(path)})

    def provenance(self) -> dict:
        p = super().provenance()
        a = next(m for m in self.model.modules() if isinstance(m, attention_class()))
        h, d = a.heads, a.head_dim
        p.update({
            "backend": "flashzoi via borzoi-pytorch (flashed=True), backend_flashzoi.FlashzoiBackend",
            "checkpoints": list(FLASHZOI_REPOS[: self.theta["replicates"]]),
            "checkpoint_sources": list(self.checkpoints[: self.theta["replicates"]]),
            "revisions": [FLASHZOI_REVISIONS[r] for r in FLASHZOI_REPOS[: self.theta["replicates"]]],
            "weights": self._weights,
            "attention": ("FlashzoiAttentionFP32: flash_attn MHA reference path in plain torch fp32 "
                          f"(GQA {h}q/{h // KV_HEAD_DIVISOR}kv, rotary {ROTARY_DIM} of {d} dims, base 20000, "
                          "non-interleaved, softmax scale 192**-0.5); flash_attn not used"),
        })
        return p
