#!/usr/bin/env python3
"""Gates for backend_flashzoi / flashzoi_register that need no weights and no GPU.

    python3 tests/test_flashzoi_backend.py

1. ATTENTION   FlashzoiAttentionFP32 equals an independently written fp64 formula of flash_attn's MHA as
               borzoi-pytorch configures it (rotary as complex rotation of (i, i+64) pairs, GQA by an
               explicit query->kv head map, softmax by exp/normalise), on random weights, to 1e-6 (the
               rotary angles are fp32, as in flash_attn).
2. GRADIENT    torch.autograd.gradcheck passes through it in fp64 (it is an ordinary differentiable module).
3. REGISTER    model "flashzoi" is a legal choice, its ModelMeta equals Borzoi's except the name, make_backend
               hands FlashzoiBackend exactly the narrow track set score_eg's Borzoi branch would hand
               BorzoiBackend (single-TSS CAGE and RNA-seq@exons configs), attention is refused before the
               run, and a missing package names requirements-borzoi.txt.
4. SWAP        fp32_flash_attention() swaps borzoi-pytorch's FlashAttention in both modules and restores
               both, including when the block raises.
5. CONSTRUCT   a flashed Borzoi builds with the replacement (no flash_attn installed) and its state-dict
               keys equal a Flashzoi checkpoint's (when the Hugging Face cache holds one), so
               from_pretrained loads every tensor.

Sections 4-5 need borzoi-pytorch (requirements-borzoi.txt).
"""
import dataclasses
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(HERE, "addons"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

import backend_flashzoi as F

FAILED = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILED.append(name)


def reference_mha(x, Wqkv, bqkv, Wo, bo, heads=8, kv_div=2, rot=128, base=20000.0, kv_map=None):
    """fp64 numpy, written independently of the module: loops over heads, complex rotary.
    `kv_map` overrides the query->kv head map (used only to show a wrong map is caught)."""
    b, s, dim = x.shape
    d = dim // heads
    hkv = heads // kv_div
    qkv = x @ Wqkv.T + bqkv
    q = qkv[..., :heads * d].reshape(b, s, heads, d)
    kvp = qkv[..., heads * d:].reshape(b, s, 2, hkv, d)
    k, v = kvp[:, :, 0], kvp[:, :, 1]
    half = rot // 2
    inv = 1.0 / base ** (np.arange(0, rot, 2, dtype=np.float32).astype(np.float64) / rot)
    ang = np.arange(s)[:, None] * inv[None, :]                       # (s, half)
    rotz = np.exp(1j * ang)[None, :, None, :]

    def rotate(t):
        z = (t[..., :half] + 1j * t[..., half:rot]) * rotz
        return np.concatenate([z.real, z.imag, t[..., rot:]], axis=-1)

    q, k = rotate(q), rotate(k)
    out = np.zeros((b, s, heads, d))
    scale = (dim / heads) ** -0.5
    for hh in range(heads):
        kh = kv_map(hh) if kv_map else hh // (heads // hkv)          # query head -> its kv head
        logits = np.einsum("bid,bjd->bij", q[:, :, hh], k[:, :, kh]) * scale
        logits -= logits.max(-1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(-1, keepdims=True)
        out[:, :, hh] = np.einsum("bij,bjd->bid", p, v[:, :, kh])
    return out.reshape(b, s, dim) @ Wo.T + bo


def main():
    torch.manual_seed(0)
    torch.set_num_threads(1)      # small tensors: one thread is fastest, and on a busy machine by far
    cls = F.attention_class()

    # ---- 1. ATTENTION ---------------------------------------------------------------------------
    m = cls(1536, heads=8, dropout=0.0).double().eval()
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.02)
    x = torch.randn(2, 37, 1536, dtype=torch.float64)
    with torch.no_grad():
        got = m(x).numpy()
    ref = reference_mha(x.numpy(), m.mha.Wqkv.weight.detach().numpy(), m.mha.Wqkv.bias.detach().numpy(),
                        m.mha.out_proj.weight.detach().numpy(), m.mha.out_proj.bias.detach().numpy())
    err = float(np.abs(got - ref).max() / np.abs(ref).max())
    # Rotary cos/sin are evaluated from fp32 angles, as flash_attn does (pos_idx_in_fp32, fp32 inv_freq);
    # the reference uses fp64 angles, so agreement is to fp32 round-off of the angles, ~1e-7, not 1e-15.
    check("attention (run in fp64) == independent fp64 formula (rel <= 1e-6)", err <= 1e-6, f"rel {err:.2e}")
    wrong = reference_mha(x.numpy(), m.mha.Wqkv.weight.detach().numpy(), m.mha.Wqkv.bias.detach().numpy(),
                          m.mha.out_proj.weight.detach().numpy(), m.mha.out_proj.bias.detach().numpy(),
                          kv_map=lambda hh: hh % 4)
    errw = float(np.abs(got - wrong).max() / np.abs(wrong).max())
    check("the comparison has power: a wrong GQA head map (h % 4) is rejected", errw > 1e-3, f"rel {errw:.2e}")
    wrong2 = reference_mha(x.numpy(), m.mha.Wqkv.weight.detach().numpy(), m.mha.Wqkv.bias.detach().numpy(),
                           m.mha.out_proj.weight.detach().numpy(), m.mha.out_proj.bias.detach().numpy(), base=10000.0)
    errw2 = float(np.abs(got - wrong2).max() / np.abs(wrong2).max())
    check("the comparison has power: a wrong rotary base (10,000) is rejected", errw2 > 1e-4, f"rel {errw2:.2e}")
    # position-dependence is live: shifting the sequence must change the output (rotary is applied)
    with torch.no_grad():
        shifted = m(torch.roll(x, 1, dims=1)).numpy()
    check("rotary is applied (a rolled input is not a rolled output)",
          np.abs(np.roll(got, 1, axis=1) - shifted).max() > 1e-6)
    m32 = cls(1536, heads=8, dropout=0.0).eval()
    m32.load_state_dict({k: v.float() for k, v in m.state_dict().items()})
    with torch.no_grad():
        got32 = m32(x.float()).double().numpy()
    err32 = float(np.abs(got32 - ref).max() / np.abs(ref).max())
    check("fp32 evaluation within fp32 round-off of fp64 (rel <= 1e-5)", err32 <= 1e-5, f"rel {err32:.2e}")

    # ---- 2. GRADIENT ----------------------------------------------------------------------------
    small = cls(1536, heads=8, dropout=0.0).double().eval()
    xs = torch.randn(1, 2, 1536, dtype=torch.float64, requires_grad=True)       # 2 positions: a full Jacobian in seconds
    w = torch.randn(1, 2, 1536, dtype=torch.float64)
    ok = torch.autograd.gradcheck(lambda t: (small(t) * w).sum(), (xs,), eps=1e-6, atol=1e-6, rtol=1e-5)
    check("autograd gradcheck through the attention (fp64)", bool(ok))

    # ---- 3. REGISTER ----------------------------------------------------------------------------
    import score_eg as S
    import flashzoi_register  # noqa: F401
    import tss_rules  # noqa: F401  (screen gschwind-mane of the config below)
    check("'flashzoi' is a legal model", "flashzoi" in S.PARAMS["model"].choices)
    a, b = S.MODEL_META["flashzoi"], S.MODEL_META["borzoi"]
    check("ModelMeta(flashzoi) == ModelMeta(borzoi) except name",
          dataclasses.replace(a, name="borzoi") == b and a.name == "flashzoi")

    import backend_borzoi
    import backend_flashzoi

    class Rec:
        got = None

        def __init__(self, meta, theta, rho, device="cuda", narrow_tracks=None, **kw):
            Rec.got = (meta.name, tuple(rho.tracks), tuple(narrow_tracks), kw)

    base = dict(S.load_config(os.path.join(HERE, "configs", "preprint",
                                           "unified-t1-S2n-flashzoi-single-tss-logscalar-none-rafter-mane.yaml")))
    cases = {"single-TSS CAGE": base,
             "RNA-seq@exons": dict(base, anchor="gene-midpoint", assay="rnaseq", region="exons", tss_width=None)}
    real_fz, real_bz = backend_flashzoi.FlashzoiBackend, backend_borzoi.BorzoiBackend
    try:
        for name, cfg_ in cases.items():
            th = S.fill_defaults(dict(cfg_))
            try:
                S.validate(th)
            except S.ConfigError as e:          # both are configs the engine accepts: a refusal fails, as does a crash
                check(f"{name}: the engine accepts the config", False, str(e).splitlines()[0][:90])
                continue
            backend_flashzoi.FlashzoiBackend = Rec
            S.make_backend(th, "real", device="cpu")
            fz = Rec.got
            backend_flashzoi.FlashzoiBackend = real_fz
            backend_borzoi.BorzoiBackend = Rec
            S.make_backend(dict(th, model="borzoi"), "real", device="cpu")
            bz = Rec.got
            backend_borzoi.BorzoiBackend = real_bz
            check(f"{name}: same readout and narrow tracks as Borzoi ({len(fz[2])} tracks)",
                  fz[0] == "flashzoi" and bz[0] == "borzoi" and fz[1:] == bz[1:],
                  f"readout {len(fz[1])} vs {len(bz[1])}, narrow {len(fz[2])} vs {len(bz[2])}")
    finally:
        backend_flashzoi.FlashzoiBackend, backend_borzoi.BorzoiBackend = real_fz, real_bz
    check("make_backend leaves score_eg's backend classes as found",
          backend_borzoi.BorzoiBackend is real_bz and backend_flashzoi.FlashzoiBackend is real_fz)
    fz_caps = S.backend_capabilities(object.__new__(backend_flashzoi.FlashzoiBackend))
    try:
        S.check_backend(dict(base, method="attention"), object.__new__(backend_flashzoi.FlashzoiBackend))
        refused = False
    except S.ConfigError:
        refused = True
    check("attention is refused before the run (IMPLEMENTS: forward, scalar_gradient)",
          refused and fz_caps == {"forward": True, "scalar_gradient": True, "attention": False}, f"{fz_caps}")
    hint = S._packages_hint("flashzoi", ImportError("No module named 'borzoi_pytorch'"))
    check("a missing package names requirements-borzoi.txt", "requirements-borzoi.txt" in hint, hint)

    # ---- 4. SWAP --------------------------------------------------------------------------------
    import borzoi_pytorch.pytorch_borzoi_model as BM
    import borzoi_pytorch.pytorch_borzoi_transformer as BT
    before = (BM.FlashAttention, BT.FlashAttention)
    with F.fp32_flash_attention() as c:
        inside = (BM.FlashAttention, BT.FlashAttention)
    check("swap installs the replacement in both modules", inside == (c, c))
    check("swap restores both originals", (BM.FlashAttention, BT.FlashAttention) == before)
    try:
        with F.fp32_flash_attention():
            raise KeyError("boom")
    except KeyError:
        pass
    check("swap restores after an exception", (BM.FlashAttention, BT.FlashAttention) == before)

    # ---- 5. CONSTRUCT ---------------------------------------------------------------------------
    from borzoi_pytorch import Borzoi
    from borzoi_pytorch.config_borzoi import BorzoiConfig
    cfg = BorzoiConfig(flashed=True, enable_mouse_head=True, return_center_bins_only=False)
    with F.fp32_flash_attention() as c:
        model = Borzoi(cfg)
    n = sum(isinstance(mm, c) for mm in model.modules())
    check("a flashed Borzoi builds with 8 fp32 attention modules and no flash_attn",
          n == 8 and not any(type(mm).__name__ == "MHA" for mm in model.modules()), f"{n} modules")
    check("crop is 16,352 bins with return_center_bins_only=False", int(model.crop.target_length) == 16_352)
    from huggingface_hub import try_to_load_from_cache
    repo = F.FLASHZOI_REPOS[0]
    snap = try_to_load_from_cache(repo, "model.safetensors", revision=F.FLASHZOI_REVISIONS[repo])
    if isinstance(snap, str):
        from safetensors import safe_open
        with safe_open(snap, "pt") as fh:
            ck = set(fh.keys())
        mine = set(model.state_dict().keys())
        check("state-dict keys == Flashzoi checkpoint keys (every tensor loads, none left at init)",
              mine == ck, f"missing {sorted(ck - mine)[:3]} unexpected {sorted(mine - ck)[:3]}")
    else:
        print("[SKIP] no Flashzoi snapshot in the Hugging Face cache: key-set check not run")

    print(f"\n{'ALL PASS' if not FAILED else 'FAILED: ' + ', '.join(FAILED)}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
