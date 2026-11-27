#!/usr/bin/env python3
"""check_cerberus_backend.py -- the checks of backend_cerberus to pass before scoring with Cerberus. Two stages:

  cpu64  (no GPU) -- the gradient-correctness gate in fp64. The model is put in fp64 with mamba_ssm's Triton scan and
         gated RMSNorm swapped for dtype-preserving torch references (`use_reference_kernels`; mamba_ssm's own
         references downcast to fp32, and Triton has no fp64 path). On the engine's real window and gene scalar:
           1. the two references equal mamba_ssm's own torch references in fp32 on random inputs;
           2. the fp64 scalar equals score_eg's numpy GENE-SCALAR on the same model outputs;
           3. autograd's input gradient equals central differences of the real scalar, along two directions
              (promoter, enhancer) and at single entries, at h = 1e-5 and 1e-4.
         Writes the fp64 outputs, scalar and gradient to --out (an .npz) for the gpu stage.
  gpu    -- the production path (Triton kernels, TRITON_F32_DEFAULT=ieee, TF32 off):
           1. the backend builds through make_backend, all eight folds SHA-256-checked, geometry from the model;
           2. the narrow head equals Calico's own full forward (SeqNNMod.forward) on the readout tracks;
           3. scalar_gradient with its GATE-VALUE / GATE-DERIV, and an fp32 central difference (as for Flashzoi);
           4. the Triton fp32 outputs, scalar and gradient against the cpu64 stage's fp64 reference;
           5. seconds and peak GPU memory per replicate's forward + backward.
         The release's own reference outputs are checked separately by baskerville's `hound_verify --family
         cerberus`.

    python tests/weights/check_cerberus_backend.py --stage cpu64 --config configs/preprint/<arm>.yaml --fasta hg38.fa \
        --threads 24 --out <arm>.fp64ref.npz
    python tests/weights/check_cerberus_backend.py --stage gpu --config configs/preprint/<arm>.yaml --fasta hg38.fa \
        --device cuda:0 --ref <arm>.fp64ref.npz

with <arm> a Cerberus config, e.g. gschwind-t1-cbr-gm-alltss-all-none-rafter.
"""
import argparse
import os
import sys
import time
import types

os.environ.setdefault("TRITON_F32_DEFAULT", "ieee")

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (os.path.join(ROOT, "addons"), ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import score  # noqa: E402,F401  registers every add-on, as a score.py run does
import score_eg as S  # noqa: E402
import backend_cerberus as BC  # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        FAILED.append(name)


# ---------------------------------------------------------------------------- fp64 reference kernels
def scan_ref(x, dt, A, B, C, chunk_size, D=None, z=None, seq_idx=None, initial_states=None, **kw):
    """`mamba_chunk_scan_combined` exactly as Hydra calls it (D, z, seq_idx, initial_states all None), through the
    Mamba-2 paper's Listing 1 (`ssd_minimal_discrete`), which keeps the input dtype. Groups expanded to heads."""
    import torch
    from einops import repeat
    from mamba_ssm.modules.ssd_minimal import ssd_minimal_discrete
    if D is not None or z is not None or seq_idx is not None or initial_states is not None or kw:
        raise NotImplementedError("scan_ref covers Hydra's call only")
    h, g = x.shape[2], B.shape[2]
    Bh = repeat(B, "b l g n -> b l (g r) n", r=h // g).to(x.dtype)
    Ch = repeat(C, "b l g n -> b l (g r) n", r=h // g).to(x.dtype)
    dt, A = dt.to(x.dtype), A.to(x.dtype)
    y, _ = ssd_minimal_discrete(x * dt[..., None], A[None, None, :] * dt, Bh, Ch, chunk_size)
    return y


def rms_ref_forward(self, x, z=None):
    """mamba_ssm.ops.triton.layernorm_gated.rms_norm_ref without its `.float()` casts (so fp64 stays fp64)."""
    import torch
    import torch.nn.functional as F
    w = self.weight.to(x.dtype)
    if z is not None and not self.norm_before_gate:
        x = x * F.silu(z)
    if self.group_size is None:
        out = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps) * w
    else:
        xg = x.reshape(*x.shape[:-1], -1, self.group_size)
        out = (xg * torch.rsqrt(xg.square().mean(dim=-1, keepdim=True) + self.eps)).reshape(x.shape) * w
    if self.bias is not None:
        out = out + self.bias.to(x.dtype)
    if z is not None and self.norm_before_gate:
        out = out * F.silu(z)
    return out


def use_reference_kernels(model):
    import baskerville.layers as BL
    BL.mamba_chunk_scan_combined = scan_ref
    n = 0
    for mod in model.modules():
        if type(mod).__name__ == "RMSNorm" and type(mod).__module__.startswith("mamba_ssm"):
            mod.forward = types.MethodType(rms_ref_forward, mod)
            n += 1
    return n


def kernel_unit_checks():
    """scan_ref and rms_ref_forward against mamba_ssm's own torch references, fp32, random inputs."""
    import torch
    from mamba_ssm.ops.triton.ssd_combined import ssd_chunk_scan_combined_ref
    from mamba_ssm.ops.triton.layernorm_gated import RMSNorm, rms_norm_ref
    g = torch.Generator().manual_seed(0)
    b, l, h, p, n = 2, 512, 4, 8, 1
    x = torch.randn(b, l, h, p, generator=g)
    dt = torch.nn.functional.softplus(torch.randn(b, l, h, generator=g) - 2)
    A = -torch.rand(h, generator=g) * 2
    B = torch.randn(b, l, 1, n, generator=g)
    C = torch.randn(b, l, 1, n, generator=g)
    ref = ssd_chunk_scan_combined_ref(x, dt, A, B, C, 256)
    ours = scan_ref(x, dt, A, B, C, 256)
    rel = float((ours - ref).abs().max() / ref.abs().max())
    check("scan_ref == mamba_ssm ssd_chunk_scan_combined_ref (fp32, random)", rel < 1e-5, f"max rel {rel:.1e}")
    m = RMSNorm(16, eps=1e-5, norm_before_gate=True)
    with torch.no_grad():
        m.weight.copy_(torch.rand(16, generator=g) + 0.5)
    xx, zz = torch.randn(3, 16, generator=g), torch.randn(3, 16, generator=g)
    ref = rms_norm_ref(xx, m.weight, m.bias, z=zz, eps=m.eps, group_size=m.group_size, norm_before_gate=True)
    ours = rms_ref_forward(m, xx, zz)
    rel = float((ours - ref).abs().max() / ref.abs().max())
    check("rms_ref_forward == mamba_ssm rms_norm_ref (fp32, random)", rel < 1e-6, f"max rel {rel:.1e}")


# ---------------------------------------------------------------------------- shared setup
def setup(config, fasta, gene_id=None):
    theta = S.fill_defaults(S.load_config(os.path.join(ROOT, config)))
    S.validate(theta)
    rho = S.resolve(theta, S.MODEL_META["cerberus"])
    S.set_reference(fasta)
    pairs = S.load_screen(theta)
    table = S.build_pair_table(pairs, theta)
    by_gene = {}
    for e, g in table:
        by_gene.setdefault(g.gid, (g, []))[1].append(e)
    return theta, rho, by_gene


def pick(theta, rho, by_gene, backend, gene_id=None):
    """The first gene with exons and an in-window enhancer, unless --gene names one."""
    gid = gene_id
    if gid is None:
        for k, (g, enhs) in by_gene.items():
            if not g.exons:
                continue
            ws = S.anchor_windows(None, g, theta, rho, backend)
            if any(0 <= e.mid() - w.start < w.length for w in ws for e in enhs):
                gid = k
                break
    gene, enhs = by_gene[gid]
    w = S.anchor_windows(None, gene, theta, rho, backend)[0]
    scalar = S.gene_scalar_fn(gene, w, theta, rho)
    x = S.one_hot(w, gene, backend)
    enh = next(e for e in enhs if 0 <= e.mid() - w.start < w.length)
    print(f"gene {gid} ({gene.strand})  window {gene.chrom}:{w.start}-{w.start + w.length}  readout "
          f"{len(scalar.bins)} bins x {len(scalar.tracks)} tracks; enhancer mid at +{enh.mid() - w.start}", flush=True)
    return gid, gene, w, scalar, x, enh.mid() - w.start


def direction(g, centre, half, L):
    """sign(g) on [centre - half, centre + half), projected onto the one-hot simplex's plane (rows sum to 0)."""
    v = np.zeros_like(g)
    lo, hi = max(0, centre - half), min(L, centre + half)
    v[lo:hi] = np.sign(g[lo:hi])
    v[lo:hi] -= v[lo:hi].mean(axis=1, keepdims=True)
    return v


# ---------------------------------------------------------------------------- cpu64
def stage_cpu64(a):
    import torch
    torch.set_num_threads(a.threads)
    print("\n1  REFERENCE KERNELS")
    kernel_unit_checks()
    theta, rho, by_gene = setup(a.config, a.fasta)
    t0 = time.time()
    backend = S.make_backend(theta, "real", device="cpu")
    meta = backend.meta
    backend.model.double()
    n_norm = use_reference_kernels(backend.model)
    check("fp64 model: every Hydra block's gated RMSNorm swapped (8)", n_norm == 8, f"{n_norm} swapped")
    print(f"   built in {time.time() - t0:.0f} s")
    gid, gene, w, scalar, x, enh_off = pick(theta, rho, by_gene, backend, a.gene)
    bins_t = torch.as_tensor(tuple(scalar.bins), dtype=torch.long)
    tracks_t = torch.as_tensor(tuple(scalar.tracks), dtype=torch.long)
    xform = getattr(scalar, "xform", None)

    def U(xx, grad=False):
        t = torch.from_numpy(np.ascontiguousarray(xx.T, dtype=np.float64))[None]
        if grad:
            t.requires_grad_(True)
        with torch.set_grad_enabled(grad):
            y = backend._head(backend._embs(t).index_select(2, bins_t), tracks_t)[0].transpose(0, 1)
            u = backend._gene_scalar_torch(y, xform)
        return t, y, u

    print("\n2  fp64 SCALAR vs score_eg's numpy GENE-SCALAR")
    t1 = time.time()
    t, y64, u64 = U(x, grad=True)
    u64.backward()
    g64 = t.grad[0].transpose(0, 1).numpy().copy()
    print(f"   forward + backward {time.time() - t1:.0f} s; U = {float(u64):.12g}", flush=True)
    Y = np.full((meta.n_bins, backend.n_tracks_total), np.nan)
    Y[np.ix_(list(scalar.bins), list(scalar.tracks))] = y64.detach().numpy()
    u_np = float(scalar(Y))
    rel = abs(u_np - float(u64)) / max(abs(u_np), 1e-300)
    check("torch fp64 scalar == numpy GENE-SCALAR on the same outputs", rel < 1e-12, f"rel {rel:.1e}")
    check("finite fp64 gradient", np.isfinite(g64).all())

    print("\n3  CENTRAL DIFFERENCES (fp64)")
    tss = int(gene.provided_tss) - w.start
    dirs = {"promoter (TSS +/- 1 kb)": direction(g64, tss, 1000, meta.seq_len),
            "enhancer (mid +/- 1 kb)": direction(g64, enh_off, 1000, meta.seq_len)}
    top = np.argsort(-np.abs(g64).sum(axis=1))[:2]
    for pos in top:
        b = int(np.argmax(np.abs(g64[pos])))
        v = np.zeros_like(g64)
        v[pos, b] = 1.0
        v[pos] -= 0.25
        dirs[f"entry {pos} base {b}"] = v
    for name, v in dirs.items():
        ana = float((g64 * v).sum())
        for h in (1e-5, 1e-4):
            t2 = time.time()
            fd = (float(U(x + h * v)[2]) - float(U(x - h * v)[2])) / (2 * h)
            rel = abs(fd - ana) / max(abs(ana), 1e-300)
            check(f"d/dh U along {name}, h={h:g} == <grad, v> (rel <= 1e-6)", rel <= 1e-6,
                  f"fd {fd:.10e} vs grad {ana:.10e}, rel {rel:.1e}, {time.time() - t2:.0f} s")
    np.savez_compressed(a.out, config=a.config, gene=gid, window_start=w.start, bins=np.array(scalar.bins),
                        tracks=np.array(scalar.tracks), y64=y64.detach().numpy(), u64=float(u64), g64=g64,
                        replicate=1)
    print(f"\nwrote {a.out}")


# ---------------------------------------------------------------------------- gpu
def stage_gpu(a):
    import torch
    theta, rho, by_gene = setup(a.config, a.fasta)
    t0 = time.time()
    backend = S.make_backend(theta, "real", device=a.device)
    S.check_backend(theta, backend)
    meta = backend.meta
    print(f"\n1  LOAD ({time.time() - t0:.0f} s)")
    check("model 'cerberus' builds CerberusBackend", type(backend).__name__ == "CerberusBackend")
    check(f"{theta['replicates']} folds, each SHA-256 = pinned",
          len(backend._weights_rec) == theta["replicates"]
          and all(r["sha256"] == BC.FOLD_SHA256[int(r["fold"][1])] for r in backend._weights_rec))
    m = backend.model
    check("geometry from the model: stride 32, crop 0, 24,576 bins, head 8,361",
          (m.output_stride, m.output_crop_bp, meta.n_bins, backend.n_tracks_total) == (32, 0, 24_576, 8_361))
    check("TRITON_F32_DEFAULT=ieee and TF32 off", backend._precision.get("triton_f32_default") == "ieee"
          and not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32)
    gid, gene, w, scalar, x, enh_off = pick(theta, rho, by_gene, backend, a.gene)
    tracks = list(scalar.tracks)

    print("\n2  NARROW HEAD == CALICO'S FULL FORWARD")
    for r in (1, theta["replicates"]):
        ours = backend.forward(x, r)[:, tracks].copy()
        with torch.no_grad():
            full = m(backend._tensor(x), 0).coverage[0][tracks].transpose(0, 1).double().cpu().numpy()
        rel = float(np.max(np.abs(ours - full) / np.maximum(np.abs(full), 1e-6)))
        check(f"replicate {r}: forward()[:, readout tracks] == SeqNNMod.forward (rel <= 1e-6)", rel <= 1e-6,
              f"max rel {rel:.1e}")

    print("\n3  GRADIENT (production path)")
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    g = backend.scalar_gradient(x, 1, scalar)
    torch.cuda.synchronize()
    sec, peak = time.time() - t1, torch.cuda.max_memory_allocated() / 2**30
    check("finite (L, 4) gradient; GATE-VALUE and GATE-DERIV passed inside",
          g.shape == (meta.seq_len, 4) and np.isfinite(g).all() and backend._gate_checks >= 1,
          f"{sec:.1f} s, peak {peak:.1f} GiB, gate value {backend._gate_worst_value:.1e}, deriv {backend._gate_worst_deriv:.1e}")
    tss = int(gene.provided_tss) - w.start
    v = direction(g, tss, 1000, meta.seq_len)
    ana = float((g * v).sum())
    eps = 1e-3
    fd = (float(scalar(backend.forward(x + eps * v, 1))) - float(scalar(backend.forward(x - eps * v, 1)))) / (2 * eps)
    rel = abs(fd - ana) / max(abs(ana), 1e-12)
    check("fp32 central difference along the promoter direction == <grad, v> (rel <= 1e-2)", rel <= 1e-2,
          f"fd {fd:.6e} vs grad {ana:.6e}, rel {rel:.2e}")

    print("\n4  TRITON fp32 vs fp64 REFERENCE")
    if not os.path.isfile(a.ref):
        check(f"fp64 reference {a.ref} exists (run --stage cpu64 first)", False)
    else:
        z = np.load(a.ref)
        same_case = str(z["gene"]) == gid and int(z["window_start"]) == w.start and list(z["bins"]) == list(scalar.bins)
        check("reference is this gene, window and readout", same_case)
        if same_case:
            y32 = backend.forward(x, 1)[np.ix_(list(scalar.bins), tracks)]
            ry = float(np.max(np.abs(y32 - z["y64"]) / np.maximum(np.abs(z["y64"]), 1e-6)))
            u32 = float(scalar(backend.forward(x, 1)))
            ru = abs(u32 - float(z["u64"])) / abs(float(z["u64"]))
            g64 = z["g64"]
            rg = float(np.linalg.norm(g - g64) / np.linalg.norm(g64))
            cos = float((g * g64).sum() / (np.linalg.norm(g) * np.linalg.norm(g64)))
            check("readout outputs: fp32 Triton vs fp64 reference (max rel <= 1e-4)", ry <= 1e-4, f"{ry:.1e}")
            check("gene scalar: fp32 Triton vs fp64 reference (rel <= 1e-5)", ru <= 1e-5, f"{ru:.1e}")
            check("input gradient: fp32 Triton vs fp64 reference (rel L2 <= 1e-3)", rg <= 1e-3,
                  f"rel L2 {rg:.1e}, cosine {cos:.9f}")

    print("\n5  COST PER REPLICATE")
    print(f"   forward + backward {sec:.1f} s, peak {peak:.1f} GiB allocated on {a.device}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("cpu64", "gpu"), required=True)
    ap.add_argument("--config", default="configs/preprint/unified-t1-S2n-cerberus-single-tss-logscalar-none-rafter-mane.yaml")
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--gene", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--out", help="cpu64: the .npz to write the fp64 reference to")
    ap.add_argument("--ref", help="gpu: the .npz the cpu64 stage wrote")
    a = ap.parse_args()
    if a.stage == "cpu64" and not a.out:
        ap.error("--stage cpu64 needs --out <file>.npz")
    if a.stage == "gpu" and not a.ref:
        ap.error("--stage gpu needs --ref <file>.npz (the cpu64 stage's --out)")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    (stage_cpu64 if a.stage == "cpu64" else stage_gpu)(a)
    print(f"\n{'ALL PASS' if not FAILED else 'FAILED: ' + ', '.join(FAILED)}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
