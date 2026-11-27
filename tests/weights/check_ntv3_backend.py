#!/usr/bin/env python3
"""
check_ntv3_backend.py -- the end-to-end gate for backend_ntv3 on the real weights and a real gene.

    NTV3_WEIGHTS=<root> python tests/weights/check_ntv3_backend.py --config configs/preprint/gschwind-t1-ntv3-rna.yaml \
        --fasta <soft-masked hg38> --device cpu [--gene ENSG...] [--fp64]

  1. LOAD      strict load, 711,256,680 parameters, every pinned sha256.
  2. FIXTURE   the authors' JAX export fixture replayed through their PyTorch modules (they report 2.3e-6 of the scale).
  3. SPECIES   human vs mouse conditioning differ (they report 72 % of the scale), so the species id reaches the head.
  4. WINDOW    on a real gene: the 4-channel embedding == embed_layer(tokens from vocab.json); backend.forward == the
               authors' full forward at every predicted position and kept track; what upper-casing would change.
  5. GRADIENT  scalar_gradient on the real readout, with its per-call scalar gate; central difference of the real scalar
               along a promoter direction == <grad, v>.
  6. --fp64    the whole engine in fp64 (the head's fp32 cast removed): central difference with h in [1e-6, 1e-5] within
               1e-5 of the gradient, and the fp32 gradient against the fp64 one. Max-pool is not differentiable at exact ties
               (homopolymers, tandem repeats with a period dividing 128), so a direction crossing them shows a kink at every h,
               which is the model's, not the gradient's (tests/test_ntv3_backend.py section 6). The gated direction therefore
               avoids the receptive field of every tie; the raw whole-window number is reported, not gated.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (os.path.join(ROOT, "addons"), ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import score                                                            # noqa: E402,F401  registers every add-on
import score_eg as S                                                    # noqa: E402
import backend_ntv3 as B                                                # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        FAILED.append(name)


def tokens_of(seq: str, vocab: dict) -> np.ndarray:
    """Token ids from vocab.json for the case-preserved sequence; IUPAC codes -> N / n, as the authors' docs say."""
    lut = np.full(256, -1, dtype=np.int64)
    for ch in "ACGTNacgtn":
        lut[ord(ch)] = vocab[ch]
    raw = np.frombuffer(seq.encode("latin-1"), dtype=np.uint8)
    tok = lut[raw]
    bad = tok < 0
    tok[bad] = np.where(raw[bad] >= ord("a"), vocab["n"], vocab["N"])
    return tok


def tie_neighbourhoods(eng, x, lower, n_mask, rf=700, tol=1e-11):
    """Boolean (L,): within `rf` bp of a max-pool pair equal in EVERY channel, at any encoder level.

    Those are the exact ties: identical sequence context on both sides (GATA1 window: 239 pairs at the 1 bp pool, homopolymers;
    24 at the 2 bp pool, (AT)n and (CA)n; none above; all at difference 0). Chance near-ties in one of 1,024-2,048 channels are
    far more common (2,679 at 1e-7 at the 1 bp pool alone) but no perturbation this small crosses them.
    """
    import torch
    L = x.shape[0]
    delta = np.zeros(L + 1, dtype=np.int64)
    pool = eng.official.modeling.max_pool
    net = eng.net

    def mark(h, level, u, s, e):
        n = h.shape[1] // 2
        tie = ((h[:, 0::2][:, :n] - h[:, 1::2][:, :n]).abs() <= tol).all(-1)[0].cpu().numpy()
        pos = u + np.flatnonzero(tie) * 2 * level
        pos = pos[(pos >= s) & (pos < e)]
        np.add.at(delta, np.maximum(0, pos - rf), 1)
        np.add.at(delta, np.minimum(L, pos + 2 * level + rf), -1)

    for s in range(0, L, eng.tile_a):
        e = min(L, s + eng.tile_a)
        u, v = max(0, s - eng.enc_halo), min(L, e + eng.enc_halo)
        xt = torch.as_tensor(np.ascontiguousarray(x[u:v]), dtype=eng.dtype, device=eng.device).unsqueeze(0)
        with torch.no_grad():
            h = net.stem(eng.embed(xt, lower[u:v], n_mask[u:v]))
            mark(h, 1, u, s, e)
            h = pool(h, 2)
            for i, block in enumerate(net.encoder_blocks):
                h = block(h)
                mark(h, 2 ** (i + 1), u, s, e)
                h = pool(h, 2)
    return np.cumsum(delta)[:L] > 0


def fp64_stage(backend, x, scalar, gene, w, g32):
    import torch
    print("\n6  FP64 (whole engine; the head's fp32 cast removed)", flush=True)
    meta = backend.meta
    cfg = json.load(open(os.path.join(backend.model_dir, "config.json")))
    net = B.build_net(backend.official, cfg["ntv3"], os.path.join(backend.model_dir, "model.safetensors"), dtype="float64")
    head = net.bigwig_head

    def head_fp64(z, conditions=None, conditions_masks=None, track_indices=None):
        z = head.layer_norm(z, conditions, conditions_masks)
        logits = torch.nn.functional.linear(z, head.head.weight[track_indices], head.head.bias[track_indices])
        return torch.nn.functional.softplus(logits + head.track_bias_layers[0](conditions[0])[:, track_indices][:, None, :])
    head.forward = head_fp64
    e32 = backend.engine
    mean = e32.mean.cpu().numpy()
    rna = e32.is_rna.cpu().numpy()
    eng = B.NTv3Engine(backend.official, net, backend.track_meta["species_vocabulary"]["human"], backend.absolute_tracks,
                       mean, rna, device="cpu", tile_c=1 << 14, q_chunk=1024)
    lower, n_mask = backend._win["lower"].cpu(), backend._win["n_mask"].cpu()
    bins = np.asarray(sorted(set(int(b) for b in scalar.bins)), dtype=np.int64)
    pos = bins + meta.crop_bins
    wv = np.zeros(len(backend.track_ids))
    wv[list(scalar.tracks)] = 1.0 / len(scalar.tracks)
    t0 = time.time()
    g, y_np, u = eng.gradient(x.astype(np.float64), lower, n_mask, pos, wv, True, meta.log_base, 0.0, S.LOG_EPS)
    print(f"fp64 gradient: {time.time() - t0:.0f} s", flush=True)
    if g32 is not None:
        nz = np.abs(g).max()
        r = float(np.abs(g32.astype(np.float64) - g).max() / nz)
        gm = (g32 * x).sum(1)
        gd = (g * x).sum(1)
        check("fp32 gradient vs fp64 gradient (max |diff| / max |g|)", r < 1e-2,
              f"{r:.2e}, Pearson {np.corrcoef(gm, gd)[0, 1]:.9f}")

    def U(z):
        y = eng.predict(z, lower, n_mask, pos)
        t = float((y * wv).sum())
        return np.log2(t + S.LOG_EPS) if meta.log_base == "2" else np.log(t + S.LOG_EPS)
    tss = int(gene.provided_tss) - w.start
    rng = np.random.RandomState(0)
    t0 = time.time()
    ties = tie_neighbourhoods(eng, x, lower, n_mask)
    print(f"max-pool ties: {ties.mean():.1%} of the window lies within 700 bp of one ({time.time() - t0:.0f} s)", flush=True)

    def central(d, h):
        t1 = time.time()
        fd = (U(x + h * d) - U(x - h * d)) / (2 * h)
        an = float((g * d).sum())
        return abs(fd - an) / max(abs(an), 1e-300), f"fd {fd:.8e} an {an:.8e}, {time.time() - t1:.0f} s"
    d0 = rng.randn(meta.seq_len, 4)
    tag_h = (("promoter +-1 kb, off ties", (np.arange(meta.seq_len) >= tss - 1000) & (np.arange(meta.seq_len) < tss + 1000) & ~ties, (1e-5,)),
             ("whole window, off ties", ~ties, (1e-5, 1e-6)))
    for tag, keep, hs in tag_h:
        d = d0 * keep[:, None]
        d /= np.linalg.norm(d)
        for h in hs:
            rel, txt = central(d, h)
            check(f"fp64 central difference, {tag}, h={h:g}: rel <= 1e-5", rel <= 1e-5, f"rel {rel:.1e}, {txt}")
    rel, txt = central(d0 / np.linalg.norm(d0), 1e-5)
    print(f"reported, not gated: the same draw including ties, h=1e-05: rel {rel:.1e}, {txt}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/preprint/gschwind-t1-ntv3-rna.yaml")
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--gene", default="ENSG00000102145", help="default GATA1")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--fp64", action="store_true")
    ap.add_argument("--skip-full", action="store_true", help="skip the authors' full 1 Mb forward (needs ~40 GB)")
    ap.add_argument("--only-fp64", action="store_true", help="load, then go straight to stage 6")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)

    theta = S.fill_defaults(S.load_config(os.path.join(ROOT, a.config)))
    S.validate(theta)
    rho = S.resolve(theta)
    meta = rho.meta
    S.set_reference(a.fasta)
    table = S.build_pair_table(S.load_screen(theta), theta)
    by_gene = {}
    for e, g in table:
        by_gene.setdefault(g.gid, (g, []))[1].append(e)

    t0 = time.time()
    backend = S.make_backend(theta, "real", device=a.device, fasta=a.fasta)
    S.check_backend(theta, backend)
    net = backend.net
    print(f"\n1  LOAD  ({time.time() - t0:.0f} s)", flush=True)
    n = sum(p.numel() for p in net.parameters())
    check("model 'ntv3' builds NTv3Backend, strict load", type(backend).__name__ == "NTv3Backend")
    check(f"{B.N_PARAMETERS:,} parameters; sha256 of the weights pinned", n == B.N_PARAMETERS
          and backend.provenance()["sha256"]["model.safetensors"] == B.SHA256["model.safetensors"], f"{n:,}")
    check("trunk unconditioned, head conditioned, crop 37.5 %",
          not net.config.conditions_dims and net.config.condition_bigwig_head and net.config.keep_target_center_fraction == 0.375)
    print("tracks:", dict(zip(backend.track_ids, backend.absolute_tracks)), flush=True)

    # ---- 2 fixture, 3 species
    print("\n2  FIXTURE", flush=True)
    fx = np.load(os.path.join(backend.model_dir, "jax_model", "roundtrip_fixture.npz"))
    tok = torch.as_tensor(fx["tokens"]).long().to(a.device)
    rows = tok.shape[0]
    with torch.no_grad():
        got = net(tok, conditions_tokens=[torch.zeros(rows, dtype=torch.long, device=a.device)],
                  conditions_masks=[torch.zeros(rows, dtype=torch.bool, device=a.device)],
                  skip_lm_head=True)["bigwig_tracks_logits"].cpu().numpy()
    want = fx["bigwig_tracks_logits"]
    delta = float(np.abs(got - want).max())
    check("JAX fixture replayed through the authors' PyTorch modules (their tolerance 1e-4)", delta / np.abs(want).max() <= 1e-4,
          f"max |delta| {delta:.2e}, {delta / np.abs(want).max():.2e} of the scale; the authors report 7.2e-06, 2.3e-06")
    print("\n3  SPECIES", flush=True)
    ids = torch.as_tensor([backend.track_meta["species_vocabulary"][s] for s in ("human", "mouse")], device=a.device)
    with torch.no_grad():
        o = net(tok[:1].repeat(2, 1), conditions_tokens=[ids], track_indices=torch.arange(8, device=a.device),
                skip_lm_head=True)["bigwig_tracks_logits"].cpu().numpy()
    eff = float(np.abs(o[0] - o[1]).max() / np.abs(o).max())
    check("human vs mouse differ (the authors report 72 % of the scale)", eff > 1e-3, f"{eff:.1%}")

    # ---- 4 window
    gene, enhs = by_gene[a.gene]
    w = S.anchor_windows(None, gene, theta, rho, backend)[0]
    scalar = S.gene_scalar_fn(gene, w, theta, rho)
    x = S.one_hot(w, gene, backend)
    print(f"\n4  WINDOW  {a.gene} ({gene.strand})  {gene.chrom}:{w.start}-{w.start + w.length}  "
          f"readout {len(scalar.bins)} bins x {len(scalar.tracks)} tracks  soft-masked {backend.soft_mask_sum:.1%}", flush=True)
    if a.only_fp64:
        fp64_stage(backend, x, scalar, gene, w, None)
        print(f"\n{'ALL PASS' if not FAILED else 'FAILED: ' + ', '.join(FAILED)}", flush=True)
        return 1 if FAILED else 0
    vocab = json.load(open(os.path.join(backend.model_dir, "vocab.json")))
    seq = backend._read_case(gene.chrom, w.start, w.length)
    tok_np = tokens_of(seq, vocab)
    lower, n_mask = backend._win["lower"], backend._win["n_mask"]
    with torch.no_grad():
        emb = backend.engine.embed(torch.as_tensor(x, dtype=torch.float32, device=a.device)[None], lower, n_mask)
        ref_emb = net.embed_layer(torch.as_tensor(tok_np, device=a.device)[None])
    check("embedding from (L, 4) + case == embed_layer(tokens from vocab.json), all 1,048,576 positions", torch.equal(emb, ref_emb))
    del emb, ref_emb
    t1 = time.time()
    y = backend.forward(x, 1)
    print(f"lean forward: {time.time() - t1:.0f} s, y {y.shape}, finite {np.isfinite(y).all()}", flush=True)
    check("forward finite, (393,216, T)", y.shape == (meta.n_bins, len(backend.track_ids)) and np.isfinite(y).all())
    if a.device.startswith("cuda") and torch.cuda.get_device_properties(torch.device(a.device)).total_memory < 40 * 2 ** 30:
        a.skip_full = True
        print("[SKIP] the authors' full 1 Mb forward does not fit on this card; established on the CPU", flush=True)
    if not a.skip_full:
        t1 = time.time()
        with torch.no_grad():
            out = net(torch.as_tensor(tok_np, device=a.device)[None],
                      conditions_tokens=[torch.as_tensor([backend.track_meta["species_vocabulary"]["human"]], device=a.device)],
                      track_indices=backend.engine.cols, skip_lm_head=True)["bigwig_tracks_logits"][0]
            ref = backend.engine.to_signal(out).cpu().numpy()
        del out
        rel = float(np.abs(y - ref).max() / np.abs(ref).max())
        med = float(np.median(np.abs(y - ref) / np.maximum(np.abs(ref), 1e-6)))
        check("backend.forward == the authors' full forward (max |diff| / max |y| <= 1e-4)", rel <= 1e-4,
              f"max {rel:.2e}, median elementwise {med:.2e}, {time.time() - t1:.0f} s")
        del ref
    u_ref = float(scalar(y))
    # what the soft mask is worth on this readout (no gate: reported)
    y_up = backend.engine.predict(x, torch.zeros_like(lower), n_mask,
                                  np.asarray(sorted(int(b) for b in scalar.bins)) + meta.crop_bins)
    yy = np.zeros((meta.n_bins, y.shape[1]))
    yy[np.asarray(sorted(int(b) for b in scalar.bins))] = y_up
    print(f"scalar with the soft mask {u_ref:.4f}; upper-cased input {float(scalar(yy)):.4f} (log2)", flush=True)

    # ---- 5 gradient
    print("\n5  GRADIENT", flush=True)
    t1 = time.time()
    g = backend.scalar_gradient(x, 1, scalar)
    check("finite (L, 4) input gradient; torch scalar == GENE-SCALAR", g.shape == (meta.seq_len, 4) and np.isfinite(g).all(),
          f"{time.time() - t1:.0f} s, worst scalar rel {backend.gate_worst:.1e}")
    check("gradient's scalar equals the forward's", abs(backend._last_u - u_ref) <= 1e-4, f"{backend._last_u:.6f} vs {u_ref:.6f}")
    tss = int(gene.provided_tss) - w.start
    lo, hi = max(0, tss - 1000), min(meta.seq_len, tss + 1000)
    v = np.zeros_like(x)
    v[lo:hi] = np.sign(g[lo:hi])
    v[lo:hi] -= v[lo:hi].mean(axis=1, keepdims=True)
    ana = float((g * v).sum())
    eps = 1e-3

    def U(xx):
        return float(scalar(backend.forward(xx, 1)))
    num = (U(x + eps * v) - U(x - eps * v)) / (2 * eps)
    rel = abs(num - ana) / max(abs(ana), 1e-12)
    check("central difference of the real scalar along a promoter direction == <grad, v> (fp32: rel <= 1e-2)", rel <= 1e-2,
          f"fd {num:.6e} vs grad {ana:.6e}, rel {rel:.2e}")
    ms = g - g.mean(axis=1, keepdims=True)
    gi = np.abs((ms * x).sum(axis=1))
    k = 2048
    prof = np.add.reduce(gi[: (len(gi) // k) * k].reshape(-1, k), axis=1)
    top = np.argsort(prof)[::-1][:8]
    print("top 2 kb bins of |centred gradient x input|, relative to the TSS (kb):",
          [round((int(t) * k + k // 2 - tss) / 1000, 1) for t in top], flush=True)
    print("share of |g x i| within 2 kb of the TSS:", round(float(gi[max(0, tss - 2000):tss + 2000].sum() / gi.sum()), 3), flush=True)
    for e in enhs[:12]:
        m = e.mid() - w.start
        if 0 <= m < meta.seq_len:
            print(f"  element {gene.chrom}:{e.mid()} ({(e.mid() - w.start - tss) / 1000:+.1f} kb): "
                  f"sum |g x i| +-500 bp / window mean = {gi[max(0, m - 500):m + 500].mean() / gi.mean():.2f}")

    if a.fp64:
        fp64_stage(backend, x, scalar, gene, w, g)
    print(f"\nprovenance: {json.dumps({k: v for k, v in backend.provenance().items() if k in ('lean', 'soft_mask_fraction_mean', 'scalar_gate_worst_rel', 'precision_flags')})}")
    print(f"\n{'ALL PASS' if not FAILED else 'FAILED: ' + ', '.join(FAILED)}", flush=True)
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
