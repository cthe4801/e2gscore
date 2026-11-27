#!/usr/bin/env python3
"""Gates for backend_ntv3 / ntv3_register that need no GPU and no NTv3 weights (only the authors' pinned code files).

    NTV3_WEIGHTS=<root> python tests/test_ntv3_backend.py

A tiny random model is built from the authors' own classes (`_NTv3WithHeads`), so every stage below is the real code. The
tiles are smaller than the window, and the authors' head has its fp32 cast removed wherever a tolerance is below fp32's.
1. TOKENS    x @ E in each position's case equals embed_layer(tokens) for A C G T N in both cases; constants = vocab.json.
2. FORWARD   tiled NTv3Engine.predict equals the authors' full forward (with track_indices), in true fp64.
3. GRADIENT  lean gradient == full autograd through the authors' forward == fp64 central differences of the real scalar:
             one region, two regions, overlapping regions, log and un-logged scalars.
4. INVARIANT tile sizes, chunked attention and host skips do not move the gradient.
5. SENSITIVE a shifted readout, swapped channels, upper-cased input and a zero halo all move the result past the tolerances
             above, so those comparisons can fail.
6. TIES      max-pool is not differentiable at exact ties (inside homopolymers and tandem repeats two adjacent activations are
             equal). With such runs: lean still == full autograd, a central difference avoiding the runs still agrees, and one
             crossing them does not, by the same amount at every h: a kink in the model, not an error in the gradient.
6b. SIGNAL   to_signal equals the README's formula and inverts the documented scaling across the soft-clip knee.
7. REGISTER  model ntv3 is a legal choice; crop_bins = 327,680; strands are positional; other backends' one_hot untouched;
             every track name is in track_metadata.json; replicates > 1 and a folder without the pinned files are refused
             before any weight loads.
"""
import contextlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(HERE, "addons"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

import backend_ntv3 as B
import ntv3_register  # noqa: F401
import score_eg as S
from regions import plan_regions

FAILED = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILED.append(name)


def pinned_dir(*parts):
    """This path under NTV3_WEIGHTS (scripts/fetch_ntv3.py fills it)."""
    root = os.environ.get("NTV3_WEIGHTS")
    p = root and os.path.join(root, *parts)
    if p and os.path.exists(p):
        return p
    raise SystemExit(f"set NTV3_WEIGHTS: {os.path.join(*parts)} is needed (scripts/fetch_ntv3.py)")


OFF = B.load_official(pinned_dir("NTv3_pretrained", B.CODE_REVISION))
TINY = dict(alphabet_size=16, pad_token_id=1, mask_token_id=2, token_embed_dim=8, conv_init_embed_dim=8, embed_dim=16,
            num_downsamples=6, num_layers=2, attention_heads=4, num_kv_heads=2, key_size=8, value_size=8,
            conditions_dims=[], conditions_vocab_size=[21], conditions_names=["species"], species_embed_dim=4,
            enable_trunk_conditioning=False, number_bigwig_tracks=6, bigwigs_per_file_assembly={"hg38": list("abcdef")},
            bed_elements_names=[], bed_num_classes=2, keep_target_center_fraction=0.375, condition_bigwig_head=True,
            condition_annotation_head=False)
L = 16_384          # 128 x 128
CROP = int(0.625 * L) // 2
HUMAN = 19
COLS = [0, 2, 3, 5]
MEAN = np.array([0.5, 2.0, 3.0, 0.25])
RNA = np.array([True, False, True, False])


def tiny_net(seed=0):
    torch.manual_seed(seed)
    net = OFF.modeling._NTv3WithHeads(OFF.configuration.NTv3TracksHeadsTorchConfig(**TINY))
    with torch.no_grad():
        for mod in net.modules():
            if hasattr(mod, "var_ema"):
                mod.var_ema.fill_(1.0)
            if isinstance(mod, OFF.modeling.StandardizedConv1D):
                torch.nn.init.normal_(mod.w, std=0.5)
            if isinstance(mod, torch.nn.Linear):
                torch.nn.init.normal_(mod.weight, std=0.3 / math.sqrt(mod.in_features))
        for lst in (net.bigwig_head.track_bias_layers, net.bigwig_head.layer_norm.modulation_layers):
            for m in lst:
                torch.nn.init.normal_(m.weight, std=0.05)
    net.eval().double()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def tiny_sequence(seed=1):
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, 4, size=L)
    x = np.zeros((L, 4), dtype=np.float64)
    x[np.arange(L), idx] = 1.0
    lower = np.zeros(L, dtype=bool)
    for s in rng.randint(0, L - 300, size=40):      # repeats: runs of lowercase
        lower[s:s + rng.randint(50, 300)] = True
    x[1000:1040] = 0.0                              # a run of N
    n_mask = x.sum(axis=1) == 0
    tok = np.where(lower, np.asarray(B.TOK_LOWER)[idx], np.asarray(B.TOK_UPPER)[idx])
    tok[n_mask] = np.where(lower[n_mask], B.TOK_N[1], B.TOK_N[0])
    return x, torch.as_tensor(lower), torch.as_tensor(n_mask), torch.as_tensor(tok)[None]


def engine(net, **kw):
    kw = {"tile_a": 2048, "tile_c": 1024, **kw}
    return B.NTv3Engine(OFF, net, HUMAN, COLS, MEAN, RNA, device="cpu", **kw)


@contextlib.contextmanager
def fp64_head(net):
    """The authors' head without its `.float()` casts: the same formula, so fp64 tolerances mean something."""
    head = net.bigwig_head

    def forward(z, conditions=None, conditions_masks=None, track_indices=None):
        z = head.layer_norm(z, conditions, conditions_masks)
        logits = torch.nn.functional.linear(z, head.head.weight[track_indices], head.head.bias[track_indices])
        return torch.nn.functional.softplus(logits + head.track_bias_layers[0](conditions[0])[:, track_indices][:, None, :])
    head.forward = forward
    try:
        yield
    finally:
        del head.forward


def full_signal_with_grad(net, eng, x, lower, n_mask):
    """The authors' whole forward, with the embedding replaced by the differentiable override. Plain autograd."""
    orig = net.embed_layer
    x_t = torch.as_tensor(x, dtype=torch.float64)[None].requires_grad_(True)
    emb = eng.embed(x_t, lower, n_mask)

    class Fixed(torch.nn.Module):
        weight = orig.weight

        def forward(self, ids):
            return emb
    net.embed_layer = Fixed()
    try:
        toks = torch.ones(1, L, dtype=torch.long) * 6
        with torch.enable_grad():
            out = net(toks, conditions_tokens=[torch.as_tensor([HUMAN])], track_indices=eng.cols, skip_lm_head=True)
            sig = eng.to_signal(out["bigwig_tracks_logits"][0])
    finally:
        net.embed_layer = orig
    return x_t, sig


def scalar(sig_at, wt, log_scalar):
    t = (sig_at * wt).sum()
    return torch.log(t + 1e-6) if log_scalar else t


def main():
    net = tiny_net()
    eng = engine(net)
    x, lower, n_mask, tok = tiny_sequence()

    # 1 tokens
    with torch.no_grad():
        got = eng.embed(torch.as_tensor(x)[None], lower, n_mask)
        want = net.embed_layer(tok)
    check("tokens: 4-channel embedding == embed_layer(tokens), both cases and N", torch.equal(got, want))
    vocab = json.load(open(pinned_dir("NTv3_tracks_1mb", B.REVISION, "vocab.json")))
    ok = (tuple(vocab[c] for c in "ACGT") == B.TOK_UPPER and tuple(vocab[c] for c in "acgt") == B.TOK_LOWER
          and (vocab["N"], vocab["n"]) == B.TOK_N)
    check("tokens: constants equal vocab.json", ok)

    # 2 forward, in true fp64
    pos = CROP + np.arange(L - 2 * CROP)
    with fp64_head(net):
        pred = eng.predict(x, lower, n_mask, pos)
        with torch.no_grad():
            out = net(tok, conditions_tokens=[torch.as_tensor([HUMAN])], track_indices=eng.cols, skip_lm_head=True)
            ref = eng.to_signal(out["bigwig_tracks_logits"][0]).numpy()
    check("output length = central 37.5 %", ref.shape == (L - 2 * CROP, len(COLS)), str(ref.shape))
    rel = np.abs(pred - ref).max() / np.abs(ref).max()
    check("forward: tiled == authors' full forward (fp64)", rel < 1e-11, f"rel {rel:.2e}")
    with fp64_head(net):
        pm = engine(net, q_chunk=64).predict(x, lower, n_mask, pos)
    r = np.abs(pm - ref).max() / np.abs(ref).max()
    check("forward: query chunks do not change it", r < 1e-11, f"rel {r:.2e}")

    # 3 gradient
    wt_np = np.full(4, 0.25)
    wt = torch.as_tensor(wt_np)
    two = np.concatenate([np.arange(5200, 5300), np.arange(10000, 10080)])
    overlap = np.concatenate([np.arange(5200, 5300), np.arange(9400, 9500)])
    cases = {"one region, log": (np.arange(8000, 8100), True, 1),
             "two regions, log": (two, True, 2),
             "two regions, un-logged": (two, False, 2),
             "overlapping halos, log": (overlap, True, 2)}
    rng = np.random.RandomState(0)
    with fp64_head(net):
        x_t, sig = full_signal_with_grad(net, eng, x, lower, n_mask)
        for name, (ps, log_scalar, n_regions) in cases.items():
            check(f"[{name}] planned regions", len(plan_regions(ps, L)) == n_regions, str(len(plan_regions(ps, L))))
            u_full = scalar(sig[torch.as_tensor(ps - CROP)], wt, log_scalar)
            g_full, = torch.autograd.grad(u_full, x_t, retain_graph=True)
            g_full = g_full[0].numpy()
            g_lean, _, u_lean = eng.gradient(x, lower, n_mask, ps, wt_np, log_scalar, "e", 0.0, 1e-6)
            rg = np.abs(g_lean - g_full).max() / np.abs(g_full).max()
            check(f"[{name}] lean == full autograd", rg < 1e-11, f"rel {rg:.2e}")
            u_f = float(u_full.detach())
            check(f"[{name}] scalar matches", abs(u_lean - u_f) < 1e-11 * max(1, abs(u_f)))
            for tag in ("random direction", "near the readout"):
                d = rng.randn(L, 4)
                if tag == "near the readout":
                    keep = np.zeros((L, 4))
                    keep[int(ps[0]) - 200:int(ps[0]) + 200] = 1.0
                    d = d * keep
                d /= np.linalg.norm(d)
                h = 1e-5

                def U(z):
                    return float(scalar(torch.as_tensor(eng.predict(z, lower, n_mask, ps)), wt, log_scalar))
                fd = (U(x + h * d) - U(x - h * d)) / (2 * h)
                an = float((g_lean * d).sum())
                r = abs(fd - an) / max(abs(an), 1e-12)
                check(f"[{name}, {tag}] fp64 central difference (h=1e-5)", r < 1e-5, f"fd {fd:.6e} an {an:.6e} rel {r:.1e}")

        # 4 invariance
        ps, log_scalar, _ = cases["two regions, log"]
        g0, y0, _ = eng.gradient(x, lower, n_mask, ps, wt_np, log_scalar, "e", 0.0, 1e-6)
        for kw in (dict(tile_c=4096), dict(tile_a=4096, tile_c=16384), dict(q_chunk=64), dict(skips_on_host=True),
                   dict(enc_halo=1024)):
            g1, _, _ = engine(net, **kw).gradient(x, lower, n_mask, ps, wt_np, log_scalar, "e", 0.0, 1e-6)
            r = np.abs(g1 - g0).max() / np.abs(g0).max()
            check(f"gradient invariant to {kw}", r < 1e-11, f"rel {r:.2e}")
        g2, _, _ = eng.gradient(x, lower, n_mask, ps, wt_np, log_scalar, "2", 0.0, 1e-6)
        check("log2 scalar: the log-e gradient / ln 2", np.abs(g2 * math.log(2) - g0).max() / np.abs(g0).max() < 1e-12)
        check("N rows carry zero gradient", np.abs(g0[1000:1040]).max() == 0.0)
        check("the tower reaches the flanks", np.abs(g0[100:400]).max() > 0)

        # 5 sensitivity: each wrong setting must exceed the tolerances above
        ps1 = np.arange(8000, 8100)
        base = eng.predict(x, lower, n_mask, ps1)

        def moved(y):
            return float(np.abs(y - base).max() / np.abs(base).max())
        for name, y in (("readout 64 bp off", eng.predict(x, lower, n_mask, ps1 - 64)),
                        ("channels C and G swapped", eng.predict(x[:, [0, 2, 1, 3]], lower, n_mask, ps1)),
                        ("upper-cased input", eng.predict(x, torch.zeros_like(lower), n_mask, ps1))):
            check(f"sensitive: {name}", moved(y) > 1e-3, f"{moved(y):.2e}")
        y_h = engine(net, tile_a=2048, enc_halo=0).predict(x, lower, n_mask, ps1)
        check("sensitive: forward with no encoder halo differs", moved(y_h) > 1e-6, f"{moved(y_h):.2e}")
        g_h, _, _ = engine(net, tile_c=1024, enc_halo=0).gradient(x, lower, n_mask, ps, wt_np, log_scalar, "e", 0.0, 1e-6)
        r = np.abs(g_h - g0).max() / np.abs(g0).max()
        check("sensitive: gradient with no encoder halo differs", r > 1e-6, f"{r:.2e}")

        # 6 ties
        z = x.copy()
        z[7000:7200] = 0.0
        z[7000:7200, 0] = 1.0                                   # poly-A
        z[9000:9200] = 0.0
        z[9000:9200:2, 0] = 1.0
        z[9001:9200:2, 3] = 1.0                                 # (AT)n
        lo = lower.clone()
        lo[7000:7200] = False
        lo[9000:9200] = False
        nm = torch.as_tensor(z.sum(1) == 0)
        ps1 = np.arange(8000, 8100)
        gz, _, _ = eng.gradient(z, lo, nm, ps1, wt_np, True, "e", 0.0, 1e-6)
        xt_z, sig_z = full_signal_with_grad(net, eng, z, lo, nm)
        gf_z, = torch.autograd.grad(scalar(sig_z[torch.as_tensor(ps1 - CROP)], wt, True), xt_z)
        r = float(np.abs(gz - gf_z[0].numpy()).max() / np.abs(gz).max())
        check("ties: lean == full autograd", r < 1e-11, f"rel {r:.2e}")

        def rel_fd(d, h):
            def Uz(q):
                return float(scalar(torch.as_tensor(eng.predict(q, lo, nm, ps1)), wt, True))
            fd = (Uz(z + h * d) - Uz(z - h * d)) / (2 * h)
            an = float((gz * d).sum())
            return abs(fd - an) / abs(an)
        d = rng.randn(L, 4)
        d /= np.linalg.norm(d)
        keep = np.ones((L, 4))
        keep[6300:7900] = 0.0
        keep[8300:9900] = 0.0
        d_off = d * keep
        d_off /= np.linalg.norm(d_off)
        r_off = rel_fd(d_off, 1e-5)
        check("ties: central difference avoiding the runs +-700 bp agrees", r_off < 1e-5, f"rel {r_off:.1e}")
        r5, r6 = rel_fd(d, 1e-5), rel_fd(d, 1e-6)
        check("ties: one crossing them shows the kink, the same at both h", r5 > 1e-5 and abs(r5 - r6) < 0.2 * r5,
              f"h=1e-5 {r5:.2e}, h=1e-6 {r6:.2e}")

    # the shipped fp32 head: lean still equals full autograd, to fp32
    x_t, sig = full_signal_with_grad(net, eng, x, lower, n_mask)
    ps, log_scalar, _ = cases["two regions, log"]
    g_full, = torch.autograd.grad(scalar(sig[torch.as_tensor(ps - CROP)], wt, log_scalar), x_t)
    g_lean, _, _ = eng.gradient(x, lower, n_mask, ps, wt_np, log_scalar, "e", 0.0, 1e-6)
    r = np.abs(g_lean - g_full[0].numpy()).max() / np.abs(g_full).max()
    check("shipped head (fp32 cast): lean == full autograd", float(r) < 1e-6, f"rel {float(r):.2e}")

    # 6b signal
    y = np.concatenate([np.linspace(0.001, 30.0, 400)[:, None]] * 4, axis=1)
    readme = np.where(y > 10, (y + 10) ** 2 / 40, y)
    readme = np.where(RNA, readme ** (1 / 0.75), readme) * MEAN
    r = float(np.abs(eng.to_signal(torch.as_tensor(y)).numpy() - readme).max() / readme.max())
    check("to_signal == the README's formula", r < 1e-14, f"rel {r:.1e}")
    sig_true = torch.logspace(-3, 3, 200, dtype=torch.float64)[:, None].repeat(1, 4) * eng.mean
    yy = sig_true / eng.mean
    yy = torch.where(eng.is_rna, yy ** 0.75, yy)
    yy = torch.where(yy > 10, 2 * torch.sqrt(10 * yy) - 10, yy)
    check("to_signal inverts target_scaling across the knee at 10",
          float(((eng.to_signal(yy) - sig_true) / sig_true).abs().max()) < 1e-10)

    # 7 register
    meta = S.MODEL_META["ntv3"]
    check("registered", "ntv3" in S.PARAMS["model"].choices and "ntv3" in S.BACKEND_REQUIREMENTS)
    check("crop_bins 327,680; n_bins 393,216", meta.crop_bins == 327_680 and meta.n_bins == 393_216)
    check("crop as the authors' crop_sequence_center",
          OFF.modeling.crop_sequence_center(torch.zeros(1, 1_048_576, 1), 0.375).shape[1] == 393_216
          and int(0.625 * 1_048_576) // 2 == 327_680)
    for key, samples in B.TRACK_SAMPLES.items():
        st = meta.track_strand_by_set[key]
        n = len(samples)
        check(f"{key}: +, then -, positional", meta.tracks[key] == tuple(range(2 * n))
              and [st[i] for i in range(2 * n)] == ["+"] * n + ["-"] * n
              and B.track_names(key)[:n] == [s + "_P" for s in samples] and B.track_names(key)[n:] == [s + "_M" for s in samples])
    names = json.load(open(pinned_dir("NTv3_tracks_1mb", B.REVISION, "track_metadata.json")))["bigwigs_per_file_assembly"]["hg38"]
    miss = [t for k in B.TRACK_SAMPLES for t in B.track_names(k) if t not in names]
    check("every track name is in track_metadata.json", not miss, str(miss))

    class Other(S.Backend):
        SYNTHETIC_SEQUENCE = True

    class G:
        chrom, gid = "chr1", "g"

    class W:
        start, length = 0, 128
    check("one_hot wrapper leaves other backends alone", S.one_hot(W, G, Other()).shape == (128, 4))

    def refusal(fn):
        try:
            fn()
        except S.ConfigError as e:
            return str(e)
        return ""
    theta = S.fill_defaults(S.load_config(os.path.join(HERE, "configs", "preprint", "gschwind-t1-ntv3-rna.yaml")))
    msg = refusal(lambda: B.NTv3Backend(meta, dict(theta, replicates=4), device="cpu"))
    check("replicates > 1 refused before the weights load", "one checkpoint" in msg, msg)
    msg = refusal(lambda: B.resolve_dirs(os.path.join(HERE, "tests")))
    check("a folder without the pinned files is refused, naming it", "not under NTV3_WEIGHTS=" in msg, msg)

    print(f"\n{'ALL PASS' if not FAILED else 'FAILED: ' + ', '.join(FAILED)}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
